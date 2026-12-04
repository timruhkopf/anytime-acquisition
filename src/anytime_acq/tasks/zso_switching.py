"""Does ZeroShotOpt switch between its teacher acquisitions within a run? (issue #15, experimental/zso/)

One member = one d. Tasks are ZeroShotOpt's GP test functions (seeds TEST_SEED0 + task_offset + i). Phase 1 runs
the pretrained model on every task (GPU, sequential). Phase 2 (CPU process pool, one job per task and runner)
replays each model trajectory and runs every teacher itself. At every step of every run, it computes all 12
teacher proposals from the same history (labelling replicate 1; a teacher's own action is replicate 0) and
records the distances of the action taken to them.

Runners: `model` (the pretrained state model, `Model/ZeroShotOptState/ckpt.pt`, through the ported sampler),
`model_ref` (the authors' published trajectories of their non-state model `Agent_20D_Large_Trajminmax` on the
same seeds, `Data/Test/test_500_full/gp_<d>d_40/`, replayed: no port of ours involved), and the 12 teachers.

Tables: `steps` (d, task, seed, runner, t, x_*, y, dist_<teacher>, d_min, margin, spread, d_rand; one row per BO
step, t = 0..n_steps-1, the history before step t has n_init + t points), `init` (the initial design's y per task),
`run_stats` (labels/run statistics, experimental/zso/labels.py), `reference` (the authors' published best y per
seed for their model and teachers: a check of our teacher port).
"""

import hashlib
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

from ..experimental.zso.labels import add_labels, run_stats, step_record
from ..experimental.zso.reference import MODEL_FILE, load_reference
from ..experimental.zso.tasks import TEST_SEED0, make_task
from ..experimental.zso.teachers import TEACHERS, all_proposals, fit_both, teacher_proposal
from ..tracking.sink import Run

MODEL = "model"
MODEL_REF = "model_ref"
RUNNERS = (MODEL, MODEL_REF, *TEACHERS)


def key(task_seed: int, runner: str, t: int, rep: int) -> int:
    """Seed of one proposal: (task, runner, step, replicate). rep 0 = the action taken, rep 1 = labelling."""
    return ((task_seed - TEST_SEED0) * 100 + RUNNERS.index(runner)) * 1000 * 4 + t * 4 + rep


def model_trajectory(policy, d: int, seed: int, n_init: int, n_steps: int) -> np.ndarray:
    """[n_steps, d] actions of the model on task `seed`."""
    task, X, y = make_task(d, seed, n_init)
    acts = []
    for t in range(n_steps):
        gen = torch.Generator().manual_seed(key(seed, MODEL, t, 0))
        a = policy.propose(X, y, n_init + n_steps, n_init, gen)
        acts.append(a)
        X, y = np.vstack([X, a]), np.append(y, task(a))
    return np.stack(acts)


def run_job(args: tuple) -> list[dict]:
    """One (task, runner): the trajectory and, per step, the distances of the action to all teacher proposals."""
    d, task_i, seed, runner, n_init, n_steps, actions = args
    torch.set_num_threads(1)
    task, X, y = make_task(d, seed, n_init)
    rng = np.random.default_rng(key(seed, runner, 0, 2))
    rows = []
    for t in range(n_steps):
        gps = fit_both(X, y)
        P = all_proposals(gps, len(X), key(seed, runner, t, 1))
        if runner in (MODEL, MODEL_REF):
            a = np.asarray(actions[t], dtype=np.float64)
        else:
            a = teacher_proposal(gps, runner, len(X), key(seed, runner, t, 0))
        rec = step_record(a, P, rng.uniform(-1, 1, d))
        f = task(a)
        rows.append(
            {"d": d, "task": task_i, "seed": seed, "runner": runner, "t": t}
            | {f"x_{k}": float(a[k]) for k in range(d)}
            | {"y": f}
            | rec
        )
        X, y = np.vstack([X, a]), np.append(y, f)
    return rows


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def zso_switching(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    from ..experimental.zso.model import ZsoPolicy

    ckpt = os.environ.get("ANYTIME_ACQ_ZSO_CKPT", t.ckpt)
    if not ckpt or not Path(ckpt).exists():
        raise FileNotFoundError(f"ZeroShotOpt checkpoint not found: {ckpt!r} (ANYTIME_ACQ_ZSO_CKPT or task.ckpt)")
    run.set_tags(zso_ckpt_sha256=_sha256(ckpt), zso_commit=t.zso_commit)
    runners = list(RUNNERS) if t.runners == "all" else list(t.runners)
    seeds = [TEST_SEED0 + t.task_offset + i for i in range(t.n_tasks)]

    init = []
    for i, s in enumerate(seeds):
        _, _, y0 = make_task(t.d, s, t.n_init)
        init += [{"d": t.d, "task": i, "seed": s, "i": j, "y": float(v)} for j, v in enumerate(y0)]
    run.log_table("init", pd.DataFrame(init))

    trajs: dict[int, np.ndarray | None] = {i: None for i in range(len(seeds))}
    ref_trajs: dict[int, np.ndarray] = {}
    # the published runs have 40 steps; shorter (smoke) runs replay their first n_steps actions
    ref_dir = Path(os.environ.get("ANYTIME_ACQ_ZSO_REF") or str(t.ref_dir)) / f"gp_{t.d}d_40"
    if MODEL_REF in runners:
        by_seed = {int(p["seed"]): p for p in load_reference(ref_dir / MODEL_FILE)}
        ref_rows = []
        for f in sorted(ref_dir.glob("*_outputs.pkl")):
            who = MODEL_REF if f.name == MODEL_FILE else f.name.removesuffix("_outputs.pkl").removeprefix("gp-")
            for p in load_reference(f):
                if int(p["seed"]) in seeds:
                    out = np.asarray(p["outputs"], dtype=float)
                    ref_rows.append(
                        {"d": t.d, "seed": int(p["seed"]), "runner": who, "best": float(np.nanmin(out[t.n_init :]))}
                    )
        run.log_table("reference", pd.DataFrame(ref_rows))
        for i, s in enumerate(seeds):
            acts = np.asarray(by_seed[s]["actions"], dtype=np.float64)
            _, X0, _ = make_task(t.d, s, t.n_init)
            if not np.allclose(acts[: t.n_init], X0):
                raise ValueError(f"reference initial design differs from ours for seed {s}")
            ref_trajs[i] = acts[t.n_init : t.n_init + t.n_steps]
    if MODEL in runners:
        torch.backends.cuda.matmul.allow_tf32 = False  # fp32 (CLAUDE.md)
        torch.backends.cudnn.allow_tf32 = False
        policy = ZsoPolicy.load(ckpt, t.device, t.batch)
        t0 = time.time()
        for i, s in enumerate(seeds):
            trajs[i] = model_trajectory(policy, t.d, s, t.n_init, t.n_steps)
            run.log_metric("progress/model_tasks", i + 1, i + 1)
        run.log_summary(**{"time/model_s": time.time() - t0})
        del policy
        torch.cuda.empty_cache()

    jobs = [
        (t.d, i, s, r, t.n_init, t.n_steps, {MODEL: trajs[i], MODEL_REF: ref_trajs.get(i)}.get(r))
        for i, s in enumerate(seeds)
        for r in runners
    ]
    rows: list[dict] = []
    t0 = time.time()
    with mp.get_context("spawn").Pool(t.workers) as pool:
        for n, res in enumerate(pool.imap_unordered(run_job, jobs), 1):
            rows += res
            run.log_metric("progress/jobs", n, n)
    run.log_summary(**{"time/label_s": time.time() - t0})
    steps = add_labels(pd.DataFrame(rows).sort_values(["task", "runner", "t"]).reset_index(drop=True))
    run.log_table("steps", steps)
    stats = run_stats(steps)
    run.log_table("run_stats", stats)

    primary = stats[stats["level"] == t.primary_level]
    groups = {**{r: [r] for r in runners if r not in TEACHERS}, "teachers": [r for r in runners if r in TEACHERS]}
    summary: dict[str, float] = {}
    for name, members in groups.items():
        sel = pd.Series(primary["runner"]).isin(members)
        summary[f"final/{name}_change_rate"] = float(primary.loc[sel, "change_rate"].mean())
        summary[f"final/{name}_none_close"] = float(steps.loc[steps["runner"].isin(members), "none_close"].mean())
    m = summary.get(f"final/{MODEL}_change_rate", float("nan"))
    run.log_summary(**summary)
    return float(m)
