"""Backward VLA idea (side direction C): train the amortized inverse of the frozen PFN, then evaluate it.

One member = one variant (B0, B1, B2, B3, B1g) and one training seed:
1. label-free training on fresh prior contexts (`inverse/train.py`); the weights are an artifact;
2. Q1 / Q4: on context banks per (source, d, n-bucket), the reference optimum, the module's proposal, the
   baselines (probe-argmax, BoTorch-style) and the polish gap, per context (table `contexts`);
3. Q1b (optional, `bo.n_tasks > 0`): a q = 1 BO loop with LogEI, same tasks and initial designs for every
   proposer (table `bo`).

Context banks and BO tasks are keyed by (split, d, source, bucket), never by the member, so every member
sees the same contexts (paired comparisons). Split 1 is never used for anything that is selected on.
"""

import time
from functools import partial
from typing import Any

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from pfn_repro.checkpoints import load

from ..inverse import eval as E
from ..inverse.module import InverseModule, ModuleConfig, propose
from ..inverse.states import Backbone
from ..inverse.train import TrainConfig, train
from ..tracking.sink import Run
from ..utils.seeding import seed_everything


def _dict(c: DictConfig) -> dict[str, Any]:
    return {str(k): v for k, v in OmegaConf.to_container(c, resolve=True).items()}  # type: ignore[union-attr]


def _bucket_ns(lo: int, hi: int, groups: int, seed: int) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return [int(v) for v in torch.randint(lo, hi + 1, (groups,), generator=g)]


def evaluate_banks(module: InverseModule, bb: Backbone, cfg: DictConfig, variant: str, dev: str) -> pd.DataFrame:
    e = cfg.task.eval
    out = []
    for d in e.ds:
        for source in e.sources:
            for b, (lo, hi) in enumerate(E.N_BUCKETS):
                if b not in e.buckets:
                    continue
                seed = E.bank_seed(e.split, d, source, b)
                groups = max(1, e.per_cell // e.group)
                for gi, n in enumerate(_bucket_ns(lo, hi, groups, seed)):
                    s = seed * 31 + gi
                    if source == "bo":
                        X, Y = E.bo_contexts(bb, d, n, e.group, s, dev)
                    else:
                        X, Y = E.context_bank(source, d, n, e.group, s, dev)
                    ctx = bb.context(X, Y)
                    B = ctx.B
                    x_ref, a_ref, f_ref, s_ref = E.timed(bb, partial(E.reference, bb, ctx, e.ctx_chunk), B)
                    gen = torch.Generator().manual_seed(s)
                    methods = {variant: partial(propose, module, bb, ctx, cfg.task.M, gen)}
                    for m in e.Ms:  # fewer starts at inference: the accuracy-vs-cost plane
                        if m != cfg.task.M:
                            methods[f"{variant}@M{m}"] = partial(propose, module, bb, ctx, m, gen)
                    if e.baselines:
                        methods["probe_argmax"] = partial(E.probe_argmax, bb, ctx, e.ctx_chunk)
                        methods["botorch"] = partial(E.botorch, bb, ctx, e.ctx_chunk)
                    for name, fn in methods.items():
                        x, a, fwd, sec = E.timed(bb, fn, B)
                        extra = {}
                        if name == variant or e.polish_baselines:
                            extra["polish_gap"] = E.polish(bb, ctx, x, e.polish_iters, e.ctx_chunk) - a
                        df = E.rows_for(name, x, a, x_ref, a_ref, fwd, sec, e.near_tie, e.hit_radius, extra)
                        df = df.assign(
                            d=d,
                            source=source,
                            bucket=b,
                            n=n,
                            group=gi,
                            ref_fwd=f_ref,
                            ref_sec=s_ref,
                            ctx=range(len(df)),
                        )
                        out.append(df)
    return pd.concat(out, ignore_index=True)


def bo_loop(module: InverseModule, bb: Backbone, cfg: DictConfig, variant: str, dev: str) -> pd.DataFrame:
    """q = 1 BO with LogEI on BNN-prior tasks: n_init shared Sobol points, then T steps, y noise-free (as in
    bo/runner.py). Same tasks and initial designs for every proposer; the module's starts are keyed by
    (task row, seed, step)."""
    from ..bo.runner import initial_design
    from ..bo.tasks import draw_tasks, task_seed

    q = cfg.task.bo
    out = []
    for d in q.ds:
        tasks = draw_tasks(d, [task_seed(q.split, d, i) for i in range(q.n_tasks)]).to(dev)
        n_init = q.n_init_per_d * d
        T = min(q.T, cfg.task.n_max_context - n_init)
        proposers = {variant: None} | ({"botorch": E.botorch} if q.baselines else {})
        for name, base in proposers.items():
            for rep in range(q.reps if base is None else 1):
                X = initial_design(tasks, n_init).to(dev)
                Y = tasks.f(X)
                t0 = time.time()
                for t in range(T):
                    ctx = bb.context(X, Y)
                    if base is None:
                        gen = torch.Generator().manual_seed(1_000_003 * rep + 7_919 * t + d)
                        x, _ = propose(module, bb, ctx, cfg.task.M, gen)
                    else:
                        x, _ = base(bb, ctx, q.ctx_chunk)
                    X = torch.cat([X, x[:, None]], 1)
                    Y = torch.cat([Y, tasks.f(x[:, None])], 1)
                best = torch.cummin(Y, 1).values[:, n_init - 1 :]
                tasks.lower_fstar(Y)
                for i in range(tasks.B):
                    out.append(
                        pd.DataFrame(
                            {
                                "method": name,
                                "rep": rep,
                                "d": d,
                                "task": i,
                                "t": range(T + 1),
                                "best_f": best[i].cpu().numpy(),
                                "sec": (time.time() - t0) / tasks.B,
                            }
                        )
                    )
        fstar = {i: float(tasks.fstar[i]) for i in range(tasks.B)}
        for df in out:
            if (df.d == d).all():
                df["fstar"] = df.task.map(fstar)
    df = pd.concat(out, ignore_index=True)
    df["regret"] = df.best_f - df.fstar
    return df


def inverse(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    dev = t.device if torch.cuda.is_available() or t.device == "cpu" else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = bool(t.tf32)
    torch.backends.cudnn.allow_tf32 = bool(t.tf32)
    seed_everything(cfg.seed)
    pfn, _ = load(t.pfn, dev)
    bb = Backbone(pfn)
    module = InverseModule(ModuleConfig(variant=t.variant, **_dict(t.module)), bb.d_model, bb.L)
    module.to(dev)
    run.log_summary(**{"module/params": sum(p.numel() for p in module.parameters())})

    tr = TrainConfig(**_dict(t.train))
    tr.M = t.M
    summary = train(module, bb, tr, cfg.seed, dev, log=run.log_metrics)
    run.log_summary(**summary)
    path = run.artifacts / "module.pt"
    torch.save({"state": module.state_dict(), "config": OmegaConf.to_container(t)}, path)

    t0 = time.time()
    df = evaluate_banks(module, bb, cfg, t.variant, dev)
    run.log_table("contexts", df)
    run.log_summary(**{"time/eval_s": time.time() - t0})
    uni = df[(df.source == "uniform") & (df.method == t.variant)]
    med = float(uni.rel_regret.median()) if len(uni) else float("nan")
    run.log_summary(**{"final/median_rel_regret": med, "final/fwd": float(uni.fwd.mean()) if len(uni) else 0.0})

    if t.bo.n_tasks > 0:
        t0 = time.time()
        run.log_table("bo", bo_loop(module, bb, cfg, t.variant, dev))
        run.log_summary(**{"time/bo_s": time.time() - t0})
    return med
