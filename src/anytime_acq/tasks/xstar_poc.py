"""Forward VLA-style optimum sampler, proof of concept (side direction C; decision 0011; handoff
docs/context/handoff_C_fwd_xstar_vla.md; pre-registration notebooks/19_2026-12-03_xstar_poc.ipynb).

`task.part`:
- `gt`   (G0, handoff §3.2): production vs reference ground-truth optimizer on the held-out bank functions, per d.
         Tables `gt` (per function and production spec) and `gt_summary`.
- `main` (§3.3-§6): build the training and held-out banks with the production optimizer, train the expert by flow
         matching on the frozen `pfn_large`, evaluate E1-E4 on held-out functions (tables `inst`, `coord`, `hist`,
         `cells`, `atoms`, `info`), the d = 2 picture book (`pb_*`), and the BO study E5 (`bo_curves`, `bo_final`,
         `bo_times`, `bo`). Verdict per analysis/xstar.py. Artifacts: `bank.pt`, `expert.pt`.
"""

import time
from typing import Any

import pandas as pd
import torch
from omegaconf import DictConfig
from pfn_repro.checkpoints import load

from ..analysis.xstar import atom_reliability, bo_summary, calibration_cells, informativeness, verdict
from ..bo.engine import Engine
from ..bo.tasks import draw_tasks, task_seed
from ..experimental.ei_opt import RefineSpec
from ..experimental.xstar import bo as xbo
from ..experimental.xstar.bank import Bank, build, chunk_prior
from ..experimental.xstar.evaluate import evaluate_d, picture_book, tune_jitter
from ..experimental.xstar.expert import Expert, ExpertSpec
from ..experimental.xstar.flow import TrainSpec, train
from ..experimental.xstar.gt import GTSpec, normalized_gap, optimize, raw, reference_spec, sobol
from ..tracking.sink import Run
from ..utils.seeding import seed_everything
from .api import _dict
from .bo import _candidates


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def gt_validation(cfg: DictConfig, run: Run) -> float:
    t, g = cfg.task, cfg.task.gt_validate
    rows = []
    specs: list[dict[str, Any]] = [_dict(s) for s in g.production]
    for d in [int(x) for x in g.ds]:
        for c in range(int(g.n_chunks)):
            prior = chunk_prior("holdout", d, c, int(t.bank.chunk), t.device)
            _sync(t.device)
            t0 = time.time()
            with torch.enable_grad():
                ref = optimize(prior, reference_spec(d))
            _sync(t.device)
            t_ref = time.time() - t0
            F_ref = prior.evaluate(ref.x[:, None], noise=False)[:, 0]
            for k, sp in enumerate(specs):
                t0 = time.time()
                with torch.enable_grad():
                    prod = optimize(prior, GTSpec(**sp))
                _sync(t.device)
                t_prod = time.time() - t0
                best = torch.minimum(ref.f, prod.f)
                rel = ref.relevant
                F_prod = prior.evaluate(prod.x[:, None], noise=False)[:, 0]
                loc = ((prod.x - ref.x).abs() * rel).amax(1)
                npin = (ref.pinned_lo | ref.pinned_hi).sum(1)
                nrel = rel.sum(1)
                rows.append(
                    pd.DataFrame(
                        {
                            "d": d,
                            "spec": k,
                            "fid": c * prior.B + torch.arange(prior.B).numpy(),
                            "gap_prod": normalized_gap(prod.f, best, ref.f_med).cpu().numpy(),
                            "gap_ref": normalized_gap(ref.f, best, ref.f_med).cpu().numpy(),
                            "Fgap": (F_prod - F_ref).cpu().numpy(),
                            "F_ref": F_ref.cpu().numpy(),
                            "loc_inf": loc.cpu().numpy(),
                            "n_rel": nrel.cpu().numpy(),
                            "n_pinned": npin.cpu().numpy(),
                            "corner": ((npin == nrel) & (nrel > 0)).cpu().numpy(),
                            "interior": (npin == 0).cpu().numpy(),
                            "sec_ref": t_ref / prior.B,
                            "sec_prod": t_prod / prior.B,
                        }
                    )
                )
            print(f"gt d={d} chunk {c}: ref {t_ref:.1f}s", flush=True)
    df = pd.concat(rows, ignore_index=True)
    tol = float(g.miss_tol)
    df["miss"] = df.gap_prod > tol
    df["near_tie"] = (df.gap_prod <= tol) & (df.loc_inf > float(g.far))
    df["ref_miss"] = df.gap_ref > tol
    summ = (
        df.groupby(["spec", "d"])
        .agg(
            n=("fid", "size"),
            miss=("miss", "mean"),
            near_tie=("near_tie", "mean"),
            ref_miss=("ref_miss", "mean"),
            gap_p99=("gap_prod", lambda s: s.quantile(0.99)),
            Fgap_max=("Fgap", "max"),
            pinned_frac=("n_pinned", "sum"),
            rel=("n_rel", "sum"),
            corner=("corner", "mean"),
            interior=("interior", "mean"),
            F_ref_zero=("F_ref", lambda s: (s <= 0).mean()),
            sec_prod=("sec_prod", "mean"),
            sec_ref=("sec_ref", "mean"),
        )
        .reset_index()
    )
    summ["pinned_frac"] = summ.pinned_frac / summ.rel
    summ = summ.drop(columns="rel")
    summ["spec_json"] = [str(specs[int(k)]) for k in summ.spec]
    run.log_table("gt", df)
    run.log_table("gt_summary", summ)
    ok = summ[summ.spec == 0].miss.max()
    run.log_summary(**{"G0/max_miss_spec0": float(ok)})
    print(summ.to_string(), flush=True)
    return float(ok)


def bo_study(cfg: DictConfig, pfn, expert: Expert, run: Run) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    t, b = cfg.task, cfg.task.bo
    engine = Engine(pfn, None, _candidates(t.candidates), base_seed=int(cfg.seed), chunk=int(t.chunk))
    S, T = int(b.n_seeds), int(b.T)
    curves, finals, times = [], [], []
    for d in [int(x) for x in b.ds]:
        seeds = [task_seed(int(b.split), d, int(b.task_offset) + i) for i in range(int(b.n_tasks))]
        with torch.enable_grad():
            tasks = draw_tasks(d, seeds, n_dense=4096, n_refine=4, refine_steps=20).to(t.device)
        with torch.enable_grad():
            ref = optimize(tasks.prior, reference_spec(d))
        gref = raw(tasks.prior, sobol(d, 2**14, 19, t.device)[None].expand(tasks.B, -1, -1)).sort(1).values
        res = {}
        for q in [int(x) for x in b.qs]:
            for m in xbo.METHODS:
                best, secs = xbo.run(
                    tasks,
                    m,
                    q,
                    T,
                    S,
                    pfn,
                    expert,
                    engine,
                    t.device,
                    steps=int(t.eval.steps),
                    refine=RefineSpec(**_dict(b.refine)),
                    seed=int(cfg.seed) + 1,
                )
                res[(q, m)] = best
                times.append(pd.DataFrame({"d": d, "q": q, "method": m, "batch": range(len(secs)), "sec": secs}))
                print(f"bo d={d} q={q} {m}: {sum(secs):.1f}s", flush=True)
        gstar = torch.minimum(
            ref.f, torch.stack([v[:, -1].view(S, -1).min(0).values for v in res.values()]).min(0).values
        )
        L = tasks.B * S
        gs = gstar.repeat(S)
        gm = ref.f_med.repeat(S)
        for (q, m), best in res.items():
            nreg = ((best - gs[:, None]) / (gm - gs).clamp(min=1e-12)[:, None]).clamp(min=1e-6)
            k = torch.searchsorted(gref.repeat(S, 1).contiguous(), best[:, -1:].contiguous()).clamp(min=1)[:, 0]
            lane = torch.arange(L)
            finals.append(
                pd.DataFrame(
                    {
                        "d": d,
                        "q": q,
                        "method": m,
                        "task": (lane % tasks.B).numpy(),
                        "seed": (lane // tasks.B).numpy(),
                        "lognreg": torch.log10(nreg[:, -1]).cpu().numpy(),
                        "logvol": torch.log10(k.double() / gref.shape[1]).cpu().numpy(),
                    }
                )
            )
            ln = torch.log10(nreg)
            evals = [q * (i + 1) for i in range(best.shape[1])]
            curves.append(
                pd.DataFrame(
                    {
                        "d": d,
                        "q": q,
                        "method": m,
                        "evals": evals,
                        "mean_lognreg": ln.mean(0).cpu().numpy(),
                        "median_lognreg": ln.median(0).values.cpu().numpy(),
                    }
                )
            )
    return (
        pd.concat(curves, ignore_index=True),
        pd.concat(finals, ignore_index=True),
        pd.concat(times, ignore_index=True),
    )


# Retraining ablations (hand-off §8), one sweep axis `task.ablation`: name -> (section, key, value) overrides.
ABLATIONS: dict[str, list[tuple[str, str, Any]]] = {
    "none": [],
    "push0": [("train", "push", 0.0)],  # push-out off: the target has exact atoms
    "push05": [("train", "push", 0.05)],  # wider push-out layer: robust to the flow's smoothing at the faces
    "push10": [("train", "push", 0.1)],
    "randinit": [("expert", "init_from_backbone", False)],
    "beta": [("train", "tau", "beta")],  # pi0's shifted Beta for tau
    "k2": [("train", "K", 2)],  # noisy copies per context
    "w64": [("expert", "width", 64)],
    "w256": [("expert", "width", 256)],
}


def _print(s: str) -> None:
    print(s, flush=True)


def _logger(run: Run):
    def log(row: dict, step: int) -> None:
        run.log_metrics({"train/loss": row["loss"]}, step)
        print(row, flush=True)

    return log


def xstar_poc(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    seed_everything(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(t.tf32)
    torch.backends.cudnn.allow_tf32 = bool(t.tf32)
    if t.part == "gt":
        return gt_validation(cfg, run)
    pfn = load(t.pfn)[0].to(t.device).eval()
    for p in pfn.parameters():
        p.requires_grad_(False)
    bk, ds = t.bank, [int(x) for x in t.train.ds]
    spec = GTSpec(**_dict(bk.production))
    t0 = time.time()
    if bk.get("load"):  # ablations: reuse an earlier member's banks (same seeds, spec and device type)
        st = torch.load(str(bk.load), weights_only=False)
        assert st["spec"] == _dict(bk.production), "bank built with another production spec"
        tr_bank, ho_bank = Bank.from_state(st["train"]), Bank.from_state(st["holdout"])
        assert all(tr_bank.n_chunks(d) == int(bk.n_train_chunks) for d in ds)
    else:
        tr_bank = build("train", ds, int(bk.n_train_chunks), int(bk.chunk), spec, t.device, log=_print)
        ho_bank = build("holdout", ds, int(bk.n_holdout_chunks), int(bk.chunk), spec, t.device, log=_print)
    run.log_summary(**{"time/bank_s": time.time() - t0})
    torch.save(
        {"train": tr_bank.state(), "holdout": ho_bank.state(), "spec": _dict(bk.production)}, run.artifacts / "bank.pt"
    )
    over = {"train": _dict(t.train), "expert": _dict(t.expert)}
    for sec, key, val in ABLATIONS[str(t.get("ablation", "none"))]:
        over[sec][key] = val
    es = ExpertSpec(**over["expert"])
    expert = Expert(pfn, es).to(t.device)
    run.log_summary(expert_params=float(sum(p.numel() for p in expert.parameters())))
    ts = TrainSpec(**over["train"])
    t0 = time.time()
    ema, hist = train(
        pfn,
        expert,
        tr_bank,
        ts,
        t.device,
        int(cfg.seed),
        log=_logger(run),
    )
    run.log_summary(**{"time/train_s": time.time() - t0})
    run.log_table("train", pd.DataFrame(hist))
    torch.save({"state": ema.state_dict(), "spec": over["expert"]}, run.artifacts / "expert.pt")
    ema.eval()
    ev = t.eval
    gen = torch.Generator(device=t.device).manual_seed(int(cfg.seed) + 7)
    S = int(ev.S)
    variants = [(int(v[0]), str(v[1])) for v in ev.variants]
    insts, coords, hists, sig = [], [], [], []
    t0 = time.time()
    for d in [int(x) for x in ev.ds]:
        sigma = tune_jitter(pfn, tr_bank, d, int(ev.jitter_chunks), S, gen, t.device)
        sig.append(pd.DataFrame({"d": d, "bucket": list(sigma), "sigma": list(sigma.values())}))
        inst, coord, hist_ = evaluate_d(
            pfn, ema, ho_bank, tr_bank, d, int(ev.n_chunks), S, int(ev.steps), variants, sigma, gen, t.device
        )
        insts.append(inst)
        coords.append(coord)
        hists.append(hist_)
        print(f"eval d={d} done", flush=True)
    inst, coord = pd.concat(insts, ignore_index=True), pd.concat(coords, ignore_index=True)
    run.log_summary(**{"time/eval_s": time.time() - t0})
    for name, df in {
        "inst": inst,
        "coord": coord,
        "hist": pd.concat(hists, ignore_index=True),
        "jitter_sigma": pd.concat(sig, ignore_index=True),
    }.items():
        run.log_table(name, df)
    if 2 in [int(x) for x in ev.ds]:
        pb = picture_book(
            pfn,
            ema,
            ho_bank,
            int(ev.pb_funcs),
            [int(x) for x in ev.pb_ns],
            S,
            int(ev.steps),
            int(ev.pb_grid),
            gen,
            t.device,
        )
        for k, v in pb.items():
            run.log_table(k, v)
    cells = calibration_cells(inst, coord, S)
    var_cells = (
        pd.concat([calibration_cells(inst, coord, S, f"{m}{s}").assign(variant=f"{m}{s}") for s, m in variants])
        if variants
        else pd.DataFrame()
    )
    atoms, info = atom_reliability(coord), informativeness(inst)
    for name, df in {"cells": cells, "cells_variants": var_cells, "atoms": atoms, "info": info}.items():
        run.log_table(name, df)
    if not bool(t.bo.enabled):
        run.log_summary(**{"G1/cells_ok": float(cells.ok.mean())})
        return float(cells.ok.mean())
    t0 = time.time()
    curves, final, times = bo_study(cfg, pfn, ema, run)
    run.log_summary(**{"time/bo_s": time.time() - t0})
    bo = bo_summary(final, times, int(t.n_boot))
    for name, df in {
        "bo_curves": curves,
        "bo_final": final,
        "bo_times": times,
        "bo": bo.astype({"win_ci": str, "med_vs_ei_ci": str}),
    }.items():
        run.log_table(name, df)
    v = verdict(cells, atoms, info, bo)
    print(v, flush=True)
    run.log_summary(**{k: float(x) for k, x in v.items() if isinstance(x, (bool, int, float))})
    run.set_tags(verdict=v["verdict"])
    return float(v["verdict"] == "GO")
