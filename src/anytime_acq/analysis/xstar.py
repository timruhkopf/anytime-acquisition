# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportGeneralTypeIssues=false
"""Gates of the forward x* sampler proof of concept (handoff §7; pre-registered in notebook 19).

G1 calibration, per (d, n-bucket) cell: SBC rank-ECDF max deviation (ranks pooled over coordinates) <= 0.05 and the
   TARP coverage curve within +-0.05 of the diagonal, in >= 80% of the cells; atom reliability (pinned at 0 / at 1,
   pooled over buckets and coordinates, bins with >= 50 entries) within +-0.05 per d.
G2 informativeness: for n >= 6 the generator's median distance to x* is below every baseline's in every d; in
   bucket 21-50 (it holds n = 50) at d <= 3 the median one-draw log10 volume regret is at least 1 below a random
   point's.
G3 BO: at T, the paired win rate of gen_ts over random search >= 0.75 in every d; at q = 1 the median paired
   difference of log10 normalized regret, gen_ts - pfn_ei, <= +0.3; at q = 10 wall-clock per batch below pfn_ei's.
The proof of concept passes (GO) if G1-G3 hold for d <= 3; d = 4-6 are reported, not gating. Calibration alone
failing with G2 and G3 passing is INCONCLUSIVE; otherwise NO-GO.
"""

import numpy as np
import pandas as pd
import torch

from ..experimental.xstar.metrics import coverage_dev, rank_ecdf_dev, reliability

BASELINES = ("prior", "random", "incumbent", "jitter", "pfn_mean")
INFORMATIVE_BUCKETS = ("6-20", "21-50", "51-100")
GATING_D = (1, 2, 3)


def calibration_cells(inst: pd.DataFrame, coord: pd.DataFrame, S: int, variant: str = "") -> pd.DataFrame:
    rk = f"rank_{variant}" if variant else "rank"
    tp = f"tarp_{variant}" if variant else "tarp"
    rows = []
    for (d, b), g in coord.groupby(["d", "bucket"], sort=False):
        r = torch.tensor(g[rk].to_numpy(), dtype=torch.long)
        per_j = [rank_ecdf_dev(torch.tensor(gj[rk].to_numpy(), dtype=torch.long), S) for _, gj in g.groupby("j")]
        f = torch.tensor(inst[(inst.d == d) & (inst.bucket == b)][tp].to_numpy())
        rows.append(
            {
                "d": d,
                "bucket": b,
                "sbc_dev": rank_ecdf_dev(r, S),
                "sbc_dev_max_j": max(per_j),
                "tarp_dev": coverage_dev(f),
                "n_inst": len(f),
            }
        )
    out = pd.DataFrame(rows)
    out["ok"] = (out.sbc_dev <= 0.05) & (out.tarp_dev <= 0.05)
    return out


def atom_reliability(coord: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d, g in coord.groupby("d"):
        pred = torch.tensor(np.concatenate([g.pred_lo.to_numpy(), g.pred_hi.to_numpy()]))
        obs = torch.tensor(np.concatenate([g.obs_lo.to_numpy(), g.obs_hi.to_numpy()]))
        _, dev = reliability(pred, obs)
        rows.append({"d": d, "atom_dev": dev, "mass_pred": float(pred.mean()), "mass_obs": float(obs.mean())})
    out = pd.DataFrame(rows)
    out["ok"] = out.atom_dev <= 0.05
    return out


def informativeness(inst: pd.DataFrame) -> pd.DataFrame:
    """Medians per (d, bucket) of distance, log10 normalized regret and log10 volume regret, per method."""
    rows = []
    for (d, b), g in inst.groupby(["d", "bucket"], sort=False):
        r = {"d": d, "bucket": b}
        for m in ("gen", "genmed", *BASELINES):
            for k in ("dist", "lognreg", "logvol"):
                r[f"{k}_{m}"] = float(g[f"{k}_{m}"].median())
        rows.append(r)
    out = pd.DataFrame(rows)
    out["beats_all_dist"] = np.all([out.dist_gen < out[f"dist_{m}"] for m in BASELINES], axis=0)
    return out


def hier_boot(per: pd.DataFrame, stat, n_boot: int, seed: int = 0) -> tuple[float, float]:
    """Hierarchical bootstrap over tasks, then seeds within task. per: columns task, seed, value."""
    rng = np.random.default_rng(seed)
    tasks = per.task.unique()
    groups = {t: per[per.task == t].value.to_numpy() for t in tasks}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(tasks, len(tasks))
        v = np.concatenate([rng.choice(groups[t], len(groups[t])) for t in pick])
        vals.append(stat(v))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def bo_summary(final: pd.DataFrame, times: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """final: d, q, method, task, seed, lognreg, logvol. -> per (d, q) win rate vs random, paired median vs pfn_ei,
    seconds per batch."""
    rows = []
    for (d, q), g in final.groupby(["d", "q"]):
        p = g.pivot_table(index=["task", "seed"], columns="method", values="lognreg").reset_index()
        win = (p.gen_ts < p.random).astype(float) + 0.5 * (p.gen_ts == p.random)
        dw = pd.DataFrame({"task": p.task, "seed": p.seed, "value": win})
        de = pd.DataFrame({"task": p.task, "seed": p.seed, "value": p.gen_ts - p.pfn_ei})
        r = {
            "d": d,
            "q": q,
            "win_vs_random": float(win.mean()),
            "win_ci": hier_boot(dw, np.mean, n_boot),
            "med_vs_ei": float(de.value.median()),
            "med_vs_ei_ci": hier_boot(de, np.median, n_boot),
        }
        for m in ("gen_ts", "random", "sobol", "pfn_ei"):
            r[f"lognreg_{m}"] = float(p[m].median())
            r[f"sec_{m}"] = float(times[(times.d == d) & (times.q == q) & (times.method == m)].sec.mean())
        rows.append(r)
    return pd.DataFrame(rows)


def verdict(cells: pd.DataFrame, atoms: pd.DataFrame, info: pd.DataFrame, bo: pd.DataFrame) -> dict[str, object]:
    gd = list(GATING_D)
    c = cells[cells.d.isin(gd)]
    g1 = bool(c.ok.mean() >= 0.8) and bool(atoms[atoms.d.isin(gd)].ok.all())
    inf = info[info.d.isin(gd)]
    g2a = bool(inf[inf.bucket.isin(INFORMATIVE_BUCKETS)].beats_all_dist.all())
    i50 = inf[inf.bucket == "21-50"]
    g2b = bool((i50.logvol_gen <= i50.logvol_random - 1).all())
    g2 = g2a and g2b
    b = bo[bo.d.isin(gd)]
    g3a = bool((b.win_vs_random >= 0.75).all())
    g3b = bool((b[b.q == 1].med_vs_ei <= 0.3).all())
    g3c = bool((b[b.q == 10].sec_gen_ts < b[b.q == 10].sec_pfn_ei).all())
    g3 = g3a and g3b and g3c
    v = "GO" if g1 and g2 and g3 else ("INCONCLUSIVE" if g2 and g3 else "NO-GO")
    return {
        "verdict": v,
        "G1": g1,
        "G1_cells": float(c.ok.mean()),
        "G1_atoms": bool(atoms[atoms.d.isin(gd)].ok.all()),
        "G2": g2,
        "G2_dist": g2a,
        "G2_vol": g2b,
        "G3": g3,
        "G3_win": g3a,
        "G3_vs_ei": g3b,
        "G3_time": g3c,
    }
