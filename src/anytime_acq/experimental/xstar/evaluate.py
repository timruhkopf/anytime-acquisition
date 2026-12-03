"""In-prior evaluation on held-out functions with uniform contexts (handoff §6 E1-E4) and the d = 2 picture book (E2).

Per d: `n_chunks` held-out bank chunks (B functions each); every function is evaluated once in every n-bucket (a
fresh n uniform in the bucket and a fresh uniform design), so buckets are paired over functions. The truth is a
draw from p(x* | f): the bank's x* on relevant coordinates, uniform on irrelevant ones (`bank.truth`).

Methods (S draws each, or one point):
  gen        the generator (EMA weights, Euler with `steps` steps unless a variant says otherwise)
  prior      ignores D: x* of random *training* functions of the same d (irrelevant coordinates uniform)
  random     a uniform point
  incumbent  x of the best observed y (one point)
  jitter     incumbent + N(0, sigma^2) clamped to the box; sigma per (d, bucket) tuned on training functions
  pfn_mean   argmin of the PFN's posterior mean over 2^12 Sobol points (one point)
  genmed     (secondary, not gating) the coordinate-wise median of the generator's draws: a point summary, comparable
             with the point estimators incumbent and pfn_mean
Informativeness per instance: mean over draws of the distance to x* on relevant coordinates, of log10 normalized
regret (raw g, gap to the pool median, floored at 1e-6) and of log10 volume regret (fraction of 2^14 Sobol points
with lower g, floored at 2^-14).
"""

import pandas as pd
import torch
from torch import Tensor, nn

from .bank import Bank, draw_context, truth
from .expert import Expert
from .flow import sample
from .gt import raw, sobol
from .metrics import log10_volume, rel_distance, sbc_ranks, tarp_f
from .states import context_states, logits_from_states

BUCKETS: dict[str, tuple[int, int]] = {
    "1": (1, 1),
    "2-5": (2, 5),
    "6-20": (6, 20),
    "21-50": (21, 50),
    "51-100": (51, 100),
}
METHODS = ("gen", "prior", "random", "incumbent", "jitter", "pfn_mean")
JITTER_GRID = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
N_VOL = 2**14
N_PFN_MEAN = 2**12
NREG_FLOOR = 1e-6


@torch.no_grad()
def pfn_mean_argmin(pfn: nn.Module, H: list[Tensor], d: int, chunk: int = 8) -> Tensor:
    """argmin of the PFN posterior mean over 2^12 Sobol points -> [B, d]."""
    C = sobol(d, N_PFN_MEAN, 17, H[0].device)
    out = []
    for s in range(0, len(H[0]), chunk):
        Hs = [h[s : s + chunk] for h in H]
        mu = pfn.bar_dist.mean(logits_from_states(pfn, Hs, C[None].expand(len(Hs[0]), -1, -1)).float())
        out.append(C[mu.argmin(1)])
    return torch.cat(out)


def _scores(prior, xs: Tensor, lab: dict[str, Tensor], gref: Tensor) -> dict[str, Tensor]:
    g = raw(prior, xs)
    nreg = ((g - lab["f"][:, None]) / (lab["f_med"] - lab["f"]).clamp(min=1e-12)[:, None]).clamp(min=NREG_FLOOR)
    return {
        "dist": rel_distance(xs, lab["x"], lab["relevant"]).mean(1),
        "lognreg": torch.log10(nreg).mean(1),
        "logvol": log10_volume(g, gref).mean(1),
    }


@torch.no_grad()
def tune_jitter(
    pfn: nn.Module, train: Bank, d: int, n_chunks: int, S: int, gen: torch.Generator, device: str
) -> dict[str, float]:
    """sigma per bucket minimizing the median distance to x* on `n_chunks` training chunks."""
    dist: dict[str, dict[float, list[Tensor]]] = {b: {s: [] for s in JITTER_GRID} for b in BUCKETS}
    for c in range(n_chunks):
        prior = train.prior(d, c, device)
        lab = {k: v[c].to(device) for k, v in train.data[d].items() if k != "ids"}
        for b, (lo, hi) in BUCKETS.items():
            n = int(torch.randint(lo, hi + 1, (1,), device=device, generator=gen))
            X, Y = draw_context(prior, n, gen)
            inc = X[torch.arange(len(X), device=device), Y.argmin(1)]
            for s in JITTER_GRID:
                xs = (inc[:, None] + s * torch.randn(len(X), S, d, device=device, generator=gen)).clamp(0, 1)
                dist[b][s].append(rel_distance(xs, lab["x"], lab["relevant"]).mean(1))
    return {b: min(JITTER_GRID, key=lambda s: float(torch.cat(dist[b][s]).median())) for b in BUCKETS}


@torch.no_grad()
def evaluate_d(
    pfn: nn.Module,
    expert: Expert,
    holdout: Bank,
    train: Bank,
    d: int,
    n_chunks: int,
    S: int,
    steps: int,
    variants: list[tuple[int, str]],
    sigma: dict[str, float],
    gen: torch.Generator,
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """-> (inst: one row per (function, bucket); coord: one row per (function, bucket, coordinate);
    hist: interior-value histograms of samples and truth per bucket)."""
    pool = train.data[d]
    pool_x, pool_rel = pool["x"].reshape(-1, d).to(device), pool["relevant"].reshape(-1, d).to(device)
    vol_pts = sobol(d, N_VOL, 19, device)
    inst, coord, hist = [], [], []
    for c in range(n_chunks):
        prior = holdout.prior(d, c, device)
        lab = {k: v[c].to(device) for k, v in holdout.data[d].items() if k != "ids"}
        B = len(lab["x"])
        xt = truth(lab["x"], lab["relevant"], gen)
        xt = torch.where(lab["pinned_lo"], torch.zeros_like(xt), torch.where(lab["pinned_hi"], torch.ones_like(xt), xt))
        gref = raw(prior, vol_pts[None].expand(B, -1, -1)).sort(1).values
        for b, (lo, hi) in BUCKETS.items():
            n = int(torch.randint(lo, hi + 1, (1,), device=device, generator=gen))
            X, Y = draw_context(prior, n, gen)
            H = context_states(pfn, X, Y)
            mem = expert.memory(H)
            xs = {"gen": sample(expert, mem, S, d, gen, steps=steps)}
            idx = torch.randint(len(pool_x), (B, S), device=device, generator=gen)
            xs["prior"] = truth(pool_x[idx], pool_rel[idx], gen)
            xs["random"] = torch.rand(B, S, d, device=device, generator=gen)
            inc = X[torch.arange(B, device=device), Y.argmin(1)]
            xs["incumbent"] = inc[:, None]
            xs["jitter"] = (inc[:, None] + sigma[b] * torch.randn(B, S, d, device=device, generator=gen)).clamp(0, 1)
            xs["pfn_mean"] = pfn_mean_argmin(pfn, H, d)[:, None]
            xs["genmed"] = xs["gen"].median(1).values[:, None]  # secondary (non-gating): a point summary of the draws
            row: dict[str, Tensor] = {}
            for m, x in xs.items():
                for k, v in _scores(prior, x, lab, gref).items():
                    row[f"{k}_{m}"] = v
            g = xs["gen"]
            row["tarp"] = tarp_f(g, xt, gen)
            row["corner_gen"] = ((g == 0) | (g == 1)).all(-1).double().mean(1)
            row["corner_true"] = ((xt == 0) | (xt == 1)).all(-1).double()
            ranks = {"main": sbc_ranks(g, xt, gen)}
            for vs, vm in variants:
                gv = sample(expert, mem, S, d, gen, steps=vs, method=vm)
                key = f"{vm}{vs}"
                row[f"tarp_{key}"] = tarp_f(gv, xt, gen)
                row[f"dist_gen_{key}"] = rel_distance(gv, lab["x"], lab["relevant"]).mean(1)
                ranks[key] = sbc_ranks(gv, xt, gen)
            df = pd.DataFrame({k: v.double().cpu().numpy() for k, v in row.items()})
            df.insert(0, "fid", c * B + torch.arange(B).numpy())
            df.insert(0, "n", n)
            df.insert(0, "bucket", b)
            df.insert(0, "d", d)
            inst.append(df)
            cd = {
                "rank": ranks["main"],
                "pred_lo": (g == 0).double().mean(1),
                "pred_hi": (g == 1).double().mean(1),
                "obs_lo": (xt == 0).double(),
                "obs_hi": (xt == 1).double(),
                "relevant": lab["relevant"].double(),
            }
            cd.update({f"rank_{k}": v for k, v in ranks.items() if k != "main"})
            cdf = pd.DataFrame({k: v.reshape(-1).double().cpu().numpy() for k, v in cd.items()})
            cdf.insert(0, "j", torch.arange(d).repeat(B).numpy())
            cdf.insert(0, "fid", (c * B + torch.arange(B)).repeat_interleave(d).numpy())
            cdf.insert(0, "bucket", b)
            cdf.insert(0, "d", d)
            coord.append(cdf)
            gi = g[(g > 0) & (g < 1)]
            ti = xt[(xt > 0) & (xt < 1)]
            hist.append(
                pd.DataFrame(
                    {
                        "d": d,
                        "bucket": b,
                        "bin": range(20),
                        "gen": torch.histc(gi, 20, 0, 1).cpu().numpy() if len(gi) else 0.0,
                        "truth": torch.histc(ti, 20, 0, 1).cpu().numpy() if len(ti) else 0.0,
                        "gen_total": float(g.numel()),
                        "truth_total": float(xt.numel()),
                    }
                )
            )
    return pd.concat(inst, ignore_index=True), pd.concat(coord, ignore_index=True), pd.concat(hist, ignore_index=True)


@torch.no_grad()
def picture_book(
    pfn: nn.Module,
    expert: Expert,
    holdout: Bank,
    n_funcs: int,
    ns: list[int],
    S: int,
    steps: int,
    grid: int,
    gen: torch.Generator,
    device: str,
) -> dict[str, pd.DataFrame]:
    """d = 2: per function the true f (ECDF scale) and the PFN mean on a grid, the context, x*, and S samples."""
    d = 2
    prior = holdout.prior(d, 0, device)
    lab = {k: v[0].to(device) for k, v in holdout.data[d].items() if k != "ids"}
    g1 = (torch.arange(grid, device=device) + 0.5) / grid
    G = torch.stack(torch.meshgrid(g1, g1, indexing="ij"), -1).reshape(-1, d)
    B = prior.B
    f = prior.evaluate(G[None].expand(B, -1, -1), noise=False)
    grids, ctx, smp = [], [], []
    for i in range(n_funcs):
        n = ns[i % len(ns)]
        X, Y = draw_context(prior, n, gen)  # all B functions; keep function i
        H = context_states(pfn, X[i : i + 1], Y[i : i + 1])
        mu = pfn.bar_dist.mean(logits_from_states(pfn, H, G[None]).float())[0]
        xs = sample(expert, expert.memory(H), S, d, gen, steps=steps)[0]
        grids.append(
            pd.DataFrame({"fid": i, "n": n, "x0": G[:, 0].cpu(), "x1": G[:, 1].cpu(), "f": f[i].cpu(), "mu": mu.cpu()})
        )
        ctx.append(pd.DataFrame({"fid": i, "x0": X[i, :, 0].cpu(), "x1": X[i, :, 1].cpu(), "y": Y[i].cpu()}))
        smp.append(pd.DataFrame({"fid": i, "x0": xs[:, 0].cpu(), "x1": xs[:, 1].cpu()}))
    star = pd.DataFrame(
        {
            "fid": range(n_funcs),
            "x0": lab["x"][:n_funcs, 0].cpu(),
            "x1": lab["x"][:n_funcs, 1].cpu(),
            "rel0": lab["relevant"][:n_funcs, 0].cpu(),
            "rel1": lab["relevant"][:n_funcs, 1].cpu(),
        }
    )
    return {"pb_grid": pd.concat(grids), "pb_ctx": pd.concat(ctx), "pb_samples": pd.concat(smp), "pb_star": star}
