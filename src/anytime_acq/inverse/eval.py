"""Evaluation: the reference optimum, cheap baselines, the polish gap, context banks and a q = 1 BO loop.

Every optimizer works on the same objective, LogEI of the frozen PFN at the context's incumbent, and is
charged in test-token forward equivalents (`states.Cost`) plus wall-clock.

  reference      LogEI on 2^14 scrambled-Sobol points, bounded L-BFGS-B from the best 32, keep the best
  probe_argmax   best of 2^10 Sobol points
  botorch        512 raw Sobol points, L-BFGS-B from the best 10 (BoTorch's raw_samples / num_restarts; the
                 restarts are the top 10 rather than Boltzmann-sampled), maxiter 200
  polish         10 L-BFGS-B iterations from a proposal: the self-check gap g = a(polish(x)) - a(x)

L-BFGS-B is scipy's, on the sum of LogEI over one context's starts (as BoTorch does), `ctx_chunk` contexts
per call (1 = one problem per context, the faithful setting).
"""

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from .acq import log_ei
from .states import Backbone, Context, take

N_BUCKETS = ((1, 1), (2, 5), (6, 20), (21, 50), (51, 100))


def sobol(d: int, n: int, seed: int = 11) -> torch.Tensor:
    return torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(n)


@torch.no_grad()
def score_points(bb: Backbone, ctx: Context, x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """LogEI at x [B, Q, d] -> [B, Q], in chunks of Q."""
    out = [
        log_ei(bb.bd, bb.probe(ctx, x[:, i : i + chunk]).logits, ctx.inc[:, None]) for i in range(0, x.shape[1], chunk)
    ]
    return torch.cat(out, 1)


def lbfgsb(bb: Backbone, ctx: Context, x0: torch.Tensor, maxiter: int, ctx_chunk: int = 1):
    """Bounded L-BFGS-B from x0 [B, K, d] -> (x [B, K, d], LogEI [B, K]). Each function+gradient call
    costs 3 forwards per point."""
    B, K, d = x0.shape
    xs, As = [], []
    for s in range(0, B, ctx_chunk):
        rows = torch.arange(s, min(B, s + ctx_chunk), device=x0.device)
        c = take(ctx, rows)
        shape = (len(rows), K, d)

        def fun(z: np.ndarray, c=c, shape=shape) -> tuple[float, np.ndarray]:
            x = torch.tensor(z, dtype=torch.float32, device=x0.device).view(shape).requires_grad_(True)
            a = log_ei(bb.bd, bb.probe(c, x).logits, c.inc[:, None])
            (g,) = torch.autograd.grad(-a.sum(), x)
            bb.count_backward(x.shape[0] * x.shape[1])
            return float(-a.detach().sum()), g.double().cpu().numpy().ravel()

        z0 = x0[rows].double().cpu().numpy().ravel()
        res = minimize(
            fun, z0, jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * z0.size, options={"maxiter": maxiter}
        )
        x = torch.tensor(res.x, dtype=torch.float32, device=x0.device).view(shape).clamp(0, 1)
        xs.append(x)
        As.append(score_points(bb, c, x))
    return torch.cat(xs), torch.cat(As)


def _best(x: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    j = a.argmax(1)
    r = torch.arange(x.shape[0], device=x.device)
    return x[r, j], a[r, j]


def multistart(bb: Backbone, ctx: Context, n_raw: int, n_starts: int, maxiter: int, ctx_chunk: int = 1, seed=11):
    """Score n_raw Sobol points, L-BFGS-B from the best n_starts, keep the best (raw points included)."""
    raw = sobol(ctx.d, n_raw, seed).to(ctx.X.device)[None].expand(ctx.B, -1, -1)
    a = score_points(bb, ctx, raw)
    top = a.topk(n_starts, 1).indices
    x0 = torch.gather(raw, 1, top[..., None].expand(-1, -1, ctx.d))
    if maxiter == 0:
        return _best(raw, a)
    x, ax = lbfgsb(bb, ctx, x0, maxiter, ctx_chunk)
    return _best(torch.cat([x, raw], 1), torch.cat([ax, a], 1))


def reference(bb: Backbone, ctx: Context, ctx_chunk: int = 1):
    return multistart(bb, ctx, 2**14, 32, 200, ctx_chunk)


def probe_argmax(bb: Backbone, ctx: Context, ctx_chunk: int = 1):
    return multistart(bb, ctx, 2**10, 1, 0, ctx_chunk)


def botorch(bb: Backbone, ctx: Context, ctx_chunk: int = 1):
    return multistart(bb, ctx, 512, 10, 200, ctx_chunk)


def polish(bb: Backbone, ctx: Context, x: torch.Tensor, iters: int = 10, ctx_chunk: int = 1) -> torch.Tensor:
    """LogEI after `iters` L-BFGS-B iterations from x [B, d] (never below the start's value)."""
    a0 = score_points(bb, ctx, x[:, None])[:, 0]
    _, a = lbfgsb(bb, ctx, x[:, None], iters, ctx_chunk)
    return torch.maximum(a[:, 0], a0)


def timed(bb: Backbone, fn: Callable[[], tuple[torch.Tensor, torch.Tensor]], B: int):
    """-> (x, a, forwards per context, seconds per context)."""
    bb.cost.fwd = 0.0
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    x, a = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return x, a, bb.cost.fwd / B, (time.time() - t) / B


# ---------------------------------------------------------------------------------------------------------
# context banks
# ---------------------------------------------------------------------------------------------------------

SOURCES = ("uniform", "bo", "rough", "shallow")
# out-of-prior BNN families (the training prior: depth 8-32, log_amp 8-20)
OOP_KWARGS = {"rough": {"log_amp_range": (24.0, 36.0)}, "shallow": {"depth_range": (2, 5)}}


def bank_seed(split: int, d: int, source: str, bucket: int) -> int:
    return 800_000_011 + split * 1_000_003 + d * 10_007 + SOURCES.index(source) * 1_009 + bucket


def context_bank(source: str, d: int, n: int, count: int, seed: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """count contexts of size n and dimension d -> (X [count, n, d], Y [count, n]); drawn on the CPU.

    uniform / rough / shallow: uniform designs on prior (or out-of-prior) functions, y with prior noise.
    Source bo (clustered designs) is `bo_contexts`."""
    from pfn_repro.checkpoints import make_prior

    prior = make_prior(x_dim=d, batch_size=count, seed=seed, **OOP_KWARGS.get(source, {}))
    assert source != "bo", "use bo_contexts"
    X = torch.rand(count, n, d, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        Y = prior.evaluate(X)
    return X.to(device), Y.to(device)


@torch.no_grad()
def bo_contexts(bb: Backbone, d: int, n: int, count: int, seed: int, device: str, n_init: int = 2):
    """Contexts shaped like BO: n_init uniform points, then greedy EI steps (best of 1024 shifted Sobol
    points, a fresh shift per step) on prior functions, y with prior noise."""
    from pfn_repro.checkpoints import make_prior

    prior = make_prior(x_dim=d, batch_size=count, seed=seed, device=device)
    g = torch.Generator().manual_seed(seed)
    n0 = min(n, n_init)
    X = torch.rand(count, n0, d, generator=g).to(device)
    Y = prior.evaluate(X)
    base = sobol(d, 1024, seed=5).to(device)
    while X.shape[1] < n:
        ctx = bb.context(X, Y)
        cand = (base[None] + torch.rand(count, 1, d, generator=g).to(device)) % 1.0
        x, _ = _best(cand, score_points(bb, ctx, cand))
        X = torch.cat([X, x[:, None]], 1)
        Y = torch.cat([Y, prior.evaluate(x[:, None])], 1)
    return X, Y


# ---------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------


def rows_for(
    method: str,
    x: torch.Tensor,
    a: torch.Tensor,
    x_ref: torch.Tensor,
    a_ref: torch.Tensor,
    fwd: float,
    sec: float,
    near_tie: float = 1e-3,
    hit_radius: float = 0.05,
    extra: dict[str, torch.Tensor] | None = None,
) -> pd.DataFrame:
    gap = (a_ref - a).cpu().numpy()
    dist = (x - x_ref).norm(dim=-1).cpu().numpy()
    df = pd.DataFrame(
        {
            "method": method,
            "logei": a.cpu().numpy(),
            "logei_ref": a_ref.cpu().numpy(),
            "gap": gap,
            "rel_regret": gap / np.abs(a_ref.cpu().numpy()),
            "dist": dist,
            "hit": (dist <= hit_radius) | (gap <= near_tie),
            "fwd": fwd,
            "sec": sec,
        }
    )
    for k, v in (extra or {}).items():
        df[k] = v.cpu().numpy()
    return df
