"""Ground-truth optimum of a BNN-prior function (handoff §3; minimization, as everywhere in this repo).

The generator learns from labels x* = argmin_x g(x), g the raw (noise-free, un-normalized) BNN output. The ECDF map
F is monotone, so argmin F(g) = argmin g, but F clamps to [0, 1] and is flat below the ECDF's smallest sample, so
the search and the value gaps use g itself.

Both optimizers are the same batched GPU routine (one function per batch slot, `BNNPrior._raw_forward`):
a scrambled-Sobol pool, the best `n_starts` pool points as starts, then projected Adam on x in [0, 1]^d (clamp after
every step, cosine-annealed lr), best iterate per start. Projection puts boundary optima exactly on the face.
- production (`GTSpec()` defaults): 4096 pool points, 32 starts, 200 steps;
- reference (`REFERENCE`): 2^16 (d <= 3) or 2^18 (d >= 4) pool points, 64 starts, 1000 steps. Deviation from the
  handoff: projected Adam instead of L-BFGS-B, to keep the reference batched on the GPU.

Irrelevant inputs (the prior's `relevant_mask`, about 30% of dims) do not affect g: x* is not identified there and
the labels treat those coordinates as uniform (bank.py, flow.py). `pinned` marks *relevant* coordinates within
`pin_tol` of 0 or 1.
"""

import math
from dataclasses import dataclass

import torch
from pfn_repro.priors.bnn import BNNPrior
from torch import Tensor


@dataclass(frozen=True)
class GTSpec:
    n_pool: int = 4096
    n_starts: int = 32
    steps: int = 200
    lr: float = 0.02
    pool_seed: int = 5
    chunk: int = 8192  # points per raw-forward call per function
    pin_tol: float = 1e-6


def reference_spec(d: int) -> GTSpec:
    return GTSpec(n_pool=2**16 if d <= 3 else 2**18, n_starts=64, steps=1000, lr=0.01, pool_seed=6)


@dataclass
class GTResult:
    x: Tensor  # [B, d] argmin
    f: Tensor  # [B] raw g at x
    f_med: Tensor  # [B] median raw g over the pool (scale of the normalized gaps)
    pinned_lo: Tensor  # [B, d] bool, relevant coordinates at 0
    pinned_hi: Tensor  # [B, d] bool, relevant coordinates at 1
    relevant: Tensor  # [B, d] bool


def raw(prior: BNNPrior, x: Tensor, chunk: int = 8192) -> Tensor:
    """Noise-free raw g at x [B, N, d] -> [B, N]."""
    return torch.cat([prior._raw_forward(x[:, i : i + chunk], noise=False) for i in range(0, x.shape[1], chunk)], 1)


def sobol(d: int, n: int, seed: int, device: str | torch.device) -> Tensor:
    return torch.quasirandom.SobolEngine(d, scramble=True, seed=seed).draw(n).to(device)


def optimize(prior: BNNPrior, spec: GTSpec | None = None) -> GTResult:
    """argmin of every function in the batch."""
    spec = spec or GTSpec()
    B, d, dev = prior.B, prior.d, prior.device
    pool = sobol(d, spec.n_pool, spec.pool_seed, dev)
    with torch.no_grad():
        fp = torch.cat(
            [
                prior._raw_forward(pool[i : i + spec.chunk][None].expand(B, -1, -1), noise=False)
                for i in range(0, spec.n_pool, spec.chunk)
            ],
            1,
        )  # [B, P]
    f_med = fp.median(1).values
    k = min(spec.n_starts, spec.n_pool)
    top = fp.topk(k, dim=1, largest=False)
    x = pool[top.indices].clone()  # [B, k, d]
    best_x, best_f = x.clone(), top.values.clone()
    x.requires_grad_(True)
    opt = torch.optim.Adam([x], lr=spec.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, spec.steps) / spec.steps))
    )
    for _ in range(spec.steps):
        opt.zero_grad(set_to_none=True)
        f = prior._raw_forward(x, noise=False)
        f.sum().backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            x.clamp_(0, 1)
    with torch.no_grad():
        f = prior._raw_forward(x, noise=False)
        better = f < best_f
        best_x = torch.where(better[..., None], x.detach(), best_x)
        best_f = torch.where(better, f, best_f)
        j = best_f.argmin(1)
        r = torch.arange(B, device=dev)
        xs, fs = best_x[r, j], best_f[r, j]
    rel = prior.relevant_mask.bool()
    return GTResult(xs, fs, f_med, (xs <= spec.pin_tol) & rel, (xs >= 1 - spec.pin_tol) & rel, rel)


def normalized_gap(f: Tensor, f_ref: Tensor, f_med: Tensor) -> Tensor:
    """(f - f_ref) / (f_med - f_ref): 0 at the reference optimum, 1 at the pool median."""
    return (f - f_ref) / (f_med - f_ref).clamp(min=1e-12)
