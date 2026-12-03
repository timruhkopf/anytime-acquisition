"""Small BO study (handoff §6 E5): generator Thompson sampling against random search, Sobol and PFN + EI.

Lanes: B prior tasks (`bo/tasks.py`, split 2 = pilot) x n_seeds seeds, lane l = seed * B + task. Budget T evaluations
including an initial design of q Sobol points (shared by every method on a (task, seed): common random numbers),
then (T - q) / q batches of q points. Observations are the noise-free task values on the prior's ECDF scale (as in
every BO run of this repo); regret is measured on the raw g (no ECDF clamp).
  gen_ts   q independent generator draws given all observations (amortized Thompson sampling)
  random   q uniform points
  sobol    the next q points of the (task, seed)'s scrambled-Sobol sequence
  pfn_ei   q = 1: EI of `pfn_large` on the engine's candidate set, then Adam refinement of the top 8 by log EI
           (experimental/ei_opt.py, "sampled+refine"; the handoff's multi-start L-BFGS, batched); q > 1: the top-q
           EI points of a 2^12 Sobol probe set (randomly shifted per batch)
"""

import time
from collections.abc import Callable

import torch
from torch import Tensor, nn

from ...bo.engine import Engine
from ...bo.tasks import Tasks
from ..ei_opt import RefineSpec, pick
from .expert import Expert
from .flow import sample

METHODS = ("gen_ts", "random", "sobol", "pfn_ei")


def _lanes_to_tasks(x: Tensor, B: int) -> Tensor:
    """[S*B, m, d] (lane = s*B + b) -> [B, S*m, d]."""
    L, m, d = x.shape
    return x.view(L // B, B, m, d).permute(1, 0, 2, 3).reshape(B, (L // B) * m, d)


def _tasks_to_lanes(v: Tensor, B: int, S: int) -> Tensor:
    """[B, S*m] -> [S*B, m]."""
    return v.view(B, S, -1).permute(1, 0, 2).reshape(S * B, -1)


def evaluate_lanes(tasks: Tasks, x: Tensor, S: int) -> tuple[Tensor, Tensor]:
    """x [L, m, d] -> (F on the ECDF scale, raw g), each [L, m]."""
    xt = _lanes_to_tasks(x, tasks.B)
    with torch.no_grad():
        F = tasks.f(xt)
        g = tasks.prior._raw_forward(xt, noise=False)
    return _tasks_to_lanes(F, tasks.B, S), _tasks_to_lanes(g, tasks.B, S)


def designs(tasks: Tasks, S: int, n: int) -> Tensor:
    """[L, n, d]: per seed a scrambled Sobol sequence, shifted per task (CRN across methods)."""
    d = tasks.d
    shifts = torch.stack(
        [torch.rand(d, generator=torch.Generator().manual_seed(int(s) % (2**31))) for s in tasks.seeds]
    )
    out = [
        (torch.quasirandom.SobolEngine(d, scramble=True, seed=100 + s).draw(n)[None] + shifts[:, None]) % 1.0
        for s in range(S)
    ]
    return torch.cat(out).to(tasks.fstar.device)


def proposer(
    method: str,
    q: int,
    pfn: nn.Module,
    expert: Expert | None,
    engine: Engine,
    d: int,
    L: int,
    seq: Tensor,
    device: str,
    steps: int,
    refine: RefineSpec,
    seed: int,
) -> Callable[[Tensor, Tensor, int], Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    cpu = torch.Generator().manual_seed(seed)

    def prop(X: Tensor, F: Tensor, k: int) -> Tensor:
        if method == "random":
            return torch.rand(L, q, d, generator=cpu).to(device)
        if method == "sobol":
            return seq[:, q * (k + 1) : q * (k + 2)]
        if method == "gen_ts":
            assert expert is not None
            from .states import context_states

            out = []
            for s in range(0, L, engine.chunk):
                H = context_states(pfn, X[s : s + engine.chunk], F[s : s + engine.chunk])
                out.append(sample(expert, expert.memory(H), q, d, gen, steps=steps))
            return torch.cat(out)
        if method == "pfn_ei" and q == 1:
            rows = torch.arange(L, device=device)
            x, _ = pick(engine, "sampled+refine", X, F, rows, rows * 0, k, L, refine)
            return x[:, None]
        if method == "pfn_ei":
            from .gt import sobol

            C0 = sobol(d, 2**12, 31, device)
            shift = torch.rand(d, generator=cpu).to(device)
            C = (C0 + shift) % 1.0
            out = []
            for s in range(0, L, engine.chunk):
                Xa, Fa = X[s : s + engine.chunk], F[s : s + engine.chunk]
                nf = torch.full((len(Xa),), d, device=device, dtype=torch.long)
                kv = pfn.context_kv(Xa, Fa, n_features=nf)
                Ca = C[None].expand(len(Xa), -1, -1)
                lg = pfn.logits_from_context_kv(kv, Ca, n_features=nf).float()
                ei = pfn.bar_dist.ei(lg, Fa.min(1).values[:, None])
                valid = torch.cdist(Ca, Xa).min(-1).values > 1e-7
                top = ei.masked_fill(~valid, -1.0).topk(q, dim=1).indices
                out.append(C[top])
            return torch.cat(out)
        raise ValueError(method)

    return prop


@torch.no_grad()
def run(
    tasks: Tasks,
    method: str,
    q: int,
    T: int,
    S: int,
    pfn: nn.Module,
    expert: Expert | None,
    engine: Engine,
    device: str,
    steps: int = 10,
    refine: RefineSpec | None = None,
    seed: int = 0,
) -> tuple[Tensor, list[float]]:
    """-> (best raw g after the initial design and after every batch [L, n_batches + 1], seconds per batch)."""
    d, L = tasks.d, tasks.B * S
    refine = refine or RefineSpec()
    seq = designs(tasks, S, T)
    X = seq[:, :q]
    F, g = evaluate_lanes(tasks, X, S)
    best = [g.min(1).values]
    secs = []
    prop = proposer(method, q, pfn, expert, engine, d, L, seq, device, steps, refine, seed)
    for k in range((T - q) // q):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.time()
        x = prop(X, F, k)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        secs.append(time.time() - t0)
        Fx, gx = evaluate_lanes(tasks, x, S)
        X, F = torch.cat([X, x], 1), torch.cat([F, Fx], 1)
        best.append(torch.minimum(best[-1], gx.min(1).values))
    return torch.stack(best, 1), secs
