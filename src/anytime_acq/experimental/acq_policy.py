"""A learned acquisition function that starts as the in-context mixture and can leave the arms' hull
(research_log/decisions/0010; tasks/acq_policy.py; notebook 18).

alpha(x | D, budget) = sum_k w_k * Z_k(x) + e(x)
- Z_k: the arms' scores, normalized within the state (`mixture.py::mixture_step`; best = 0, median = -1).
- w = softmax(theta @ phi): the mixture's weights (`mixture.py`), theta trainable.
- e(x): the *extra score*, a head on the acquisition branch's query tokens (`acq_branch.py`). Its last layer starts
  at zero, so at the start alpha is the mixture given by theta exactly; the branch can start from a distilled one.

Deployment: argmax of alpha over the seed-s candidates (ties to the lower posterior mean, as the arms do).
Training: a sample from softmax(alpha / tau) restricted to the `top_m` candidates of alpha, so that the policy
gradient needs the branch's gradient at `top_m` queries only.
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from ..bo.engine import Engine
from .acq_branch import AcqBranch, BranchSpec, budget_features, pfn_inputs
from .api import _argmax
from .mixture import mixture_step, phi

Policy = Callable[[Tensor, Tensor, Tensor, Tensor, int], Tensor]
Stats = tuple[Tensor, Tensor]


def branch_spec(b: dict) -> BranchSpec:
    return BranchSpec(
        width=int(b["width"]),
        heads=int(b["heads"]),
        ff_mult=int(b["ff_mult"]),
        read=tuple(int(x) for x in b["read"]) if b.get("read") is not None else None,
        self_attn=bool(b["self_attn"]),
        query_state=bool(b["query_state"]),
        dropout=float(b["dropout"]),
        post=int(b["post"]),
        y_in=bool(b["y_in"]),
        inc_token=bool(b["inc_token"]),
        aligned=bool(b["aligned"]),
    )


class AcqPolicy(nn.Module):
    def __init__(self, branch: AcqBranch, theta0: Tensor):
        super().__init__()
        w = branch.spec.width
        self.branch = branch
        self.theta = nn.Parameter(theta0.clone().float())  # [K, 3 + F]
        self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Linear(w, 1))
        last = self.head[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def weights(self, p: Tensor) -> Tensor:
        """p [L, 3 + F] -> mixture weights [L, K]."""
        return torch.softmax(p @ self.theta.T, -1)

    def extra(self, engine: Engine, X: Tensor, Y: Tensor, xq: Tensor, budget: Tensor, chunk: int = 64) -> Tensor:
        """The extra score e [L, Q] (gradients flow into the branch and the head)."""
        out = []
        for a in range(0, len(X), chunk):
            s = slice(a, a + chunk)
            Zc, zq = pfn_inputs(engine, X[s], Y[s], xq[s], self.branch.spec.query_state)
            mem = self.branch.encode(Zc, X[s], Y[s], budget[s])
            out.append(self.head(self.branch.features(mem, xq[s], budget[s], zq))[..., 0])
        return torch.cat(out)

    def alpha(self, Z: Tensor, p: Tensor, e: Tensor | None) -> Tensor:
        """Z [L, Q, K], p [L, 3 + F], e [L, Q] or None -> alpha [L, Q]."""
        a = (Z * self.weights(p)[:, None]).sum(-1)
        return a if e is None else a + e


def _state(pol: AcqPolicy, engine: Engine, arms: list[str], X: Tensor, Y: Tensor, s: int, T: int, t: int,
           stats: Stats, use_extra: bool) -> tuple[dict[str, Tensor], Tensor, Tensor, Tensor]:  # fmt: skip
    """One no-grad pass: the mixture's state, phi, the budget features and alpha over all candidates."""
    st = mixture_step(engine, arms, X, Y, s, T)
    p = phi(st["feats"], t, T, *stats)
    budget = budget_features(t, T, X.shape[1], len(X), X.device)
    e = pol.extra(engine, X, Y, st["C"], budget) if use_extra else None
    return st, p, budget, pol.alpha(st["Z"], p, e)


def greedy_policy(pol: AcqPolicy, engine: Engine, arms: list[str], T: int, s: int, stats: Stats,
                  use_extra: bool = True, record: list[Tensor] | None = None) -> Policy:  # fmt: skip
    """The deployed policy: argmax of alpha. `record` collects, per step, [L, 2]: the mean |e| over the candidates
    and whether the pick differs from the pick without the extra score."""

    @torch.no_grad()
    def policy(X: Tensor, Y: Tensor, rows: Tensor, reps: Tensor, t: int) -> Tensor:
        out, rec = [], []
        for a in range(0, len(X), engine.chunk):
            sl = slice(a, a + engine.chunk)
            st, p, _, al = _state(pol, engine, arms, X[sl], Y[sl], s, T, t, stats, use_extra)
            j = _argmax(al, st["mu"], st["valid"])
            out.append(st["C"][torch.arange(len(j), device=X.device), j])
            if record is not None:
                base = pol.alpha(st["Z"], p, None)
                j0 = _argmax(base, st["mu"], st["valid"])
                rec.append(torch.stack([(al - base).abs().mean(1), (j != j0).float()], 1))
        if record is not None:
            record.append(torch.cat(rec).cpu())
        return torch.cat(out)

    return policy


def sampling_policy(pol: AcqPolicy, engine: Engine, arms: list[str], T: int, s: int, stats: Stats, tau: float,
                    top_m: int, gen: torch.Generator, record: list[dict[str, Tensor]]) -> Policy:  # fmt: skip
    """The training policy: a sample from softmax(alpha / tau) over the `top_m` valid candidates of alpha.
    `record` gets one dict per step: C [L, m, d], Z [L, m, K], p [L, 3 + F], act [L] (index into the m)."""

    @torch.no_grad()
    def policy(X: Tensor, Y: Tensor, rows: Tensor, reps: Tensor, t: int) -> Tensor:
        parts: list[dict[str, Tensor]] = []
        for a in range(0, len(X), engine.chunk):
            sl = slice(a, a + engine.chunk)
            st, p, _, al = _state(pol, engine, arms, X[sl], Y[sl], s, T, t, stats, True)
            top = al.masked_fill(~st["valid"], float("-inf")).topk(top_m, 1)
            u = torch.rand(top.values.shape, generator=gen).clamp(1e-9, 1 - 1e-9).to(X.device)
            act = (top.values / tau - torch.log(-torch.log(u))).argmax(1)
            idx = top.indices
            parts.append(
                {
                    "C": torch.gather(st["C"], 1, idx[..., None].expand(-1, -1, X.shape[-1])),
                    "Z": torch.gather(st["Z"], 1, idx[..., None].expand(-1, -1, st["Z"].shape[-1])),
                    "p": p,
                    "act": act,
                }
            )
        step = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        record.append(step)
        return step["C"][torch.arange(len(X), device=X.device), step["act"]]

    return policy


def log_prob(pol: AcqPolicy, engine: Engine, X: Tensor, Y: Tensor, step: dict[str, Tensor], t: int, T: int,
             tau: float) -> tuple[Tensor, Tensor]:  # fmt: skip
    """With gradients: log-probability of the recorded action [L] and the entropy [L] at one recorded step."""
    budget = budget_features(t, T, X.shape[1], len(X), X.device)
    e = pol.extra(engine, X, Y, step["C"], budget, chunk=len(X))
    lp = torch.log_softmax(pol.alpha(step["Z"], step["p"], e) / tau, -1)
    return lp.gather(1, step["act"][:, None])[:, 0], -(lp.exp() * lp).sum(-1)


def returns_to_go(lr: Tensor, w_final: float) -> Tensor:
    """lr [L, T + 1] (log regret after 0..T steps) -> G [L, T]: minus the part of J that the action at step t can
    still change, J = w_final * lr_T + (1 - w_final) * mean_{s=1..T} lr_s (higher G = better)."""
    T = lr.shape[1] - 1
    tail = lr[:, 1:].flip(1).cumsum(1).flip(1)  # sum_{s > t} lr_s for t = 0..T-1
    return -(w_final * lr[:, -1:] + (1 - w_final) / T * tail)


def loo_advantage(G: Tensor, n_tasks: int, reps: int) -> Tensor:
    """G [reps * n_tasks, T], lanes ordered replicate by replicate -> G minus the mean of the other replicates of
    the same task (same task, initial design and candidate seed), normalized by its standard deviation."""
    g = G.view(reps, n_tasks, -1)
    adv = (g - (g.sum(0, keepdim=True) - g) / (reps - 1)).view_as(G)
    return adv / adv.std().clamp(min=1e-8)
