"""Calibration and informativeness metrics for samples of x* (handoff §6 E3-E4). Pure tensor functions.

Boundary atoms make many samples (and the truth) sit exactly on 0 or 1, so every rank or distance comparison
breaks ties uniformly at random; this keeps SBC and TARP uniform under a calibrated sampler.
"""

import torch
from torch import Tensor


def sbc_ranks(samples: Tensor, truth: Tensor, gen: torch.Generator) -> Tensor:
    """samples [n_i, S, d], truth [n_i, d] -> rank of the truth among the samples per coordinate, in 0..S [n_i, d]."""
    lt = (samples < truth[:, None]).sum(1)
    eq = (samples == truth[:, None]).sum(1)
    u = torch.rand(eq.shape, device=eq.device, generator=gen)
    return lt + torch.floor(u * (eq + 1)).long()


def rank_ecdf_dev(ranks: Tensor, S: int) -> float:
    """Max |ECDF(rank) - uniform CDF| over the S + 1 rank values."""
    r = ranks.flatten()
    cnt = torch.bincount(r, minlength=S + 1).double().cumsum(0) / len(r)
    ref = torch.arange(1, S + 2, dtype=torch.float64, device=r.device) / (S + 1)
    return float((cnt - ref).abs().max())


def tarp_f(samples: Tensor, truth: Tensor, gen: torch.Generator) -> Tensor:
    """TARP (Lemos et al. 2023, arXiv:2302.03026) on the joint d-vector: a reference point uniform in the box per
    instance; f = fraction of samples closer to it than the truth (ties at random). Calibrated: f ~ U(0, 1).
    -> [n_i]."""
    n_i, S, d = samples.shape
    ref = torch.rand(n_i, d, device=samples.device, generator=gen)
    ds = (samples - ref[:, None]).norm(dim=-1)
    dt = (truth - ref).norm(dim=-1)[:, None]
    lt = (ds < dt).sum(1).double()
    eq = (ds == dt).sum(1).double()
    u = torch.rand(n_i, device=samples.device, generator=gen, dtype=torch.float64)
    return (lt + u * eq) / S


def coverage_curve(f: Tensor, n_alpha: int = 101) -> tuple[Tensor, Tensor]:
    """-> (alpha, expected coverage = P(f < alpha))."""
    a = torch.linspace(0, 1, n_alpha, dtype=torch.float64, device=f.device)
    return a, (f[None] < a[:, None]).double().mean(1)


def coverage_dev(f: Tensor) -> float:
    a, c = coverage_curve(f)
    return float((c - a).abs().max())


def reliability(pred: Tensor, obs: Tensor, n_bins: int = 10, min_count: int = 50) -> tuple[list[dict], float]:
    """Predicted probability vs observed frequency of an event (an atom), binned. -> (rows, max |obs - pred| over
    bins with at least min_count entries)."""
    p, o = pred.flatten().double(), obs.flatten().double()
    b = (p * n_bins).long().clamp(max=n_bins - 1)
    rows, dev = [], 0.0
    for k in range(n_bins):
        m = b == k
        c = int(m.sum())
        if c == 0:
            continue
        r = {"bin": k, "count": c, "pred": float(p[m].mean()), "obs": float(o[m].mean())}
        rows.append(r)
        if c >= min_count:
            dev = max(dev, abs(r["obs"] - r["pred"]))
    return rows, dev


def rel_distance(x: Tensor, xstar: Tensor, relevant: Tensor) -> Tensor:
    """Euclidean distance on the relevant coordinates (x* is a set along irrelevant ones). x [n_i, S, d] -> [n_i, S]."""
    return ((x - xstar[:, None]) * relevant[:, None]).norm(dim=-1)


def log10_volume(g: Tensor, g_sorted_ref: Tensor) -> Tensor:
    """log10 of the fraction of the domain (a sorted Sobol reference [n_i, M] of g) strictly below g [n_i, S], floored
    at 1/M."""
    M = g_sorted_ref.shape[1]
    k = torch.searchsorted(g_sorted_ref.contiguous(), g.contiguous(), right=False)
    return torch.log10(k.clamp(min=1).double() / M)
