"""The coordinate stencil: x and x +- h e_j for each dimension j (2d + 1 probes).

At a face the outward point is clamped onto x itself, so the step is one-sided there; the actual steps
are returned so slopes use the true spacing. h shrinks geometrically over the update steps.
"""

import math

import torch


def h_schedule(S: int, h0: float = 0.1, h1: float = 0.005) -> list[float]:
    """S values from h0 to h1, geometric."""
    if S == 1:
        return [h0]
    r = math.log(h1 / h0) / (S - 1)
    return [h0 * math.exp(r * s) for s in range(S)]


def stencil(x: torch.Tensor, h: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [..., d] in [0, 1] -> (points [..., 2d + 1, d]: centre, then +e_0, -e_0, +e_1, ...;
    dp [..., d] actual + step; dm [..., d] actual - step)."""
    d = x.shape[-1]
    eye = torch.eye(d, device=x.device, dtype=x.dtype)
    plus = (x.unsqueeze(-2) + h * eye).clamp(0, 1)  # [..., d, d], row j moves coordinate j
    minus = (x.unsqueeze(-2) - h * eye).clamp(0, 1)
    dp = plus.diagonal(dim1=-2, dim2=-1) - x
    dm = x - minus.diagonal(dim1=-2, dim2=-1)
    pm = torch.stack([plus, minus], -2).flatten(-3, -2)  # [..., 2d, d]
    return torch.cat([x.unsqueeze(-2), pm], -2), dp, dm
