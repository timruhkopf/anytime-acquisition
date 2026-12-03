"""LogEI on the PFN's bar distribution, minimization: log E[max(inc - Y, 0)].

Per bin [lo, hi) with uniform density, the contribution is (c - lo) * (inc - (c + lo) / 2) / w with
c = clamp(inc, lo, hi) (`BarDistribution.ei`, rewritten to stay >= 0 in floating point). LogEI is the
log-sum-exp of log p_bin + log contribution, so it stays finite and smooth far below the incumbent where EI
underflows. Contributions of 0 (bins above the incumbent) are floored at `TINY`.
"""

from typing import Any

import torch

TINY = 1e-30


def log_ei(bd: Any, logits: torch.Tensor, inc: torch.Tensor) -> torch.Tensor:
    """logits [..., nb], inc broadcastable to logits[..., 0] -> [...]."""
    lo, hi, w = bd.borders[:-1], bd.borders[1:], bd.bucket_widths
    t = inc.unsqueeze(-1)
    c = torch.minimum(torch.maximum(t, lo), hi)
    contrib = (c - lo) * (t - (c + lo) / 2) / w
    return torch.logsumexp(torch.log_softmax(logits, -1) + torch.log(contrib.clamp_min(TINY)), -1)
