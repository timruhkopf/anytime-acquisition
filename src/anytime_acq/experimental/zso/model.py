"""The pretrained ZeroShotOpt policy: one proposal from a history, ported from `model/test_state_kv.py::test`
(cec9ded) with the README's test settings (norm `traj_minmax_scaled_high`, length `adaptive`, top-p 0.9 sampling,
temperature 1, `ev_style linear`, batch 4, 2000 action bins).

The authors' script uses a KV-cached model (`model_kv.py`, not in the repository). This port runs the shipped
`model/model.py` GPT on the full sequence for every generated token: the same computation without the cache.

Token layout (one token per scalar): two prefix tokens [regret target 0, total length / 100] with step tokens
(100, 101) and dim tokens (51, 52); then per observation the d coordinates in [0, 1] (dim tokens d..1) and the
normalised y (dim token 0), all with the observation's step index. A proposal samples B candidates coordinate by
coordinate, predicts each candidate's y distribution, and keeps the candidate with the largest expected
improvement below the current normalised minimum.
"""

from dataclasses import dataclass

import numpy as np
import torch

from . import zso_dir

N_BINS = 2000
MAX_STEPS = 100
MAX_DIM = 50
TOP_P = 0.9


@dataclass
class ZsoPolicy:
    model: torch.nn.Module
    device: torch.device
    batch: int = 4

    @classmethod
    def load(cls, ckpt: str, device: str = "cpu", batch: int = 4) -> "ZsoPolicy":
        zso_dir()
        from model.model import GPT, GPTConfig

        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        net = GPT(GPTConfig(**state["model_args"]))
        sd = {k.removeprefix("_orig_mod."): v for k, v in state["model"].items()}
        net.load_state_dict(sd)
        dev = torch.device(device)
        return cls(net.float().eval().to(dev), dev, batch)

    @torch.no_grad()
    def propose(self, X: np.ndarray, y: np.ndarray, n_total: int, n_init: int, gen: torch.Generator) -> np.ndarray:
        """Next x in [-1, 1]^d given the history X [j, d] in [-1, 1], y [j] (minimised); n_total = init + steps."""
        j, d = X.shape
        n_steps = n_total - n_init
        lo, hi = float(y.min()), float(y.max())
        norm = (y - lo) / (hi - lo + 1e-5)
        upper = 0.05 + 0.05 * ((n_total - j) / n_steps)
        lower = 0.1 + 0.4 * ((n_total - j) / n_steps)
        norm = norm * (1 - (upper + lower)) + lower
        min_state = float(norm.min())
        edges = torch.tensor(np.linspace(0, 1, N_BINS - 1))  # float64, as theirs
        min_bucket = int(torch.bucketize(torch.tensor(min_state, dtype=torch.float64), edges, right=False))
        mids = ((edges[:-1] + edges[1:]) / 2.0).float().to(self.device)
        norm = np.clip(norm, 0, 1)
        acts = (X + 1) / 2

        vals = np.concatenate([[0.0, n_total / 100], np.column_stack([acts, norm]).ravel()])
        steps = np.concatenate([[MAX_STEPS, MAX_STEPS + 1], np.repeat(np.arange(j), d + 1)])
        dims = np.concatenate([[MAX_DIM + 1, MAX_DIM + 2], np.tile(np.arange(d + 1)[::-1], j)])
        B = self.batch
        v = torch.tensor(vals, dtype=torch.float32, device=self.device).expand(B, -1).clone()
        s = torch.tensor(steps, device=self.device).expand(B, -1).clone()
        dm = torch.tensor(dims, device=self.device).expand(B, -1).clone()

        cand = torch.empty(B, d, dtype=torch.float64)
        for k in range(d):
            logits, _ = self.model(v, s, dm)
            probs = torch.softmax(logits[:, -1].float().cpu(), dim=-1)
            idx = torch.tensor([_top_p(probs[b], gen) for b in range(B)])
            x = _bin_value(idx, edges)
            cand[:, k] = x
            v = torch.cat([v, x.float().to(self.device)[:, None]], 1)
            s = torch.cat([s, torch.full((B, 1), j, device=self.device)], 1)
            dm = torch.cat([dm, torch.full((B, 1), d - k, device=self.device)], 1)
        logits, _ = self.model(v, s, dm)
        probs = torch.softmax(logits[:, -1].float(), dim=-1)
        if min_bucket == 0:
            ev = probs[:, 0]
        else:
            w = min_state - mids
            ev = (probs[:, 1:min_bucket] * w[: min_bucket - 1]).sum(1) + probs[:, 0]
        best = int(torch.argmax(ev.cpu()))
        return (2 * cand[best] - 1).numpy()


def _top_p(p: torch.Tensor, gen: torch.Generator) -> int:
    sp, si = torch.sort(p, descending=True)
    cut = torch.where(torch.cumsum(sp, 0) > TOP_P)[0]
    c = int(cut[0]) if len(cut) else len(sp) - 1
    q = sp[: c + 1] / sp[: c + 1].sum()
    return int(si[torch.multinomial(q, 1, generator=gen)])


def _bin_value(idx: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Bin index -> value in [0, 1]: 0 and N_BINS-1 are the ends, else the bin's midpoint (as theirs)."""
    lo = edges[(idx - 1).clamp(0, len(edges) - 1)]
    hi = edges[idx.clamp(0, len(edges) - 1)]
    x = (lo + hi) / 2
    x = torch.where(idx == 0, torch.zeros_like(x), x)
    return torch.where(idx == N_BINS - 1, torch.ones_like(x), x)
