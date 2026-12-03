"""The frozen PFN as a backbone: cached per-layer context states, probe test tokens with their per-layer
states, and a cost counter.

Mirrors `pfn_repro.surrogates.pfn.PFN.context_kv` / `logits_from_context_kv` (which return only K/V and
logits) so that the per-layer *states* are available too; the forward session needs the same and writes
its own version (see NOTES.md, overlap). `test_states.py` checks that the logits match `PFN.forward`.

Cost unit: one test token through all layers = 1; a backward pass through it counts 2 more.
"""

from dataclasses import dataclass, field
from typing import Any

import torch
from pfn_repro.surrogates.pfn import _pad_and_rescale_features


@dataclass
class Cost:
    """Test-token forward equivalents, per context (divide by the batch when reporting)."""

    fwd: float = 0.0

    def add(self, n_tokens: int, backward: bool = False) -> None:
        self.fwd += n_tokens * (3 if backward else 1)


@dataclass
class Context:
    """Cached states of B contexts (one n and one d for the whole batch)."""

    K: list[torch.Tensor]  # per layer [B, N, d_model]: keys exactly as test tokens see them
    V: list[torch.Tensor]
    C: list[torch.Tensor]  # per layer [B, N, d_model]: ln1-normed train tokens (the input to attention)
    nf: torch.Tensor  # [B] real feature count
    inc: torch.Tensor  # [B] incumbent (best observed y; minimization)
    X: torch.Tensor  # [B, N, d]
    Y: torch.Tensor  # [B, N]

    @property
    def B(self) -> int:
        return self.X.shape[0]

    @property
    def d(self) -> int:
        return self.X.shape[-1]


@dataclass
class Probe:
    logits: torch.Tensor  # [B, Q, n_bins]
    final: torch.Tensor  # out_ln output, the output head's input [B, Q, d_model]
    layers: list[torch.Tensor] = field(default_factory=list)  # per block output [B, Q, d_model] (if asked)


class Backbone:
    """A frozen PFN (eval mode, no parameter gradients) with a cost counter."""

    def __init__(self, pfn: torch.nn.Module):
        self.pfn: Any = pfn.eval()
        for p in self.pfn.parameters():
            p.requires_grad_(False)
        self.L: int = len(self.pfn.blocks)
        self.d_model: int = self.pfn.out_head.in_features
        self.bd: Any = pfn.bar_dist
        self.cost = Cost()

    @torch.no_grad()
    def context(self, X: torch.Tensor, Y: torch.Tensor) -> Context:
        B, _, d = X.shape
        nf = torch.full((B,), d, device=X.device, dtype=torch.long)
        x = _pad_and_rescale_features(X, self.pfn.max_x_dim, nf)
        tok = self.pfn.train_embed(torch.cat([x, Y.unsqueeze(-1)], -1))
        K, V, C = [], [], []
        for blk in self.pfn.blocks:
            c = blk.ln1(tok)
            C.append(c)
            K.append(blk.attn.k_proj(c))
            V.append(blk.attn.v_proj(c))
            tok, _ = blk(tok, tok[:, :0])  # advance train tokens only
        return Context(K, V, C, nf, Y.min(1).values, X, Y)

    def probe(self, ctx: Context, x: torch.Tensor, layers: bool = False, count: bool = True) -> Probe:
        """x [B, Q, d] -> logits and (optionally) every block's output at the probes. Differentiable in x;
        wrap in no_grad when no gradient is needed. Counts B*Q forwards (backward is counted by the
        caller via `count_backward`)."""
        B, Q, _ = x.shape
        xs = _pad_and_rescale_features(x, self.pfn.max_x_dim, ctx.nf)
        tok = self.pfn.test_x_embed(xs) + self.pfn.test_placeholder.view(1, 1, -1)
        out = []
        for blk, K, V in zip(self.pfn.blocks, ctx.K, ctx.V, strict=True):
            a = blk.attn
            N = K.shape[1]
            q = a.q_proj(blk.ln1(tok)).view(B, Q, a.h, a.dk).transpose(1, 2)
            k = K.view(B, N, a.h, a.dk).transpose(1, 2)
            v = V.view(B, N, a.h, a.dk).transpose(1, 2)
            att = ((q @ k.transpose(-2, -1)) / (a.dk**0.5)).softmax(-1)
            tok = tok + a.out_proj((att @ v).transpose(1, 2).reshape(B, Q, -1))
            tok = tok + blk.ff(blk.ln2(tok))
            if layers:
                out.append(tok)
        final = self.pfn.out_ln(tok)
        if count:
            self.cost.add(B * Q)
        return Probe(self.pfn.out_head(final), final, out)

    def count_backward(self, n_tokens: int) -> None:
        self.cost.fwd += 2 * n_tokens


def take(ctx: Context, rows: torch.Tensor) -> Context:
    """The sub-batch of contexts `rows`."""
    return Context(
        [k[rows] for k in ctx.K],
        [v[rows] for v in ctx.V],
        [c[rows] for c in ctx.C],
        ctx.nf[rows],
        ctx.inc[rows],
        ctx.X[rows],
        ctx.Y[rows],
    )
