"""The inverse module: (context, LogEI) -> a location that maximizes LogEI, in S update steps from M starts.

It keeps one token per input coordinate. Token j holds x_j (Fourier features), a dimension-ID embedding and
a step embedding, plus a residual state carried across the steps. Each step:
  1. reads PFN information at the current x (variant-specific, below);
  2. runs L expert layers (L = the backbone's depth): self-attention over the d tokens, cross-attention to
     the backbone's context states (expert layer i reads backbone layer i), the probe read-out, an MLP;
  3. outputs dx = dx_s * tanh(.) per token (dx_s shrinks over the steps; unbounded moves overshoot the
     faces and collapse onto corners) and sets x <- clamp(x + dx, 0, 1) (straight-through, so the faces
     are reachable exactly).

Variants (what step 1 reads):
  B0   nothing: context states only.
  B1   2d + 1 probes (stencil, `probes.py`); token j gets the decoded LogEI of the centre and of its own
       pair, and every expert layer reads the probes' final state (the output head's input).
  B2   as B1, but expert layer i reads the probes' state at backbone layer L - 1 - i (output -> input).
  B3   as B2 with forward pairing (expert layer i reads backbone layer i): the order ablation.
  B1g  as B1 with one probe, the centre, plus dLogEI/dx_j from one backward pass through the frozen PFN.

Probes see a detached x: their features are inputs, and the trajectory gradient flows only through the
module's own updates (x_{s+1} = x_s + dx_s), so training never back-propagates through a probe.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .acq import log_ei
from .probes import h_schedule, stencil
from .states import Backbone, Context

VARIANTS = ("B0", "B1", "B2", "B3", "B1g")
N_SCALARS = 8


@dataclass
class ModuleConfig:
    variant: str = "B1"
    width: int = 128
    heads: int = 4
    S: int = 8
    h0: float = 0.1
    h1: float = 0.005
    dx0: float = 0.5  # largest move per coordinate at the first step: dx = dx_s * tanh(head), dx_s shrinks
    dx1: float = 0.02  # ... geometrically to this at the last step
    max_d: int = 6
    n_freq: int = 6
    loge_scale: float = 10.0  # LogEI inputs are divided by this


def st_clamp(x: torch.Tensor) -> torch.Tensor:
    """clamp(x, 0, 1) forward, identity backward."""
    return x + (x.clamp(0, 1) - x).detach()


class ExpertLayer(nn.Module):
    def __init__(self, w: int, heads: int, d_model: int, probe_dim: int):
        super().__init__()
        self.ln_s = nn.LayerNorm(w)
        self.self_attn = nn.MultiheadAttention(w, heads, batch_first=True)
        self.ln_c = nn.LayerNorm(w)
        self.cross = nn.MultiheadAttention(w, heads, batch_first=True, kdim=d_model, vdim=d_model)
        self.probe = nn.Sequential(nn.LayerNorm(probe_dim), nn.Linear(probe_dim, w)) if probe_dim else None
        self.ln_f = nn.LayerNorm(w)
        self.ff = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))

    def forward(self, h: torch.Tensor, C: torch.Tensor, M: int, pf: torch.Tensor | None) -> torch.Tensor:
        """h [B*M, d, w]; C [B, N, d_model] context states of this layer; pf [B*M, d, probe_dim] or None."""
        R, d, w = h.shape
        B = R // M
        a = self.ln_s(h)
        h = h + self.self_attn(a, a, a, need_weights=False)[0]
        q = self.ln_c(h).reshape(B, M * d, w)  # starts of one context share its K/V
        h = h + self.cross(q, C, C, need_weights=False)[0].reshape(R, d, w)
        if self.probe is not None and pf is not None:
            h = h + self.probe(pf)
        return h + self.ff(self.ln_f(h))


class InverseModule(nn.Module):
    def __init__(self, cfg: ModuleConfig, d_model: int, n_layers: int):
        super().__init__()
        if cfg.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {cfg.variant!r}")
        self.cfg = cfg
        self.L = n_layers
        w = cfg.width
        self.slots = {"B0": 0, "B1g": 1}.get(cfg.variant, 3)  # probe states per token: centre (+ its pair)
        self.x_in = nn.Linear(2 * cfg.n_freq + 1, w)
        self.s_in = nn.Linear(N_SCALARS, w)
        self.dim_emb = nn.Embedding(cfg.max_d, w)
        self.step_emb = nn.Embedding(cfg.S, w)
        self.layers = nn.ModuleList(ExpertLayer(w, cfg.heads, d_model, self.slots * d_model) for _ in range(n_layers))
        self.ln_out = nn.LayerNorm(w)
        self.head = nn.Linear(w, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.hs = h_schedule(cfg.S, cfg.h0, cfg.h1)
        self.dxs = h_schedule(cfg.S, cfg.dx0, cfg.dx1)

    def _fourier(self, x: torch.Tensor) -> torch.Tensor:
        freq = math.pi * 2.0 ** torch.arange(self.cfg.n_freq, device=x.device, dtype=x.dtype)
        z = x.unsqueeze(-1) * freq
        return torch.cat([x.unsqueeze(-1), z.sin(), z.cos()], -1)

    def pairing(self, i: int) -> int:
        """Backbone layer read by expert layer i (B2 backward, B3 forward; B1/B1g use the final state)."""
        return self.L - 1 - i if self.cfg.variant == "B2" else i

    def _read(self, bb: Backbone, ctx: Context, x: torch.Tensor, h: float, M: int):
        """x [R, d] detached -> (scalars [R, d, N_SCALARS], per expert layer probe features or None)."""
        R, d = x.shape
        B = R // M
        v, sc = self.cfg.variant, self.cfg.loge_scale
        scal = x.new_zeros(R, d, N_SCALARS)
        scal[..., 0] = math.log(h)
        if v == "B0":
            return scal, None
        if v == "B1g":
            with torch.enable_grad():
                xg = x.clone().requires_grad_(True)
                pr = bb.probe(ctx, xg.view(B, M, d))
                a = log_ei(bb.bd, pr.logits, ctx.inc[:, None]).reshape(R)
                (g,) = torch.autograd.grad(a.sum(), xg)
            bb.count_backward(R)
            a = a.detach()
            scal[..., 1] = (a / sc)[:, None]
            scal[..., 2] = g * h
            scal[..., 3] = g.sign() * g.abs().log1p()
            fin = pr.final.detach().reshape(R, 1, -1).expand(R, d, -1)
            return scal, [fin] * self.L
        pts, dp, dm = stencil(x, h)  # [R, 2d+1, d]
        P = 2 * d + 1
        with torch.no_grad():
            pr = bb.probe(ctx, pts.reshape(B, M * P, d), layers=v in ("B2", "B3"))
            a = log_ei(bb.bd, pr.logits, ctx.inc[:, None]).reshape(R, P)
        a0, ap, am = a[:, :1], a[:, 1::2], a[:, 2::2]
        scal[..., 1] = (a0 / sc).expand(R, d)
        scal[..., 2] = ap - a0
        scal[..., 3] = am - a0
        scal[..., 4] = (ap - am) / (dp + dm).clamp_min(1e-9) * h
        scal[..., 5] = dp / h
        scal[..., 6] = dm / h
        scal[..., 7] = (a0 / sc).expand(R, d) - (ctx.inc.clamp_min(1e-6).log() / sc).repeat_interleave(M)[:, None]

        def per_token(st: torch.Tensor) -> torch.Tensor:  # [B, M*P, dm] -> [R, d, 3*dm]
            st = st.reshape(R, P, -1)
            return torch.cat([st[:, :1].expand(R, d, -1), st[:, 1::2], st[:, 2::2]], -1)

        if v == "B1":
            return scal, [per_token(pr.final)] * self.L
        feats = [per_token(s) for s in pr.layers]
        return scal, [feats[self.pairing(i)] for i in range(self.L)]

    def forward(self, bb: Backbone, ctx: Context, x0: torch.Tensor, return_path: bool = False):
        """x0 [B, M, d] starts -> final x [B, M, d] (and the path [S + 1, B, M, d] if asked)."""
        B, M, d = x0.shape
        R = B * M
        x = x0.reshape(R, d)
        tok = x.new_zeros(R, d, self.cfg.width)
        dim_e = self.dim_emb.weight[:d]
        path = [x0]
        for s, h in enumerate(self.hs):
            scal, pf = self._read(bb, ctx, x.detach(), h, M)
            tok = tok + self.x_in(self._fourier(x)) + dim_e + self.step_emb.weight[s] + self.s_in(scal)
            for i, layer in enumerate(self.layers):
                tok = layer(tok, ctx.C[i], M, None if pf is None else pf[i])
            x = st_clamp(x + self.dxs[s] * torch.tanh(self.head(self.ln_out(tok)).squeeze(-1)))
            if return_path:
                path.append(x.reshape(B, M, d))
        x = x.reshape(B, M, d)
        return (x, torch.stack(path)) if return_path else x


def score(bb: Backbone, ctx: Context, x: torch.Tensor) -> torch.Tensor:
    """LogEI at x [B, M, d] -> [B, M] (differentiable in x; counts B*M forwards)."""
    return log_ei(bb.bd, bb.probe(ctx, x).logits, ctx.inc[:, None])


def propose(module: InverseModule, bb: Backbone, ctx: Context, M: int, gen: torch.Generator | None = None):
    """Inference: M uniform starts, the module, then the best final candidate by its PFN LogEI.
    -> (x [B, d], LogEI [B])."""
    x0 = torch.rand(ctx.B, M, ctx.d, generator=gen, device="cpu").to(ctx.X.device)
    with torch.no_grad():
        x = module(bb, ctx, x0)
        a = score(bb, ctx, x)
    j = a.argmax(1)
    r = torch.arange(ctx.B, device=x.device)
    return x[r, j], a[r, j]
