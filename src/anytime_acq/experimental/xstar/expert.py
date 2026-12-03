"""The action expert (handoff §4.2-4.3): a flow-matching velocity field over one candidate x, one token per input
dimension, reading the frozen PFN's cached context states at every layer (pi0's action expert on a VLM prefix).

Sample token j of a candidate at flow time tau (centred coordinates z = 2x - 1):
    s_j = Linear(1 -> w_e)(z_j) + E_dim[j] + MLP(sinusoid(tau)) + E_d[d]
E_dim[j] refers to input column j, the same column the backbone reads for coordinate j (it zero-pads d < 6 at the
end, after a 6/d rescale; states.py).

Expert layer l (pre-norm attention, then an MLP with ratio `ff_mult`, own weights) reads backbone layer l. Its
attention has the backbone's heads and head dimension (8 x 32 for `pfn_large`), so its keys/values over the context
can start as the backbone's own projections of h_l (`init_from_backbone`): at initialization the context half of
the attention is exactly pi0's shared attention. Queries come from the sample tokens (residual width w_e); keys and
values are the concatenation, under one softmax, of
    context:        K_c = W_k^e h_l,  V_c = W_v^e h_l    (h_l cached, detached)
    own candidate:  K_s = W_k^s s,    V_s = W_v^s s      (the candidate's own d tokens)
Mask: sample tokens see the context and their own candidate's tokens; never other candidates. Context tokens are
the backbone's and never see samples (they are computed before, without the expert). Candidates are a batch axis.
Output: LayerNorm + Linear(w_e -> 1) per token = the velocity of coordinate j (zero-initialized).
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class ExpertSpec:
    width: int = 128  # w_e; the backbone's d_model is 256 (handoff default w / 2)
    ff_mult: int = 4
    init_from_backbone: bool = True
    d_embed: bool = True  # E_d[d]
    max_x_dim: int = 6
    t_freqs: int = 64


def sinusoid(t: Tensor, n: int) -> Tensor:
    """t [...] in [0, 1] -> [..., 2n]."""
    f = torch.exp(torch.linspace(0, math.log(1000.0), n, device=t.device))
    a = t[..., None] * f * 2 * math.pi
    return torch.cat([a.sin(), a.cos()], -1)


class ExpertLayer(nn.Module):
    def __init__(self, w_e: int, d_model: int, heads: int, ff_mult: int):
        super().__init__()
        self.h, self.dk = heads, d_model // heads
        inner = heads * self.dk
        self.ln1 = nn.LayerNorm(w_e)
        self.q = nn.Linear(w_e, inner)
        self.k_c = nn.Linear(d_model, inner)
        self.v_c = nn.Linear(d_model, inner)
        self.k_s = nn.Linear(w_e, inner)
        self.v_s = nn.Linear(w_e, inner)
        self.out = nn.Linear(inner, w_e)
        self.ln2 = nn.LayerNorm(w_e)
        self.ff = nn.Sequential(nn.Linear(w_e, ff_mult * w_e), nn.GELU(), nn.Linear(ff_mult * w_e, w_e))

    def context_kv(self, h: Tensor) -> tuple[Tensor, Tensor]:
        """h [B, n, d_model] -> K_c, V_c [B, H, n, dk]."""
        B, n, _ = h.shape
        k = self.k_c(h).view(B, n, self.h, self.dk).transpose(1, 2)
        v = self.v_c(h).view(B, n, self.h, self.dk).transpose(1, 2)
        return k, v

    def forward(self, s: Tensor, kc: Tensor, vc: Tensor, return_attn: bool = False):
        """s [B, q, d, w_e] (q candidates per context), kc/vc [B, H, n, dk] -> s'."""
        B, q, d, _ = s.shape
        x = self.ln1(s)

        def heads(t: Tensor) -> Tensor:
            return t.view(B, q, d, self.h, self.dk).permute(0, 3, 1, 2, 4)  # [B, H, q, d, dk]

        Q, Ks, Vs = heads(self.q(x)), heads(self.k_s(x)), heads(self.v_s(x))
        sc_c = torch.einsum("bhqid,bhnd->bhqin", Q, kc)
        sc_s = torch.einsum("bhqid,bhqjd->bhqij", Q, Ks)  # own candidate only: candidates are independent
        att = (torch.cat([sc_c, sc_s], -1) / math.sqrt(self.dk)).softmax(-1)
        n = kc.shape[2]
        o = torch.einsum("bhqin,bhnd->bhqid", att[..., :n], vc) + torch.einsum("bhqij,bhqjd->bhqid", att[..., n:], Vs)
        s = s + self.out(o.permute(0, 2, 3, 1, 4).reshape(B, q, d, self.h * self.dk))
        s = s + self.ff(self.ln2(s))
        return (s, att) if return_attn else s


class Expert(nn.Module):
    def __init__(self, pfn: nn.Module, spec: ExpertSpec | None = None):
        super().__init__()
        spec = spec or ExpertSpec()
        self.spec = spec
        w, dm = spec.width, pfn.blocks[0].attn.q_proj.in_features
        H = pfn.blocks[0].attn.h
        self.x_in = nn.Linear(1, w)
        self.e_dim = nn.Embedding(spec.max_x_dim, w)
        self.e_d = nn.Embedding(spec.max_x_dim + 1, w) if spec.d_embed else None
        self.t_mlp = nn.Sequential(nn.Linear(2 * spec.t_freqs, w), nn.GELU(), nn.Linear(w, w))
        self.layers = nn.ModuleList([ExpertLayer(w, dm, H, spec.ff_mult) for _ in pfn.blocks])
        self.ln_out = nn.LayerNorm(w)
        self.head = nn.Linear(w, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if spec.init_from_backbone:
            with torch.no_grad():
                for lay, blk in zip(self.layers, pfn.blocks, strict=True):
                    lay.k_c.weight.copy_(blk.attn.k_proj.weight)
                    lay.k_c.bias.copy_(blk.attn.k_proj.bias)
                    lay.v_c.weight.copy_(blk.attn.v_proj.weight)
                    lay.v_c.bias.copy_(blk.attn.v_proj.bias)

    def memory(self, H: list[Tensor]) -> list[tuple[Tensor, Tensor]]:
        """Per-layer context keys/values from the cached (detached) backbone states."""
        return [lay.context_kv(h.detach()) for lay, h in zip(self.layers, H, strict=True)]

    def tokens(self, z: Tensor, tau: Tensor) -> Tensor:
        """z [B, q, d] (centred), tau [B, q] -> s [B, q, d, w_e]."""
        d = z.shape[-1]
        s = self.x_in(z[..., None]) + self.e_dim.weight[:d] + self.t_mlp(sinusoid(tau, self.spec.t_freqs))[:, :, None]
        if self.e_d is not None:
            s = s + self.e_d.weight[d]
        return s

    def forward(self, mem: list[tuple[Tensor, Tensor]], z: Tensor, tau: Tensor) -> Tensor:
        """Velocity [B, q, d] of q candidates z [B, q, d] at flow times tau [B, q]."""
        s = self.tokens(z, tau)
        for lay, (kc, vc) in zip(self.layers, mem, strict=True):
            s = lay(s, kc, vc)
        return self.head(self.ln_out(s)).squeeze(-1)


def joint_velocity(expert: Expert, H: list[Tensor], z: Tensor, tau: Tensor) -> Tensor:
    """Reference (test-only) implementation without the cache or the candidate axis: every candidate's tokens of
    one context in a single flat sequence, one explicit [context + all samples] key set per layer, and the
    block-diagonal mask of the module docstring. Must equal `Expert.forward`."""
    B, q, d = z.shape
    s = expert.tokens(z, tau).reshape(B, q * d, -1)
    grp = torch.arange(q, device=z.device).repeat_interleave(d)
    for lay, h in zip(expert.layers, H, strict=True):
        n = h.shape[1]
        x = lay.ln1(s)
        Q = lay.q(x).view(B, q * d, lay.h, lay.dk).transpose(1, 2)
        K = torch.cat([lay.k_c(h), lay.k_s(x)], 1).view(B, n + q * d, lay.h, lay.dk).transpose(1, 2)
        V = torch.cat([lay.v_c(h), lay.v_s(x)], 1).view(B, n + q * d, lay.h, lay.dk).transpose(1, 2)
        allowed = torch.cat([torch.ones(q * d, n, dtype=torch.bool, device=z.device), grp[:, None] == grp[None]], 1)
        sc = (Q @ K.transpose(-2, -1)) / math.sqrt(lay.dk)
        att = sc.masked_fill(~allowed, float("-inf")).softmax(-1)
        o = (att @ V).transpose(1, 2).reshape(B, q * d, -1)
        s = s + lay.out(o)
        s = s + lay.ff(lay.ln2(s))
    return expert.head(expert.ln_out(s)).squeeze(-1).view(B, q, d)
