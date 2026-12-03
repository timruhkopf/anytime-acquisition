"""The frozen PFN's per-layer context states (handoff §2.2, §4.1).

`pfn_large` blocks are pre-norm (`PFNBlock`: x + attn(ln1(x)), then x + ff(ln2(x))) with a custom shared-weight
`MaskedMHA`. Context (train) tokens self-attend over the context only; test tokens cross-attend to the context only.
The tensor layer l's attention consumes as the context's key/value input is

    h_l = ln1^l(Z^l)    (Z^l: the context tokens' residual stream entering block l; Z^0 = train_embed([x, y])),

after the pre-attention norm and before `k_proj` / `v_proj`. `PFN.context_kv` returns (k_proj(h_l), v_proj(h_l)).
Inputs follow the checkpoint's conventions exactly: x in [0, 1]^d zero-padded to max_x_dim with the fan-in
rescale max_x_dim / d (`_pad_and_rescale_features`), y on the training prior's ECDF scale, n_features passed.
"""

import torch
from pfn_repro.surrogates.pfn import _pad_and_rescale_features
from torch import Tensor, nn


def n_features(X: Tensor) -> Tensor:
    return torch.full((len(X),), X.shape[-1], device=X.device, dtype=torch.long)


@torch.no_grad()
def context_states(pfn: nn.Module, X: Tensor, Y: Tensor) -> list[Tensor]:
    """X [B, n, d], Y [B, n] -> [h_0, ..., h_{L-1}], each [B, n, d_model]: the context tokens' key/value input
    of every block (after ln1, before the projections)."""
    x = _pad_and_rescale_features(X, pfn.max_x_dim, n_features(X))
    tok = pfn.train_embed(torch.cat([x, Y.unsqueeze(-1)], dim=-1))
    out = []
    for blk in pfn.blocks:
        out.append(blk.ln1(tok))
        tok, _ = blk(tok, tok[:, :0])  # advance the context tokens only (test tokens never feed back)
    return out


def kv_from_states(pfn: nn.Module, H: list[Tensor]) -> list[tuple[Tensor, Tensor]]:
    return [(blk.attn.k_proj(h), blk.attn.v_proj(h)) for blk, h in zip(pfn.blocks, H, strict=True)]


@torch.no_grad()
def logits_from_states(pfn: nn.Module, H: list[Tensor], x_test: Tensor) -> Tensor:
    """The PFN's own test-token predictions from the cached states (reproduces `pfn(X, Y, x_test)`)."""
    return pfn.logits_from_context_kv(kv_from_states(pfn, H), x_test, n_features(x_test))
