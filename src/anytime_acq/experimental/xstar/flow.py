"""Conditional flow matching for x* | D (handoff §5) and sampling (§5.4).

Per training step: one bank chunk (B functions of one d), one n ~ U{n_min..n_max}, a fresh uniform design per
function, y from the prior's noisy ECDF-scale observation (the PFN's training convention), one frozen backbone pass
(`context_states`), then K noisy copies per context sharing it:
    target  x~* : x* with pinned relevant coordinates pushed out of the box (0 -> -s|xi|, 1 -> 1 + s|xi|, xi fresh)
                  and irrelevant coordinates uniform (x* is not identified there); centred z1 = 2 x~* - 1;
    tau ~ logit-normal(0, 1), eps ~ N(0, I);  z_tau = tau z1 + (1 - tau) eps;  loss = |v(z_tau, tau; D) - (z1 - eps)|^2.
Sampling: z ~ N(0, I), Euler (or Heun) from tau = 0 to 1, x = clamp((z + 1) / 2, 0, 1): mass pushed outside the box
collapses onto exactly the right faces and corners.
"""

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from .bank import Bank, draw_context
from .expert import Expert
from .states import context_states


@dataclass
class TrainSpec:
    steps: int = 30_000
    K: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 1000
    ema: float = 0.999
    push: float = 0.02  # push-out scale s (x units); 0 = off
    tau: str = "logitnormal"  # or "beta" (pi0's shifted Beta)
    bf16: bool = True
    ds: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    d2_steps: int = 0  # the first d2_steps use d = 2 only
    n_min: int = 1
    n_max: int = 100
    log_every: int = 200
    grad_clip: float = 1.0


def push_target(x: Tensor, relevant: Tensor, lo: Tensor, hi: Tensor, K: int, s: float, gen: torch.Generator) -> Tensor:
    """[B, d] labels -> [B, K, d] targets in x units (push-out on pinned, uniform on irrelevant coordinates)."""
    B, d = x.shape
    xk = x[:, None].expand(B, K, d)
    xi = torch.randn(B, K, d, device=x.device, generator=gen).abs() * s
    out = torch.where(lo[:, None], -xi, torch.where(hi[:, None], 1 + xi, xk))
    u = torch.rand(B, K, d, device=x.device, generator=gen)
    return torch.where(relevant[:, None], out, u)


def draw_tau(shape: tuple[int, ...], kind: str, gen: torch.Generator, device: torch.device | str) -> Tensor:
    if kind == "logitnormal":
        return torch.sigmoid(torch.randn(shape, device=device, generator=gen))
    if kind == "beta":  # pi0 (data at tau = 1): tau = s (1 - u), u ~ Beta(1.5, 1), s = 0.999; emphasizes noisy tau
        r = torch.rand(shape, device=device, generator=gen)
        return 0.999 * (1 - r ** (1 / 1.5))
    raise ValueError(kind)


def lr_lambda(spec: TrainSpec) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < spec.warmup:
            return (step + 1) / spec.warmup
        p = (step - spec.warmup) / max(1, spec.steps - spec.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    return f


def train(
    pfn: nn.Module,
    expert: Expert,
    bank: Bank,
    spec: TrainSpec,
    device: str,
    seed: int,
    log: Callable[[dict, int], None] | None = None,
) -> tuple[Expert, list[dict]]:
    """-> (EMA expert, loss history)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    cpu = torch.Generator().manual_seed(seed + 1)
    ema = copy.deepcopy(expert).requires_grad_(False)
    opt = torch.optim.AdamW(expert.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(spec))
    hist, acc, t0 = [], [], time.time()
    for step in range(spec.steps):
        ds = [2] if step < spec.d2_steps else spec.ds
        d = ds[int(torch.randint(len(ds), (1,), generator=cpu))]
        i = int(torch.randint(bank.n_chunks(d), (1,), generator=cpu))
        n = int(torch.randint(spec.n_min, spec.n_max + 1, (1,), generator=cpu))
        prior = bank.prior(d, i, device)
        X, Y = draw_context(prior, n, gen)
        H = context_states(pfn, X, Y)
        lab = {k: v[i].to(device) for k, v in bank.data[d].items() if k != "ids"}
        z1 = 2 * push_target(lab["x"], lab["relevant"], lab["pinned_lo"], lab["pinned_hi"], spec.K, spec.push, gen) - 1
        B = z1.shape[0]
        tau = draw_tau((B, spec.K), spec.tau, gen, device)
        eps = torch.randn(z1.shape, device=device, generator=gen)
        zt = tau[..., None] * z1 + (1 - tau[..., None]) * eps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=spec.bf16 and device.startswith("cuda")):
            v = expert(expert.memory(H), zt, tau)
        loss = (v.float() - (z1 - eps)).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(expert.parameters(), spec.grad_clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), expert.parameters(), strict=True):
                pe.lerp_(p, 1 - spec.ema)
        acc.append(loss.item())
        if (step + 1) % spec.log_every == 0 or step + 1 == spec.steps:
            row = {"step": step + 1, "loss": sum(acc) / len(acc), "lr": sched.get_last_lr()[0], "s": time.time() - t0}
            hist.append(row)
            acc = []
            if log is not None:
                log(row, step + 1)
    return ema, hist


@torch.no_grad()
def sample(
    expert: Expert,
    mem: list[tuple[Tensor, Tensor]],
    q: int,
    d: int,
    gen: torch.Generator,
    steps: int = 10,
    method: str = "euler",
    clamp: bool = True,
) -> Tensor:
    """q candidates per context -> x [B, q, d] in [0, 1]^d (clamped)."""
    B = mem[0][0].shape[0]
    dev = mem[0][0].device
    z = torch.randn(B, q, d, device=dev, generator=gen)
    dt = 1.0 / steps
    for k in range(steps):
        t = torch.full((B, q), k * dt, device=dev)
        v = expert(mem, z, t)
        if method == "heun":
            z2 = z + dt * v
            v2 = expert(mem, z2, t + dt)
            z = z + 0.5 * dt * (v + v2)
        else:
            z = z + dt * v
    x = (z + 1) / 2
    return x.clamp(0, 1) if clamp else x


@torch.no_grad()
def sample_chunked(
    expert: Expert,
    pfn: nn.Module,
    X: Tensor,
    Y: Tensor,
    q: int,
    gen: torch.Generator,
    steps: int = 10,
    method: str = "euler",
    chunk: int = 64,
) -> Tensor:
    """x samples [B, q, d] for contexts (X, Y), `chunk` contexts per backbone + expert pass."""
    outs = []
    for s in range(0, len(X), chunk):
        H = context_states(pfn, X[s : s + chunk], Y[s : s + chunk])
        outs.append(sample(expert, expert.memory(H), q, X.shape[-1], gen, steps, method))
    return torch.cat(outs)
