"""Label-free training: push the module's M final candidates through the frozen PFN and maximize a smooth
maximum of their LogEI,

    L = - T * logsumexp_m( LogEI(x_m) / T ),

which rewards spreading the starts over the acquisition's modes. Gradients flow through the frozen PFN into
the module (the backbone has no trainable parameters). Contexts are fresh prior draws with uniform designs,
y with the prior's noise, n uniform in [n_min, n_max], d uniform over `ds` (one d and one n per batch).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from pfn_repro.checkpoints import make_prior

from .module import InverseModule, score
from .states import Backbone

# training prior seeds live far from every task split (bo/tasks.py::task_seed: split * 10_000_019 + ...)
TRAIN_SEED_BASE = 900_000_007


@dataclass
class TrainConfig:
    steps: int = 2000
    batch: int = 32  # contexts per step
    M: int = 16  # starts per context
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 100
    grad_clip: float = 1.0
    T: float = 0.1
    ds: list[int] = field(default_factory=lambda: [2])
    n_min: int = 1
    n_max: int = 100
    reset_every: int = 1  # draw fresh functions every k steps (designs and n are fresh every step)
    log_every: int = 50


class ContextStream:
    """Fresh prior contexts on `device`: one BNNPrior per d, functions redrawn every `reset_every` calls."""

    def __init__(self, ds: list[int], batch: int, n_min: int, n_max: int, seed: int, device: str, reset_every: int):
        self.priors = {
            d: make_prior(x_dim=d, batch_size=batch, seed=TRAIN_SEED_BASE + seed * 101 + d, device=device) for d in ds
        }
        self.ds, self.n_min, self.n_max, self.reset_every = ds, n_min, n_max, reset_every
        self.g = torch.Generator().manual_seed(seed)
        self.calls = {d: 0 for d in ds}

    def __call__(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.ds[int(torch.randint(len(self.ds), (1,), generator=self.g))]
        n = int(torch.randint(self.n_min, self.n_max + 1, (1,), generator=self.g))
        p = self.priors[d]
        if self.calls[d] and self.calls[d] % self.reset_every == 0:
            p.reset()
        self.calls[d] += 1
        X, Y, _, _ = p.sample_episode(n, 0)
        return X, Y


def smooth_max_loss(a: torch.Tensor, T: float) -> torch.Tensor:
    """a [B, M] LogEI -> scalar loss."""
    return -(T * torch.logsumexp(a / T, 1)).mean()


def train(
    module: InverseModule,
    bb: Backbone,
    cfg: TrainConfig,
    seed: int,
    device: str,
    log: Callable[[dict[str, float], int], None] | None = None,
) -> dict[str, float]:
    torch.manual_seed(seed)
    stream = ContextStream(cfg.ds, cfg.batch, cfg.n_min, cfg.n_max, seed, device, cfg.reset_every)
    opt = torch.optim.AdamW(module.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / cfg.warmup)
            * 0.5
            * (1 + torch.cos(torch.tensor(torch.pi * min(s, cfg.steps) / cfg.steps)).item())
        ),
    )
    module.train()
    t0, acc, nan_steps = time.time(), {}, 0
    for step in range(cfg.steps):
        X, Y = stream()
        ctx = bb.context(X, Y)
        x0 = torch.rand(ctx.B, cfg.M, ctx.d, device=device)
        x = module(bb, ctx, x0)
        a = score(bb, ctx, x)
        loss = smooth_max_loss(a, cfg.T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(loss):
            nan_steps += 1
            continue
        gn = torch.nn.utils.clip_grad_norm_(module.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            a0 = score(bb, ctx, x0)
            stats = {
                "train/loss": loss.item(),
                "train/best_logei": a.max(1).values.mean().item(),
                "train/start_best_logei": a0.max(1).values.mean().item(),
                "train/mean_move": (x - x0).norm(dim=-1).mean().item(),
                "train/at_face": ((x == 0) | (x == 1)).float().mean().item(),
                "train/grad_norm": gn.item(),
            }
        for k, v in stats.items():
            acc[k] = acc.get(k, 0.0) + v
        if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.steps:
            k = (step % cfg.log_every) + 1
            row = {key: v / k for key, v in acc.items()} | {
                "train/lr": sched.get_last_lr()[0],
                "train/elapsed_s": time.time() - t0,
            }
            if log is not None:
                log(row, step + 1)
            acc = {}
    module.eval()
    return {"train/steps": float(cfg.steps), "train/nan_steps": float(nan_steps), "train/time_s": time.time() - t0}
