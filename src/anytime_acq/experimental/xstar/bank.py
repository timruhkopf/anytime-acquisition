"""Function bank (handoff §3.3): chunks of prior functions with their ground-truth optimum.

A chunk is `chunk` functions of one d drawn by `pfn_repro.checkpoints.make_prior(x_dim=d, batch_size=chunk,
seed=chunk_seed(...))` (the checkpoints' training-prior family and ECDF). Weights are regenerated from the seed on
the bank's device; the BNN prior draws with a device-side generator, so a bank is tied to the device type it was
built on (cuda for every reported run; tests build theirs on the CPU). Train and held-out chunks use disjoint seed
ranges, both disjoint from the BO task seeds (`bo/tasks.py::task_seed`, CPU-drawn, batch size 1).

Contexts are never stored: each training example draws n and a uniform design afresh (x* and D are conditionally
independent given f).
"""

from dataclasses import dataclass

import torch
from pfn_repro.checkpoints import make_prior
from pfn_repro.priors.bnn import BNNPrior
from torch import Tensor

from .gt import GTSpec, optimize

SPLITS = {"train": 0, "holdout": 1}


def chunk_seed(split: str, d: int, c: int) -> int:
    return 900_000_000 + SPLITS[split] * 50_000_000 + d * 5_000_000 + c


def chunk_prior(split: str, d: int, c: int, chunk: int, device: str | torch.device) -> BNNPrior:
    return make_prior(x_dim=d, batch_size=chunk, seed=chunk_seed(split, d, c), device=str(device))


@dataclass
class Bank:
    """Per d: x* [C, chunk, d], f (raw g*), f_med, pinned_lo, pinned_hi, relevant; chunk ids [C]."""

    split: str
    chunk: int
    data: dict[int, dict[str, Tensor]]

    def prior(self, d: int, i: int, device: str | torch.device) -> BNNPrior:
        return chunk_prior(self.split, d, int(self.data[d]["ids"][i]), self.chunk, device)

    def n_chunks(self, d: int) -> int:
        return len(self.data[d]["ids"])

    def state(self) -> dict:
        return {"split": self.split, "chunk": self.chunk, "data": self.data}

    @staticmethod
    def from_state(s: dict) -> "Bank":
        return Bank(s["split"], s["chunk"], s["data"])


def build(
    split: str,
    ds: list[int],
    n_chunks: int,
    chunk: int,
    spec: GTSpec,
    device: str | torch.device,
    offset: int = 0,
    log=None,
) -> Bank:
    data: dict[int, dict[str, Tensor]] = {}
    for d in ds:
        rows: dict[str, list[Tensor]] = {k: [] for k in ("x", "f", "f_med", "pinned_lo", "pinned_hi", "relevant")}
        for c in range(offset, offset + n_chunks):
            with torch.enable_grad():
                res = optimize(chunk_prior(split, d, c, chunk, device), spec)
            for k in rows:
                rows[k].append(getattr(res, k).detach().cpu())
            if log is not None and (c - offset) % 100 == 0:
                log(f"bank {split} d={d}: chunk {c - offset}/{n_chunks}")
        data[d] = {k: torch.stack(v) for k, v in rows.items()}
        data[d]["ids"] = torch.arange(offset, offset + n_chunks)
    return Bank(split, chunk, data)


def draw_context(prior: BNNPrior, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    """A uniform design of n points and y = the prior's noisy ECDF-scale observation (the PFN's training
    convention)."""
    X = torch.rand(prior.B, n, prior.d, device=prior.device, generator=gen)
    with torch.no_grad():
        Y = prior.evaluate(X, noise=True)
    return X, Y


def truth(x: Tensor, relevant: Tensor, gen: torch.Generator) -> Tensor:
    """A draw from p(x* | f): the optimizer's x* on relevant coordinates, uniform on irrelevant ones."""
    u = torch.rand(x.shape, device=x.device, generator=gen)
    return torch.where(relevant, x, u)
