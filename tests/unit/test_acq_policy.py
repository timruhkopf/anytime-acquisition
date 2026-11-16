from pathlib import Path

import pandas as pd
import torch
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
from pfn_repro.checkpoints import load

from anytime_acq.bo.engine import Engine
from anytime_acq.experimental.acq_branch import AcqBranch, BranchSpec
from anytime_acq.experimental.acq_policy import (
    AcqPolicy,
    greedy_policy,
    log_prob,
    loo_advantage,
    returns_to_go,
    sampling_policy,
)
from anytime_acq.experimental.mixture import FEATURES, N_TIME, mixture_policy
from anytime_acq.tasks.acq_policy import acq_policy
from anytime_acq.tasks.bo import _candidates
from anytime_acq.tracking.sink import Run

ARMS = ["ei", "pi0.01", "ucb0.995", "mes", "mean"]


def _setup():
    pfn = load("pfn_smoke")[0].eval()
    cand = _candidates(OmegaConf.create({"n_sobol": 64, "n_local": 4, "local_sigmas": [0.01, 0.2]}))
    eng = Engine(pfn, None, cand, chunk=4)
    d_pfn = int(pfn.blocks[0].attn.q_proj.in_features)  # type: ignore[union-attr]
    spec = BranchSpec(width=32, heads=2, post=1, y_in=True, inc_token=True, aligned=True)
    branch = AcqBranch(d_pfn, len(pfn.blocks), int(pfn.max_x_dim), 5, spec)  # type: ignore[arg-type]
    g = torch.Generator().manual_seed(0)
    theta = torch.randn(5, N_TIME + len(FEATURES), generator=g)
    X, Y = torch.rand(6, 7, 2, generator=g), torch.rand(6, 7, generator=g)
    stats = (torch.zeros(len(FEATURES)), torch.ones(len(FEATURES)))
    return eng, AcqPolicy(branch, theta), theta, X, Y, stats


def test_starts_as_the_mixture_and_the_extra_score_changes_picks() -> None:
    eng, pol, theta, X, Y, stats = _setup()
    rows = torch.arange(6)
    ref = mixture_policy(eng, ARMS, theta[None], torch.ones(1, theta.shape[1]), rows * 0, 10, 0, stats)
    x0 = ref(X, Y, rows, rows * 0, 3)
    assert torch.allclose(greedy_policy(pol, eng, ARMS, 10, 0, stats)(X, Y, rows, rows * 0, 3), x0)
    torch.nn.init.normal_(pol.head[-1].weight, std=5.0)  # type: ignore[arg-type]
    rec: list[torch.Tensor] = []
    x1 = greedy_policy(pol, eng, ARMS, 10, 0, stats, True, rec)(X, Y, rows, rows * 0, 3)
    assert not torch.allclose(x1, x0) and float(rec[0][:, 1].sum()) > 0
    assert torch.allclose(greedy_policy(pol, eng, ARMS, 10, 0, stats, False)(X, Y, rows, rows * 0, 3), x0)


def test_sampling_and_log_prob_gradients() -> None:
    eng, pol, _, X, Y, stats = _setup()
    rows = torch.arange(6)
    rec: list[dict[str, torch.Tensor]] = []
    gen = torch.Generator().manual_seed(1)
    x = sampling_policy(pol, eng, ARMS, 10, 2, stats, 0.5, 8, gen, rec)(X, Y, rows, rows * 0, 3)
    st = rec[0]
    assert st["C"].shape == (6, 8, 2) and st["Z"].shape == (6, 8, 5)
    assert torch.allclose(x, st["C"][rows, st["act"]])
    lp, h = log_prob(pol, eng, X, Y, st, 3, 10, 0.5)
    assert lp.shape == (6,) and bool((lp <= 0).all()) and bool((h >= 0).all())
    lp.sum().backward()
    assert pol.theta.grad is not None and float(pol.theta.grad.abs().sum()) > 0
    assert float(pol.head[-1].weight.grad.abs().sum()) > 0  # type: ignore[union-attr]


def test_returns_and_leave_one_out_advantage() -> None:
    lr = torch.tensor([[0.0, -1.0, -2.0], [0.0, 0.0, -2.0]])  # T = 2
    G = returns_to_go(lr, 0.5)
    assert torch.allclose(G[0], torch.tensor([1.0 + 0.75, 1.0 + 0.5]))  # final 2 * 0.5; area (1 + 2) / 2 * 0.5
    assert torch.allclose(G[1], torch.tensor([1.0 + 0.5, 1.0 + 0.5]))
    adv = loo_advantage(torch.tensor([[1.0], [5.0], [3.0], [5.0]]), 2, 2)  # 2 tasks x 2 replicates
    assert float(adv[0, 0]) < 0 < float(adv[2, 0]) and float(adv[1, 0]) == 0.0 == float(adv[3, 0])


def test_pipeline_end_to_end(tmp_path: Path) -> None:
    with initialize_config_module(config_module="anytime_acq.configs", version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[
                "experiment=acq_policy", "task.device=cpu", "task.pfn=pfn_smoke", "task.d=2", "task.n_init=3",
                "task.T=3", "task.candidates.n_sobol=32", "task.candidates.n_local=2", "task.branch.width=32",
                "task.branch.heads=2", "task.train.updates=2", "task.train.tasks_per_update=3", "task.train.reps=2",
                "task.train.top_m=8", "task.train.val_every=1", "task.train_tasks.n_tasks=6",
                "task.val_tasks.n_tasks=4", "task.test_tasks.n_tasks=5", "task.task_chunk=4",
                "task.task_draw.n_dense=64", "task.task_draw.refine_steps=2", "task.n_boot=20", "task.chunk=8",
            ],
        )  # fmt: skip
    run = Run(tmp_path)
    acq_policy(cfg, run)
    tables = {p.stem: pd.read_parquet(p) for p in (run.artifacts / "tables").glob("*.parquet")}
    assert {"train", "test_per_task", "test_curves", "extra", "summary"} <= set(tables)
    per, summ = tables["test_per_task"], tables["summary"]
    assert len(per) == 5 * 8 * 2 and set(per.policy) == {*ARMS, "start", "weights", "full"}
    assert bool((per.regret_final >= 0).all())
    s = summ[(summ.variant == "full") & (summ.seed == 0)].set_index("contrast")
    assert {"vs_base", "vs_static", "vs_weights", "vs_ei"} <= set(s.index)
    assert len(tables["train"]) == 3 and len(tables["extra"]) == 3
    assert (run.artifacts / "acq_policy.pt").exists()
