"""A learned acquisition function outside the arms' hull, trained on the outcome by a policy gradient
(experimental/acq_policy.py; decision 0010; pre-registration: notebooks/18_2026-11-14_acq_policy.ipynb).

- Policy: alpha = mixture of the normalized arm scores + the branch's extra score (zero at the start).
  Start: theta from a mixture_policy run (`theta_init`, entry `theta_key`), branch from an acq_distill run
  (`branch_init`). Without them (tests): uniform weights and a fresh branch.
- Objective J as in mixture_policy: w_final * log10(R_T + eps) + (1 - w_final) * mean_t log10(R_t + eps).
- Training (`train`): per update `tasks_per_update` tasks x `reps` sampled runs each (same task, initial design and
  candidate seed; candidate seeds 2.. rotate over updates). REINFORCE with the return-to-go of J; the baseline of a
  run is the mean of the other replicates of its task. Every `val_every` updates the greedy policy is run on the
  validation tasks (candidate seed 0) and kept only if its mean J is lower than the accepted one's.
- Test: fresh tasks, candidate seeds 0 and 1: every arm, `start` (the initial mixture), `weights` (the learned
  theta without the extra score) and `full`. Tables: `train`, `test_per_task`, `test_curves`, `extra`, `summary`.
"""

import copy
import time
from typing import cast

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from pfn_repro.checkpoints import load

from ..analysis.option_policy import policy_verdict
from ..analysis.stats import bootstrap_ci
from ..bo.engine import Engine
from ..bo.runner import initial_design
from ..bo.tasks import draw_tasks, task_seed
from ..experimental.acq_branch import AcqBranch
from ..experimental.acq_policy import (
    AcqPolicy,
    Stats,
    branch_spec,
    greedy_policy,
    log_prob,
    loo_advantage,
    returns_to_go,
    sampling_policy,
)
from ..experimental.api import f_lanes, rollout
from ..experimental.mixture import FEATURES, N_TIME, mixture_policy, mixture_step, one_hot_theta
from ..tracking.sink import Run
from ..utils.seeding import seed_everything
from .api import _dict
from .bo import _candidates
from .mixture_policy import Chunk, objective, run_policies

CONTRASTS = (("vs_base", "best_arm"), ("vs_static", "start"), ("vs_weights", "weights"), ("vs_ei", "ei"))


def draw(t: DictConfig, spec: DictConfig, chunk: int) -> list[Chunk]:
    d, n_init, N = int(t.d), int(t.n_init), int(spec.n_tasks)
    seeds = [task_seed(int(spec.split), d, int(spec.task_offset) + i) for i in range(N)]
    out = []
    for c0 in range(0, N, chunk):
        with torch.enable_grad():  # draw_tasks refines f* by gradient descent
            tasks = draw_tasks(d, seeds[c0 : c0 + chunk], **_dict(t.task_draw)).to(t.device)
        rows = torch.arange(tasks.B, device=t.device)
        X0 = initial_design(tasks, n_init).to(t.device)
        F0 = f_lanes(tasks, X0.reshape(-1, d), rows.repeat_interleave(n_init)).view(tasks.B, n_init)
        out.append((tasks, X0, F0))
    return out


@torch.no_grad()
def run_greedy(t: DictConfig, engine: Engine, pol: AcqPolicy, chunk: Chunk, stats: Stats, s: int, use_extra: bool,
               record: list[torch.Tensor] | None = None) -> torch.Tensor:  # fmt: skip
    """Best value so far [B, T + 1] of the greedy policy on every task of the chunk."""
    tasks, X0, F0 = chunk
    rows = torch.arange(tasks.B, device=X0.device)
    policy = greedy_policy(pol, engine, [str(a) for a in t.arms], int(t.T), s, stats, use_extra, record)
    _, F = rollout(tasks, X0, F0, rows, rows * 0, 0, int(t.T), policy)
    return F.cummin(1).values[:, X0.shape[1] - 1 :]


def greedy_J(t: DictConfig, engine: Engine, pol: AcqPolicy, chunks: list[Chunk], stats: Stats) -> float:
    js = []
    for ch in chunks:
        best = run_greedy(t, engine, pol, ch, stats, 0, True)[None]
        js.append(objective(best, ch[0].fstar, float(t.eps), float(t.w_final))["J"][0])
    return float(torch.cat(js).mean())


def train(t: DictConfig, engine: Engine, pol: AcqPolicy, chunks: list[Chunk], val: list[Chunk], stats: Stats,
          gen: torch.Generator, run: Run) -> pd.DataFrame:  # fmt: skip
    tr = t.train
    arms, T, R = [str(a) for a in t.arms], int(t.T), int(tr.reps)
    tau, top_m = float(tr.tau), int(tr.top_m)
    opt = torch.optim.AdamW(
        [
            {"params": pol.branch.parameters(), "lr": float(tr.lr_branch)},
            {"params": pol.head.parameters(), "lr": float(tr.lr_head)},
            {"params": [pol.theta], "lr": float(tr.lr_theta), "weight_decay": 0.0},
        ],
        weight_decay=float(tr.weight_decay),
    )
    params = [p for p in pol.parameters() if p.requires_grad]
    accepted = copy.deepcopy(pol.state_dict())
    j_acc = greedy_J(t, engine, pol, val, stats)
    rows = [{"update": -1, "J_sampled": float("nan"), "J_val": j_acc, "J_accepted": j_acc, "accepted": True}]
    for u in range(int(tr.updates)):
        tasks, X0, F0 = chunks[u % len(chunks)]
        B, n0 = tasks.B, X0.shape[1]
        gi = torch.arange(B, device=X0.device).repeat(R)
        s = 2 + u % int(tr.cand_seeds)
        rec: list[dict[str, torch.Tensor]] = []
        with torch.no_grad():
            sampler = sampling_policy(pol, engine, arms, T, s, stats, tau, top_m, gen, rec)
            X, F = rollout(tasks, X0[gi], F0[gi], gi, gi * 0, 0, T, sampler)
            best = F.cummin(1).values[:, n0 - 1 :]  # [R * B, T + 1]
            fstar = torch.minimum(tasks.fstar, best.view(R, B, -1).amin((0, 2)))[gi]
            lr = torch.log10((best - fstar[:, None]).clamp(min=0).double() + float(t.eps)).float()
            adv = loo_advantage(returns_to_go(lr, float(t.w_final)), B, R)
        opt.zero_grad(set_to_none=True)
        ent = 0.0
        for i, step in enumerate(rec):
            lp, h = log_prob(pol, engine, X[:, : n0 + i], F[:, : n0 + i], step, i, T, tau)
            (-(adv[:, i] * lp).mean() / T - float(tr.entropy) * h.mean() / T).backward()
            ent += float(h.mean()) / T
        gn = float(torch.nn.utils.clip_grad_norm_(params, float(tr.clip)))
        opt.step()
        J = objective(best[None], fstar, float(t.eps), float(t.w_final))["J"][0]
        row = {"update": u, "J_sampled": float(J.mean()), "J_val": float("nan"), "accepted": False,
               "entropy": ent, "grad_norm": gn, "loo_sd": float(J.view(R, B).std(0).mean())}  # fmt: skip
        if (u + 1) % int(tr.val_every) == 0 or u == int(tr.updates) - 1:
            jv = greedy_J(t, engine, pol, val, stats)
            row["J_val"] = jv
            if jv < j_acc:
                accepted, j_acc, row["accepted"] = copy.deepcopy(pol.state_dict()), jv, True
        row["J_accepted"] = j_acc
        rows.append(row)
        if u % int(tr.log_every) == 0 or not np.isnan(row["J_val"]):
            run.log_metrics({f"train/{k}": float(v) for k, v in row.items() if k not in ("update", "accepted")}, step=u)
    pol.load_state_dict(accepted)
    return pd.DataFrame(rows)


def acq_policy(cfg: DictConfig, run: Run) -> float:
    t = cfg.task
    seed_everything(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = bool(t.tf32)
    torch.backends.cudnn.allow_tf32 = bool(t.tf32)
    pfn = load(t.pfn)[0].to(t.device).eval()
    for p in pfn.parameters():
        p.requires_grad_(False)
    engine = Engine(pfn, None, _candidates(t.candidates), base_seed=cfg.seed, chunk=int(t.chunk))
    T, arms = int(t.T), [str(a) for a in t.arms]
    K, nf = len(arms), N_TIME + len(FEATURES)
    gen = torch.Generator().manual_seed(int(cfg.seed) + 47)
    t0 = time.time()
    chunks, val = draw(t, t.train_tasks, int(t.train.tasks_per_update)), draw(t, t.val_tasks, int(t.task_chunk))

    # --- the start: theta and the feature standardization of a mixture_policy run, or uniform weights
    const = torch.zeros(1, nf)
    const[0, 0] = 1.0
    if t.theta_init is not None:
        ck = torch.load(str(t.theta_init), map_location="cpu")
        assert list(ck["arms"]) == arms and tuple(ck["features"]) == FEATURES
        theta0 = ck[str(t.theta_key)].float()
        stats: Stats = (ck["stats"][0].to(t.device), ck["stats"][1].to(t.device))
    else:
        theta0 = torch.zeros(K, nf)
        tasks, X0, F0 = val[0]
        r_ = torch.arange(tasks.B, device=t.device)
        ident: Stats = (torch.zeros(len(FEATURES), device=t.device), torch.ones(len(FEATURES), device=t.device))
        pol0 = mixture_policy(engine, arms, theta0[None].to(t.device), const.to(t.device), r_ * 0, T, 0, ident)
        Xc, Fc = rollout(tasks, X0, F0, r_, r_ * 0, 0, T, pol0)
        n0 = X0.shape[1]
        fs = torch.cat([mixture_step(engine, arms, Xc[:, :n], Fc[:, :n], 0, T)["feats"] for n in range(n0, n0 + T)])
        stats = (fs.mean(0), fs.std(0).clamp(min=1e-6))
    blocks = cast(torch.nn.ModuleList, pfn.blocks)
    d_pfn = int(cast(torch.nn.Linear, blocks[0].attn.q_proj).in_features)  # type: ignore[union-attr]
    spec, state, n_out = _dict(t.branch), None, K
    if t.branch_init is not None:
        bk = torch.load(str(t.branch_init), map_location="cpu")
        spec, state, n_out = dict(bk["spec"]), bk["state"], len(bk["arms"])
    branch = AcqBranch(d_pfn, len(blocks), int(cast(int, pfn.max_x_dim)), n_out, branch_spec(spec))
    if state is not None:
        branch.load_state_dict(state)
    pol = AcqPolicy(branch, theta0).to(t.device)
    start = copy.deepcopy(pol).eval()
    run.log_summary(policy_params=float(sum(p.numel() for p in pol.parameters())))

    # --- the arms on the validation tasks: the best one is the comparator
    th_arms = torch.stack([one_hot_theta(k, K) for k in range(K)])
    j_arms = torch.cat(
        [
            objective(run_policies(t, engine, ch, th_arms, const.expand(K, -1), stats), ch[0].fstar, float(t.eps),
                      float(t.w_final))["J"]
            for ch in val
        ],
        1,
    ).mean(1)  # fmt: skip
    best_arm = arms[int(j_arms.argmin())]
    run.log_summary(**{f"val_J/{a}": float(j) for a, j in zip(arms, j_arms, strict=True)})

    run.log_table("train", train(t, engine, pol, chunks, val, stats, gen, run))
    run.log_summary(**{"time/train_s": time.time() - t0})
    run.artifacts.mkdir(parents=True, exist_ok=True)
    torch.save({"state": pol.state_dict(), "spec": spec, "arms": arms, "stats": [s.cpu() for s in stats]},
               run.artifacts / "acq_policy.pt")  # fmt: skip
    del chunks, val
    pol.eval()

    # --- test on fresh tasks, both candidate seeds
    t0 = time.time()
    names = [*arms, "start", "weights", "full"]
    per, curves = [], {0: [], 1: []}
    ex_rows: list[torch.Tensor] = []
    off = 0
    for ch in draw(t, t.test_tasks, int(t.task_chunk)):
        B = ch[0].B
        best = {}
        for s in (0, 1):
            rec: list[torch.Tensor] = []
            parts = [
                run_policies(t, engine, ch, th_arms, const.expand(K, -1), stats, s),
                run_greedy(t, engine, start, ch, stats, s, False)[None],
                run_greedy(t, engine, pol, ch, stats, s, False)[None],
                run_greedy(t, engine, pol, ch, stats, s, True, rec)[None],
            ]
            best[s] = torch.cat(parts)  # [M, B, T + 1]
            if s == 0:
                ex_rows.append(torch.stack(rec))  # [T, B, 2]
        fstar = torch.minimum(ch[0].fstar, torch.minimum(best[0].amin((0, 2)), best[1].amin((0, 2))))
        for s in (0, 1):
            reg = (best[s] - fstar[None, :, None]).clamp(min=0)
            for m, name in enumerate(names):
                row = {"task": off + np.arange(B), "policy": name, "seed": s,
                       "regret_final": reg[m, :, -1].cpu().numpy().astype("float32")}  # fmt: skip
                for eps in t.report_eps:
                    o = objective(best[s][m : m + 1], fstar, float(eps), float(t.w_final))
                    row |= {f"{k}@{float(eps):g}": v[0].cpu().numpy().astype("float32") for k, v in o.items()}
                per.append(pd.DataFrame(row))
            curves[s].append(reg.cpu())
        off += B
    per_task = pd.concat(per, ignore_index=True)
    run.log_table("test_per_task", per_task)
    ex = torch.cat(ex_rows, 1).mean(1).numpy()  # [T, 2]
    run.log_table("extra", pd.DataFrame({"step": np.arange(T), "abs_extra": ex[:, 0], "changed": ex[:, 1]}))
    cur_rows = []
    for s in (0, 1):
        reg = torch.cat(curves[s], 1)
        for eps in t.report_eps:
            lr = torch.log10(reg.double() + float(eps)).mean(1)
            for m, name in enumerate(names):
                cur_rows += [{"policy": name, "seed": s, "eps": float(eps), "step": i, "log_regret": float(lr[m, i])}
                             for i in range(T + 1)]  # fmt: skip
    run.log_table("test_curves", pd.DataFrame(cur_rows))

    # --- summary: contrasts at the training floor (positive = better than the comparator)
    eps0 = f"{float(t.eps):g}"
    rows = []
    for metric in ("J", "final", "auc"):
        wide = per_task.pivot(index=["task", "seed"], columns="policy", values=f"{metric}@{eps0}")
        for s in (0, 1):
            w_s = wide.xs(s, level="seed")
            for variant in ("full", "weights", "start"):
                for contrast, ref in CONTRASTS:
                    ref = best_arm if ref == "best_arm" else ref
                    if variant == ref or (contrast == "vs_weights" and variant != "full"):
                        continue
                    x = (w_s[ref] - w_s[variant]).to_numpy().astype(float)
                    lo, hi = bootstrap_ci(x, n_boot=int(t.n_boot))
                    rows.append({"variant": variant if metric == "J" else f"{variant}:{metric}", "metric": metric,
                                 "seed": s, "contrast": contrast, "ref": ref, "mean": float(x.mean()), "lo": lo,
                                 "hi": hi, "n_tasks": len(x)})  # fmt: skip
            for a in names:
                rows.append({"variant": f"level:{a}", "metric": metric, "seed": s, "contrast": "level", "ref": "",
                             "mean": float(w_s[a].to_numpy().mean()), "lo": float("nan"), "hi": float("nan"),
                             "n_tasks": len(w_s)})  # fmt: skip
    summary = pd.DataFrame(rows)
    run.log_table("summary", summary)
    run.log_summary(**{"time/test_s": time.time() - t0})
    s0 = summary[(summary.seed == 0) & (summary.metric == "J") & (summary.contrast != "level")]
    for variant, contrast, mean in zip(s0.variant, s0.contrast, s0["mean"], strict=True):
        run.log_summary(**{f"gain/{variant}/{contrast}": float(mean)})
    verdict = policy_verdict(pd.DataFrame(summary[summary.metric == "J"]), "full", float(t.worthwhile_log10))
    run.log_summary(verdict_go=float(verdict == "GO"), verdict_nogo=float(verdict == "NO-GO"))
    return float(s0.loc[(s0.variant == "full") & (s0.contrast == "vs_static"), "mean"].to_numpy()[0])
