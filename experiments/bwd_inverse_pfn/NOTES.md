# bwd_inverse_pfn: notes

Exploratory branch `explore/bwd-inverse-pfn` (side direction C, backward idea). Handoff: `HANDOFF.md` here
(copied from Tim's 2026-12-03 hand-off). Never pushed to GitHub, never merged: Tim decides what is kept.

## How the handoff maps onto this repository

The handoff was written for a DESIGN.md / `experiments/NNN_*` layout. Here:

| Handoff | This repository |
|---|---|
| `src/<pkg>/inverse/` | `src/anytime_acq/inverse/` (states, probes, acq, module, train, eval) |
| `run.py`, `config.yaml` | pipeline `tasks/inverse.py` (registered as `inverse`), `configs/task/inverse.yaml`, `configs/experiment/bwd_inverse_pfn.yaml` |
| `PREREG.md` | the description at the top of `notebooks/03_2026-12-03_bwd_inverse_pfn.ipynb` (written before the first run) |
| `report.ipynb` + HTML | the same notebook, `just notebook` |
| `results/` | `runs/bwd_inverse_pfn/<stage>_<ts>/`, snapshots in `results/bwd_inverse_pfn/` |
| session log, STATUS | `research_log/entries/2026-12-03_bwd-inverse-pfn.md` |
| `FINDINGS.md` | `FINDINGS.md` here, at the end |

## Checkpoint conventions (`pfn_large`, pfn-repro v0.1.0)

- Architecture: d_model 256, 8 layers, 8 heads, d_ff 1024, pre-LN blocks; train tokens self-attend, test tokens
  cross-attend to the train tokens only (never to each other). 6.6M parameters.
- d < 6: x is zero-padded to `max_x_dim = 6` and the real columns are rescaled by 6 / d (fan-in correction);
  `n_features` must be passed (here: `Backbone.context` sets it to d).
- n: trained on 1..100 context points (`REGISTRY["pfn_large"].train_n`).
- y: ECDF of the raw BNN output pooled over the variable-d training prior (`bnn_ecdf_d6`), so y is in [0, 1].
  Minimization.
- Output head: 1000 uniform bins on [0, 1] (bar distribution, bounded borders, no half-normal tails).
- **No latent head.** The single head predicts the noisy y (the prior's output noise is small: std 4e-4 to
  1.3e-3 on the raw scale). The acquisition therefore uses the noisy head.
- Attention internals used here: per layer l, the test tokens' keys/values are `k_proj(ln1(Z_l))`,
  `v_proj(ln1(Z_l))` of the train tokens' block input `Z_l` (`Backbone.context` caches K, V and `ln1(Z_l)`).

## Design choices not fixed by the handoff

- **Context read-out**: every variant's expert layer i cross-attends to `ln1(Z_i)`, the backbone's normed train
  tokens at layer i (forward pairing), projected by attention's kdim/vdim.
- **Persistent tokens**: the d tokens carry a residual state across the S steps; x enters each step through
  Fourier features. The expert layers are shared over the steps (a step embedding tells them apart).
- **B1** reads the probes' final state (out_ln output, the head's input) at *every* expert layer, so B1, B2 and
  B3 differ only in which backbone layer each expert layer reads (final / reversed / forward).
- **Probe features are inputs**: probes see a detached x; the training gradient flows through the final
  LogEI and the module's own updates, never back through a probe. B1g's gradient is detached too.
- **Bounded moves** (found in the smoke tests): with an unbounded dx and a straight-through clamp the module
  overshoots the faces and collapses onto corners (best LogEI ends below the random starts'). Now
  dx = dx_s * tanh(.), dx_s geometric from 0.5 to 0.02 over the 8 steps. The clamp is still straight-through,
  so faces are reached exactly (`test_module_can_end_exactly_on_faces`).
- **LogEI** is a log-sum-exp over bins of log p + log(contribution), contributions floored at 1e-30, so it
  stays finite where EI underflows. Matches `BarDistribution.ei` and Monte Carlo (tests).
- **BoTorch-style baseline**: 512 Sobol raw points, L-BFGS-B (scipy, bounds [0, 1], maxiter 200) from the
  best 10 on the sum over restarts, as BoTorch does. BoTorch samples restarts by a Boltzmann rule on the raw
  values; the top 10 are used here (deterministic, slightly greedier).
- **Inference M sweep**: the module trained with M = 16 is also evaluated with M = 4 and 1 starts, to trace the
  accuracy-vs-cost plane.
- **Training contexts** use prior seeds `900_000_007 + ...`, far from every task split; context banks for
  evaluation use `bank_seed(split, d, source, bucket)`, the same for every member (paired).

## Issues to raise with Tim

1. **M1's cost bar vs the handoff's defaults.** At d = 2 the BoTorch-style baseline costs about 1,000 to 1,350
   test-token forward equivalents per context in the smoke run (L-BFGS-B converges in a few dozen iterations),
   so "10x cheaper" means <= ~130. B1/B2/B3 with M = 16, S = 8 cost M * (S * (2d + 1) + 1) = 656 at d = 2;
   B1g costs 400; B0 costs 16. With the pre-registered defaults, only B0 or the module at M <= 2-3 can meet M1's
   cost condition. Left as written (a design choice for Tim); the M sweep reports the trade-off.
2. **Out-of-prior GP draws** (Q4 source 3) need a GP prior. pfn-repro v0.1.0 has none; the RFF GP prior is
   pfn-repro PR #8 (unreleased). Q4 uses BNN families outside the training range instead: `rough`
   (log-amplification 24-36 vs 8-20) and `shallow` (depth 2-5 vs 8-32).

## Overlap with the forward session

The forward session (branch `exp/cfwd-xstar-poc`) also extracts per-layer backbone states and has its own GT
optimizer. This branch has its own minimal versions (`inverse/states.py`, `inverse/eval.py`) and does not
import from that branch.
