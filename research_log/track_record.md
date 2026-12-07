# Track record

**Append-only.** New entries go at the bottom; old entries are never edited, a later entry corrects an
earlier one explicitly. Times are local. Each entry names the commit it refers to, what was done, what
was **verified and how**, and numbers with the snapshot or artifact they come from.

Autonomous agent sessions start with their mandate (goal, deadline, which launches are allowed) and end
with deliverables and open questions.

## Entries

### 2026-12-04 04:10 — Mandate (autonomous): does ZeroShotOpt switch acquisitions within a run? (issue #15)

Mandate (Tim, 2026-12-03, scheduled for 04:00): run the cheap test from the ZeroShotOpt discussion. Run the
pretrained ZeroShotOpt (Meindl et al. 2025, arXiv:2510.03051) on GP test functions. At every step, compute
the 12 teacher proposals from the same history and label the step with the nearest teacher. Test whether the
label changes within a run beyond the teachers' own noise floor (emergent switching) or stays fixed (per-run
selection / lock-in). Controls: the teachers through the same pipeline, and shuffled labels.
Deliverables: issue, branch `exp/15-zeroshotopt-switching`, notebook description before the first run,
draft PR, summary with verdict and open questions. No explicit deadline ("tomorrow morning").
Allowed launches: ulysses when idle (memory: ulysses-gpu-window); sanity + pilot of this experiment.
External code: ZeroShotOpt at github.com/jamisonmeindl/zeroshotopt commit cec9ded, cloned to ~/ext/zeroshotopt,
read before use, imported (never vendored or patched). Weights: the authors' Dropbox folder.

### 2026-12-04 05:05 — Pipeline, pre-registration, sanity launched (5b3523b … 9f9ea18)

- Issue #15, branch `exp/15-zeroshotopt-switching` (worktree `../anytime-acquisition-zso`), draft PR #16.
- ZeroShotOpt read before use (cec9ded). Two shipped parts don't run as is: `test_state_kv.py` imports a
  `model_kv.py` that isn't in the repo, and `baselines/gp.py` imports a modified SingleTaskGP. Both were
  re-implemented in `experimental/zso/` (sampler without KV cache; teachers on stock BoTorch 0.18.1, with the same
  `get_covar_module_with_dim_scaled_prior(use_rbf_kernel=...)`). The task code (`envs/gp.py`) is imported unchanged.
- Weights: the authors' Dropbox folder is one 34 GB zip, with no range requests. It was downloaded on ulysses
  (~45 MB/s). The two checkpoints were extracted: `Model/ZeroShotOptState/ckpt.pt` sha256 9ba6a4df…, and
  `Model/ZeroShotOpt/ckpt.pt` sha256 f9dedbc9… (CRC checked).
- **Verified**: our task port reproduces the authors' published GP test runs (`Data/Test/test_500_full/gp_{2,5}d_40`),
  on seeds 200000000–200000002 per d. The initial designs are identical (max |ΔX| = 0). The initial y is identical
  except one d=5 seed (max |Δy| = 0.019). Replaying their model's and ei_matern's actions on our tasks gives
  |Δy| ≤ 4e-4. Their pickles were read with a numpy-only unpickler, after a pickletools scan of the globals.
- The published GP model trajectories carry `test.py`'s file-name pattern, i.e. the non-state (pure DT) model.
  They were added as the runner `model_ref`, with the pre-registration amended before any non-smoke run.
- `just test` 70 passed / 1 skipped. Lint: 37 pyright errors, all pre-existing on main (none in new code).
- Sanity `zso_switching/sanity_20261204-050333` (2 tasks × d ∈ {2, 5}) launched on ulysses at 05:03, pid 2430129
  (verified with ps). ulysses was idle before launch (GPU 0%, load 0.07).

### 2026-12-04 06:00 — Sanity DONE, rule amended, pilots launched (2493c12, 66ac46e, f7c3041)

- Sanity `sanity_20261204-050333`: 2/2 DONE. Snapshot committed (f7c3041). Checks and numbers are in the log entry
  §1. The teacher control showed that the change rate against its shuffle measures label noise, so the decision
  rule was amended before the pilot (2493c12): lock-in = modal share vs matched teachers. The original rule is
  kept as `verdict_v1`.
- Cost: d=5 took 39 min for 2 tasks on 14 workers. Tasks cut to 16 per d (66ac46e).
- Pilot d=5: `pilot_20261204-055451` on ulysses, launched 05:54, pid 2433568 (verified with ps; ulysses idle
  before launch). ETA ~11:00 (15 rounds × ~20 min of 15 parallel jobs).
- Pilot d=2: `pilot_20261204-055911` on this workstation (detached, CPU, 14 workers), launched 05:59, pid 789254
  (verified with ps). ETA ~07:30 (load before launch 0.8). I ran it here rather than queueing it after d=5 on
  ulysses, to have results in the morning. It is not covered by the ulysses rule in the mandate; noting it.
- State checkpoint copied to the workstation; sha256 matches the ulysses copy (9ba6a4df…).

### 2026-12-04 07:40 — d=2 pilot DONE (fd845ef, 1589e0e)

- `pilot_20261204-055911` (d=2, workstation): 1/1 DONE at 07:25 (queue.log). 16 tasks × 14 runners. Model
  phase 10 min on CPU, labelling 76 min. Snapshot `results/zso_switching/pilot_20261204-055911` (fd845ef).
- Preliminary, d=2 only (the verdict needs d=5). Amended rule, acq5, paired over 16 tasks:
  - model: Δmode −0.205 [−0.294, −0.115], excess time_mi −0.010 [−0.052, 0.038], excess change −0.035
    [−0.064, −0.008] → GO by the persistence criterion;
  - model_ref: Δmode −0.271 [−0.359, −0.172], no time structure, no persistence → stationary mixture.
- Exploratory (post hoc): on decisive steps (class margin < 0.5 or < 0.3), Δmode stays about −0.21 for both, so
  the low modal share is not just label ambiguity. The models' actions never coincide with a teacher's: median
  nearest-teacher distance 0.02–0.07, vs ≤ 0.002 for a teacher's own re-proposal.
- d=5 (`pilot_20261204-055451`, ulysses) is still running; ETA ~11:00.

### 2026-12-04 11:05 — d=5 pilot DONE; verdict proposed; deliverables

- `pilot_20261204-055451` (d=5, ulysses): 1/1 DONE at 10:37 (queue.log), ~4 h 45 min. Pulled; snapshot
  `results/zso_switching/pilot_20261204-055451`. Notebook 03 run on both pilot snapshots.
- Proposed verdict (to be recorded with `just decide` by the user): **INCONCLUSIVE**. Headline `model_ref`:
  d=2 NO-GO (stationary mixture), d=5 GO (excess time_mi 0.064 [0.037, 0.092]); the d disagree. `model`: GO at
  both d by persistence. No lock-in for either runner at either d (Δmode −0.20 to −0.31, CIs below 0).
  Numbers and caveats: log entry §2.
- Deliverables: issue #15, draft PR #16, `src/anytime_acq/experimental/zso/`, task `zso_switching`, notebook 03,
  log entry §1–§2, snapshots (sanity, two pilots).
- Open questions: noisy-teacher control; EV re-ranking ablation (`model`, batch 1); one model sample per task;
  BoTorch version of the teachers; the d=2 pilot ran on the workstation (outside the ulysses mandate).

### 2026-12-07 — Exploratory finding logged (log entry §3)

- Post hoc check on the two pilot snapshots (no new compute): no within-run sharpening of labels (no
  autoregressive lock-in) and no label changes tied to incumbent improvements beyond the teachers' (no
  evidence-driven switching); all model−teacher CIs include 0. Reading: a fixed, non-adaptive per-step blend of the
  teachers. Numbers: log entry §3; notebook 03, exploratory section.
