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
