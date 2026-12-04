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
