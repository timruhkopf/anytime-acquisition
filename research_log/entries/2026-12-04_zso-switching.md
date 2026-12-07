---
experiment: zso_switching
sweeps: []
---
# Does ZeroShotOpt switch between its teacher acquisitions within a run?

## Question

See the description at the top of `notebooks/03_2026-12-04_zso_switching.ipynb`; not retyped here.

## §1 Sanity (2026-12-04)

**What ran.** `sanity_20261204-050333` on ulysses (commit 9f9ea18): 2 tasks × d ∈ {2, 5}, all 14 runners
(model, model_ref, 12 teachers), 40 steps. 2/2 DONE (0 failed, 0 started, 0 missing). Wall time 10 min (d=2) and
39 min (d=5) on 14 CPU workers. Snapshot `results/zso_switching/sanity_20261204-050333`.

**Pipeline checks (snapshot tables `steps`, `reference`, `init`).**
- `model_ref` replays the authors' trajectories exactly: our best y equals theirs (d=2: −0.410 and −0.295 on
  both seeds).
- Our teachers match the authors' runs on seed 200000001 (d=2) to about 1e-2. On seed 200000000 they differ by up
  to 0.6, which is single-run stochasticity (one run per teacher and seed).
- Port sanity of the state model (our score, 1 = the best of the 14 runs): 1.000 at d=2 and 0.853 at d=5. The
  median teacher scored 0.926 and 0.558.
- Actions are near the teachers. Median nearest-teacher distance: 0.027/0.067 (model), 0.018/0.104 (model_ref),
  0.003/0.046 (teachers' own runs), against 0.30/0.60 for a uniform point (d=2/d=5). none_close: 0.19/0.01
  (model), 0.11/0.04 (model_ref).

**The control did not behave as planned.** The teachers' acq5 change rate was 0.50 against 0.54 for their
shuffled labels (d=2). On decisive steps only (nearest class ≥ 2× nearer than the next) it was 0.40 vs 0.42. A
fixed teacher's run looks like one dominant label (self-share 0.60, matched-class 0.72) plus nearly independent
mislabels, so the change rate against its shuffle measures label noise, not lock-in. Consequences:
- the decision rule was amended before the pilot (notebook 03, "Amendment after the sanity run"): lock-in = the
  modal share is not below the matched teachers' self-share; switching = excess time structure (label × run
  quarter mutual information) or excess persistence over the matched teachers; otherwise a stationary mixture;
- the original rule is kept as `verdict_v1` (secondary);
- cost cut to 16 tasks per d (24 would take ~7.5 h on ulysses).

**Next.** Pilot with 16 tasks per d: d=5 on ulysses (`pilot_20261204-055451`), d=2 on the workstation
(`pilot_20261204-055911`, model on CPU). Both use the same commit f7c3041 and the same task seeds.

## §2 Pilot (2026-12-04)

**What ran.** Commit f7c3041, 16 tasks per d (seeds 200000000–200000015), 40 steps, all 14 runners.
d=2: `pilot_20261204-055911` (workstation, CPU), 1/1 DONE. d=5: `pilot_20261204-055451` (ulysses), 1/1 DONE at
10:37 (queue.log). 0 failed, 0 started, 0 missing. Snapshots `results/zso_switching/pilot_20261204-055911` and
`results/zso_switching/pilot_20261204-055451`. Numbers below are from notebook 03 run on both snapshots.

**Checks (all pass at both d).** Port sanity: `model` score 0.969 (d=2) / 0.870 (d=5) vs median teacher
0.952 / 0.819; `model_ref` 0.968 / 0.877. Teacher self-share (acq5) 0.613 / 0.613. none_close (mean)
`model` 0.18 / 0.17, `model_ref` 0.15 / 0.13. Our teachers' mean best y is within 0.16 of the authors' published
runs on the same seeds (notebook cell "teacher port").

**Amended rule, acq5, paired over 16 tasks, 95% bootstrap CIs.**

| runner | d | Δmode | excess time_mi | excess change rate | verdict |
|---|---|---|---|---|---|
| model | 2 | −0.205 [−0.294, −0.115] | −0.010 [−0.052, 0.038] | −0.035 [−0.064, −0.008] | GO |
| model | 5 | −0.293 [−0.396, −0.199] | 0.029 [−0.003, 0.065] | −0.050 [−0.076, −0.024] | GO |
| model_ref | 2 | −0.271 [−0.359, −0.172] | −0.000 [−0.036, 0.042] | −0.004 [−0.040, 0.032] | NO-GO (stationary mixture) |
| model_ref | 5 | −0.307 [−0.421, −0.193] | 0.064 [0.037, 0.092] | −0.040 [−0.076, −0.007] | GO |

Overall, as pre-registered (both d must agree, headline `model_ref`): **INCONCLUSIVE** for `model_ref`; `model`
GO. Secondary `verdict_v1`: `model` GO (d=2) / NO-GO lock-in (d=5) → INCONCLUSIVE; `model_ref` NO-GO diffuse
(d=2) / NO-GO lock-in (d=5).

**What is robust.** No lock-in: at both d and for both runners, the modal acq5 share of a model run is 0.2–0.3
below the self-share of the teacher class it most resembles. On decisive steps only (class margin < 0.5 or < 0.3,
exploratory) Δmode stays between −0.15 and −0.23 with CIs below 0.

**What is not.**
- The switching evidence is weak and d-dependent: small excess persistence (−0.035 to −0.05 in change rate) and,
  for `model_ref` at d=5 only, excess time structure.
- At d=5 the modal class is UCB in 12/16 (`model`) and 14/16 (`model_ref`) runs. UCB is the most identifiable
  teacher (self-share 0.94 at d=5), so the matched baseline is high there.
- The models' actions sit off the teachers, increasingly over the run: median nearest-teacher distance per
  quarter 0.12 / 0.12 / 0.26 / 0.27 (`model`, d=5), against 0.01–0.05 for teachers. Growing off-teacher noise
  late in the run creates label × time structure without any switching, so the d=5 time_mi result is
  confounded. No noisy-teacher control separates the two.

**Reading for Direction B.** ZeroShotOpt is not a per-run selector: it does not commit to one acquisition.
What it does instead looks mostly like a per-step blend near the teachers, with at most weak, d-dependent
segment structure. That is not evidence that outcome-conditioned imitation learns a switching schedule.

**Open.** (1) a noisy-teacher control (teacher actions + noise matched to the models' distance profile) to
separate imprecise imitation from mixing; (2) the `model` vs `model_ref` difference mixes two factors (state
model with EV re-ranking over 4 samples vs pure DT); a `model` run with batch 1 isolates the re-ranking;
(3) one model sample per task; (4) teachers on BoTorch 0.18.1, the authors' on 0.12.0.

## §3 Exploratory: in-context lock-in or event-driven switching? (2026-12-07)

Post hoc, not part of the pre-registered rule. Same two pilot snapshots (`results/zso_switching/pilot_20261204-055911`,
`results/zso_switching/pilot_20261204-055451`); notebook 03, section "Exploratory (post hoc, 2026-12-07)". acq5,
model minus the teachers' mean, paired over 16 tasks, 95% bootstrap CIs.

**Autoregressive lock-in (self-delusion) predicts labels sharpen over the run.** They do not. Within-quarter
modal share, first → last quarter: `model` 0.506 → 0.469 (d=2), 0.631 → 0.538 (d=5); `model_ref` 0.544 → 0.525,
0.662 → 0.606; teachers 0.724 → 0.635, 0.728 → 0.599. Model minus teachers in that change: `model` +0.051
[−0.036, 0.126] (d=2), +0.035 [−0.092, 0.151] (d=5); `model_ref` +0.070 [−0.038, 0.169], +0.072 [−0.032, 0.184].

**In-context switching on evidence predicts label changes tied to events.** P(change | the previous step improved
the incumbent) − P(change | it did not), model minus teachers: `model` +0.030 [−0.132, 0.163] (d=2), −0.070
[−0.161, 0.012] (d=5); `model_ref` −0.001 [−0.113, 0.106], −0.020 [−0.155, 0.125]. No coupling beyond the
teachers'.

**Finding.** Neither in-context lock-in nor evidence-driven switching. Combined with §2 (no per-run lock-in,
label changes not structured in time beyond the confounded d=5 result), ZeroShotOpt behaves like a fixed,
non-adaptive per-step blend of its teachers: a hedge only in the weak sense of averaging, not a portfolio that
re-weights on evidence (as GP-Hedge does). A plausible reading: the teachers' proposals are close enough that
the model's own history never identifies which one it imitates, so its implicit posterior over teachers stays
diffuse and does not collapse. At d=5 the UCB preference is present from step 0 (a default, not an in-context
decision). Limits: 16 tasks (CIs about ±0.12 on the event effect, so moderate effects are not excluded);
proximity labels cannot separate a deliberate blend from imprecise imitation (no noisy-teacher control).

**For Direction B.** Imitation of single-acquisition teachers with outcome conditioning yields a robust average,
not a controller; within-run adaptivity has to be trained for explicitly.
