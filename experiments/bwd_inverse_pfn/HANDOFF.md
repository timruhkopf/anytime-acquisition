# Hand-off: backward VLA idea, an amortized inverse of a frozen PFN (exploratory branch)

*For an **independent** Claude Code session in the AnytimeAcquisition repository. Written 2026-12-03 from a conversation with Tim. Read the whole document before acting.*

---

## 0. Read this first

### 0.1 What this is

- An **exploratory feasibility study** in side direction C, opened by Tim on 2026-12-03.
- It is outside Direction A's scope; do not touch Direction A.
- **Another session** is working on the forward sampler at the same time, on branch `exp/NNN-cfwd-xstar-poc` (handoff: `handoff_C_fwd_xstar_vla.md`). Do not edit that branch.

**Branch.**
- Create `explore/bwd-inverse-pfn` from `main`. Never push and never merge.
- Tim decides what, if anything, gets merged.
- If you need code that the forward session also writes (per-layer state extraction, the GT optimizer), implement your own minimal version inside your branch under `src/<pkg>/inverse/`. Note the overlap in `NOTES.md`.

**Protocol.** DESIGN.md is binding, with a lighter experiment lifecycle:
- `PREREG.md` (short), pilot, `report.ipynb` with HTML export, `NOTES.md`;
- the experiment folder is `experiments/NNN_cbwd_inverse_pfn/`;
- CRN and "never best-of-runs" still apply.

**Timebox.** About 3 working sessions or 48 GPU-hours, whichever comes first. Then write the findings and stop.

### 0.2 The idea

- A PFN maps a location x to a predictive distribution p(y | x, D).
- In ordinary PFN-based BO, an acquisition a(x) (EI, UCB, PI) is a functional of that predictive. Choosing a query means **back-propagating with respect to x through the frozen PFN**: about 512 raw samples plus 10 restarts × 50–200 L-BFGS iterations per point.
- **The backward idea:** learn a module that **inverts** the PFN, mapping (D, acquisition) → an x that maximizes a. It moves the gradient work from query time to training time.
- Its intended structure ("backward" in Tim's sense): it reads the PFN's states **from the output domain (top layers) down to the input domain (bottom layers)** and writes a location in x.

**Correction from a check Tim ran:**
- Context-token states at the last layer are **not** in the output head's space: decoding them hits y's bin 0% of the time. No loss trains them.
- Test tokens **are** in that space: placed at the context x's, their predictive mode lands in y's exact bin 12–39% of the time and within ±1 bin 31–75% of the time.
- **So the backward module must read test-token states**, i.e. probe queries, not context outputs.

### 0.3 How it differs from the forward sampler

| | Forward sampler (other session) | Backward module (this branch) |
|---|---|---|
| Learns | a second posterior, p(x\* \| D), supervised with the true x\* | the inverse of the PFN's own posterior: argmax of a(x) |
| Labels | ground-truth optima of prior functions | none (the PFN defines the target) |
| Joint quantities (TS, x\*) | yes | no; only functionals of per-point predictives |
| Self-check at deployment | none (x\* is never observed) | **yes**: evaluate a(proposal) with the PFN |
| Error added | a second amortization of the prior | amortization of the *optimization* only |

### 0.4 Questions this branch must answer

- **Q1 (accuracy and cost).** Can the amortized inverse reach near-optimal acquisition values at much lower cost than multi-start L-BFGS through the PFN?
- **Q2 (probes).** Does reading the PFN at the current candidate (a moving probe) help, compared with reading only the context?
- **Q3 (order).** Does the backward layer order (output → input) beat the forward order?
- **Q4 (self-check).** Does the gap between a proposal and a short polish of it signal that the inverse is being used out of distribution (BO-shaped contexts, out-of-prior tasks)?

---

## 1. Inputs (placeholders; ask Tim if missing)

| Name | Value |
|---|---|
| PFN checkpoint (BNN prior, d ≤ 6, unit cube) | `<PFN_CKPT>` |
| Its prior config | `<PRIOR_CFG>` |
| pfn-repro path | `<PFN_REPRO_PATH>` |

**First establish the checkpoint's conventions:**
- how d < 6 is represented;
- the training range of n;
- the y normalization;
- the bin borders;
- whether a latent head exists;
- the attention internals.

Write them in `NOTES.md`.

**Use the latent head for the acquisition if one exists, otherwise the noisy head.** Record which.

---

## 2. The acquisition and its reference optimum

- **Acquisition:** LogEI on the PFN's binned predictive, relative to the incumbent (the best observed y). Implement it analytically from bin probabilities and borders; pfn-repro may already have it. It must be differentiable with respect to x.
- **Optional, only after LogEI works:** UCB with β ∈ {1, 2, 4}, passed to the module as an acquisition token.
- **Reference optimum a\*:**
  - LogEI on 2^14 Sobol points;
  - then bounded L-BFGS-B from the top 32, through the frozen PFN;
  - keep the best.
  - This defines the target, and its cost is the comparison point.
- **Cheap baselines:**

| Name | Method |
|---|---|
| Probe-argmax | best of 2^10 Sobol points |
| BoTorch-style | 512 raw samples + 10 restarts of L-BFGS-B |

- **Cost unit:** count everything in **test-token forward equivalents** (one test token through all layers; backward ≈ 2 forwards), plus wall-clock time.

---

## 3. Architecture

**Common to all variants:**
- The backbone is frozen and computed once per D; cache the per-layer context states.
- The module keeps **d tokens**, one per coordinate. Token j holds the current value x_j plus a dimension-ID embedding and a step embedding.
- It runs **S = 8 update steps** (my pick).
- Each step:
  1. reads PFN information;
  2. updates the tokens;
  3. outputs Δx;
  4. sets x ← clamp(x + Δx, 0, 1).

**Starting points:** M = 16 random draws per call (a learned multi-start). Return the candidate with the highest PFN acquisition value. Evaluating a at M points is cheap and is part of the method.

### 3.1 The variants

| Variant | What the expert reads at each step |
|---|---|
| **B0 (no probe)** | context states h_l at every layer, forward pairing (expert layer l reads backbone layer l). Essentially the forward architecture, trained on acquisition reward. |
| **B1 (probe, output only)** | test tokens at x (clamped to [0,1]^d) and at a **stencil** x ± h·e_j for each dimension j: 2d + 1 probes. Token j reads the **final-layer state** (just before the output head) and the decoded LogEI of its own stencil pair and the centre. Use a one-sided step at a face. h shrinks over the steps, from 0.1 to 0.005 (my pick). |
| **B2 (probe, all layers, backward)** | as B1, but token j reads the probes' states at **every layer, in reverse order**: expert layer 1 reads backbone layer L, …, expert layer L reads backbone layer 1. This is Tim's backward idea. |
| **B3 (probe, all layers, forward)** | as B2 with forward pairing. This is the ablation that answers Q3. |
| **B1g (gradient instead of stencil)** | as B1, but token j receives ∂LogEI/∂x_j at x, computed by one backward pass through the frozen PFN, instead of a stencil. |

All variants also attend to the context states h_l (forward pairing). Probes only cross-attend to the context, so each one costs one test-token forward.

### 3.2 Training (label-free; primary)

- Push the final candidates through the frozen PFN and **maximize a smooth maximum over the M starts**:

  `L = − T · logsumexp_m( LogEI(x_m) / T ),` with T = 0.1 (my pick).

- The smooth max rewards spreading the starts across modes without an explicit diversity term.
- Gradients flow through the frozen PFN into the module's parameters. These are exactly the gradient steps that ordinary BO takes at query time, now taken during training.
- **Clamping:** use a straight-through estimator, or parameterize with a sigmoid near the faces. Optima on the boundary are common, so verify that the module can reach exact faces.
- **Contexts:** the PFN's prior with uniform designs; n over the checkpoint's range; d = 2 first, then mixed d ∈ {1, …, 6}.

### 3.3 Fallback: supervised distillation

- Only use this if label-free training is unstable.
- Precompute a\* and its argmax for a bank of contexts with the reference optimizer.
- Train with the MSE of the final x to the argmax, using the closest of several near-ties.

### 3.4 Unit tests

- Probe test tokens reproduce the PFN's own predictive.
- The backbone gets no gradient.
- LogEI matches Monte Carlo from bin samples.
- The clamp reaches the faces.
- The cost counter is correct.

---

## 4. Evaluation

**In-prior, held-out contexts:** d ∈ {1, 2, 3, 6}, n-buckets as in the forward handoff, ≥ 1,000 contexts per cell.

### Q1: accuracy and cost

Per variant and baseline:
- **acquisition regret:** relative LogEI regret (a\* − a(x))/|a\*| and the absolute LogEI gap;
- distance to the reference argmax, with near-ties counted as hits;
- cost in test-token forward equivalents, and wall-clock.
- Plot each method as a point on an accuracy-vs-cost plane.

### Q1b: BO

- Plug each variant into a q = 1 BO loop: T = 100, 50 functions × 3 seeds, d ∈ {2, 3, 6}, CRN.
- Compare against BoTorch-style LogEI on the same PFN.
- The acquisition is the same everywhere, so **any regret difference is optimizer error alone.**

### Q2 / Q3: comparisons

- Q2: B0 vs B1/B2.
- Q3: B2 vs B3.
- B1g vs B1: is the stencil worth more or less than the true gradient at equal cost?

### Q4: the self-check

- **Gap:** g = a(polish(x)) − a(x), where polish is 10 L-BFGS-B steps through the PFN from the proposal.
- **Three context sources:**
  1. uniform, in-prior (the training distribution);
  2. contexts from BO trajectories (clustered designs);
  3. out-of-prior tasks: BNNs with depth or width outside the prior range, larger weight scale (rougher), or GP draws.
- **Report:**
  - the distribution of g per source;
  - the AUROC for separating source 1 from 2, and 1 from 3, using g;
  - whether regret in Q1b grows when g is large.

---

## 5. Merit criteria (pre-register; Tim confirms)

| Criterion | Proposed default |
|---|---|
| M1 accuracy at low cost | median relative LogEI regret ≤ 5% at ≥ 10× lower cost than BoTorch-style, for d ≤ 3, for the best variant |
| M2 probes help | B1 or B2 beats B0 on median relative regret by ≥ 2 percentage points, with a bootstrap CI excluding 0 |
| M3 self-check | AUROC ≥ 0.7 for source 1 vs 2 or 1 vs 3 |
| Q3 is reported either way | no threshold; report the effect size and CI |

**The idea "holds merit" if M1 holds and at least one of M2 or M3 holds.** Otherwise write up why it failed. That is a result too.

**My prior odds, for calibrating the write-up:**
- M1: about 70%;
- the backward order beats the forward order by more than noise: about 30%;
- M3: about 50%.

---

## 6. Stop rules

- If label-free training does not beat probe-argmax on relative regret after the pilot plus two fixes, switch to distillation (§3.3).
- If distillation also fails, stop and write up.
- If cost per training step makes 48 GPU-hours insufficient for d ≤ 3, cut B3 and B1g first, then d = 6.
- Do not extend the scope. Write ideas (other acquisitions, batch selection, region queries "where is P(f ≥ u) ≥ p") to `FUTURE_WORK.md` under "Direction C".

---

## 7. Deliverables

- Branch `explore/bwd-inverse-pfn` with `src/<pkg>/inverse/`:
  - `states.py`, `probes.py`, `acq.py`, `module.py`, `train.py`, `eval.py`;
  - tests.
- `experiments/NNN_cbwd_inverse_pfn/`:
  - `PREREG.md`, `config.yaml`, `run.py`, `results/`;
  - `report.ipynb` and its HTML export, per DESIGN §6. The architecture section shows the probe stencil and the layer-pairing diagram;
  - `NOTES.md`.
- A one-page `FINDINGS.md` in the experiment folder:
  - a verdict on M1–M3 and Q3;
  - a recommendation: continue, merge pieces, or drop.
- `logs/STATUS.md` and a session log. Proposed `DECISIONS.md` entries are **proposals only**.
