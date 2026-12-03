# Hand-off: forward VLA-style optimum sampler (proof of concept)

*For a Claude Code session in the AnytimeAcquisition repository. Written 2026-12-03 from a conversation with Tim. Read the whole document before acting.*

---

## 0. Read this first

### 0.1 What this is

- A **side direction ("Direction C: amortized optimum sampling")**, opened by Tim on 2026-12-03.
- It sits **outside Direction A's scope** (DESIGN.md §1.5). Do not change Direction A's experiments, queue or docs.
- **On start:**
  - Add a dated entry to `DECISIONS.md`: *"Opened side direction C (amortized optimum sampling), by Tim, 2026-12-03; see handoff."*
  - Store this file as `docs/context/handoff_C_fwd_xstar_vla.md`.
- **Protocol.** Everything else in DESIGN.md is binding, in particular §4 (pre-registration, pilot, report notebook, logs, CRN, statistical hygiene) and §8 (autonomy rules).
- **Branch.** Work on `exp/NNN-cfwd-xstar-poc`, where NNN is the next free experiment number. Never push.

### 0.2 The one question

> **Can a VLA-style generator (π0's "action expert" pattern), reading a frozen PFN's cached per-layer context states and trained by flow matching, produce well-calibrated, informative samples of the optimum location x\* | D, and use them for good BO?**

- This is a **proof of concept only**.
- Comparing against FIBO's mean pooling, and harder tasks where pooling should fail, come **later and are gated** (§9). Do not build them now.

### 0.3 Background in five lines

**FIBO** (Sutter et al., 2025, arXiv:2505.23913):
- trains a generative model of p(x\* | D) on prior samples with known x\*;
- sampling it is amortized Thompson sampling (TS), and a batch of q is q independent draws;
- its condition is the **mean of the encoder's final-layer context outputs**, fed to an autoregressive neural spline flow.

**Our replacements:**
- **Readout:** the generator attends to the PFN's context states at **every layer**, as π0's action expert attends to the VLM's prefix tokens.
- **Generator:** a flow-matching sampler with **one token per input dimension** plus a flow-time (τ) embedding.

---

## 1. Inputs you need (placeholders; ask Tim if missing)

| Name | Value |
|---|---|
| PFN checkpoint (BNN prior, d ≤ 6, unit cube) | `<PFN_CKPT>` |
| Prior config the checkpoint was trained on | `<PRIOR_CFG>` (or locate it in pfn-repro / the checkpoint metadata) |
| pfn-repro path | `<PFN_REPRO_PATH>` |
| GPU host | per `scripts/remote.env` |

**Check `logs/STATUS.md` first.** Reuse the Exp 0 deliverables that already exist (BNN prior sampler, shared CDF F, GT optimizer, PFN wrapper, BO loop with CRN, regret evaluators) instead of rewriting them.

---

## 2. Stage 0: facts to establish before any generator code

Write the answers to `experiments/NNN_cfwd_xstar_poc/NOTES.md`. **Stop and ask Tim** if any answer contradicts this document.

1. **Checkpoint interface.**
   - How is d < 6 represented: zero-padding, a rescaling such as 6/d, or a feature mask?
   - What is the training range of n (N_min, N_max)?
   - How is y normalized (shared CDF F, noise)?
   - What does the output distribution look like (number of bins, borders)?
   - Is there a latent head, or only a noisy one?
   - The generator's inputs must match the checkpoint's training conventions **exactly**.
2. **Attention internals.**
   - Pre-norm or post-norm?
   - Does it use `nn.MultiheadAttention` or a custom implementation?
   - What are the number of heads and the head dimension?
   - How do test tokens attend (to context only)?
   - **Identify the exact tensor that layer l's attention consumes as the context's key/value input.** Call it h_l (after any pre-attention norm, before projection).
3. **BNN activation(s) in the prior.**
   - ReLU makes g piecewise linear: optima sit at kinks or on the box boundary, and gradient ascent stalls on flat regions.
   - Smooth activations are easier.
   - Record which activations occur and how often.

---

## 3. Stage 1: ground-truth optimum quality (gate G0)

The generator learns from labels x\* = argmax_x g(x). This works only if those labels are right. Optimize the raw BNN g: F is monotone, so the argmax is unchanged.

### 3.1 Reference vs production optimizer

**Reference (slow, used for validation only):**
- dense Sobol, 2^16 points for d ≤ 3 and 2^18 for d = 4–6;
- then bounded L-BFGS-B polish from the top 64 Sobol points;
- keep the best.

**Production (fast, used for the training bank):**
- batched multi-start projected gradient ascent / L-BFGS-B on the GPU, e.g. 32–128 starts per function, seeded from the best of a few thousand random points;
- **tune it against the reference.**

### 3.2 Validation on 2,000 functions per d ∈ {1, …, 6}

- **Value gap** f\*_ref − f\*_prod, on the F scale.
- **Location agreement** ‖x\*_ref − x\*_prod‖_∞.
- **Classify each disagreement:**
  - *near-tie*: values within 1e-4 on the F scale but locations far apart. This ambiguity is irreducible; report its rate.
  - *miss*: production is clearly worse.
- **Boundary structure**, per d:
  - fraction of coordinates of x\* pinned at 0 or 1 (within 1e-6 after bounded optimization);
  - fraction of corner optima;
  - fraction of strictly interior optima.
  - For context: under FIBO's GP prior we measured roughly 75–80% of coordinates pinned and 25–79% corners, depending on d. Expect a similar picture here, possibly stronger with ReLU.
- **Cost per function**, from which you size the training bank.

**Gate G0.** Misses below 1% for every d. If not, add starts or a larger seed pool. If production is still too slow, use the reference optimizer to build a smaller bank, and record the decision.

### 3.3 Training bank

- Store (task seed, d, x\*, f\*, pinned mask) for **≥ 200k functions per d**. The pilot decides the exact size.
- Weights are regenerated from the seed; store the weights only if regeneration is slow.
- Hold out **2,000 functions per d** for evaluation; they are never used in training.
- **Contexts are drawn fresh every time.** x\* and D are conditionally independent given f (FIBO's factorization), so each training example draws n and a uniform design anew.

---

## 4. Architecture

### 4.1 Backbone (frozen)

- The checkpoint is frozen, with no gradient: `requires_grad_(False)`, eval mode, no dropout.
- One backbone pass per context D. **Cache h_l for every layer l** (see §2.2), shape (n, w).
- Write `src/<pkg>/pfn/states.py` with a function `context_states(model, X, y) -> list[Tensor]`.
- **Unit test:** running the backbone through this path reproduces the model's own test-token predictions exactly.

### 4.2 Sample tokens (the generator's input)

- One candidate x ∈ [0,1]^d is represented by **d tokens**, one per coordinate.
- **Token j at flow time τ:**

  `s_j = Linear(1→w_e)(x^τ_j) + E_dim[j] + MLP(sinusoid(τ)) [+ E_d[d]]`

  - x^τ_j is the current, partly generated value of coordinate j. It starts as noise; see §5.
  - E_dim[j] is a learned dimension-ID embedding. Index j must refer to the **same input column** the backbone uses for coordinate j (§2.1).
  - E_d[d] is an optional embedding of the active dimension count.
- **Work in centred coordinates** z = 2x − 1, so data and noise have similar scale. Convert back at the end.

### 4.3 The expert

**Shape:**
- L layers, the same depth as the backbone. Layer l reads backbone layer l: forward pairing.
- Residual width w_e. Default w_e = w / 2 (my pick); report the parameter count.
- Each layer is pre-norm attention followed by an MLP with ratio 4, with its own weights.

**Attention in expert layer l:**
- Queries come from the sample tokens: Q = W_q^e · s.
- Keys and values are the concatenation of two blocks, normalized in **one softmax**:
  - **context:** K_c = W_k^e · h_l, V_c = W_v^e · h_l, where h_l is cached and detached;
  - **own candidate:** K_s = W_k^s · s, V_s = W_v^s · s.
- **Initialization option:** if the head dimensions match, initialize W_k^e and W_v^e from the backbone's layer-l key/value projections. At initialization this is exactly π0's shared attention. Otherwise initialize randomly.

**Masking:**

| query \ key | context | own candidate's d tokens | other candidates |
|---|---|---|---|
| sample token | ✓ | ✓ | ✗ |
| context | (backbone only; never sees samples) | ✗ | ✗ |

- Candidates are independent. This is required for the TS interpretation and for training on independent targets.
- Batch q candidates as q groups with a block-diagonal mask, or simply as a batch dimension.

**Output:** `Linear(w_e→1)` per token, giving the velocity for coordinate j.

### 4.4 Required unit tests

- **The cache equals the joint forward:** velocities computed from cached h_l match a non-cached joint pass.
- **Candidate independence:** perturbing candidate 2 leaves candidate 1's velocity bit-identical.
- **Stop-gradient:** after `loss.backward()`, every backbone parameter has `grad is None`.
- **Context isolation:** adding or removing sample tokens leaves the context states and the backbone's test predictions unchanged.
- **Push-out / clamp round trip:** see §5.2.
- **Evaluation code on a known posterior:** a toy conditional Gaussian where p(x\* | D) is analytic. SBC and TARP must come out uniform and on the diagonal.

---

## 5. Training objective: conditional flow matching

### 5.1 Per training example

1. Draw a function from the bank, n ∈ [N_min, N_max], and a uniform design. Compute y with the checkpoint's noise and normalization conventions, then cache the backbone states.
2. Build the target x̃\* with the push-out trick (§5.2), in centred coordinates.
3. Draw **K = 8** independent (τ, ε) pairs. These are K noisy copies sharing one backbone pass:
   - τ ~ logit-normal(0, 1) (my pick; π0's shifted Beta is the alternative);
   - ε ~ N(0, I_d).
4. Form x^τ = τ·x̃\* + (1 − τ)·ε.
5. **Loss:** MSE between the expert's output v_θ(x^τ, τ; D) and the target velocity (x̃\* − ε), averaged over coordinates and copies.

### 5.2 Boundary atoms (push-out and clamp)

- Most x\* coordinates sit **exactly** on 0 or 1, so the target has point masses.
- **Training:**
  - a pinned coordinate at 0 becomes −s·|ξ|;
  - a pinned coordinate at 1 becomes 1 + s·|ξ|;
  - ξ ~ N(0, 1) is drawn fresh each time, and s = 0.02 (my pick).
  - The target is then smooth on a slightly enlarged box.
- **Sampling:** clamp the result to [0, 1]^d. All mass outside the box collapses onto exactly the right faces and corners.
- **Do not** reweight the prior to make the x\* marginal uniform (FIBO does). That quietly selects rough functions and makes the PFN and the generator disagree about the prior.

### 5.3 Defaults (my picks; tune in the pilot)

| Setting | Default |
|---|---|
| Optimizer | AdamW, lr 3e-4, weight decay 0.01, cosine schedule with 1k warm-up |
| Batch | 64 contexts × 8 noisy copies |
| Steps | 200k (sized by the pilot) |
| EMA of expert weights | 0.999; evaluate with the EMA |
| Precision | bf16 autocast |
| d during training | first d = 2 only (debuggable), then a mix over d ∈ {1, …, 6} |

### 5.4 Sampling

1. Compute the backbone states once per D.
2. Draw z ~ N(0, I) for each of q candidates.
3. Take 10 Euler steps from τ = 0 to 1: z ← z + 0.1·v_θ(z, τ; D).
4. Map back with x = (z + 1)/2 and clamp to [0, 1]^d.
5. Check 5 and 20 steps, and a Heun integrator, in the ablations.

---

## 6. Evaluation (in-prior, held-out functions, uniform contexts)

Bucket n as {1 (or 0 if supported), 2–5, 6–20, 21–50, 51–N_max}. Use ≥ 1,000 instances per (d, n-bucket) and 255 samples per instance.

### E1. Sanity: does the generator reproduce the prior?

At the smallest n, compare the sample marginal with the empirical marginal of the bank's x\*:
- per-coordinate mass at 0 and at 1;
- the histogram of interior values;
- the corner fraction.

These must match the Stage 1 statistics.

### E2. d = 2 picture book

For about 20 functions, overlay:
- contours of the true f, the context D and the true x\*;
- 255 generator samples;
- the PFN's predictive mean.

Use this for debugging and put it in the report.

### E3. Calibration

**Simulation-based calibration (SBC).** For each coordinate, find the rank of the true x\*_j among the samples. Break ties at the boundary atoms uniformly at random, which keeps SBC valid. Report:
- rank histograms;
- the maximum deviation of the rank ECDF from uniform, per (d, n-bucket).

**TARP coverage curve** on the joint d-vector.

**Atom reliability:** predicted P(coordinate pinned at 0 / at 1) against the observed frequency.

### E4. Informativeness (calibrated but useless is a failure)

Compute both metrics exactly from the true f, per (d, n-bucket):
- **distance** from samples to the true x\*;
- **one-draw regret:** the normalized and volume regret (log₁₀ v) of a single generator sample.

Compare against these baselines:

| Baseline | What it does |
|---|---|
| Prior sampler | ignores D; draws from the bank's x\* marginal |
| Incumbent | x of the best observed y |
| Incumbent + jitter | Gaussian jitter, σ tuned on train functions |
| PFN-mean argmax | argmax of the PFN mean over 2^12 Sobol points |

### E5. Small BO study

- **Settings:** d ∈ {2, 3, 6}; T = 100 evaluations; q ∈ {1, 10}; initial design of q Sobol points.
- **Scale:** 50 held-out functions × 3 seeds per d.
- **Methods:**
  - **generator-TS:** each batch is q fresh draws;
  - random search and Sobol;
  - PFN + LogEI: multi-start L-BFGS on the PFN at q = 1, and the top-q EI points on a 2^12 Sobol probe set at q = 10.
- **Metrics:** normalized regret, log₁₀ volume regret, and wall-clock per batch.
- **Protocol:** CRN and the hierarchical bootstrap, per DESIGN §4.2.
- **Caveat:** BO-shaped contexts differ from the uniform training contexts (error source E2). Report it, and do not fix it in this proof of concept.

---

## 7. Gates (pre-register in `PREREG.md`; Tim confirms the numbers before the full run)

| Gate | Criterion (proposed default) |
|---|---|
| G0 | GT optimizer misses < 1% for every d (§3) |
| G1 calibration | SBC rank-ECDF max deviation ≤ 0.05 and TARP curve within ±0.05 of the diagonal, in ≥ 80% of (d, n-bucket) cells; atom reliability within ±0.05 |
| G2 informativeness | for n ≥ 6, median sample-to-x\* distance below every §E4 baseline in every d; at n = 50 and d ≤ 3, median one-draw volume regret at least 10× better than a random point |
| G3 BO | generator-TS paired win rate vs random search ≥ 0.75 at T, in every d; at q = 1, median paired log₁₀ normalized regret vs PFN-LogEI ≤ +0.3; wall-clock per batch at q = 10 below PFN-LogEI's |

**The proof of concept passes if G1–G3 hold for d ≤ 3.** Results at d = 6 are reported, but they are not gating.

---

## 8. Ablations (only after the main run; cheap ones first)

- Number of Euler steps: 5 / 10 / 20; Heun vs Euler.
- τ distribution: logit-normal vs π0's shifted Beta.
- Push-out on vs off: the effect on atom reliability.
- Per-dimension tokens vs one token per candidate, at fixed d = 3.
- Expert width: w/4, w/2, w.
- Initialization of W_k^e and W_v^e from the backbone vs random.
- K, the number of noisy copies per context.

### Failure modes to look for, and their diagnostics

| Symptom | Likely cause | Check |
|---|---|---|
| Samples do not sharpen as n grows (they look like the prior) | the generator ignores the context | E4 vs n; attention entropy over context tokens |
| U-shaped SBC histogram | overconfidence | more data, EMA, fewer steps |
| Atom mass wrong | push-out scale s | atom reliability vs s |
| Good in E3–E4, bad in BO | context-design shift (E2) | E4 on contexts taken from BO trajectories |
| Results differ by d | the d < 6 convention is mismatched | re-check §2.1 |

---

## 9. Later phases (gated; log them in FUTURE_WORK.md, do not start)

- **Phase 2: is pooling the bottleneck?** On the same frozen backbone:
  - mean pool of h_{L−1} (not the final layer, whose context states are untrained) + autoregressive NSF;
  - the same pool + flow matching;
  - this sampler;
  - plus a FIBO replica fine-tuned end-to-end.
  - Apply push-out and clamp to every arm.
- **Phase 3: a task where pooling should fail.** Higher d with larger n, so that n does not saturate the domain. This needs a new backbone beyond d = 6.
- **Optional:** FIBO's Fourier-feature GP prior, to compare on their turf.

---

## 10. Deliverables

- `src/<pkg>/pfn/states.py`, plus a new package `src/<pkg>/xstar/`:
  - `gt.py`: production and reference optimizers;
  - `bank.py`;
  - `expert.py`;
  - `flow.py`: training and sampling;
  - `eval.py`: SBC, TARP, atom reliability, E4 metrics.
- A `generator_ts` acquisition in `bo/`.
- Tests for everything in §4.4, plus GT tests.
- `experiments/NNN_cfwd_xstar_poc/`:
  - `PREREG.md`, `config.yaml`, `run.py`, `results/`;
  - `report.ipynb` and its HTML export, following DESIGN §6. The architecture section shows the attention mask diagram from §4.3;
  - `NOTES.md`.
- The checkpoint registered in `models/REGISTRY.md`, with config hash and validation metrics.
- `logs/STATUS.md` and a session log. **Ask Tim** before anything takes more than 24 GPU-hours.

## 11. Decisions owned by Tim (ask; until answered, use the default)

| Decision | Default |
|---|---|
| d schedule | d = 2 first, then mixed d ∈ {1, …, 6} |
| n range | the checkpoint's training range |
| T and q in E5 | T = 100; q ∈ {1, 10} |
| Gate margins in §7 | the proposed defaults |
| Push-out scale s | 0.02 |
| Expert initialization | from the backbone if head dimensions match |
