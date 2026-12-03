<!-- Claude, 2026-12-03, recording Tim's hand-off of the same day. Status: open. -->

# Side direction C: amortized optimum sampling (a forward, VLA-style x* sampler)

Dec 3, 2026 · opened by Tim, written up by Claude · hand-off: `docs/context/handoff_C_fwd_xstar_vla.md`

## 1. Decision

Opened side direction C, amortized optimum sampling, by Tim, 2026-12-03. It sits beside the acquisition-policy
line (issue #13, decisions 0003-0010) and changes none of its experiments.

The question: can a generator in the pattern of pi0's action expert, reading `pfn_large`'s cached per-layer context
states and trained by flow matching, produce calibrated, informative samples of x* | D, and use them for good BO
(amortized Thompson sampling, a batch of q being q independent draws)? FIBO (Sutter Pessurno de Carvalho et al. 2025, arXiv:2505.23913; `decarvalho2025simplifying`)
conditions a normalizing flow on the mean of the encoder's final-layer context outputs; here the generator attends
to every layer, with one token per input dimension.

## 2. How the hand-off maps onto this repo

The hand-off was written against a different repository layout (DESIGN.md, PREREG.md, logs/STATUS.md). Here:

| Hand-off | This repo |
|---|---|
| DECISIONS.md entry | this record |
| `experiments/NNN_cfwd_xstar_poc/PREREG.md` | the description of `notebooks/19_2026-12-03_xstar_poc.ipynb` (written before the first run) |
| `NOTES.md` (Stage 0 facts) | `research_log/entries/2026-12-03_xstar-poc.md` §0 |
| `report.ipynb` | notebook 19 |
| `logs/STATUS.md`, session log | `research_log/track_record.md` |
| `src/<pkg>/pfn/states.py`, `src/<pkg>/xstar/`, `bo/generator_ts` | `src/anytime_acq/experimental/xstar/` (new ideas go to `experimental/`, docs/agent_rules.md) |
| branch `exp/NNN-cfwd-xstar-poc`, never push | branch `exp/cfwd-xstar-poc`; code reaches ulysses by `just push` (git over ssh), nothing is pushed to GitHub |
| `models/REGISTRY.md` | the trained expert is an artifact of its sweep (`expert.pt`), named in the log entry |
| PFN checkpoint, d <= 6, BNN prior | `pfn_large` (pfn-repro v0.1.0): d <= 6, n in [1, 100] |

## 3. Gating

Proof of concept only. The comparison against FIBO's mean pooling and harder tasks where pooling should fail
(hand-off §9) are not started. Tim confirms the gate numbers before any confirm run (hand-off §7); the pilot is
not reportable. Anything above 24 GPU-hours needs Tim.
