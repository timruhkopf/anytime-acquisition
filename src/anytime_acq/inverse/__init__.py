"""Backward VLA idea (side direction C, exploratory): an amortized inverse of the frozen PFN.

A module that maps (context D, acquisition) to a location x that maximizes the acquisition, reading the
frozen PFN's test-token states at probe locations. It moves the gradient work of multi-start L-BFGS through
the PFN from query time to training time. Handoff: `experiments/bwd_inverse_pfn/HANDOFF.md`.

  states.py   frozen backbone: cached per-layer context states, probe test tokens with per-layer states,
              and a cost counter in test-token forward equivalents
  acq.py      LogEI on the bar distribution (minimization), differentiable in x
  probes.py   the coordinate stencil and its step-size schedule
  module.py   the inverse module, variants B0, B1, B2, B3, B1g
  train.py    label-free training (smooth max of LogEI over the starts)
  eval.py     reference optimum, baselines, metrics, polish gap, BO loop
"""
