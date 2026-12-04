"""Probe of ZeroShotOpt (Meindl et al. 2025, arXiv:2510.03051): does the distilled model switch between its
teacher acquisitions within a run (issue #15)?

The external code (github.com/jamisonmeindl/zeroshotopt, commit cec9ded) is imported from the checkout named by
`ANYTIME_ACQ_ZSO_DIR`, never copied or patched. Two parts of it cannot be used as shipped, and are re-implemented
here, faithfully, with the file they follow named in each docstring:
- `model/test_state_kv.py` imports `model_kv`, which is not in the repository: `model.py` sampler without KV cache;
- `baselines/gp.py` imports a modified copy of BoTorch's SingleTaskGP: the teachers use stock BoTorch with the same
  kernel factory (`get_covar_module_with_dim_scaled_prior(use_rbf_kernel=...)`).
"""

import os
import sys
from pathlib import Path


def zso_dir() -> Path:
    """The ZeroShotOpt checkout, put on sys.path (its modules are top-level: `envs`, `model`)."""
    d = Path(os.environ.get("ANYTIME_ACQ_ZSO_DIR", str(Path.home() / "ext" / "zeroshotopt")))
    if not (d / "envs" / "gp.py").exists():
        raise FileNotFoundError(f"ZeroShotOpt checkout not found at {d} (set ANYTIME_ACQ_ZSO_DIR)")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    return d
