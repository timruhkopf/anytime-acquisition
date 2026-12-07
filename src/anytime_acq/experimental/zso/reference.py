"""The authors' published test trajectories (Dropbox `Data/Test/test_500_full/gp_<d>d_40/*.pkl`) as a reference.

The pickles are untrusted downloads: they are read with an unpickler that resolves only the numpy globals these
files use (checked with pickletools: `_reconstruct`, `ndarray`, `dtype`, `scalar`); anything else raises.
Each file holds an object array of dicts per test seed: seed, actions [50, d] in [-1, 1], outputs [50], score, ...
"""

import pickle
from pathlib import Path

import numpy as np

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"refusing global {module}.{name}")
        module = module.replace("numpy.core.", "numpy._core.") if hasattr(np, "_core") else module
        return super().find_class(module, name)


def load_reference(path: str | Path) -> list[dict]:
    with open(path, "rb") as fh:
        return list(_NumpyOnly(fh).load())


MODEL_FILE = "Agent_20D_Large_Trajminmax_traj_minmax_scaled_high_adaptive_top_p_1.0_True_outputs.pkl"
