"""ZeroShotOpt's GP test functions and initial design, as in `model/test_state_kv.py::test` (cec9ded).

A task is the authors' `envs.gp.GP` (random sum/product of up to two GPy kernels, conditioned on 10d..30d LHS
points) on [-1, 1]^d, identified by its seed. Their test seeds start at 200_000_000 (training data uses small
seeds). The initial design is 9 LHS points (seeded by the task seed) followed by the reset point, as theirs.
"""

import random
from dataclasses import dataclass

import numpy as np
import torch

from . import zso_dir

TEST_SEED0 = 200_000_000


@dataclass
class ZsoTask:
    d: int
    seed: int
    f: object  # envs.gp.GP

    def __call__(self, x: np.ndarray) -> float:
        x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)  # gym ClipAction
        return float(np.asarray(self.f.evaluate(x)).item())


def make_task(d: int, seed: int, n_init: int = 10) -> tuple[ZsoTask, np.ndarray, np.ndarray]:
    """(task, X0 [n_init, d] in [-1, 1], y0 [n_init]): their reset + get_initial_observations order."""
    zso_dir()
    from envs.gp import GPEnv
    from scipy.stats.qmc import LatinHypercube

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (their GP draws from the legacy global RNG)
    torch.manual_seed(seed)
    env = GPEnv(N=d)
    obs, _ = env.reset(seed=seed, options={"reset_f": True, "find_min": False})
    task = ZsoTask(d, seed, env.f)
    X_lhs = LatinHypercube(d=d, seed=seed).random(n=n_init - 1) * 2 - 1
    X0 = np.vstack([X_lhs, obs[None, :d].astype(np.float64)])
    # the reset point was evaluated in float64 and stored as float32 by the env; re-evaluate in float64
    y0 = np.array([task(x) for x in X0])
    return task, X0, y0
