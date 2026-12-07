"""ZeroShotOpt's 12 behaviour policies (6 acquisitions x {Matern-5/2, RBF} GP), following `baselines/gp.py`
(cec9ded): inputs scaled from [-1, 1] to the unit cube, y negated (BoTorch maximises) and standardised, a
SingleTaskGP with BoTorch's dimension-scaled priors (`use_rbf_kernel` picks RBF vs Matern-5/2) fit by ML-II every
step, `optimize_acqf(num_restarts=5, raw_samples=20)`. EI and LogEI use best_f = max(-y), UCB beta = 0.1, TS 1000
Sobol candidates (seed = len(X)) with MaxPosteriorSampling, MES qLowerBoundMaxValueEntropy over 1000 uniform
candidates, JES 32 sampled optima. Float64 on CPU, as theirs.

One fit per kernel serves all six acquisitions at a history (the authors refit per algorithm, on the same data;
ML-II from the same initialisation gives the same fit). Proposals return x in [-1, 1]^d.
"""

from contextlib import ExitStack

import gpytorch.settings as gpts
import numpy as np
import torch
from botorch.acquisition import ExpectedImprovement, UpperConfidenceBound
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.joint_entropy_search import qJointEntropySearch
from botorch.acquisition.max_value_entropy_search import qLowerBoundMaxValueEntropy
from botorch.acquisition.utils import get_optimal_samples
from botorch.fit import fit_gpytorch_mll
from botorch.generation import MaxPosteriorSampling
from botorch.models import SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
from botorch.optim import optimize_acqf
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.mlls import ExactMarginalLogLikelihood

ACQS = ("ei", "logei", "ucb", "ts", "mes", "jes")
KERNELS = ("matern", "rbf")
TEACHERS = tuple(f"{a}_{k}" for a in ACQS for k in KERNELS)  # 12, order: acquisition-major

DT = torch.float64


def fit_gp(X: np.ndarray, y: np.ndarray, kernel: str) -> SingleTaskGP:
    """X [n, d] in [-1, 1], y [n] minimised."""
    Xt = torch.tensor((X + 1) / (2 + 1e-9), dtype=DT)
    Yt = torch.tensor(-y, dtype=DT)[:, None]
    covar = get_covar_module_with_dim_scaled_prior(ard_num_dims=X.shape[1], use_rbf_kernel=kernel == "rbf")
    gp = SingleTaskGP(Xt, Yt, covar_module=covar, outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    return gp


def propose(gp: SingleTaskGP, acq: str, d: int, n_obs: int) -> np.ndarray:
    """One proposal of acquisition `acq` on a fitted GP; the caller seeds torch's global RNG."""
    unit = torch.stack([torch.zeros(d, dtype=DT), torch.ones(d, dtype=DT)])
    best_f = gp.outcome_transform.untransform(gp.train_targets[:, None])[0].max()
    if acq == "ts":
        Xc = draw_sobol_samples(bounds=unit, n=1000, q=1, seed=n_obs).squeeze(-2)
        with ExitStack() as es:
            es.enter_context(gpts.fast_computations(covar_root_decomposition=True))
            es.enter_context(gpts.max_cholesky_size(0))
            es.enter_context(gpts.ciq_samples(True))
            es.enter_context(gpts.minres_tolerance(2e-3))
            es.enter_context(gpts.num_contour_quadrature(15))
            x = MaxPosteriorSampling(model=gp, replacement=False)(Xc, num_samples=1).squeeze(0)
    else:
        if acq == "ei":
            a = ExpectedImprovement(gp, best_f=best_f)
        elif acq == "logei":
            a = LogExpectedImprovement(gp, best_f=best_f)
        elif acq == "ucb":
            a = UpperConfidenceBound(gp, beta=0.1)
        elif acq == "mes":
            a = qLowerBoundMaxValueEntropy(model=gp, candidate_set=torch.rand(1000, d, dtype=DT))
        elif acq == "jes":
            xs, fs = get_optimal_samples(gp, bounds=unit, num_optima=32, num_restarts=5)
            a = qJointEntropySearch(model=gp, optimal_inputs=xs, optimal_outputs=fs)
        else:
            raise ValueError(acq)
        x, _ = optimize_acqf(a, bounds=unit, q=1, num_restarts=5, raw_samples=20)
        x = x.squeeze(0)
    return (x.detach().numpy() * (2 + 1e-9) - 1).clip(-1, 1)


def fit_both(X: np.ndarray, y: np.ndarray) -> dict[str, SingleTaskGP]:
    return {k: fit_gp(X, y, k) for k in KERNELS}


def teacher_proposal(gps: dict[str, SingleTaskGP], name: str, n_obs: int, seed: int) -> np.ndarray:
    acq, k = name.split("_")
    torch.manual_seed(seed)
    return propose(gps[k], acq, gps[k].train_inputs[0].shape[-1], n_obs)


def all_proposals(gps: dict[str, SingleTaskGP], n_obs: int, seed: int) -> np.ndarray:
    """[12, d] proposals of every teacher from one history (order TEACHERS); teacher i is seeded seed*16+i."""
    return np.stack([teacher_proposal(gps, name, n_obs, seed * 16 + i) for i, name in enumerate(TEACHERS)])
