"""Step labels (nearest teacher proposal) and per-run label statistics for the switching probe (issue #15).

A step's distances are Euclidean in the unit cube between the action taken and each teacher's proposal from the
same history. Labels at four granularities: `teacher` (12), `family` (6 acquisitions; a family's distance is its
nearer kernel), `acq5` (EI and LogEI merged: they propose (nearly) the same point by construction, so the 6-way
label splits their ties arbitrarily; the primary level) and `kernel` (2; the kernel of the nearest teacher).
"""

from itertools import pairwise

import numpy as np
import pandas as pd

from .teachers import ACQS, KERNELS, TEACHERS

LEVELS = ("teacher", "family", "acq5", "kernel")
ACQ5 = {"ei": "ei", "logei": "ei", "ucb": "ucb", "ts": "ts", "mes": "mes", "jes": "jes"}


def step_record(action: np.ndarray, props: np.ndarray, rand_point: np.ndarray) -> dict:
    """Distances of one step. action, rand_point [d], props [12, d], all in [-1, 1]."""
    to01 = lambda z: (np.asarray(z) + 1) / 2  # noqa: E731
    a, P, u = to01(action), to01(props), to01(rand_point)
    dist = np.linalg.norm(P - a, axis=1)
    pair = np.linalg.norm(P[:, None] - P[None], axis=-1)[np.triu_indices(len(P), 1)]
    order = np.sort(dist)
    rec = {f"dist_{t}": float(x) for t, x in zip(TEACHERS, dist, strict=True)}
    rec.update(
        d_min=float(order[0]),
        margin=float(order[0] / max(order[1], 1e-12)),  # nearest / second nearest; small = clear label
        spread=float(np.median(pair)),  # median pairwise distance between the teachers
        d_rand=float(np.linalg.norm(P - u, axis=1).min()),  # nearest-teacher distance of a uniform point
    )
    return rec


def add_labels(steps: pd.DataFrame) -> pd.DataFrame:
    """Adds label_teacher / label_family / label_kernel and none_close (d_min >= d_rand)."""
    D = steps[[f"dist_{t}" for t in TEACHERS]].to_numpy()
    out = steps.copy()
    out["label_teacher"] = np.asarray(TEACHERS)[D.argmin(1)]
    fam = np.stack([D[:, [TEACHERS.index(f"{a}_{k}") for k in KERNELS]].min(1) for a in ACQS], 1)
    out["label_family"] = np.asarray(ACQS)[fam.argmin(1)]
    acq5 = sorted(set(ACQ5.values()))
    f5 = np.stack([D[:, [TEACHERS.index(t) for t in TEACHERS if ACQ5[t.split("_")[0]] == a]].min(1) for a in acq5], 1)
    out["label_acq5"] = np.asarray(acq5)[f5.argmin(1)]
    out["label_kernel"] = out["label_teacher"].str.split("_").str[1]
    out["none_close"] = out["d_min"] >= out["d_rand"]
    return out


def seq_stats(labels: np.ndarray) -> dict:
    """Statistics of one run's label sequence."""
    lab = np.asarray(labels)
    T = len(lab)
    changes = int((lab[1:] != lab[:-1]).sum())
    runs, cur = [], 1
    for a, b in pairwise(lab):
        cur = cur + 1 if a == b else (runs.append(cur), 1)[1]
    runs.append(cur)
    _, counts = np.unique(lab, return_counts=True)
    p = counts / T
    h = T // 2
    early, late = lab[:h], lab[h:]
    early_mode = _mode(early)
    quarter = np.arange(T) * 4 // T
    return {
        "time_mi": _mi(lab, quarter),
        "change_rate": changes / (T - 1),
        "longest_run": max(runs) / T,
        "entropy": float(-(p * np.log(p)).sum()),
        "mode_share": float(p.max()),
        "early_late_mismatch": float(early_mode != _mode(late)),
        "late_match_early_mode": float((late == early_mode).mean()),
    }


def _mi(a: np.ndarray, b: np.ndarray) -> float:
    """Plug-in mutual information (nats) between two label sequences (here: label and run quarter). Its small-sample
    bias is the same for the shuffled null (same counts), so compare against `time_mi_shuf`."""
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    joint = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(joint, (ia, ib), 1.0)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())


def _mode(a: np.ndarray) -> object:
    v, c = np.unique(a, return_counts=True)
    return v[c.argmax()]


def run_stats(steps: pd.DataFrame, n_perm: int = 50, seed: int = 0) -> pd.DataFrame:
    """One row per (d, task, runner, level): observed statistics, shuffled-null means (suffix _shuf), the
    self-identification share (teacher runs: share of steps labelled with the runner's own teacher/family/kernel)
    and the none_close share."""
    steps = steps if "label_teacher" in steps else add_labels(steps)
    rng = np.random.default_rng(seed)
    rows = []
    for (d, task, runner), g in steps.sort_values("t").groupby(["d", "task", "runner"], sort=True):
        for level in LEVELS:
            lab = g[f"label_{level}"].to_numpy()
            obs = seq_stats(lab)
            shuf = pd.DataFrame([seq_stats(rng.permutation(lab)) for _ in range(n_perm)]).mean()
            row = {"d": d, "task": task, "runner": runner, "level": level, **obs}
            row.update({f"{k}_shuf": float(v) for k, v in shuf.items()})
            row["none_close"] = float(g["none_close"].mean())
            if runner in TEACHERS:
                acq, kern = runner.split("_")
                own = {"teacher": runner, "family": acq, "acq5": ACQ5[acq], "kernel": kern}[level]
                row["self_share"] = float((lab == own).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def paired_boot(diff: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap CI of per-task paired differences."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
