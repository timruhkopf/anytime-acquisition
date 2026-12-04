"""Analysis of the zso_switching probe: scores (port sanity), paired comparisons and the pre-registered verdict
(notebook 03 description)."""

import numpy as np
import pandas as pd

from .labels import paired_boot
from .teachers import TEACHERS

MODEL = "model"
MODEL_REF = "model_ref"
MODELS = (MODEL, MODEL_REF)
STATS = ("change_rate", "longest_run", "entropy", "mode_share", "early_late_mismatch")


def scores(steps: pd.DataFrame, init: pd.DataFrame) -> pd.DataFrame:
    """The authors' score per (d, task, runner): (median y_init - best y) / (median y_init - best over all runners
    and the initial design on that task); 1 = the best any of our runners found. (The authors' published scores
    use the best over their own runs, so absolute values differ; compare runners within this table.)"""
    best = steps.groupby(["d", "task", "runner"])["y"].min().rename("best").reset_index()
    y0 = init.groupby(["d", "task"])["y"].agg(med="median", y0min="min").reset_index()
    out = best.merge(y0, on=["d", "task"])
    fstar = out.groupby(["d", "task"])["best"].transform("min").combine(out["y0min"], min)
    den = out["med"] - fstar
    out["score"] = np.where(den == 0, 1.0, (out["med"] - out["best"]) / den)
    return out[["d", "task", "runner", "score"]]


def comparisons(stats: pd.DataFrame, level: str, model: str = MODEL) -> pd.DataFrame:
    """Per d and statistic: the model, the teachers' mean, model - teachers (paired over tasks, bootstrap CI) and
    model - its shuffled null."""
    s = stats[stats.level == level]
    rows = []
    for d, g in s.groupby("d"):
        m = g[g.runner == model].set_index("task")
        if m.empty:
            continue
        tch = g[g.runner.isin(TEACHERS)].groupby("task")[list(STATS) + [f"{k}_shuf" for k in STATS]].mean()
        tasks = m.index.intersection(tch.index)
        for k in STATS:
            dt = paired_boot((m.loc[tasks, k] - tch.loc[tasks, k]).to_numpy(), seed=1)
            ds = paired_boot((m.loc[tasks, k] - m.loc[tasks, f"{k}_shuf"]).to_numpy(), seed=2)
            dts = paired_boot((tch.loc[tasks, k] - tch.loc[tasks, f"{k}_shuf"]).to_numpy(), seed=3)
            rows.append(
                {
                    "d": d,
                    "runner": model,
                    "stat": k,
                    "n": len(tasks),
                    "model": m.loc[tasks, k].mean(),
                    "teachers": tch.loc[tasks, k].mean(),
                    "model_shuf": m.loc[tasks, f"{k}_shuf"].mean(),
                    "d_teach": dt[0],
                    "d_teach_lo": dt[1],
                    "d_teach_hi": dt[2],
                    "d_shuf": ds[0],
                    "d_shuf_lo": ds[1],
                    "d_shuf_hi": ds[2],
                    "teach_d_shuf": dts[0],
                    "teach_d_shuf_lo": dts[1],
                    "teach_d_shuf_hi": dts[2],
                }
            )
    return pd.DataFrame(rows)


def verdict(
    stats: pd.DataFrame, steps: pd.DataFrame, sc: pd.DataFrame, level: str = "acq5", model: str = MODEL
) -> pd.DataFrame:
    """The pre-registered rule, per d, for one model runner (notebook 03 description, GO / NO-GO)."""
    comp = comparisons(stats, level, model).set_index(["d", "stat"])
    s = stats[stats.level == level]
    rows = []
    for d in sorted(s[s.runner == model].d.unique()):
        teach_mean = sc[(sc.d == d) & sc.runner.isin(TEACHERS)].groupby("runner")["score"].mean()
        model_score = sc[(sc.d == d) & (sc.runner == model)]["score"].mean()
        self_share = s[(s.d == d) & s.runner.isin(TEACHERS)]["self_share"].mean()
        none_close = steps[(steps.d == d) & (steps.runner == model)]["none_close"].mean()
        c = comp.loc[(d, "change_rate")]
        e = comp.loc[(d, "early_late_mismatch")]
        sanity = model_score >= teach_mean.median()
        checks = {
            "port_sanity": bool(sanity),
            "identifiable": bool(self_share >= 0.4),
            "near_teachers": bool(none_close <= 0.5),
        }
        if not all(checks.values()):
            v = "INCONCLUSIVE"
        elif c.d_teach_lo <= 0:
            v = "NO_GO (lock-in)"
        elif c.d_shuf_hi < 0 and e.d_teach_lo > 0:
            v = "GO (emergent switching)"
        else:
            v = "NO_GO (diffuse)"
        rows.append(
            {
                "d": d,
                "runner": model,
                "model_score": model_score,
                "median_teacher_score": teach_mean.median(),
                "best_teacher_score": teach_mean.max(),
                "teacher_self_share": self_share,
                "model_none_close": none_close,
                **checks,
                "d_change": c.d_teach,
                "d_change_ci": (round(c.d_teach_lo, 3), round(c.d_teach_hi, 3)),
                "d_change_vs_shuf_ci": (round(c.d_shuf_lo, 3), round(c.d_shuf_hi, 3)),
                "d_early_late_ci": (round(e.d_teach_lo, 3), round(e.d_teach_hi, 3)),
                "verdict": v,
            }
        )
    return pd.DataFrame(rows)


def label_mix(steps: pd.DataFrame, level: str, bins: tuple[int, ...] = (0, 10, 20, 30, 40)) -> pd.DataFrame:
    """Share of each label per step bucket, per model runner and pooled over teacher runs."""
    st = steps.assign(
        who=np.where(steps.runner.isin(TEACHERS), "teachers", steps.runner),
        bucket=pd.cut(steps.t, bins=list(bins), right=False),
    )
    tab = st.groupby(["d", "who", "bucket"], observed=True)[f"label_{level}"].value_counts(normalize=True)
    return tab.rename("share").reset_index()
