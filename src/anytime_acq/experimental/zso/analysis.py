"""Analysis of the zso_switching probe: scores (port sanity), paired comparisons and the pre-registered verdict
(notebook 03 description)."""

import numpy as np
import pandas as pd

from .labels import ACQ5, paired_boot
from .teachers import TEACHERS

MODEL = "model"
MODEL_REF = "model_ref"
MODELS = (MODEL, MODEL_REF)
STATS = ("mode_share", "time_mi", "change_rate", "longest_run", "entropy", "early_late_mismatch")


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


def verdict_v1(
    stats: pd.DataFrame, steps: pd.DataFrame, sc: pd.DataFrame, level: str = "acq5", model: str = MODEL
) -> pd.DataFrame:
    """The rule pre-registered at 04:20 (superseded after the sanity run; reported as secondary)."""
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


def verdict(
    stats: pd.DataFrame, steps: pd.DataFrame, sc: pd.DataFrame, level: str = "acq5", model: str = MODEL
) -> pd.DataFrame:
    """The rule pre-registered after the sanity run (notebook 03, GO / NO-GO), per d, for one model runner.

    Checks (INCONCLUSIVE if any fails): port sanity (`model` only), identifiability, actions near the teachers.
    The reference per task is the *matched* teachers: the teacher runs (both kernels) of the class the model's run
    is mostly labelled as. Lock-in if the model's modal share is not below the matched teachers' self-share (how
    often a run of that teacher is labelled as itself; CI of the paired difference reaches 0). Otherwise switching
    (GO) if its labels carry more time structure than the matched teachers' (excess time_mi over the shuffled null,
    model minus teachers, CI above 0) or come in more persistent segments (excess change rate, CI below 0);
    otherwise a stationary per-step mixture (NO-GO).
    """
    s = stats[stats.level == level]
    rows = []
    for d in sorted(s[s.runner == model].d.unique()):
        g = s[s.d == d]
        m = g[g.runner == model].set_index("task")
        tch = _matched_teachers(g, steps[(steps.d == d) & (steps.runner == model)], level)
        tasks = m.index.intersection(tch.index)
        mode = paired_boot((m.loc[tasks, "mode_share"] - tch.loc[tasks, "self_share"]).to_numpy(), seed=11)
        ex = {}
        for k in ("time_mi", "change_rate"):
            dm = m.loc[tasks, k] - m.loc[tasks, f"{k}_shuf"]
            dt = tch.loc[tasks, k] - tch.loc[tasks, f"{k}_shuf"]
            ex[k] = paired_boot((dm - dt).to_numpy(), seed=12)
        teach_mean = sc[(sc.d == d) & sc.runner.isin(TEACHERS)].groupby("runner")["score"].mean()
        model_score = sc[(sc.d == d) & (sc.runner == model)]["score"].mean()
        self_share = g[g.runner.isin(TEACHERS)]["self_share"].mean()
        none_close = steps[(steps.d == d) & (steps.runner == model)]["none_close"].mean()
        checks = {
            "port_sanity": bool(model != MODEL or model_score >= teach_mean.median()),
            "identifiable": bool(self_share >= 0.4),
            "near_teachers": bool(none_close <= 0.5),
        }
        if not all(checks.values()):
            v = "INCONCLUSIVE"
        elif mode[2] >= 0:
            v = "NO_GO (lock-in)"
        elif ex["time_mi"][1] > 0 or ex["change_rate"][2] < 0:
            v = "GO (emergent switching)"
        else:
            v = "NO_GO (stationary mixture)"
        rows.append(
            {
                "d": d,
                "runner": model,
                "n": len(tasks),
                "model_score": model_score,
                "median_teacher_score": teach_mean.median(),
                "teacher_self_share": self_share,
                "model_none_close": none_close,
                **checks,
                "model_mode_share": m.loc[tasks, "mode_share"].mean(),
                "matched_teacher_self_share": tch.loc[tasks, "self_share"].mean(),
                "d_mode": mode[0],
                "d_mode_ci": (round(mode[1], 3), round(mode[2], 3)),
                "excess_time_mi": ex["time_mi"][0],
                "excess_time_mi_ci": (round(ex["time_mi"][1], 4), round(ex["time_mi"][2], 4)),
                "excess_change": ex["change_rate"][0],
                "excess_change_ci": (round(ex["change_rate"][1], 3), round(ex["change_rate"][2], 3)),
                "verdict": v,
            }
        )
    return pd.DataFrame(rows)


def _matched_teachers(stats_d: pd.DataFrame, model_steps: pd.DataFrame, level: str) -> pd.DataFrame:
    """Per task: the mean run statistics of the teacher runs whose class (at `level`) is the model run's modal label."""
    col = f"label_{level}"
    modal = model_steps.groupby("task")[col].agg(lambda x: x.value_counts().index[0])
    t = stats_d[stats_d.runner.isin(TEACHERS)].copy()
    acq = t.runner.str.split("_").str[0]
    t["cls"] = {
        "teacher": t.runner,
        "family": acq,
        "acq5": acq.map(ACQ5),
        "kernel": t.runner.str.split("_").str[1],
    }[level]
    t = t[t.cls.to_numpy() == modal.reindex(t.task).to_numpy()]
    return t.groupby("task").mean(numeric_only=True)
