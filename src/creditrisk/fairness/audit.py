"""Fairness audit: how the PD behaves for groups of a sensitive or demographic attribute (ADR-019).

The attributes are not model inputs (SEX and MARRIAGE by ADR-002; AGE and EDUCATION were left out by
ADR-011). The audit describes differences between groups; it does not test them against any legal
standard and does not change the models.

Conventions: PD in [0, 1]; an account is flagged when its PD is at or above the threshold (the same
rule as ``creditrisk.validation.metrics.confusion_at_threshold``). Gaps are the group's value minus
the value of all the other accounts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from creditrisk.monitoring.stability import calibration_check

# Labels of the source codes (ADR-008 already merged undocumented codes into "others").
SEX = {1: "male", 2: "female"}
EDUCATION = {1: "graduate_school", 2: "university", 3: "high_school", 4: "others"}
MARRIAGE = {1: "married", 2: "single", 3: "others"}
METRICS = ["auc", "observed_to_expected", "flag_rate", "recall", "false_positive_rate"]


def group_labels(df: pd.DataFrame, age_edges: list[int]) -> pd.DataFrame:
    """Group of every account for SEX, AGE_BAND, EDUCATION and MARRIAGE.

    ``age_edges`` start new bands: [30, 40, 50] gives 21-29, 30-39, 40-49 and 50+ (the youngest
    account in the data is 21).
    """
    starts = [int(df["AGE"].min()), *age_edges]
    names = [f"{a}-{b - 1}" for a, b in zip(starts[:-1], starts[1:], strict=True)]
    names.append(f"{starts[-1]}+")
    band = np.searchsorted(np.asarray(age_edges), df["AGE"].to_numpy(), side="right")
    return pd.DataFrame(
        {
            "SEX": df["SEX"].map(SEX),
            "AGE_BAND": pd.Series(np.asarray(names)[band], index=df.index),
            "EDUCATION": df["EDUCATION"].map(EDUCATION),
            "MARRIAGE": df["MARRIAGE"].map(MARRIAGE),
        }
    )


def flag_threshold(pd_hat, share: float) -> float:
    """PD of the last account flagged when the ``share`` of highest-PD accounts is flagged."""
    ranked = np.sort(np.asarray(pd_hat, dtype=float))[::-1]
    k = int(round(share * ranked.size))
    return float(ranked[k - 1])


def rates(y, pd_hat, threshold: float) -> dict[str, float]:
    """Default rate, mean PD, observed / expected defaults and the operating-point rates."""
    y, p = np.asarray(y), np.asarray(pd_hat, dtype=float)
    flag = p >= threshold
    defaults = y == 1
    return {
        "default_rate": float(defaults.mean()),
        "mean_pd": float(p.mean()),
        "observed_to_expected": float(defaults.sum() / p.sum()),
        "flag_rate": float(flag.mean()),
        "recall": float(flag[defaults].mean()),
        "false_positive_rate": float(flag[~defaults].mean()),
    }


def _metrics(y, p, threshold) -> dict[str, float]:
    return {"auc": float(roc_auc_score(y, p)), **rates(y, p, threshold)}


def group_table(
    y, pd_hat, groups: pd.Series, threshold: float, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """One row per group: size, metrics, and the gap to the other accounts, with 95% intervals.

    Intervals are percentile bootstrap: the group and the other accounts are resampled separately,
    each keeping its size. Calibration also gets the +- 1.96 sigma band of
    ``calibration_check`` (a test of the PD inside the group, as in the monitoring policy).
    """
    y, p = np.asarray(y), np.asarray(pd_hat, dtype=float)
    labels = groups.to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for name in sorted(pd.unique(labels)):
        inside, outside = np.flatnonzero(labels == name), np.flatnonzero(labels != name)
        if len(np.unique(y[inside])) < 2 or len(np.unique(y[outside])) < 2:
            raise ValueError(f"group {name!r} or the other accounts lack defaults or non-defaults")
        point, rest = (
            _metrics(y[inside], p[inside], threshold),
            _metrics(y[outside], p[outside], threshold),
        )
        draws = []
        for _ in range(n_boot):
            g = rng.choice(inside, size=inside.size, replace=True)
            r = rng.choice(outside, size=outside.size, replace=True)
            mg, mr = _metrics(y[g], p[g], threshold), _metrics(y[r], p[r], threshold)
            draws.append([mg[m] for m in METRICS] + [mg[m] - mr[m] for m in METRICS])
        low, high = np.quantile(np.array(draws), [0.025, 0.975], axis=0)
        band = calibration_check(y[inside], p[inside])
        row = {
            "group": name,
            "n": int(inside.size),
            "share": inside.size / y.size,
            "defaults": int(y[inside].sum()),
            "default_rate": point["default_rate"],
            "mean_pd": point["mean_pd"],
            "observed_to_expected_band": [band["lower"], band["upper"]],
        }
        for i, m in enumerate(METRICS):
            gap = i + len(METRICS)
            row[m], row[f"{m}_low"], row[f"{m}_high"] = point[m], low[i], high[i]
            row[f"{m}_gap"], row[f"{m}_gap_low"], row[f"{m}_gap_high"] = (
                point[m] - rest[m],
                low[gap],
                high[gap],
            )
        rows.append(row)
    return pd.DataFrame(rows)


def proxy_auc(X: pd.DataFrame, member: pd.Series, seed: int = 0, n_folds: int = 5) -> float:
    """How well the features predict membership of a group: out-of-fold AUC (0.5 = not at all).

    A gradient-boosting classifier with default settings (it handles missing values) is fitted in
    stratified folds; the AUC of its out-of-fold probabilities is returned.
    """
    target = np.asarray(member, dtype=int)
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    model = HistGradientBoostingClassifier(random_state=seed)
    proba = cross_val_predict(model, X, target, cv=folds, method="predict_proba")[:, 1]
    return float(roc_auc_score(target, proba))
