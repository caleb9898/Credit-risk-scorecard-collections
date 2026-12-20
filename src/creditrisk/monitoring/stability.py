"""Stability of scores and characteristics (PSI and CSI) and the monitoring triggers (ADR-018).

The same index is called PSI for a score and CSI for a characteristic. Bins come from the
reference sample only, so the index does not depend on the sample being checked. Missing values
(for example a payment ratio when there was nothing to pay) are a bin of their own, and a variable
with few distinct values (a flag, a band) is compared value by value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from creditrisk.data.schema import N_MONTHS
from creditrisk.features.engineering import payment_ratios, utilisation

MISSING = -1


def _bin_labels(values: np.ndarray, reference: np.ndarray, bins: int) -> np.ndarray:
    """Bin of every value, with bins taken from the observed (not missing) reference values."""
    labels = np.full(values.shape, MISSING)
    seen = ~np.isnan(values)
    observed = reference[~np.isnan(reference)]
    distinct = np.unique(observed)
    if distinct.size <= bins:
        # One bin per reference value, plus one for values the reference never had.
        position = np.searchsorted(distinct, values[seen])
        known = (position < distinct.size) & (
            distinct[np.minimum(position, distinct.size - 1)] == values[seen]
        )
        labels[seen] = np.where(known, position, distinct.size)
    else:
        edges = np.unique(np.quantile(observed, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        labels[seen] = np.searchsorted(edges, values[seen], side="right") - 1
    return labels


def stability_index(expected, actual, bins: int = 10, eps: float = 1e-6) -> float:
    """PSI (or CSI) of ``actual`` against the reference sample ``expected``.

    Continuous values use the reference deciles; shares are floored at ``eps`` so that an empty
    bin keeps the logarithm finite. The floor matters when a value never seen in the reference
    appears: a share s of such values adds about s x ln(s / eps), roughly 0.09 for s = 1%.
    Rule of thumb: <0.10 stable, 0.10-0.25 moderate, >0.25 major.
    """
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    if e.size == 0 or a.size == 0:
        raise ValueError("expected and actual must be non-empty")
    e_labels, a_labels = _bin_labels(e, e, bins), _bin_labels(a, e, bins)
    labels = np.union1d(e_labels, a_labels)
    e_share = np.array([(e_labels == g).mean() for g in labels])
    a_share = np.array([(a_labels == g).mean() for g in labels])
    e_share, a_share = np.clip(e_share, eps, None), np.clip(a_share, eps, None)
    return float(np.sum((a_share - e_share) * np.log(a_share / e_share)))


def csi_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """CSI of every column of ``current`` against ``reference``, largest first."""
    rows = [{"feature": c, "csi": stability_index(reference[c], current[c])} for c in columns]
    return pd.DataFrame(rows).sort_values("csi", ascending=False, ignore_index=True)


def monthly_csi(df: pd.DataFrame) -> pd.DataFrame:
    """CSI of each single-month variable from one month to the next, on the same accounts.

    Month k+1 is the reference and month k the current one (month 1 = September). These are the
    same accounts one month apart, not a new population, so the figure describes how much the
    characteristics move from month to month, not out-of-time drift.
    """
    series = {
        "UTIL": (utilisation(df), "UTIL_{}", N_MONTHS),
        "PAY_RATIO": (payment_ratios(df), "PAY_RATIO_{}", N_MONTHS - 1),
        "BILL_AMT": (df, "BILL_AMT{}", N_MONTHS),
        "PAY_AMT": (df, "PAY_AMT{}", N_MONTHS),
    }
    rows = []
    for name, (frame, column, last) in series.items():
        for k in range(last - 1, 0, -1):
            csi = stability_index(frame[column.format(k + 1)], frame[column.format(k)])
            rows.append({"variable": name, "from_month": k + 1, "to_month": k, "csi": csi})
    return pd.DataFrame(rows)


def calibration_check(y, pd_hat, z: float = 1.96, accounts=None) -> dict[str, float]:
    """Observed against expected defaults, with a +- z standard deviation band if the PD is right.

    Expected = sum of PD. If the PDs are correct, the number of defaults has variance
    sum of PD x (1 - PD). The band is ratio +- z x sqrt(variance) / expected, centred on the
    observed ratio: it excludes 1 exactly when the observed count is more than z standard deviations
    from the expected one. It is a test of the PD, not a confidence interval for the ratio.

    ``accounts`` (optional) identifies the account of each row. In a resample an account can appear
    c times and its copies default together, so it adds c^2 x PD x (1 - PD) to the variance.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(pd_hat, dtype=float)
    copies = np.ones_like(p) if accounts is None else _copies(accounts)
    observed, expected = float(y.sum()), float(p.sum())
    # Summing c x PD x (1 - PD) over the c rows of an account gives c^2 x PD x (1 - PD).
    half = z * float(np.sqrt(np.sum(copies * p * (1 - p)))) / expected
    ratio = observed / expected
    return {
        "observed": observed,
        "expected": expected,
        "ratio": ratio,
        "lower": ratio - half,
        "upper": ratio + half,
    }


def _copies(accounts) -> np.ndarray:
    """How many rows each row's account has."""
    _, inverse, counts = np.unique(np.asarray(accounts), return_inverse=True, return_counts=True)
    return counts[inverse].astype(float)


def auc_interval(
    y, score, accounts, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """AUC with a percentile bootstrap interval that resamples accounts, not rows.

    A resampled scenario repeats accounts; drawing whole accounts keeps their copies together.
    Each replicate weights every row by how many times its account was drawn.
    Returns (point estimate, lower, upper).
    """
    y, s = np.asarray(y), np.asarray(score, dtype=float)
    _, inverse = np.unique(np.asarray(accounts), return_inverse=True)
    n = inverse.max() + 1
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        weight = np.bincount(rng.integers(0, n, size=n), minlength=n)[inverse]
        draws[b] = roc_auc_score(y, s, sample_weight=weight)
    lower, upper = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(roc_auc_score(y, s)), float(lower), float(upper)


def _psi_status(value: float, rules: dict) -> str:
    if value >= rules["psi_action"]:
        return "action"
    return "watch" if value >= rules["psi_watch"] else "ok"


def monitoring_flags(
    psi_score: float, csi_max: float, auc_drop: float, calibration: dict, rules: dict
) -> dict[str, str]:
    """Status of every trigger of the monitoring policy (rules from ``config/project.yaml``).

    ``auc_drop`` is the development AUC minus the current one (positive = worse).
    """
    calibrated = calibration["lower"] <= 1 <= calibration["upper"]
    return {
        "psi_score": _psi_status(psi_score, rules),
        "csi_max": _psi_status(csi_max, rules),
        "auc": "review" if auc_drop > rules["auc_drop"] else "ok",
        "calibration": "ok" if calibrated else "recalibrate",
    }
