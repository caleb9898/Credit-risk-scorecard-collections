"""Who to contact first: capture of next month's defaulters at a limited contact capacity.

A rule gives every account a priority (higher = contact first). The capture rate at capacity c is
the share of all October defaulters among the c x 100% of accounts with the highest priority. Tied
accounts are taken in random order, and the expected capture is reported: a tied group that
straddles the cut-off contributes in proportion to the share of it that is contacted. That way a
coarse rule (the bucket alone) is not helped or hurt by an arbitrary tie-break.

These results are EMPIRICAL: they use observed outcomes and assume nothing about treatment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.validation.metrics import auc, bootstrap_ci


def severity(bucket: pd.Series, late_states: list[str]) -> pd.Series:
    """0 for a current state, then 1, 2, ... for the late states in the given order."""
    level = {state: i + 1 for i, state in enumerate(late_states)}
    return bucket.map(lambda state: level.get(state, 0)).astype(int)


def bucket_then_pd(sev: pd.Series, pd_hat: pd.Series) -> pd.Series:
    """Priority that sorts by severity first and by PD within a severity level."""
    if not ((pd_hat >= 0) & (pd_hat < 1)).all():
        raise ValueError("PD must be in [0, 1) to break ties within a bucket")
    return sev + pd_hat


def expected_captured(value, priority, n_contacts) -> np.ndarray:
    """Expected sum of ``value`` over the ``n`` accounts with the highest priority, for each n."""
    data = pd.DataFrame(
        {"priority": np.asarray(priority, float), "value": np.asarray(value, float)}
    )
    groups = data.groupby("priority").agg(size=("value", "size"), total=("value", "sum"))
    groups = groups.iloc[::-1]  # highest priority first
    size, total = groups["size"].to_numpy(), groups["total"].to_numpy()
    before = np.cumsum(size) - size
    taken = np.clip(np.asarray(n_contacts)[:, None] - before, 0, size)
    return (taken / size * total).sum(axis=1)


def n_contacts(capacities, n_accounts: int) -> np.ndarray:
    """Number of accounts that can be contacted at each capacity (share of accounts)."""
    return np.rint(np.asarray(capacities, float) * n_accounts).astype(int)


def capture_rates(y, priority, capacities) -> np.ndarray:
    """Share of all defaulters among the accounts contacted at each capacity."""
    y = np.asarray(y, float)
    return expected_captured(y, priority, n_contacts(capacities, len(y))) / y.sum()


def bootstrap_capture(
    y, priorities: dict, capacities, n_boot: int = 1000, seed: int = 0
) -> dict[str, np.ndarray]:
    """Capture rates of every rule in ``n_boot`` resamples of the accounts.

    Each array has shape (n_boot, capacities). All rules are recomputed on the same resampled
    accounts, so differences between rules are paired.
    """
    y = np.asarray(y, float)
    priorities = {name: np.asarray(p, float) for name, p in priorities.items()}
    rng = np.random.default_rng(seed)
    draws = {name: np.empty((n_boot, len(capacities))) for name in priorities}
    for b in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        for name, p in priorities.items():
            draws[name][b] = capture_rates(y[rows], p[rows], capacities)
    return draws


def auc_by_group(
    y: pd.Series, score: pd.Series, group: pd.Series, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """AUC of ``score`` within every group, with a 95% bootstrap interval.

    The bootstrap is stratified by class within the group (``bootstrap_ci``). The AUC and its
    interval are None where the group has only one class.
    """
    rows = []
    for name, rows_y in y.groupby(group, sort=False):
        s = score.loc[rows_y.index]
        value = lower = upper = None
        if rows_y.nunique() == 2:
            value, lower, upper = bootstrap_ci(auc, rows_y, s, n_boot=n_boot, seed=seed)
        rows.append(
            {
                "group": name,
                "n": int(len(rows_y)),
                "defaults": int(rows_y.sum()),
                "auc": value,
                "lower": lower,
                "upper": upper,
            }
        )
    return pd.DataFrame(rows, dtype=object)


def assign_treatment(bucket: pd.Series, band, rule: dict, late_states: list[str]) -> pd.Series:
    """ASSUMPTION, illustrative: the action of every account from its bucket and risk band.

    A late account gets the action of its bucket; a current one gets the action of its band.
    """
    band = pd.Series(np.asarray(band), index=bucket.index)
    by_band = band.map({int(k): v for k, v in rule["current_by_band"].items()})
    by_bucket = bucket.map({state: rule[state] for state in late_states})
    return by_bucket.where(bucket.isin(late_states), by_band).rename("treatment")
