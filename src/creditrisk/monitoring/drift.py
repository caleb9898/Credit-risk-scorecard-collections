"""SIMULATION: declared drift scenarios built from the training accounts (ADR-003, ADR-018).

Nothing here is observed drift: the data is one snapshot. Two kinds of scenario are built:

- A change in the mix of the portfolio: real accounts are resampled so that one segment's share
  grows. Each account keeps its features and its outcome, so the link between features and default
  is the one in the data.
- A change in that link: the features stay as they are and some non-defaults of a segment are
  turned into defaults, so that the segment's odds of default are multiplied by a given value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def segment_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Segments used by the scenarios, with cut-offs taken from ``df`` (the training accounts).

    ``late_aug``: a delay code (1 or more) in August; ``current_aug``: the others.
    ``low_limit``: the lowest fifth of the credit limit; ``high_utilisation``: the highest fifth of
    September utilisation (bill floored at zero over the limit).
    """
    util = df["BILL_AMT1"].clip(lower=0) / df["LIMIT_BAL"]
    late = df["PAY_2"] >= 1
    return {
        "late_aug": late,
        "current_aug": ~late,
        "low_limit": df["LIMIT_BAL"] <= df["LIMIT_BAL"].quantile(0.2),
        "high_utilisation": util > util.quantile(0.8),
    }


def resample_mix(mask: pd.Series, multiplier: float, seed: int) -> np.ndarray:
    """Positions of a resample of the same size in which the segment's share is multiplied.

    The share is capped at 1. Accounts are drawn with replacement inside and outside the segment,
    in the exact numbers needed.
    """
    inside = np.flatnonzero(mask.to_numpy())
    outside = np.flatnonzero(~mask.to_numpy())
    n = len(mask)
    k = int(round(min(1.0, inside.size / n * multiplier) * n))
    rng = np.random.default_rng(seed)
    parts = [rng.choice(inside, size=k, replace=True)]
    if n - k > 0:
        parts.append(rng.choice(outside, size=n - k, replace=True))
    return np.concatenate(parts)


def shift_outcomes(y: pd.Series, mask: pd.Series, odds_multiplier: float, seed: int) -> pd.Series:
    """Outcomes with the segment's odds of default multiplied by ``odds_multiplier`` (>= 1).

    Each non-default in the segment becomes a default with the probability q that moves the
    segment's default rate from r to r' = m x odds / (1 + m x odds): q = (r' - r) / (1 - r).
    Outside the segment nothing changes.
    """
    if odds_multiplier < 1:
        raise ValueError("odds_multiplier must be at least 1")
    rate = y[mask].mean()
    odds = odds_multiplier * rate / (1 - rate)
    q = (odds / (1 + odds) - rate) / (1 - rate)
    draw = np.random.default_rng(seed).uniform(size=len(y))
    flip = mask.to_numpy() & (y.to_numpy() == 0) & (draw < q)
    return y.where(~flip, 1)
