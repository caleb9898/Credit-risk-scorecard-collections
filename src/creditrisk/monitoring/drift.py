"""SIMULATION: declared drift scenarios built from the training accounts (ADR-003, ADR-018).

Nothing here is observed drift: the data is one snapshot. Two kinds of scenario are built:

- A change in the mix of the portfolio: real accounts are resampled so that one segment's share
  grows. Each account keeps its features and its outcome, so the link between features and default
  is the one in the data.
- A change in that link: the features stay as they are and some non-defaults are turned into
  defaults. ``shift_outcomes_by_risk`` multiplies every account's odds of default, using a PD as the
  account's risk; ``shift_outcomes_at_random`` uses one probability for the whole segment, which is
  label noise unrelated to risk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def segment_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Segments used by the scenarios, with cut-offs taken from ``df`` (the training accounts).

    ``late_aug``: a delay code (1 or more) in August; ``current_aug``: the others.
    ``low_limit``: credit limit at or below its 20th percentile (ties at the cut-off make this more
    than a fifth of the accounts); ``high_utilisation``: September utilisation above its 80th
    percentile (bill floored at zero over the limit).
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


def shift_outcomes_at_random(
    y: pd.Series, mask: pd.Series, odds_multiplier: float, seed: int
) -> pd.Series:
    """Outcomes with the segment's odds of default multiplied by ``odds_multiplier`` (>= 1).

    Each non-default in the segment becomes a default with the same probability q, whatever its
    risk: q moves the segment's default rate from r to r' = m x odds / (1 + m x odds), so
    q = (r' - r) / (1 - r). The segment's odds are multiplied, not each account's: the added
    defaults are noise the model cannot rank. Outside the segment nothing changes.
    """
    if odds_multiplier < 1:
        raise ValueError("odds_multiplier must be at least 1")
    rate = y[mask].mean()
    odds = odds_multiplier * rate / (1 - rate)
    q = (odds / (1 + odds) - rate) / (1 - rate)
    draw = np.random.default_rng(seed).uniform(size=len(y))
    flip = mask.to_numpy() & (y.to_numpy() == 0) & (draw < q)
    return y.where(~flip, 1)


def shift_outcomes_by_risk(
    y: pd.Series, risk: pd.Series, odds_multiplier: float, seed: int
) -> pd.Series:
    """Outcomes with every account's odds of default multiplied by ``odds_multiplier`` (>= 1).

    ``risk`` is the probability of default taken as each account's true risk p. Each non-default
    becomes a default with q = (p' - p) / (1 - p), where p' = m p / (1 - p + m p) is p with its odds
    multiplied by m; that simplifies to q = (m - 1) p / (1 - p + m p). If the outcomes follow p,
    the new ones follow p'. Riskier accounts receive more of the new defaults.
    """
    if odds_multiplier < 1:
        raise ValueError("odds_multiplier must be at least 1")
    p = risk.to_numpy(dtype=float)
    q = (odds_multiplier - 1) * p / (1 - p + odds_multiplier * p)
    draw = np.random.default_rng(seed).uniform(size=len(y))
    flip = (y.to_numpy() == 0) & (draw < q)
    return y.where(~flip, 1)
