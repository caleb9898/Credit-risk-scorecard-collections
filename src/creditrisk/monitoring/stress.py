"""Stress scenarios for the PD (ADR-018).

A scenario multiplies the portfolio mean PD by an ASSUMED factor. Every account's log-odds move by
the same amount, chosen so that the mean PD hits the target. That keeps the ranking of the
accounts and every PD between 0 and 1, unlike multiplying each PD and capping it at 1, which would
flatten the riskiest accounts. The multipliers are not derived from a macroeconomic model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit


def shift_to_mean(pd_hat: pd.Series, target_mean: float) -> tuple[pd.Series, float]:
    """PDs moved by one log-odds shift so that their mean is ``target_mean``; also the shift."""
    if not 0 < target_mean < 1:
        raise ValueError("target_mean must be strictly between 0 and 1")
    base = logit(pd_hat.to_numpy(dtype=float))
    delta = brentq(lambda d: expit(base + d).mean() - target_mean, -30, 30, xtol=1e-12)
    return pd.Series(expit(base + delta), index=pd_hat.index, name=pd_hat.name), float(delta)


def band_migration(base_band, new_band, bands: list[int]) -> pd.DataFrame:
    """Accounts by band before (rows) and after (columns) the stress."""
    table = pd.crosstab(np.asarray(base_band), np.asarray(new_band))
    return table.reindex(index=bands, columns=bands, fill_value=0)
