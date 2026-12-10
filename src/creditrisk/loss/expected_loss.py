"""Expected loss: EL = PD x EAD x LGD (ADR-004, ADR-015).

Only the PD is estimated. EAD and LGD are ASSUMPTIONS set in ``config/assumptions.yaml``: the data
has neither the balance at default nor any recovery. Amounts are NT dollars of 2005, and the PD is
for one month (default in October 2005), so the EL is a one-month loss, not a 12-month one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ead_proxy(bill: pd.Series, limit: pd.Series, ccf: float) -> pd.Series:
    """ASSUMPTION: exposure at default = current balance + ``ccf`` x undrawn credit.

    The balance is the September bill floored at zero (a credit balance is no exposure). The
    undrawn credit is the limit minus the bill, floored at zero for accounts over their limit. For
    a credit balance it is slightly more than the limit (the client can also spend that balance).
    """
    if not 0 <= ccf <= 1:
        raise ValueError("ccf must be between 0 and 1")
    return (bill.clip(lower=0) + ccf * (limit - bill).clip(lower=0)).rename("ead")


def expected_loss(pd_hat: pd.Series, ead: pd.Series, lgd: float) -> pd.Series:
    """Expected loss of every account. ``lgd`` is an ASSUMPTION, the same for all accounts."""
    if not 0 <= lgd <= 1:
        raise ValueError("lgd must be between 0 and 1")
    return (pd_hat * ead * lgd).rename("el")


def sensitivity_grid(
    pd_hat: pd.Series, bill: pd.Series, limit: pd.Series, ccf_grid, lgd_grid
) -> pd.DataFrame:
    """Portfolio EAD, EL and EL / EAD for every combination of the assumed CCF and LGD."""
    rows = []
    for ccf in ccf_grid:
        ead = ead_proxy(bill, limit, ccf)
        for lgd in lgd_grid:
            el = float(expected_loss(pd_hat, ead, lgd).sum())
            total = float(ead.sum())
            rows.append({"ccf": ccf, "lgd": lgd, "ead": total, "el": el, "el_rate": el / total})
    return pd.DataFrame(rows)


def loss_by_group(group, pd_hat: pd.Series, ead: pd.Series, lgd: float) -> pd.DataFrame:
    """Accounts, exposure and expected loss of every group, with its share of each total."""
    data = pd.DataFrame(
        {
            "group": np.asarray(group),
            "pd": pd_hat,
            "ead": ead,
            "el": expected_loss(pd_hat, ead, lgd),
        }
    )
    table = data.groupby("group").agg(
        n=("pd", "size"),
        mean_pd=("pd", "mean"),
        mean_ead=("ead", "mean"),
        ead=("ead", "sum"),
        el=("el", "sum"),
    )
    for column in ("n", "ead", "el"):
        table[f"share_{column}"] = table[column] / table[column].sum()
    table["el_rate"] = table["el"] / table["ead"]
    return table.reset_index()


def exposure_check(pd_hat, ead, y, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Predicted against observed exposure in default, with a 95% bootstrap interval of the ratio.

    Predicted = sum of PD x EAD; observed = sum of the EAD of the accounts that defaulted. A ratio
    of 1 means the PD is calibrated in money, not only in number of accounts. It does not depend on
    the LGD, but it does depend on the assumed CCF: the EAD itself is not checked. The bootstrap
    resamples accounts and keeps the PDs fixed.
    """
    predicted = np.asarray(pd_hat) * np.asarray(ead)
    observed = np.asarray(y) * np.asarray(ead)
    if observed.sum() == 0:
        raise ValueError("No exposure in default: the ratio is not defined")
    rng = np.random.default_rng(seed)
    n = len(predicted)
    ratios = np.empty(n_boot)
    for b in range(n_boot):
        rows = rng.integers(0, n, n)
        ratios[b] = predicted[rows].sum() / observed[rows].sum()
    low, high = np.quantile(ratios, [0.025, 0.975])
    return {
        "predicted": float(predicted.sum()),
        "observed": float(observed.sum()),
        "ratio": float(predicted.sum() / observed.sum()),
        "ratio_low": float(low),
        "ratio_high": float(high),
    }
