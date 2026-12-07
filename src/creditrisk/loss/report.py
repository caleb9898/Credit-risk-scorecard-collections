"""Phase 8 on training data: expected loss of the 24,000 training accounts (ADR-015).

Every account gets the out-of-fold PD (repeat 1) of a model that did not see it, from the project's
PD model (LightGBM, ADR-013) and from the logistic champion as a comparison. The test set is not
used.

The loss is broken down by the bands of the published scorecard (ADR-014). That card was fitted on
these same accounts, so the predicted-against-observed check by band is also done with bands from
the out-of-fold logistic score, which did not see the account.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.data.split import make_cv
from creditrisk.features.engineering import build_features
from creditrisk.features.selection import champion_specs
from creditrisk.loss.expected_loss import (
    ead_proxy,
    expected_loss,
    exposure_check,
    loss_by_group,
    sensitivity_grid,
)
from creditrisk.models.evaluation import records
from creditrisk.models.gbm import cross_validate_gbm, load_frozen
from creditrisk.models.pipeline import cross_validate
from creditrisk.models.scorecard import assign_band, load_scorecard, score
from creditrisk.validation.metrics import auc


def out_of_fold_pds(train: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold PD of both models (columns ``lightgbm`` and ``logistic``), repeat 1."""
    X, y = build_features(train), train[TARGET]
    folds = list(make_cv().split(np.zeros(len(y)), y))
    n_folds = load_config("project")["split"]["cv_folds"]
    folds = folds[:n_folds]  # the folds of repeat 1
    frozen = load_frozen()
    gbm = cross_validate_gbm(frozen.specs, frozen.params, X, y, folds, n_folds, frozen.seed)
    logistic = cross_validate(champion_specs(), X, y, folds, n_folds=n_folds)
    return pd.DataFrame({"lightgbm": gbm["oof"][1], "logistic": logistic["oof"][1]})


def crossover_ccf(by_band_at_0: pd.Series, by_band_at_1: pd.Series, a: int, b: int) -> float | None:
    """CCF at which bands ``a`` and ``b`` have the same expected loss (None if not within 0-1).

    The expected loss of a band is linear in the CCF, so its values at 0 and 1 are enough.
    """
    gap_0 = by_band_at_0[a] - by_band_at_0[b]
    gap_1 = by_band_at_1[a] - by_band_at_1[b]
    if gap_0 * gap_1 >= 0:
        return None
    return float(gap_0 / (gap_0 - gap_1))


def _check_by_group(group, pd_hat, ead, y, n_boot: int, seed: int) -> list[dict]:
    group = np.asarray(group)
    return [
        {
            "group": int(g),
            **exposure_check(pd_hat[group == g], ead[group == g], y[group == g], n_boot, seed),
        }
        for g in np.unique(group)
    ]


def loss_report(train: pd.DataFrame, pds: pd.DataFrame, n_boot: int = 1000) -> dict:
    """Expected loss by account, band and portfolio, and its sensitivity to the assumptions."""
    assumptions = load_config("assumptions")
    ccf_grid, ccf = assumptions["ead"]["ccf_grid"], assumptions["ead"]["ccf_base"]
    lgd_grid, lgd = assumptions["lgd"]["lgd_grid"], assumptions["lgd"]["lgd_base"]
    seed = load_config("project")["seed"]
    bill, limit, y = train["BILL_AMT1"], train["LIMIT_BAL"], train[TARGET]
    main = pds["lightgbm"]

    table, scaling, edges = load_scorecard()
    band = assign_band(score(table, build_features(train)), edges)
    oof_band = assign_band(np.rint(scaling.score_from_pd(pds["logistic"])), edges)
    ead = ead_proxy(bill, limit, ccf)
    el = expected_loss(main, ead, lgd)
    largest = el.sort_values(ascending=False)
    grid = sensitivity_grid(main, bill, limit, ccf_grid, lgd_grid)

    bands_by_ccf = {}
    for value in ccf_grid:
        by_band = loss_by_group(band, main, ead_proxy(bill, limit, value), lgd)
        bands_by_ccf[str(value)] = by_band["share_el"].tolist()

    checks = []
    for model in pds:
        for value in ccf_grid:
            result = exposure_check(pds[model], ead_proxy(bill, limit, value), y, n_boot, seed)
            checks.append({"model": model, "ccf": value, **result})

    el_at = {
        value: expected_loss(main, ead_proxy(bill, limit, value), lgd).groupby(band).sum()
        for value in (0.0, 1.0)
    }
    balance, undrawn = bill.clip(lower=0), (limit - bill).clip(lower=0)
    by_size = pd.qcut(ead, 5, labels=False) + 1

    return {
        "ASSUMPTIONS": {
            "ccf_reference": ccf,
            "lgd_reference": lgd,
            "ccf_grid": ccf_grid,
            "lgd_grid": lgd_grid,
            "horizon": "default in one month (October 2005)",
            "currency": "NT dollars of 2005",
        },
        "n_accounts": int(len(train)),
        "oof_auc": {model: auc(y, pds[model]) for model in pds},
        "portfolio": {
            "balance": float(bill.clip(lower=0).sum()),
            "undrawn": float((limit - bill).clip(lower=0).sum()),
            "n_without_balance": int((bill <= 0).sum()),
            "n_over_limit": int((bill > limit).sum()),
        },
        "reference": {
            "ead": float(ead.sum()),
            "el": float(el.sum()),
            "el_rate": float(el.sum() / ead.sum()),
            "mean_pd": float(main.mean()),
            "ead_weighted_pd": float((main * ead).sum() / ead.sum()),
            "el_logistic": float(expected_loss(pds["logistic"], ead, lgd).sum()),
            "account_el_median": float(el.median()),
            "account_el_mean": float(el.mean()),
            "account_el_p99": float(el.quantile(0.99)),
            "share_el_top_10pct_accounts": float(largest.iloc[: len(el) // 10].sum() / el.sum()),
        },
        "sensitivity": records(grid),
        "el_max_over_min": float(grid["el"].max() / grid["el"].min()),
        "bands": records(loss_by_group(band, main, ead, lgd).rename(columns={"group": "band"})),
        "share_el_by_band_and_ccf": bands_by_ccf,
        "ccf_where_bands_1_and_6_have_equal_el": crossover_ccf(el_at[0.0], el_at[1.0], 1, 6),
        "share_balance_by_band": (balance.groupby(band).sum() / balance.sum()).tolist(),
        "share_undrawn_by_band": (undrawn.groupby(band).sum() / undrawn.sum()).tolist(),
        "exposure_check": checks,
        "exposure_check_reference_ccf": {
            "by_published_band": _check_by_group(band, main, ead, y, n_boot, seed),
            "by_out_of_fold_band": _check_by_group(oof_band, main, ead, y, n_boot, seed),
            "by_exposure_quintile": _check_by_group(by_size, main, ead, y, n_boot, seed),
        },
    }
