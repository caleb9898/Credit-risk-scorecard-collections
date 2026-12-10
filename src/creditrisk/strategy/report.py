"""Phase 10 on training data: roll rates, prioritisation and a simulated treatment (ADR-017).

Everything uses the 24,000 training accounts; the test set is not used. The PDs are out of fold
(repeat 1, ``creditrisk.loss.report.out_of_fold_pds``), so every account is scored by a model that
did not see it.

The report keeps two parts apart:
- EMPIRICAL: transitions, cure and roll rates, default rate by bucket, ranking power and capture
  rates. They use observed data only.
- SIMULATION: the value of contacting accounts under ASSUMED treatment effects, EAD and LGD.

The current bucket is the August status (``PAY_2``), the latest status the PD model can use. The
September status (``PAY_1``) appears only as a sensitivity: its information value raised the leakage
alarm of ADR-009, and the transitions into September are not comparable with the earlier ones
(ADR-008). The comparison is not on equal information: the PD also uses the September bill and the
September payment (``UTIL_1``, ``PAY_RATIO_1``), which the August bucket does not have.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.loss.expected_loss import ead_proxy
from creditrisk.models.evaluation import records
from creditrisk.models.scorecard import assign_band, load_scorecard
from creditrisk.strategy.capture import (
    assign_treatment,
    auc_by_group,
    bootstrap_capture,
    bucket_then_pd,
    capture_rates,
    expected_captured,
    n_contacts,
    severity,
)
from creditrisk.strategy.rollrates import (
    account_counts,
    bootstrap_sums,
    default_rates,
    interval,
    load_buckets,
    matrix,
    rates,
    to_bucket,
)
from creditrisk.strategy.simulation import incremental_break_even, simulate
from creditrisk.validation.metrics import auc, bootstrap_ci, paired_bootstrap_diff

MAPPINGS = ("main", "current_merged")
# Transition periods: April -> August (months 5 to 2) pooled, and August -> September on its own.
PERIODS = {"apr_aug": [5, 4, 3, 2], "aug_sep": [1]}
MONTH_NAMES = {5: "apr_may", 4: "may_jun", 3: "jun_jul", 2: "jul_aug", 1: "aug_sep"}
CURVE_CAPACITIES = np.round(np.arange(1, 101) / 100, 2)


def _nested(values) -> list:
    """Array as nested lists, with NaN written as None (JSON has no NaN)."""
    array = np.asarray(values, dtype=float)
    return np.where(np.isnan(array), None, array).tolist()


def _period(train, months, mapping, states, late, n_boot, seed) -> dict:
    """Counts, shares and rates of one period, with 95% bootstrap intervals (accounts resampled)."""
    per_account = account_counts(train, months, mapping, states)
    counts = per_account.sum(axis=0)
    draws = bootstrap_sums(per_account, n_boot, seed)
    lower, upper = interval(matrix(draws))
    table = rates(counts, states, late)
    drawn = [rates(d, states, late) for d in draws]
    for column in ("worsen", "to_current"):
        low, high = interval(np.stack([d[column].to_numpy() for d in drawn]))
        table[f"{column}_lower"], table[f"{column}_upper"] = low, high
    return {
        "counts": _nested(counts),
        "shares": _nested(matrix(counts)),
        "shares_lower": _nested(lower),
        "shares_upper": _nested(upper),
        "rates": records(table),
    }


def _transitions(train, name: str, late, n_boot: int, seed: int) -> dict:
    mapping, states = load_buckets(name)
    by_month = {}
    for k, label in MONTH_NAMES.items():
        counts = account_counts(train, [k], mapping, states).sum(axis=0)
        by_month[label] = {"counts": _nested(counts), "rates": records(rates(counts, states, late))}
    return {
        "states": states,
        "periods": {
            period: _period(train, months, mapping, states, late, n_boot, seed)
            for period, months in PERIODS.items()
        },
        "by_month": by_month,
    }


def _with_interval(metric, y, score, n_boot, seed) -> dict:
    point, lower, upper = bootstrap_ci(metric, y, score, n_boot=n_boot, seed=seed)
    return {"value": point, "lower": lower, "upper": upper}


def _paired(metric, y, a, b, n_boot, seed) -> dict:
    point, lower, upper = paired_bootstrap_diff(metric, y, a, b, n_boot=n_boot, seed=seed)
    return {"difference": point, "lower": lower, "upper": upper}


def _capture(y, priorities, capacities, n_boot, seed) -> dict:
    draws = bootstrap_capture(y, priorities, capacities, n_boot, seed)
    out = {"capacities": list(capacities), "rules": {}}
    for name, p in priorities.items():
        lower, upper = interval(draws[name])
        out["rules"][name] = {
            "capture": capture_rates(y, p, capacities).tolist(),
            "lower": lower.tolist(),
            "upper": upper.tolist(),
        }
    out["differences"] = {}
    for a, b in (("pd_lightgbm", "bucket_aug"), ("bucket_aug_then_pd", "pd_lightgbm")):
        point = capture_rates(y, priorities[a], capacities) - capture_rates(
            y, priorities[b], capacities
        )
        lower, upper = interval(draws[a] - draws[b])
        out["differences"][f"{a}_minus_{b}"] = {
            "difference": point.tolist(),
            "lower": lower.tolist(),
            "upper": upper.tolist(),
        }
    return out


def collections_report(train: pd.DataFrame, pds: pd.DataFrame, n_boot: int = 1000) -> dict:
    """Roll rates, ranking power, capture, segmentation and the simulated treatment value."""
    assumptions = load_config("assumptions")
    col = assumptions["collections"]
    late, capacities = col["late_states"], col["capacity_grid_pct"]
    ccf, lgd = assumptions["ead"]["ccf_base"], assumptions["lgd"]["lgd_base"]
    seed = load_config("project")["seed"]
    y = train[TARGET]
    pd_main = pds["lightgbm"]

    mapping, states = load_buckets("main")
    bucket_aug = to_bucket(train["PAY_2"], mapping)
    bucket_sep = to_bucket(train["PAY_1"], mapping)
    sev_aug, sev_sep = severity(bucket_aug, late), severity(bucket_sep, late)
    priorities = {
        "pd_lightgbm": pd_main,
        "pd_logistic": pds["logistic"],
        "bucket_aug": sev_aug,
        "bucket_aug_then_pd": bucket_then_pd(sev_aug, pd_main),
        "bucket_sep": sev_sep,
        "random": pd.Series(0.0, index=train.index),
    }

    # EMPIRICAL -------------------------------------------------------------------------------
    roll_to_default = {}
    for name in MAPPINGS:
        name_mapping, name_states = load_buckets(name)
        roll_to_default[name] = {
            month: records(
                default_rates(to_bucket(train[column], name_mapping), y, name_states, n_boot, seed)
            )
            for month, column in (("aug", "PAY_2"), ("sep", "PAY_1"))
        }

    ranking = {
        "auc": {
            name: _with_interval(auc, y, p, n_boot, seed)
            for name, p in priorities.items()
            if name != "random"
        },
        "auc_differences": {
            "pd_lightgbm_minus_bucket_aug": _paired(auc, y, pd_main, sev_aug, n_boot, seed),
            "bucket_aug_then_pd_minus_pd_lightgbm": _paired(
                auc, y, priorities["bucket_aug_then_pd"], pd_main, n_boot, seed
            ),
            "pd_lightgbm_minus_bucket_sep": _paired(auc, y, pd_main, sev_sep, n_boot, seed),
        },
        "auc_within_aug_bucket": {
            model: records(auc_by_group(y, pds[model], bucket_aug, n_boot, seed)) for model in pds
        },
        "auc_within_aug_current": {
            model: _with_interval(auc, y[sev_aug == 0], pds[model][sev_aug == 0], n_boot, seed)
            for model in pds
        },
    }

    is_current = (sev_aug == 0).astype(float)
    counts = n_contacts(capacities, len(y))
    capture = _capture(y, priorities, capacities, n_boot, seed)
    capture["share_late_in_aug"] = float(1 - is_current.mean())
    capture["share_of_defaults_current_in_aug"] = float(y[sev_aug == 0].sum() / y.sum())
    capture["share_of_contacts_current_in_aug"] = {
        name: (expected_captured(is_current, priorities[name], counts) / counts).tolist()
        for name in ("pd_lightgbm", "bucket_aug_then_pd")
    }
    capture["curves"] = {
        "capacities": CURVE_CAPACITIES.tolist(),
        **{
            name: capture_rates(y, priorities[name], CURVE_CAPACITIES).tolist()
            for name in ("pd_lightgbm", "bucket_aug", "bucket_aug_then_pd", "bucket_sep", "random")
        },
    }

    table, scaling, edges = load_scorecard()
    band = pd.Series(
        assign_band(np.rint(scaling.score_from_pd(pd_main)), edges), index=train.index, name="band"
    )
    cells = (
        pd.DataFrame({"band": band, "state": bucket_aug, "y": y})
        .groupby(["band", "state"])["y"]
        .agg(n="size", defaults="sum")
        .reset_index()
    )
    cells["default_rate"] = cells["defaults"] / cells["n"]
    treatment = assign_treatment(bucket_aug, band, col["treatment_rule"], late)
    by_treatment = (
        pd.DataFrame({"treatment": treatment, "y": y})
        .groupby("treatment")["y"]
        .agg(n="size", defaults="sum")
        .reset_index()
    )
    by_treatment["share_accounts"] = by_treatment["n"] / len(y)
    by_treatment["default_rate"] = by_treatment["defaults"] / by_treatment["n"]
    by_treatment["share_defaulters"] = by_treatment["defaults"] / y.sum()
    by_band = band.groupby(band).agg(n="size").reset_index()
    by_band["default_rate"] = y.groupby(band).mean().to_numpy()

    # SIMULATION ------------------------------------------------------------------------------
    ead = ead_proxy(train["BILL_AMT1"], train["LIMIT_BAL"], ccf)
    grid = [
        {"rule": rule, "capacity": c, "uplift": u, **simulate(y, priorities[rule], ead, c, u, lgd)}
        for rule in ("pd_lightgbm", "bucket_aug_then_pd", "bucket_aug")
        for c in capacities
        for u in col["contact_effect_grid"]
    ]
    incremental = []
    for rule in ("pd_lightgbm", "bucket_aug_then_pd", "bucket_aug"):
        for u in col["contact_effect_grid"]:
            rows = [r for r in grid if r["rule"] == rule and r["uplift"] == u]
            for row, value in zip(rows, incremental_break_even(rows), strict=True):
                incremental.append(
                    {"rule": rule, "capacity": row["capacity"], "uplift": u, "break_even": value}
                )
    reference = col["simulation_reference"]
    reference_capacity, reference_uplift = reference["capacity"], reference["contact_effect"]
    sensitivity = [
        {
            "ccf": c,
            "lgd": g,
            **simulate(
                y,
                pd_main,
                ead_proxy(train["BILL_AMT1"], train["LIMIT_BAL"], c),
                reference_capacity,
                reference_uplift,
                g,
            ),
        }
        for c in assumptions["ead"]["ccf_grid"]
        for g in assumptions["lgd"]["lgd_grid"]
    ]

    return {
        "ASSUMPTIONS": {
            "bucket_mappings": {name: load_buckets(name)[1] for name in MAPPINGS},
            "late_states": late,
            "current_bucket": "August status (PAY_2); September (PAY_1) only as a sensitivity",
            "capacity_grid": capacities,
            "contact_effect_grid": col["contact_effect_grid"],
            "prevented_default_saves": "its whole EAD x LGD (no later default)",
            "uplift_meaning": "share of contacted October defaulters kept out of default",
            "treatment_rule": col["treatment_rule"],
            "ccf_reference": ccf,
            "lgd_reference": lgd,
            "horizon": "default in one month (October 2005)",
            "currency": "NT dollars of 2005",
        },
        "n_accounts": int(len(train)),
        "n_defaults": int(y.sum()),
        "code_counts": {
            f"PAY_{k}": {
                str(code): int(n)
                for code, n in train[f"PAY_{k}"].value_counts().sort_index().items()
            }
            for k in range(1, 7)
        },
        "EMPIRICAL": {
            "transitions": {
                name: _transitions(train, name, late, n_boot, seed) for name in MAPPINGS
            },
            "roll_to_default": roll_to_default,
            "ranking": ranking,
            "capture": capture,
            "segmentation": {
                "band_edges": edges,
                "bands": records(by_band),
                "cells": records(cells),
                "treatments": records(by_treatment),
            },
        },
        "SIMULATION": {
            "grid": grid,
            "incremental_break_even": incremental,
            "reference": {
                "rule": "pd_lightgbm",
                "capacity": reference_capacity,
                "uplift": reference_uplift,
            },
            "ccf_lgd_sensitivity": sensitivity,
        },
    }
