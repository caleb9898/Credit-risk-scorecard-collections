"""Phase 13 on training data: cut-off policy and its business impact (ADR-020).

Every account has the out-of-fold PD (repeat 1) of both models, from
``creditrisk.loss.report.out_of_fold_pds``. The test set is not used: the thresholds are a policy
choice and are made with training data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.fairness.audit import flag_threshold
from creditrisk.loss.expected_loss import ead_proxy, expected_loss
from creditrisk.policy.costs import (
    bayes_threshold,
    bootstrap_min_cost,
    bootstrap_point,
    implied_ratio,
    min_cost_point,
    policy_point,
    recall_threshold,
)
from creditrisk.validation.metrics import auc

MODELS = ("lightgbm", "logistic")


def _share_el_by_ccf(p, flag, bill, limit, ccf_grid) -> dict[str, float]:
    """Share of the expected loss held by the flagged accounts, for every CCF (LGD cancels out)."""
    shares = {}
    for ccf in ccf_grid:
        el = p * ead_proxy(bill, limit, ccf).to_numpy()
        shares[str(ccf)] = float(el[flag].sum() / el.sum())
    return shares


def business_impact_report(
    train: pd.DataFrame, pds: pd.DataFrame, n_boot: int | None = None
) -> dict:
    """Policy points by cost ratio, recall target and capacity, with bootstrap intervals."""
    assumptions, project = load_config("assumptions"), load_config("project")
    settings, seed = project["policy"], project["seed"]
    n_boot = settings["n_boot"] if n_boot is None else n_boot
    ratios = assumptions["policy"]["cost_ratio_fn_to_fp_grid"]
    targets = assumptions["policy"]["recall_target_grid"]
    ccf_grid, ccf = assumptions["ead"]["ccf_grid"], assumptions["ead"]["ccf_base"]
    lgd = assumptions["lgd"]["lgd_base"]
    bill, limit = train["BILL_AMT1"], train["LIMIT_BAL"]
    y = train[TARGET].to_numpy()
    ead = ead_proxy(bill, limit, ccf).to_numpy()
    default_rate = float(y.mean())
    low, high = settings["ratio_curve"]

    models = {}
    for model in MODELS:
        p = pds[model].to_numpy()
        el = expected_loss(pds[model], pd.Series(ead, index=pds.index), lgd).to_numpy()

        def point(threshold, ratio=None, p=p, el=el):
            return bootstrap_point(y, p, threshold, el, ead, ratio, n_boot=n_boot, seed=seed)

        by_ratio = []
        for ratio in ratios:
            t = bayes_threshold(ratio)
            best = min_cost_point(y, p, ratio, el, ead)
            bayes = point(t, ratio)
            # Without a model the cheapest choice is to flag nobody or everybody.
            trivial = min(ratio * default_rate, 1 - default_rate)
            by_ratio.append(
                {
                    "ratio": ratio,
                    "bayes": bayes,
                    "bayes_share_el_by_ccf": _share_el_by_ccf(p, p >= t, bill, limit, ccf_grid),
                    "min_cost": {**best, **bootstrap_min_cost(y, p, ratio, n_boot, seed)},
                    "cost_flag_none": ratio * default_rate,
                    "cost_flag_all": 1 - default_rate,
                    "saving_at_bayes": trivial - bayes["cost"],
                    "relative_saving_at_bayes": 1 - bayes["cost"] / trivial,
                }
            )
        by_target = [
            {"target": target, **point(recall_threshold(y, p, target))} for target in targets
        ]
        by_capacity = []
        for share in settings["flag_shares"]:
            t = flag_threshold(p, share)
            by_capacity.append(
                {
                    "flag_share": share,
                    **point(t),
                    "implied_ratio": implied_ratio(t),
                    "share_el_by_ccf": _share_el_by_ccf(p, p >= t, bill, limit, ccf_grid),
                }
            )
        curve = []
        for ratio in range(low, high + 1):
            t = bayes_threshold(ratio)
            bayes = policy_point(y, p, t, ratio=ratio)
            best = min_cost_point(y, p, ratio)
            curve.append(
                {
                    "ratio": ratio,
                    "bayes_threshold": t,
                    "bayes_flag_rate": bayes["flag_rate"],
                    "bayes_cost": bayes["cost"],
                    "min_cost_threshold": best["threshold"],
                    "min_cost_flag_rate": best["flag_rate"],
                    "min_cost": best["cost"],
                }
            )
        models[model] = {
            "oof_auc": auc(y, p),
            "el_total": float(el.sum()),
            "by_cost_ratio": by_ratio,
            "by_recall_target": by_target,
            "by_capacity": by_capacity,
            "ratio_curve": curve,
        }

    return {
        "ASSUMPTIONS": {
            "cost_ratio_fn_to_fp_grid": ratios,
            "cost_unit": "one false alarm (flagged account that does not default)",
            "recall_target_grid": targets,
            "ccf_reference": ccf,
            "lgd_reference": lgd,
            "ccf_grid": ccf_grid,
            "action": "preventive action on existing accounts (line freeze or early contact)",
            "horizon": "default in one month (October 2005)",
            "currency": "NT dollars of 2005",
        },
        "n_accounts": int(len(train)),
        "n_defaults": int(y.sum()),
        "default_rate": default_rate,
        "ead_total": float(np.sum(ead)),
        "defaulted_exposure": float(np.sum(ead * y)),
        "settings": settings,
        "n_boot": n_boot,
        "models": models,
    }
