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
    paired_bootstrap,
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


def _share_defaulted_exposure_by_ccf(y, flag, bill, limit, ccf_grid) -> dict[str, float]:
    """Share of the exposure of the defaulted accounts held by the flagged ones, for every CCF."""
    shares = {}
    for ccf in ccf_grid:
        defaulted = ead_proxy(bill, limit, ccf).to_numpy() * y
        shares[str(ccf)] = float(defaulted[flag].sum() / defaulted.sum())
    return shares


def _paired_statistic(ratios, shares, targets):
    """Statistic for ``paired_bootstrap``: savings, capacity and recall points, model gaps."""

    def statistic(y, scores):
        rate, out = y.mean(), {}
        for model, p in scores.items():
            for ratio in ratios:
                cost = policy_point(y, p, bayes_threshold(ratio), ratio=ratio)["cost"]
                out[f"{model}/cost/{ratio}"] = cost
                out[f"{model}/saving/{ratio}"] = min(ratio * rate, 1 - rate) - cost
            for share in shares:
                t = flag_threshold(p, share)
                out[f"{model}/recall/{share}"] = policy_point(y, p, t)["recall"]
                out[f"{model}/implied_ratio/{share}"] = implied_ratio(t)
            for target in targets:
                t = recall_threshold(y, p, target)
                out[f"{model}/flag_rate/{target}"] = policy_point(y, p, t)["flag_rate"]
        # Gaps are signed so that a positive value favours LightGBM.
        for ratio in ratios:
            out[f"gap/cost/{ratio}"] = out[f"logistic/cost/{ratio}"] - out[f"lightgbm/cost/{ratio}"]
        for share in shares:
            out[f"gap/recall/{share}"] = (
                out[f"lightgbm/recall/{share}"] - out[f"logistic/recall/{share}"]
            )
        for target in targets:
            out[f"gap/flag_rate/{target}"] = (
                out[f"logistic/flag_rate/{target}"] - out[f"lightgbm/flag_rate/{target}"]
            )
        return out

    return statistic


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

    shares = settings["flag_shares"]
    paired = paired_bootstrap(
        y,
        {model: pds[model].to_numpy() for model in MODELS},
        _paired_statistic(ratios, shares, targets),
        n_boot=n_boot,
        seed=seed,
    )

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
            by_ratio.append(
                {
                    "ratio": ratio,
                    "bayes": bayes,
                    "bayes_share_el_by_ccf": _share_el_by_ccf(p, p >= t, bill, limit, ccf_grid),
                    "min_cost": {**best, **bootstrap_min_cost(y, p, ratio, n_boot, seed)},
                    "cost_flag_none": ratio * default_rate,
                    "cost_flag_all": 1 - default_rate,
                    # Saving of the theoretical threshold against the cheaper of flagging nobody
                    # and flagging everybody, per account (SIMULATION: it rests on the ratio).
                    "saving": paired[f"{model}/saving/{ratio}"],
                }
            )
        by_target = [
            {"target": target, **point(recall_threshold(y, p, target))} for target in targets
        ]
        bayes_cost = {row["ratio"]: row["bayes"]["cost"] for row in by_ratio}
        by_capacity = []
        for share in shares:
            t = flag_threshold(p, share)
            capacity_cost = {r: policy_point(y, p, t, ratio=r)["cost"] for r in ratios}
            by_capacity.append(
                {
                    "flag_share": share,
                    **point(t),
                    "share_pd": float(p[p >= t].sum() / p.sum()),
                    # Cost of the capacity cut-off for every R, and how much more it costs than
                    # the theoretical threshold (SIMULATION).
                    "cost_by_ratio": {str(r): capacity_cost[r] for r in ratios},
                    "excess_cost_by_ratio": {
                        str(r): capacity_cost[r] - bayes_cost[r] for r in ratios
                    },
                    # R for which this capacity is the theoretical cut-off (PD assumed calibrated).
                    "implied_ratio": paired[f"{model}/implied_ratio/{share}"],
                    "share_el_by_ccf": _share_el_by_ccf(p, p >= t, bill, limit, ccf_grid),
                    "share_defaulted_exposure_by_ccf": _share_defaulted_exposure_by_ccf(
                        y, p >= t, bill, limit, ccf_grid
                    ),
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
        # Paired bootstrap of the two models; a positive gap favours LightGBM.
        "model_gaps": {
            "cost_logistic_minus_lightgbm": [
                {"ratio": r, **paired[f"gap/cost/{r}"]} for r in ratios
            ],
            "recall_lightgbm_minus_logistic": [
                {"flag_share": s, **paired[f"gap/recall/{s}"]} for s in shares
            ],
            "flag_rate_logistic_minus_lightgbm": [
                {"target": g, **paired[f"gap/flag_rate/{g}"]} for g in targets
            ],
        },
        "n_boot": n_boot,
        "models": models,
    }
