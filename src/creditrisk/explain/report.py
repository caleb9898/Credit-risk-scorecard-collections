"""Phase 9 on training data: explain the frozen LightGBM and the published scorecard (ADR-016).

Both models are the final ones: LightGBM read from its frozen file, and the scorecard from
``artifacts/final`` (with the logistic champion refitted on train and checked against the frozen
specification). The explanations describe the models on the 24,000 training accounts, which the
models were fitted on; they say nothing about performance. The test set is not used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.explain.contributions import (
    FAMILIES,
    by_family,
    centred_points,
    linear_contributions,
    pick_examples,
    points_shortfall,
    rank_correlation,
    reason_codes,
    reason_text,
)
from creditrisk.features.engineering import build_features
from creditrisk.models.gbm import load_frozen
from creditrisk.models.scorecard import assign_band, load_scorecard, points_by_feature, score
from creditrisk.models.scorecard_report import frozen_champion
from creditrisk.reporting import load_metrics


def _value(x) -> float | None:
    """A feature value for the JSON report (missing becomes None)."""
    return None if pd.isna(x) else float(x)


def _shares(values: pd.Series) -> dict[str, float]:
    return (values / values.sum()).to_dict()


def explain_report(train: pd.DataFrame) -> tuple[dict, dict]:
    """Explanations of both models on train.

    Returns the JSON-friendly report and the per-account frames used by the figures: ``shap``
    (LightGBM SHAP values), ``family_shap``, ``X``, ``pd_lightgbm``, ``score`` and ``reasons``.
    """
    X, y = build_features(train), train[TARGET]
    iv = {row["feature"]: row["iv"] for row in load_metrics("woe_iv")["iv_table"]}

    # LightGBM: SHAP by feature and by family.
    gbm = load_frozen()
    features = list(gbm.specs)
    shap = gbm.contributions(X)
    family_shap = by_family(shap, FAMILIES)
    pd_gbm = gbm.predict_pd(X)
    log_odds = np.log(pd_gbm / (1 - pd_gbm))
    mean_abs = shap[features].abs().mean().sort_values(ascending=False)
    family_abs = family_shap.drop(columns="base").abs().mean().sort_values(ascending=False)

    # Scorecard: points against the best bin (reason codes) and against the training mean.
    model = frozen_champion(train)
    table, scaling, edges = load_scorecard()
    card_features = list(table["feature"].unique())
    if card_features != list(model.features_):
        raise ValueError("The published card and the frozen champion have different features")
    points = points_by_feature(table, X)
    card_score = score(table, X)
    band = pd.Series(assign_band(card_score, edges), index=X.index)
    best = table.groupby("feature", sort=False)["points"].max()
    centred = centred_points(table, X, reference=X)
    linear = linear_contributions(model, X, reference=X)
    pd_logistic = model.predict_pd(X)
    logistic_log_odds = np.log(pd_logistic / (1 - pd_logistic))
    reasons = reason_codes(table, X)
    texts = load_config("reason_codes")
    card_abs = centred.abs().mean().sort_values(ascending=False)

    checks = {
        # base + SHAP values = log-odds of the LightGBM PD, account by account.
        "lightgbm_max_abs_error_log_odds": float((shap.sum(axis=1) - log_odds).abs().max()),
        "lightgbm_max_abs_error_pd": float(
            (1 / (1 + np.exp(-shap.sum(axis=1))) - pd_gbm).abs().max()
        ),
        # Centred points / (-factor) = the logistic model's linear SHAP values, feature by feature.
        "card_vs_logistic_max_abs_error_log_odds": float(
            (centred / -scaling.factor - linear).abs().to_numpy().max()
        ),
        # Their sum = the logistic log-odds minus its training mean.
        "centred_points_sum_max_abs_error": float(
            (centred.sum(axis=1) / -scaling.factor - (logistic_log_odds - logistic_log_odds.mean()))
            .abs()
            .max()
        ),
        # Points below the best bins add up to the gap between the best score and the client's.
        "shortfall_equals_gap_to_best_score": bool(
            (points_shortfall(table, X).sum(axis=1) == best.sum() - card_score).all()
        ),
    }

    examples = []
    for rule, account in pick_examples(pd_gbm, -card_score).items():
        top = shap.loc[account, features].abs().sort_values(ascending=False).index[:5]
        examples.append(
            {
                "rule": rule,
                "account": int(account),
                "observed_default": int(y[account]),
                "pd_lightgbm": float(pd_gbm[account]),
                "shap_by_family": family_shap.loc[account].drop("base").to_dict(),
                "top_shap_features": [
                    {
                        "feature": name,
                        "value": _value(X.loc[account, name]),
                        "shap": float(shap.loc[account, name]),
                    }
                    for name in top
                ],
                "score": int(card_score[account]),
                "band": int(band[account]),
                "pd_card": float(scaling.pd_from_score(card_score[account])),
                "card_values": {name: _value(X.loc[account, name]) for name in card_features},
                "points": {name: int(points.loc[account, name]) for name in card_features},
                "reasons": [
                    {
                        "feature": name,
                        "points_below_best": int(best[name] - points.loc[account, name]),
                        "text": reason_text(name, X.loc[account, name], texts),
                    }
                    for name in reasons.loc[account]
                    if name is not None
                ],
            }
        )

    report = {
        "n_accounts": int(len(X)),
        "data": "training accounts (in-sample: both models were fitted on them); test not used",
        "lightgbm": {
            "method": "LightGBM TreeSHAP (path-dependent), log-odds of default",
            "base_log_odds": float(shap["base"].iloc[0]),
            "mean_abs_shap_by_feature": mean_abs.to_dict(),
            "share_by_feature": _shares(mean_abs),
            "mean_abs_shap_by_family": family_abs.to_dict(),
            "share_by_family": _shares(family_abs),
            "families": {name: FAMILIES[name] for name in features},
            "spearman_iv_vs_mean_abs_shap": rank_correlation(
                [iv[name] for name in features], mean_abs[features]
            ),
        },
        "scorecard": {
            "method": "points against the best bin (reason codes) and the training mean",
            "best_score": int(best.sum()),
            "best_points_by_feature": {name: int(v) for name, v in best.items()},
            "mean_abs_centred_points_by_feature": card_abs.to_dict(),
            "share_by_feature": _shares(card_abs),
            "spearman_iv_vs_mean_abs_points": rank_correlation(
                [iv[name] for name in card_features], card_abs[card_features]
            ),
            "share_first_reason": (reasons["reason_1"].value_counts() / len(reasons)).to_dict(),
            "share_in_top_3": {
                name: float((reasons == name).any(axis=1).mean()) for name in card_features
            },
            "share_without_reasons": float(reasons["reason_1"].isna().mean()),
        },
        "iv": {name: iv[name] for name in features},
        "rank_correlation_pd_lightgbm_vs_card": rank_correlation(pd_gbm, -card_score),
        "consistency_checks": checks,
        "examples": examples,
    }
    frames = {
        "shap": shap,
        "family_shap": family_shap,
        "X": X,
        "pd_lightgbm": pd_gbm,
        "score": card_score,
        "reasons": reasons,
    }
    return report, frames
