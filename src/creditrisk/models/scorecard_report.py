"""Phase 7 on training data: build the scorecard and its bands from the frozen champion (ADR-014).

The bands are set with out-of-fold scores (repeat 1 of the cross-validation), so the default rate
of a band does not come from a model that saw those clients. The fold models refit the whole chain
and may use other variables than the published card, so the edges are transferred to the card; the
report also gives the bands of the published card on train (in-sample). Nothing here touches the
test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.data.split import make_cv
from creditrisk.features.engineering import build_features
from creditrisk.features.selection import champion_specs
from creditrisk.models.evaluation import records
from creditrisk.models.pipeline import WoeLogitModel, cross_validate, model_spec, same_spec
from creditrisk.models.scorecard import (
    assign_band,
    band_table,
    card_identity,
    equal_size_edges,
    make_bands,
    neighbour_p_values,
    points_table,
    project_scaling,
    rates_fall,
    score,
)
from creditrisk.reporting import load_metrics
from creditrisk.validation.metrics import auc


def frozen_champion(train: pd.DataFrame) -> WoeLogitModel:
    """Refit the champion on train and check it is the frozen model of ``pd_logistic_cv.json``."""
    model = WoeLogitModel(champion_specs()).fit(build_features(train), train[TARGET])
    if not same_spec(model_spec(model), load_metrics("pd_logistic_cv")["models"]["champion"]):
        raise ValueError("The refitted champion is not the frozen model of pd_logistic_cv.json")
    return model


def scorecard_report(train: pd.DataFrame, model: WoeLogitModel) -> tuple[dict, pd.DataFrame, list]:
    """Points table, rounding error and score bands, all on train.

    Returns the JSON-friendly report, the points table and the band edges.
    """
    config = load_config("project")
    settings = config["scorecard"]
    scaling = project_scaling()
    X, y = build_features(train), train[TARGET]

    table = points_table(model, scaling)
    exact, integer = score(table, X, "points_exact"), score(table, X)
    pd_model = model.predict_pd(X)
    pd_gap = (scaling.pd_from_score(integer) - pd_model).abs()

    folds = list(make_cv().split(np.zeros(len(y)), y))
    cv = cross_validate(champion_specs(), X, y, folds, n_folds=config["split"]["cv_folds"])
    oof_score = np.rint(scaling.score_from_pd(cv["oof"][1])).astype(int)
    rule = (oof_score, y, settings["initial_bands"], settings["min_band_share"])
    edges = make_bands(*rule, max_p=settings["max_band_p_value"])
    edges_before_p_rule = make_bands(*rule, max_p=1.0)
    initial_edges = equal_size_edges(oof_score, settings["initial_bands"])
    oof_bands = band_table(oof_score, y, edges, scaling)
    card_bands = band_table(integer, y, edges, scaling)

    per_feature = table.groupby("feature", sort=False)["points"]
    report = {
        "n_train_rows": int(len(train)),
        "settings": settings,
        "factor": float(scaling.factor),
        "offset": float(scaling.offset),
        "points": records(table.drop(columns=["lower", "upper"])),
        "points_range_by_feature": (per_feature.max() - per_feature.min()).to_dict(),
        "lowest_possible_score": int(per_feature.min().sum()),
        "highest_possible_score": int(per_feature.max().sum()),
        "train_score": {
            "min": int(integer.min()),
            "median": float(integer.median()),
            "max": int(integer.max()),
            "n_distinct": int(integer.nunique()),
        },
        "equivalence": {
            "max_abs_pd_gap_exact_points": float(
                (scaling.pd_from_score(exact) - pd_model).abs().max()
            ),
            "max_abs_pd_gap_integer_points": float(pd_gap.max()),
            "mean_abs_pd_gap_integer_points": float(pd_gap.mean()),
            "max_abs_score_gap": float((integer - exact).abs().max()),
            "score_gap_bound": 0.5 * len(model.features_),
            "train_auc_model": auc(y, pd_model),
            "train_auc_integer_points": auc(y, -integer),
        },
        "initial_bands_oof": records(band_table(oof_score, y, initial_edges, scaling)),
        "bands_oof_before_p_value_rule": records(
            band_table(oof_score, y, edges_before_p_rule, scaling)
        ),
        "band_edges": edges,
        "card": card_identity(table, scaling, edges),
        "bands_oof": records(oof_bands),
        "bands_oof_ordered": rates_fall(oof_bands),
        "bands_oof_neighbour_p_values": neighbour_p_values(
            oof_bands["n"], oof_bands["defaults"]
        ).tolist(),
        "bands_card_in_sample": records(card_bands),
        "bands_card_in_sample_ordered": rates_fall(card_bands),
        "bands_card_in_sample_neighbour_p_values": neighbour_p_values(
            card_bands["n"], card_bands["defaults"]
        ).tolist(),
        "share_changing_band_oof_to_card": float(
            (assign_band(oof_score, edges) != assign_band(integer, edges)).mean()
        ),
    }
    return report, table, edges
