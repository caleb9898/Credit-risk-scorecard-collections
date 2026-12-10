"""Phase 9 report on the training data, with the frozen LightGBM and the published scorecard."""

import numpy as np
import pytest

from creditrisk.config import load_config
from creditrisk.data.split import load_train
from creditrisk.explain.contributions import FAMILIES
from creditrisk.explain.report import explain_report
from creditrisk.models.gbm import load_frozen
from creditrisk.models.scorecard import load_scorecard


@pytest.fixture(scope="module")
def result():
    return explain_report(load_train())


def test_every_feature_of_the_frozen_model_has_a_family():
    assert set(load_frozen().specs) <= set(FAMILIES)


def test_every_card_feature_has_a_reason_text():
    texts = load_config("reason_codes")
    assert set(load_scorecard()[0]["feature"]) <= set(texts)
    assert all(entry["text"] for entry in texts.values())


def test_contributions_add_up_to_both_models(result):
    checks = result[0]["consistency_checks"]
    assert checks["lightgbm_max_abs_error_log_odds"] < 1e-9
    assert checks["lightgbm_max_abs_error_pd"] < 1e-9
    assert checks["card_vs_logistic_max_abs_error_log_odds"] < 1e-9
    assert checks["centred_points_sum_max_abs_error"] < 1e-9
    assert checks["shortfall_equals_gap_to_best_score"] is True
    assert checks["gap_by_family_max_abs_error_log_odds"] < 1e-9


def test_delay_recency_and_gap_breakdown(result):
    report = result[0]
    by_recency = report["lightgbm"]["delay_history_shap_by_months_since_delay"]
    assert sum(v["n"] for v in by_recency.values()) == report["n_accounts"]
    assert sum(report["model_gap"]["share_by_family"].values()) == pytest.approx(1)
    assert 0 <= report["scorecard"]["share_first_reason_changes_with_mean_reference"] <= 1


def test_importance_shares_sum_to_one(result):
    gbm = result[0]["lightgbm"]
    assert sum(gbm["share_by_feature"].values()) == pytest.approx(1)
    assert sum(gbm["share_by_family"].values()) == pytest.approx(1)
    card = result[0]["scorecard"]
    assert sum(card["share_by_feature"].values()) == pytest.approx(1)


def test_reason_frequencies_cover_every_account(result):
    card = result[0]["scorecard"]
    first = sum(card["share_first_reason"].values())
    assert first + card["share_without_reasons"] == pytest.approx(1)
    assert all(0 <= share <= 1 for share in card["share_in_top_3"].values())


def test_examples_are_three_distinct_accounts_that_add_up(result):
    report, frames = result
    examples = report["examples"]
    assert [e["rule"] for e in examples] == ["high_risk", "median", "disagreement"]
    assert len({e["account"] for e in examples}) == 3
    for example in examples:
        log_odds = np.log(example["pd_lightgbm"] / (1 - example["pd_lightgbm"]))
        total = sum(example["shap_by_family"].values()) + report["lightgbm"]["base_log_odds"]
        assert total == pytest.approx(log_odds, abs=1e-9)
        shortfall = sum(r["points_below_best"] for r in example["reasons"])
        assert shortfall <= report["scorecard"]["best_score"] - example["score"]
    assert len(frames["shap"]) == report["n_accounts"]
