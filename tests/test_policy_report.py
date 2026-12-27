"""The Phase 13 report must follow its settings, be consistent with itself and skip the test set."""

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from creditrisk.config import load_config
from creditrisk.data.split import load_train
from creditrisk.policy import report as policy


@pytest.fixture(scope="module")
def out():
    train = load_train()
    rng = np.random.default_rng(0)  # made-up PDs: only the bookkeeping is checked here
    pds = pd.DataFrame(
        rng.uniform(0.05, 0.6, (len(train), 2)), train.index, ["lightgbm", "logistic"]
    )
    return policy.business_impact_report(train, pds, n_boot=5)


def test_every_assumed_value_is_reported(out):
    assumptions = load_config("assumptions")["policy"]
    for model in policy.MODELS:
        result = out["models"][model]
        assert [r["ratio"] for r in result["by_cost_ratio"]] == assumptions[
            "cost_ratio_fn_to_fp_grid"
        ]
        assert [r["target"] for r in result["by_recall_target"]] == assumptions[
            "recall_target_grid"
        ]


def test_recall_targets_are_reached(out):
    for model in policy.MODELS:
        for row in out["models"][model]["by_recall_target"]:
            assert row["recall"] >= row["target"]


def test_capacities_flag_the_configured_share(out):
    for model in policy.MODELS:
        for row in out["models"][model]["by_capacity"]:
            assert row["flag_rate"] == pytest.approx(row["flag_share"], abs=0.001)


def test_lowest_cost_is_never_above_the_theoretical_threshold_cost(out):
    for model in policy.MODELS:
        for row in out["models"][model]["by_cost_ratio"]:
            assert row["min_cost"]["cost"] <= row["bayes"]["cost"] + 1e-12
            assert row["min_cost"]["cost"] <= min(row["cost_flag_none"], row["cost_flag_all"])


def test_shares_grow_with_capacity_and_match_the_reference_ccf(out):
    reference = str(out["ASSUMPTIONS"]["ccf_reference"])
    for model in policy.MODELS:
        rows = out["models"][model]["by_capacity"]
        shares = [r["share_el"] for r in rows]
        assert shares == sorted(shares)
        for row in rows:
            assert row["share_el_by_ccf"][reference] == pytest.approx(row["share_el"])
            assert row["share_defaulted_exposure_by_ccf"][reference] == pytest.approx(
                row["share_defaulted_exposure"]
            )


def test_report_does_not_touch_the_test_set():
    source = inspect.getsource(policy)
    for name in ("load_test", "final_evaluation", "_test"):
        assert name not in source


def test_report_can_be_saved_as_strict_json(out):
    # save_metrics refuses NaN and infinity; undefined rates must already be None.
    json.dumps(out, allow_nan=False, default=lambda v: v.item())


def test_saving_is_measured_against_the_cheaper_trivial_policy(out):
    for model in policy.MODELS:
        for row in out["models"][model]["by_cost_ratio"]:
            trivial = min(row["cost_flag_none"], row["cost_flag_all"])
            saving = row["saving"]
            assert saving["estimate"] == pytest.approx(trivial - row["bayes"]["cost"])
            assert saving["low"] <= saving["high"]


def test_model_gaps_match_the_point_estimates(out):
    lgbm, logistic = out["models"]["lightgbm"], out["models"]["logistic"]
    gaps = out["model_gaps"]
    for gap, a, b in zip(
        gaps["cost_logistic_minus_lightgbm"],
        logistic["by_cost_ratio"],
        lgbm["by_cost_ratio"],
        strict=True,
    ):
        assert gap["estimate"] == pytest.approx(a["bayes"]["cost"] - b["bayes"]["cost"])
    for gap, a, b in zip(
        gaps["recall_lightgbm_minus_logistic"],
        lgbm["by_capacity"],
        logistic["by_capacity"],
        strict=True,
    ):
        assert gap["estimate"] == pytest.approx(a["recall"] - b["recall"])

    for gap, a, b in zip(
        gaps["flag_rate_logistic_minus_lightgbm"],
        logistic["by_recall_target"],
        lgbm["by_recall_target"],
        strict=True,
    ):
        assert gap["estimate"] == pytest.approx(a["flag_rate"] - b["flag_rate"])


def test_capacity_never_costs_less_than_the_lowest_observed_cost(out):
    for model in policy.MODELS:
        best = {
            str(r["ratio"]): r["min_cost"]["cost"] for r in out["models"][model]["by_cost_ratio"]
        }
        for row in out["models"][model]["by_capacity"]:
            for ratio, cost in row["cost_by_ratio"].items():
                assert cost >= best[ratio] - 1e-12


def test_paired_gaps_favour_the_better_model():
    # Known answer: model "lightgbm" ranks perfectly, "logistic" is noise, so every gap is positive.
    rng = np.random.default_rng(5)
    y = (rng.uniform(0, 1, 2000) < 0.25).astype(int)
    good = np.where(y == 1, rng.uniform(0.6, 0.9, y.size), rng.uniform(0.05, 0.3, y.size))
    noise = rng.uniform(0.05, 0.9, y.size)
    statistic = policy._paired_statistic([2, 5], [0.2], [0.5])
    out = statistic(y, {"lightgbm": good, "logistic": noise})
    for name in ("gap/cost/2", "gap/cost/5", "gap/recall/0.2", "gap/flag_rate/0.5"):
        assert out[name] > 0, name
