"""Known-answer and edge-case tests for the cut-off policy functions (Phase 13)."""

import numpy as np
import pytest

from creditrisk.policy.costs import (
    bayes_threshold,
    bootstrap_min_cost,
    bootstrap_point,
    expected_cost,
    implied_ratio,
    min_cost_point,
    policy_point,
    recall_threshold,
    tradeoff_curve,
)

# Six accounts, sorted by PD: three defaults.
Y = np.array([1, 1, 0, 1, 0, 0])
PD = np.array([0.9, 0.7, 0.6, 0.4, 0.2, 0.1])


def test_bayes_threshold():
    assert bayes_threshold(1) == 0.5
    assert bayes_threshold(4) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        bayes_threshold(0)


def test_expected_cost_counts_false_alarms_once_and_misses_ratio_times():
    # 2 false alarms and 1 missed default among 10 accounts, ratio 5: (2 + 5) / 10.
    assert expected_cost(fp=2, fn=1, n=10, ratio=5) == pytest.approx(0.7)


def test_tradeoff_curve_starts_with_no_account_flagged():
    curve = tradeoff_curve(Y, PD)
    first = curve.iloc[0]
    assert first["n_flagged"] == 0
    assert first["recall"] == 0
    assert first["default_rate_unflagged"] == pytest.approx(0.5)
    last = curve.iloc[-1]
    assert last["flag_rate"] == 1
    assert last["recall"] == 1
    assert np.isnan(last["default_rate_unflagged"])


def test_undefined_rates_are_none():
    assert policy_point(Y, PD, np.inf)["precision"] is None
    assert policy_point(Y, PD, np.inf)["threshold"] is None
    assert policy_point(Y, PD, 0.0)["default_rate_unflagged"] is None


def test_tradeoff_curve_known_point():
    curve = tradeoff_curve(Y, PD)
    row = curve[curve["threshold"] == 0.6].iloc[0]
    assert row["tp"] == 2 and row["fp"] == 1
    assert row["recall"] == pytest.approx(2 / 3)
    assert row["precision"] == pytest.approx(2 / 3)
    assert row["default_rate_unflagged"] == pytest.approx(1 / 3)


def test_tradeoff_curve_keeps_ties_together():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.8, 0.5, 0.5, 0.1])
    curve = tradeoff_curve(y, p)
    assert curve["n_flagged"].tolist() == [0, 1, 3, 4]


def test_tradeoff_curve_shares_of_loss_and_exposure():
    el = np.array([4.0, 3.0, 2.0, 1.0, 0.0, 0.0])
    exposure = np.array([10.0, 10.0, 99.0, 20.0, 99.0, 99.0])
    curve = tradeoff_curve(Y, PD, el=el, exposure=exposure)
    row = curve[curve["threshold"] == 0.7].iloc[0]
    assert row["share_el"] == pytest.approx(0.7)
    # Exposure of the flagged defaulters over the exposure of all defaulters: 20 / 40.
    assert row["share_defaulted_exposure"] == pytest.approx(0.5)


def test_policy_point_matches_the_curve():
    curve = tradeoff_curve(Y, PD)
    point = policy_point(Y, PD, 0.4, ratio=2)
    row = curve[curve["threshold"] == 0.4].iloc[0]
    for name in ("flag_rate", "recall", "precision", "default_rate_unflagged"):
        assert point[name] == pytest.approx(row[name])
    # Flag the top four: 1 false alarm, no missed default.
    assert point["cost"] == pytest.approx(1 / 6)


def test_min_cost_point():
    # Ratio 1: flagging the top two costs 1 missed default; every other threshold costs more.
    best = min_cost_point(Y, PD, ratio=1)
    assert best["threshold"] == 0.7
    assert best["cost"] == pytest.approx(1 / 6)
    # Very large ratio: missing a default is so costly that every default is flagged.
    assert min_cost_point(Y, PD, ratio=1000)["recall"] == 1


def test_recall_threshold():
    assert recall_threshold(Y, PD, 0.5) == 0.7  # 2 of 3 defaults needed
    assert recall_threshold(Y, PD, 1.0) == 0.4
    assert policy_point(Y, PD, recall_threshold(Y, PD, 0.6))["recall"] >= 0.6
    for target in (0, 1.2):
        with pytest.raises(ValueError):
            recall_threshold(Y, PD, target)


def test_bootstrap_point_brackets_the_estimate_and_is_deterministic():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p).astype(int)
    a = bootstrap_point(y, p, 0.5, ratio=3, n_boot=200, seed=7)
    b = bootstrap_point(y, p, 0.5, ratio=3, n_boot=200, seed=7)
    assert a == b
    for name in ("recall", "flag_rate", "cost", "default_rate_unflagged"):
        assert a[f"{name}_low"] <= a[name] <= a[f"{name}_high"], name


def test_bootstrap_min_cost_gives_an_interval_for_the_chosen_threshold():
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p).astype(int)
    a = bootstrap_min_cost(y, p, ratio=3, n_boot=200, seed=7)
    assert a == bootstrap_min_cost(y, p, ratio=3, n_boot=200, seed=7)
    assert a["threshold_low"] <= a["threshold_high"]
    assert a["flag_rate_low"] <= a["flag_rate_high"]
    # With calibrated PDs the theoretical threshold (0.25) should fall inside the interval.
    assert a["threshold_low"] <= bayes_threshold(3) <= a["threshold_high"]


def test_implied_ratio_inverts_the_theoretical_threshold():
    for ratio in (0.5, 2, 9):
        assert implied_ratio(bayes_threshold(ratio)) == pytest.approx(ratio)
    with pytest.raises(ValueError):
        implied_ratio(1.0)
