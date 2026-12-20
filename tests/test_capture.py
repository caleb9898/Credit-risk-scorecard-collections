import numpy as np
import pandas as pd
import pytest

from creditrisk.strategy import capture as cap

LATE = ["late_1_2", "late_3_plus"]


def test_severity_ranks_late_states_and_ties_the_current_ones():
    bucket = pd.Series(["no_balance", "revolving", "late_1_2", "late_3_plus"])
    assert cap.severity(bucket, LATE).tolist() == [0, 0, 1, 2]


def test_perfect_ranking_captures_every_defaulter_first():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    priority = np.linspace(1, 0, 10)
    assert cap.capture_rates(y, priority, [0.1, 0.2, 0.5]).tolist() == [0.5, 1.0, 1.0]


def test_ties_are_shared_out_in_expectation():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0])
    # A constant priority is a random order: capture equals the capacity.
    assert cap.capture_rates(y, np.zeros(8), [0.25, 0.5]) == pytest.approx([0.25, 0.5])
    # The two top accounts are tied with one defaulter between them: one contact captures half.
    priority = np.array([2, 2, 1, 1, 1, 1, 1, 1])
    assert cap.expected_captured(y, priority, [1, 2, 5]) == pytest.approx([0.5, 1.0, 1.5])


def test_bucket_then_pd_orders_by_bucket_first():
    sev = pd.Series([0, 2, 1, 1])
    pd_hat = pd.Series([0.9, 0.1, 0.2, 0.3])
    order = cap.bucket_then_pd(sev, pd_hat).sort_values(ascending=False).index.tolist()
    assert order == [1, 3, 2, 0]
    with pytest.raises(ValueError):
        cap.bucket_then_pd(sev, pd.Series([1.0, 0.1, 0.2, 0.3]))


def test_bootstrap_capture_is_paired_and_deterministic():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    priorities = {"good": y + rng.uniform(0, 0.5, 300), "random": np.zeros(300)}
    a = cap.bootstrap_capture(y, priorities, [0.1, 0.3], n_boot=50, seed=1)
    b = cap.bootstrap_capture(y, priorities, [0.1, 0.3], n_boot=50, seed=1)
    assert a["good"].shape == (50, 2) and np.array_equal(a["good"], b["good"])
    assert np.allclose(a["random"], [0.1, 0.3])  # the same in every resample
    assert (a["good"] > a["random"]).all()


def test_auc_by_group_skips_groups_with_one_class():
    y = pd.Series([0, 1, 0, 1, 0, 0])
    score = pd.Series([0.1, 0.9, 0.8, 0.2, 0.3, 0.4])
    group = pd.Series(["a", "a", "b", "b", "c", "c"])
    out = cap.auc_by_group(y, score, group, n_boot=20).set_index("group")
    assert out.loc["a", "auc"] == 1.0 and out.loc["b", "auc"] == 0.0
    assert out.loc["c", "auc"] is None and out.loc["c", "lower"] is None
    assert out.loc["c", "defaults"] == 0


def test_treatment_rule_uses_bucket_then_band():
    rule = {
        "late_3_plus": "intensive",
        "late_1_2": "call",
        "current_by_band": {1: "call", 2: "reminder", 3: "none"},
    }
    bucket = pd.Series(["late_3_plus", "late_1_2", "revolving", "no_balance", "paid_in_full"])
    band = pd.Series([3, 3, 1, 2, 3])
    out = cap.assign_treatment(bucket, band, rule, LATE)
    assert out.tolist() == ["intensive", "call", "call", "reminder", "none"]


def test_expected_capture_ignores_row_order_and_counts_duplicates():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 50).astype(float)
    priority = rng.integers(0, 5, 50).astype(float)  # many ties
    order = rng.permutation(50)
    n = [5, 17, 40]
    assert cap.expected_captured(y[order], priority[order], n) == pytest.approx(
        cap.expected_captured(y, priority, n)
    )
    # A bootstrap resample repeats rows: two copies count twice.
    doubled = cap.expected_captured(np.tile(y, 2), np.tile(priority, 2), [2 * k for k in n])
    assert doubled == pytest.approx(2 * cap.expected_captured(y, priority, n))


def test_auc_by_group_gives_an_interval_around_the_auc():
    rng = np.random.default_rng(5)
    y = pd.Series(rng.integers(0, 2, 400))
    score = pd.Series(y + rng.normal(0, 1, 400))
    group = pd.Series(np.repeat(["a", "b"], 200))
    out = cap.auc_by_group(y, score, group, n_boot=200, seed=1)
    for row in out.itertuples():
        assert row.lower < row.auc < row.upper
