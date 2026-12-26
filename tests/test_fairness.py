import numpy as np
import pandas as pd
import pytest
from scipy import stats

from creditrisk.fairness import audit


def test_group_labels_use_the_source_codes_and_age_bands():
    df = pd.DataFrame(
        {
            "SEX": [1, 2, 2, 1],
            "EDUCATION": [1, 2, 3, 4],
            "MARRIAGE": [1, 2, 3, 2],
            "AGE": [21, 29, 30, 50],
        }
    )
    out = audit.group_labels(df, age_edges=[30, 40, 50])
    assert out["SEX"].tolist() == ["male", "female", "female", "male"]
    assert out["EDUCATION"].tolist() == ["graduate_school", "university", "high_school", "others"]
    assert out["MARRIAGE"].tolist() == ["married", "single", "others", "single"]
    # An edge starts the band above it.
    assert out["AGE_BAND"].tolist() == ["21-29", "21-29", "30-39", "50+"]


def test_flag_threshold_flags_the_requested_share():
    pd_hat = np.linspace(0.01, 0.99, 1000)
    threshold = audit.flag_threshold(pd_hat, 0.2)
    assert np.mean(pd_hat >= threshold) == pytest.approx(0.2)


def test_rates_known_answer():
    y = np.array([1, 1, 0, 0, 0, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.7, 0.3, 0.2])
    out = audit.rates(y, p, threshold=0.5)
    assert out["flag_rate"] == pytest.approx(3 / 8)
    assert out["recall"] == pytest.approx(2 / 3)
    assert out["false_positive_rate"] == pytest.approx(1 / 5)
    assert out["default_rate"] == pytest.approx(3 / 8)
    assert out["mean_pd"] == pytest.approx(p.mean())
    assert out["observed_to_expected"] == pytest.approx(3 / p.sum())


def _two_groups(seed=0):
    # Group "a" is well ranked; group "b" has a PD unrelated to its outcome.
    rng = np.random.default_rng(seed)
    n = 4000
    group = pd.Series(np.where(np.arange(n) < n // 2, "a", "b"))
    p = rng.uniform(0.05, 0.6, n)
    y = (rng.uniform(size=n) < p).astype(int)
    y[group == "b"] = (rng.uniform(size=(group == "b").sum()) < 0.3).astype(int)
    return y, p, group


def test_group_table_finds_the_group_that_is_not_ranked():
    y, p, group = _two_groups()
    table = audit.group_table(y, p, group, threshold=0.4, n_boot=200, seed=1)
    a, b = table.set_index("group").loc["a"], table.set_index("group").loc["b"]
    assert a["auc"] > 0.65 and b["auc"] == pytest.approx(0.5, abs=0.05)
    assert a["auc_low"] < a["auc"] < a["auc_high"]
    # The gap is the group minus the rest, so the two groups have opposite gaps.
    assert a["auc_gap"] == pytest.approx(a["auc"] - b["auc"])
    assert b["auc_gap"] == pytest.approx(-a["auc_gap"])
    assert a["auc_gap_low"] > 0 and b["auc_gap_high"] < 0
    assert table["n"].sum() == len(y) and table["share"].sum() == pytest.approx(1)


def test_group_table_is_reproducible():
    y, p, group = _two_groups()
    first = audit.group_table(y, p, group, threshold=0.4, n_boot=50, seed=3)
    second = audit.group_table(y, p, group, threshold=0.4, n_boot=50, seed=3)
    pd.testing.assert_frame_equal(first, second)


def test_group_without_both_outcomes_is_refused():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.full(6, 0.5)
    group = pd.Series(["a", "a", "b", "b", "b", "b"])
    with pytest.raises(ValueError):
        audit.group_table(y, p, group, threshold=0.5, n_boot=10, seed=0)


def test_proxy_auc_is_near_half_for_an_unrelated_attribute():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(3000, 3)), columns=["x1", "x2", "x3"])
    unrelated = pd.Series(rng.uniform(size=3000) < 0.4)
    related = pd.Series(X["x1"] + 0.3 * rng.normal(size=3000) > 0)
    assert audit.proxy_auc(X, unrelated, seed=0)["auc"] == pytest.approx(0.5, abs=0.05)
    assert audit.proxy_auc(X, related, seed=0)["auc"] > 0.9


def test_flag_threshold_refuses_a_share_that_flags_nobody():
    with pytest.raises(ValueError):
        audit.flag_threshold(np.linspace(0, 1, 10), 0.01)


def test_tied_pds_at_the_threshold_are_all_flagged():
    # Four accounts share the PD at the cut-off: flagging 20% of 10 flags all of them.
    pd_hat = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.2, 0.1, 0.1, 0.1, 0.1])
    threshold = audit.flag_threshold(pd_hat, 0.2)
    assert threshold == 0.5 and np.mean(pd_hat >= threshold) == pytest.approx(0.5)


def test_holm_known_answer():
    # Sorted p-values times (m, m-1, ...), made monotone and capped at 1.
    adjusted = audit.holm([0.01, 0.04, 0.03, 0.5])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_group_table_calibration_test_known_answer():
    # Group "a": 400 accounts with PD 0.25 and 130 defaults; z = (130 - 100) / sqrt(75).
    y = np.array([1] * 130 + [0] * 270 + [1, 0] * 200)
    p = np.full(800, 0.25)
    p[400:] = 0.5
    group = pd.Series(["a"] * 400 + ["b"] * 400)
    a = audit.group_table(y, p, group, threshold=0.3, n_boot=20, seed=0).set_index("group").loc["a"]
    z = 30 / np.sqrt(400 * 0.25 * 0.75)
    assert a["calibration_z"] == pytest.approx(z)
    assert a["calibration_p"] == pytest.approx(2 * (1 - stats.norm.cdf(z)))
    lower, upper = a["observed_to_expected_band"]
    assert (lower + upper) / 2 == pytest.approx(1.3)


def test_bootstrap_keeps_each_sample_size():
    # Every account of group "a" is flagged and none of "b": whatever the resample, as long as it
    # stays inside its own group, the flag rates are 1 and 0, with zero-width intervals.
    rng = np.random.default_rng(1)
    p = np.concatenate([rng.uniform(0.6, 0.9, 500), rng.uniform(0.05, 0.3, 500)])
    y = (rng.uniform(size=1000) < p).astype(int)
    group = pd.Series(["a"] * 500 + ["b"] * 500)
    table = audit.group_table(y, p, group, threshold=0.5, n_boot=50, seed=2).set_index("group")
    assert table.loc["a", "flag_rate_low"] == table.loc["a", "flag_rate_high"] == 1
    assert table.loc["a", "flag_rate_gap_low"] == table.loc["a", "flag_rate_gap_high"] == 1


def test_proxy_auc_reports_the_fold_range():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(2000, 2)), columns=["x1", "x2"])
    member = pd.Series(X["x1"] + rng.normal(size=2000) > 0)
    out = audit.proxy_auc(X, member, seed=0)
    assert out["fold_min"] <= out["auc"] <= out["fold_max"]
    assert out == audit.proxy_auc(X, member, seed=0)
