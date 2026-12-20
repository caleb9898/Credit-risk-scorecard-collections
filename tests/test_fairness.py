import numpy as np
import pandas as pd
import pytest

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
    assert audit.proxy_auc(X, unrelated, seed=0) == pytest.approx(0.5, abs=0.05)
    assert audit.proxy_auc(X, related, seed=0) > 0.9
