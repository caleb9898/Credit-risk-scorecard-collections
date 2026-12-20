import numpy as np
import pandas as pd
import pytest

from creditrisk.strategy import rollrates as rr

STATES = ["current", "late_1_2", "late_3_plus"]
MAPPING = {
    -2: "current",
    -1: "current",
    0: "current",
    1: "late_1_2",
    2: "late_1_2",
    3: "late_3_plus",
}


def test_both_configured_mappings_cover_every_documented_code():
    for name in ("main", "current_merged"):
        mapping, states = rr.load_buckets(name)
        assert set(mapping) == set(range(-2, 10))
        assert set(mapping.values()) == set(states)


def test_unmapped_code_is_an_error():
    with pytest.raises(ValueError, match="10"):
        rr.to_bucket(pd.Series([0, 10]), MAPPING)


def test_to_bucket_known_answer():
    assert rr.to_bucket(pd.Series([-2, 1, 2, 3]), MAPPING).tolist() == [
        "current",
        "late_1_2",
        "late_1_2",
        "late_3_plus",
    ]


def _two_accounts():
    # Account 0: April 0 -> May 2 -> June 3; account 1: April 2 -> May 0 -> June 0.
    return pd.DataFrame({"PAY_6": [0, 2], "PAY_5": [2, 0], "PAY_4": [3, 0]})


def test_account_counts_follow_each_account_month_by_month():
    counts = rr.account_counts(_two_accounts(), [5, 4], MAPPING, STATES)
    assert counts.shape == (2, 3, 3)
    # Account 0 moves current -> late_1_2 (April to May) and late_1_2 -> late_3_plus (May to June).
    assert counts[0, 0, 1] == 1 and counts[0, 1, 2] == 1 and counts[0].sum() == 2
    # Account 1 is cured (April to May) and stays current (May to June).
    assert counts[1, 1, 0] == 1 and counts[1, 0, 0] == 1 and counts[1].sum() == 2


def test_matrix_rows_add_up_to_one_and_empty_rows_are_nan():
    counts = rr.account_counts(_two_accounts(), [5, 4], MAPPING, STATES).sum(axis=0)
    shares = rr.matrix(counts)
    assert np.allclose(shares[:2].sum(axis=1), 1)
    assert shares[0].tolist() == [0.5, 0.5, 0.0]  # from current: one stays, one rolls
    assert np.isnan(shares[2]).all()  # nobody starts in late_3_plus


def test_rates_known_answer():
    counts = np.array([[80, 15, 5], [30, 50, 20], [10, 0, 90]])
    out = rr.rates(counts, STATES, ["late_1_2", "late_3_plus"]).set_index("state")
    assert out["n"].tolist() == [100, 100, 100]
    # From current, any late state is worse; from late_1_2 only late_3_plus is; nothing is worse
    # than late_3_plus.
    assert out["worsen"].tolist() == pytest.approx([0.20, 0.20, 0.0])
    assert out["to_current"].tolist() == pytest.approx([0.80, 0.30, 0.10])


def test_bootstrap_sums_are_deterministic_and_centred():
    per_account = np.arange(200, dtype=float).reshape(100, 2)
    a = rr.bootstrap_sums(per_account, n_boot=200, seed=3)
    b = rr.bootstrap_sums(per_account, n_boot=200, seed=3)
    assert a.shape == (200, 2) and np.array_equal(a, b)
    assert np.allclose(a.mean(axis=0), per_account.sum(axis=0), rtol=0.03)


def test_default_rates_known_answer_and_interval():
    bucket = pd.Series(["current"] * 400 + ["late_1_2"] * 100)
    y = pd.Series([1] * 40 + [0] * 360 + [1] * 50 + [0] * 50)
    out = rr.default_rates(bucket, y, STATES, n_boot=300, seed=0).set_index("state")
    assert out.loc["current", "rate"] == pytest.approx(0.10)
    assert out.loc["late_1_2", "rate"] == pytest.approx(0.50)
    assert out.loc["current", "lower"] < 0.10 < out.loc["current", "upper"]
    assert out.loc["late_3_plus", "n"] == 0 and np.isnan(out.loc["late_3_plus", "rate"])


def test_interval_ignores_nan_draws():
    draws = np.array([[0.1, np.nan], [0.2, np.nan], [0.3, np.nan], [np.nan, np.nan]])
    lower, upper = rr.interval(draws, alpha=0.0)
    assert lower[0] == pytest.approx(0.1) and upper[0] == pytest.approx(0.3)
    assert np.isnan(lower[1]) and np.isnan(upper[1])
