import numpy as np
import pandas as pd
import pytest

from creditrisk.monitoring import stability as st


def test_same_sample_is_stable():
    x = np.random.default_rng(0).normal(size=1000)
    assert st.stability_index(x, x) == pytest.approx(0)


def test_continuous_shift_is_detected():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=20_000)
    assert 0 <= st.stability_index(ref, rng.normal(size=20_000)) < 0.02
    assert st.stability_index(ref, rng.normal(loc=1.0, size=20_000)) > 0.25


def test_continuous_index_uses_reference_deciles():
    # A current sample that sits entirely in the reference's top decile: shares 0.1 -> 1 there and
    # 0.1 -> eps in the other nine bins.
    ref = np.arange(1000, dtype=float)
    out = st.stability_index(ref, np.full(500, 995.0))
    eps = 1e-6
    expected = (1 - 0.1) * np.log(1 / 0.1) + 9 * (eps - 0.1) * np.log(eps / 0.1)
    assert out == pytest.approx(expected)


def test_few_values_are_compared_value_by_value():
    e = np.array([0] * 80 + [1] * 20)
    a = np.array([0] * 60 + [1] * 40)
    expected = (0.6 - 0.8) * np.log(0.6 / 0.8) + (0.4 - 0.2) * np.log(0.4 / 0.2)
    assert st.stability_index(e, a) == pytest.approx(expected)


def test_missing_values_are_a_bin_of_their_own():
    e = np.array([1.0, 2.0, 3.0, 4.0] * 25 + [np.nan] * 100)  # half missing
    a = np.array([1.0, 2.0, 3.0, 4.0] * 25)  # none missing
    # The missing bin goes from 50% to almost 0%, which must show up as a large index.
    assert st.stability_index(e, a) > 1
    assert st.stability_index(e, e) == pytest.approx(0)


def test_new_values_in_the_current_sample_count_as_shift():
    e = np.array([0, 1] * 50)
    a = np.array([0, 1, 2, 2] * 25)  # value 2 never seen in the reference
    assert st.stability_index(e, a) > 0.25


def test_monthly_csi_compares_consecutive_months():
    rng = np.random.default_rng(2)
    n = 500
    df = pd.DataFrame({"LIMIT_BAL": np.full(n, 1000.0)})
    for k in range(1, 7):
        df[f"BILL_AMT{k}"] = rng.uniform(0, 1000, n)
        df[f"PAY_AMT{k}"] = rng.uniform(0, 100, n)
    out = st.monthly_csi(df)
    assert set(out["variable"]) == {"UTIL", "PAY_RATIO", "BILL_AMT", "PAY_AMT"}
    # Five month pairs for the six-month series, four for the payment ratios.
    assert out.groupby("variable").size().to_dict() == {
        "BILL_AMT": 5,
        "PAY_AMT": 5,
        "PAY_RATIO": 4,
        "UTIL": 5,
    }
    assert (out["csi"] < 0.1).all()  # same distribution every month


def test_calibration_check_known_answer():
    pd_hat = np.full(400, 0.25)
    y = np.array([1] * 100 + [0] * 300)
    out = st.calibration_check(y, pd_hat, z=1.96)
    assert out["observed"] == 100 and out["expected"] == pytest.approx(100)
    assert out["ratio"] == pytest.approx(1)
    half = 1.96 * np.sqrt(400 * 0.25 * 0.75) / 100
    assert out["lower"] == pytest.approx(1 - half) and out["upper"] == pytest.approx(1 + half)


def test_calibration_band_is_centred_on_the_observed_ratio():
    pd_hat = np.full(400, 0.25)
    y = np.array([1] * 130 + [0] * 270)
    out = st.calibration_check(y, pd_hat, z=1.96)
    half = 1.96 * np.sqrt(400 * 0.25 * 0.75) / 100
    assert out["ratio"] == pytest.approx(1.3)
    assert out["lower"] == pytest.approx(1.3 - half) and out["upper"] == pytest.approx(1.3 + half)


def test_calibration_band_counts_repeated_accounts_together():
    # Every account drawn twice: twice the defaults, twice the expected, and the copies move
    # together, so the band of the ratio is the same as for the accounts drawn once.
    rng = np.random.default_rng(2)
    pd_hat = rng.uniform(0.05, 0.5, size=300)
    y = (rng.uniform(size=300) < pd_hat).astype(int)
    once = st.calibration_check(y, pd_hat)
    ids = np.tile(np.arange(300), 2)
    twice = st.calibration_check(y[ids], pd_hat[ids], accounts=ids)
    assert twice["ratio"] == pytest.approx(once["ratio"])
    assert twice["upper"] - twice["lower"] == pytest.approx(once["upper"] - once["lower"])
    naive = st.calibration_check(y[ids], pd_hat[ids])
    assert naive["upper"] - naive["lower"] < twice["upper"] - twice["lower"]


def test_auc_interval_resamples_accounts():
    rng = np.random.default_rng(3)
    score = rng.uniform(size=2000)
    y = (rng.uniform(size=2000) < score).astype(int)
    point, lower, upper = st.auc_interval(y, score, np.arange(2000), n_boot=200, seed=0)
    assert lower < point < upper
    assert (point, lower, upper) == st.auc_interval(y, score, np.arange(2000), n_boot=200, seed=0)
    ids = np.tile(np.arange(2000), 2)
    p2, lo2, hi2 = st.auc_interval(y[ids], score[ids], ids, n_boot=200, seed=0)
    assert p2 == pytest.approx(point)
    assert hi2 - lo2 == pytest.approx(upper - lower, rel=0.25)


def test_missing_and_unseen_values_together():
    ref = np.array([0.0, 1.0, 1.0, np.nan] * 50)
    current = np.array([0.0, 1.0, 2.0, np.nan] * 50)  # 2 never appears in the reference
    eps = 1e-6
    # shares: 0 -> .25/.25, 1 -> .5/.25, missing -> .25/.25, new -> eps/.25
    expected = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.25 - eps) * np.log(0.25 / eps)
    assert st.stability_index(ref, current) == pytest.approx(expected)


def test_monitoring_flags_follow_the_rules():
    rules = {"psi_watch": 0.10, "psi_action": 0.25, "auc_drop": 0.03, "calibration_z": 1.96}
    calm = st.monitoring_flags(0.02, 0.05, 0.01, {"lower": 0.9, "upper": 1.1}, rules)
    assert set(calm.values()) == {"ok"}
    alarm = st.monitoring_flags(0.30, 0.15, 0.05, {"lower": 1.1, "upper": 1.3}, rules)
    assert alarm == {
        "psi_score": "action",
        "csi_max": "watch",
        "auc": "review",
        "calibration": "recalibrate",
    }
