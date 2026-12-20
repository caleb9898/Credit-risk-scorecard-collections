import numpy as np
import pandas as pd
import pytest

from creditrisk.monitoring import drift


def test_resample_reaches_the_requested_share_exactly():
    mask = pd.Series([True] * 200 + [False] * 800)
    rows = drift.resample_mix(mask, multiplier=2.0, seed=0)
    assert len(rows) == 1000
    assert mask.to_numpy()[rows].mean() == pytest.approx(0.4)
    assert np.array_equal(rows, drift.resample_mix(mask, multiplier=2.0, seed=0))


def test_resample_caps_the_share_at_one():
    mask = pd.Series([True] * 600 + [False] * 400)
    rows = drift.resample_mix(mask, multiplier=2.0, seed=1)
    assert mask.to_numpy()[rows].all()


def test_random_shift_multiplies_the_segment_odds():
    rng = np.random.default_rng(3)
    y = pd.Series((rng.uniform(size=20_000) < 0.2).astype(int))
    mask = pd.Series(np.arange(20_000) < 10_000)
    shifted = drift.shift_outcomes_at_random(y, mask, odds_multiplier=2.0, seed=4)
    rate_before, rate_after = y[mask].mean(), shifted[mask].mean()
    odds = rate_before / (1 - rate_before)
    assert rate_after == pytest.approx(2 * odds / (1 + 2 * odds), abs=0.01)
    assert shifted[~mask].equals(y[~mask])  # outside the segment nothing changes
    assert (shifted >= y).all()  # only non-defaults are turned into defaults


def test_multiplier_one_changes_nothing():
    y = pd.Series([0, 1, 0, 0, 1])
    mask = pd.Series([True] * 5)
    assert drift.shift_outcomes_at_random(y, mask, 1.0, seed=0).equals(y)


def test_multipliers_below_one_are_refused():
    y = pd.Series([0, 1, 0])
    with pytest.raises(ValueError):
        drift.shift_outcomes_at_random(y, pd.Series([True] * 3), 0.8, seed=0)
    with pytest.raises(ValueError):
        drift.shift_outcomes_by_risk(y, pd.Series([0.1, 0.5, 0.2]), 0.8, seed=0)


def test_shift_by_risk_multiplies_each_account_odds():
    # Outcomes drawn from known risks; after the shift each risk group follows odds x 2.
    rng = np.random.default_rng(5)
    risk = pd.Series(np.repeat([0.05, 0.2, 0.6], 20_000))
    y = pd.Series((rng.uniform(size=risk.size) < risk).astype(int))
    shifted = drift.shift_outcomes_by_risk(y, risk, odds_multiplier=2.0, seed=6)
    for p in (0.05, 0.2, 0.6):
        target = 2 * p / (1 - p + 2 * p)
        assert shifted[risk == p].mean() == pytest.approx(target, abs=0.01)
    assert (shifted >= y).all()


def test_shift_by_risk_with_multiplier_one_changes_nothing():
    y = pd.Series([0, 1, 0, 0])
    risk = pd.Series([0.1, 0.9, 0.5, 0.3])
    assert drift.shift_outcomes_by_risk(y, risk, 1.0, seed=0).equals(y)


def test_segments_use_training_cut_offs():
    df = pd.DataFrame(
        {
            "PAY_2": [0, 2, -1, 3, 0],
            "LIMIT_BAL": [10.0, 20.0, 30.0, 40.0, 50.0],
            "BILL_AMT1": [9.0, 2.0, 3.0, 4.0, 50.0],
        }
    )
    masks = drift.segment_masks(df)
    assert masks["late_aug"].tolist() == [False, True, False, True, False]
    assert masks["low_limit"].tolist() == [True, False, False, False, False]
    # September utilisation: 0.9, 0.1, 0.1, 0.1, 1.0 -> the top fifth is the last account.
    assert masks["high_utilisation"].tolist() == [False, False, False, False, True]
    assert masks["current_aug"].tolist() == [True, False, True, False, True]
