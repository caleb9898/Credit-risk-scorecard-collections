import numpy as np
import pandas as pd
import pytest

from creditrisk.monitoring import stress

PD = pd.Series(np.random.default_rng(0).uniform(0.02, 0.7, 5000))


@pytest.mark.parametrize("multiplier", [1.25, 1.5, 2.0])
def test_shift_reaches_the_target_mean_and_keeps_the_order(multiplier):
    shifted, delta = stress.shift_to_mean(PD, multiplier * PD.mean())
    assert shifted.mean() == pytest.approx(multiplier * PD.mean(), rel=1e-9)
    assert delta > 0
    assert (shifted.rank() == PD.rank()).all()
    assert ((shifted > 0) & (shifted < 1)).all()


def test_same_mean_changes_nothing():
    shifted, delta = stress.shift_to_mean(PD, PD.mean())
    assert delta == pytest.approx(0, abs=1e-9)
    assert np.allclose(shifted, PD)


def test_shift_is_the_same_on_the_log_odds_scale():
    shifted, delta = stress.shift_to_mean(PD, 0.4)
    logit = np.log(PD / (1 - PD))
    assert np.allclose(np.log(shifted / (1 - shifted)) - logit, delta)


def test_unreachable_target_is_an_error():
    with pytest.raises(ValueError):
        stress.shift_to_mean(PD, 1.0)


def test_band_migration_rows_add_up_to_the_base_bands():
    base = pd.Series([1, 2, 2, 3, 3, 3])
    new = pd.Series([1, 1, 2, 2, 3, 3])
    table = stress.band_migration(base, new, bands=[1, 2, 3])
    assert table.sum(axis=1).tolist() == [1, 2, 3]
    assert table.loc[2, 1] == 1 and table.loc[3, 2] == 1
