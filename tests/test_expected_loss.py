import numpy as np
import pandas as pd
import pytest

from creditrisk.config import load_config
from creditrisk.loss import expected_loss as el

BILL = pd.Series([500.0, -100.0, 1200.0, 0.0])
LIMIT = pd.Series([1000.0, 1000.0, 1000.0, 2000.0])
PD = pd.Series([0.2, 0.1, 0.5, 0.05])


def test_ead_known_answers():
    # Half of the undrawn credit: 500 + 250; credit balance: 0 + half of 1100; over the limit: no
    # undrawn credit; unused line: half of 2000.
    assert el.ead_proxy(BILL, LIMIT, 0.5).tolist() == [750, 550, 1200, 1000]
    assert el.ead_proxy(BILL, LIMIT, 0.0).tolist() == [500, 0, 1200, 0]


def test_expected_loss_known_answer():
    ead = el.ead_proxy(BILL, LIMIT, 0.5)
    # 0.2*750*0.4 = 60, 0.1*550*0.4 = 22, 0.5*1200*0.4 = 240, 0.05*1000*0.4 = 20
    assert np.allclose(el.expected_loss(PD, ead, 0.4), [60, 22, 240, 20])


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_assumptions_outside_zero_one_are_rejected(value):
    with pytest.raises(ValueError):
        el.ead_proxy(BILL, LIMIT, value)
    with pytest.raises(ValueError):
        el.expected_loss(PD, BILL, value)


def test_grid_is_proportional_to_lgd_and_rises_with_ccf():
    grid = el.sensitivity_grid(PD, BILL, LIMIT, [0.0, 0.5, 1.0], [0.4, 0.8])
    wide = grid.pivot(index="ccf", columns="lgd", values="el")
    assert np.allclose(wide[0.8], 2 * wide[0.4])
    assert wide[0.4].is_monotonic_increasing
    assert wide.loc[0.5, 0.4] == pytest.approx(342)
    row = grid[(grid["ccf"] == 0.5) & (grid["lgd"] == 0.4)].iloc[0]
    assert row["el_rate"] == pytest.approx(342 / 3500)


def test_groups_add_up_to_the_portfolio():
    ead = el.ead_proxy(BILL, LIMIT, 0.5)
    table = el.loss_by_group([1, 1, 2, 2], PD, ead, 0.4)
    assert table["el"].tolist() == pytest.approx([82, 260])
    assert table["ead"].sum() == ead.sum()
    for column in ("share_n", "share_ead", "share_el"):
        assert table[column].sum() == pytest.approx(1)


def test_exposure_check_known_ratio():
    y = pd.Series([1, 0, 1, 0])
    ead = pd.Series([100.0, 100.0, 300.0, 100.0])
    # predicted 20 + 10 + 150 + 5 = 185; observed 100 + 300 = 400. Few rows: repeat them so that
    # every resample has defaults.
    many = [pd.concat([s] * 100, ignore_index=True) for s in (PD, ead, y)]
    out = el.exposure_check(*many, n_boot=100, seed=1)
    assert out["ratio"] == pytest.approx(185 / 400)
    assert out["ratio_low"] < out["ratio"] < out["ratio_high"]


def test_exposure_check_needs_some_default():
    with pytest.raises(ValueError, match="No exposure in default"):
        el.exposure_check(PD, BILL.clip(lower=1), [0, 0, 0, 0])


def test_exposure_check_is_one_for_a_calibrated_pd():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.5, 50_000)
    y = rng.random(50_000) < p
    out = el.exposure_check(p, rng.lognormal(10, 1, 50_000), y, n_boot=200)
    assert out["ratio_low"] < 1 < out["ratio_high"]


def test_reference_values_belong_to_their_grids():
    cfg = load_config("assumptions")
    assert cfg["ead"]["ccf_base"] in cfg["ead"]["ccf_grid"]
    assert cfg["lgd"]["lgd_base"] in cfg["lgd"]["lgd_grid"]
