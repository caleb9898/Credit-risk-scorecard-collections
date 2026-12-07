"""The Phase 8 report must add up: account, band, grid and reference figures agree."""

import numpy as np
import pandas as pd
import pytest

from creditrisk.data.split import load_train
from creditrisk.loss.report import loss_report


@pytest.fixture(scope="module")
def report():
    train = load_train()
    rng = np.random.default_rng(0)  # made-up PDs: only the arithmetic is checked here
    pds = pd.DataFrame(
        rng.uniform(0.05, 0.6, (len(train), 2)), train.index, ["lightgbm", "logistic"]
    )
    return train, pds, loss_report(train, pds, n_boot=20)


def test_reference_scenario_matches_a_direct_calculation(report):
    train, pds, out = report
    ccf, lgd = out["ASSUMPTIONS"]["ccf_reference"], out["ASSUMPTIONS"]["lgd_reference"]
    bill, limit = train["BILL_AMT1"], train["LIMIT_BAL"]
    ead = np.maximum(bill, 0) + ccf * np.maximum(limit - bill, 0)
    assert out["reference"]["ead"] == pytest.approx(ead.sum())
    assert out["reference"]["el"] == pytest.approx((pds["lightgbm"] * ead * lgd).sum())
    assert out["reference"]["el_logistic"] == pytest.approx((pds["logistic"] * ead * lgd).sum())


def test_bands_and_grid_agree_with_the_reference(report):
    _, _, out = report
    reference = out["reference"]
    assert sum(b["el"] for b in out["bands"]) == pytest.approx(reference["el"])
    assert sum(b["n"] for b in out["bands"]) == out["n_accounts"]
    ccf, lgd = out["ASSUMPTIONS"]["ccf_reference"], out["ASSUMPTIONS"]["lgd_reference"]
    cell = [r for r in out["sensitivity"] if r["ccf"] == ccf and r["lgd"] == lgd]
    assert len(cell) == 1 and cell[0]["el"] == pytest.approx(reference["el"])
    by_band = out["exposure_check_by_band_reference_ccf"]
    total = [c for c in out["exposure_check"] if c["model"] == "lightgbm" and c["ccf"] == ccf][0]
    assert sum(c["observed"] for c in by_band) == pytest.approx(total["observed"])
