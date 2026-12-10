"""The Phase 8 report must add up: account, band, grid and reference figures agree."""

import numpy as np
import pandas as pd
import pytest

from creditrisk.data.split import load_train
from creditrisk.loss.expected_loss import ead_proxy, expected_loss
from creditrisk.loss.report import crossover_ccf, loss_report, out_of_fold_pds
from creditrisk.reporting import load_metrics
from creditrisk.validation.metrics import auc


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
    total = [c for c in out["exposure_check"] if c["model"] == "lightgbm" and c["ccf"] == ccf][0]
    for groups in out["exposure_check_reference_ccf"].values():
        assert sum(c["observed"] for c in groups) == pytest.approx(total["observed"])


def test_crossover_ccf_gives_equal_losses():
    pds, band = pd.Series([0.6, 0.1]), pd.Series([1, 6])
    bill, limit = pd.Series([1000.0, 2000.0]), pd.Series([1000.0, 20_000.0])
    el = {c: expected_loss(pds, ead_proxy(bill, limit, c), 0.5).groupby(band).sum() for c in (0, 1)}
    # 0.6 * 1000 = 0.1 * (2000 + ccf * 18000)  ->  ccf = 4000 / 18000
    assert crossover_ccf(el[0], el[1], 1, 6) == pytest.approx(4000 / 18_000)
    assert crossover_ccf(el[0], el[0], 1, 6) is None


def test_pds_are_the_out_of_fold_predictions_of_the_frozen_settings():
    train = load_train()
    pds = out_of_fold_pds(train)
    assert pds.index.equals(train.index) and pds.notna().all().all()
    # In-sample PDs would give a clearly higher AUC. The tolerance allows for other platforms.
    saved = {
        "lightgbm": load_metrics("pd_gbm_cv")["cv"]["repeat_1"],
        "logistic": load_metrics("pd_logistic_cv")["models"]["champion"]["cv"]["repeat_1"],
    }
    for model, metrics in saved.items():
        expected = metrics["auc"]["estimate"]
        assert auc(train["DEFAULT"], pds[model]) == pytest.approx(expected, abs=0.001)
