"""The Phase 12 report must be consistent with its own settings and never use the test set."""

import inspect

import numpy as np
import pandas as pd
import pytest

from creditrisk.data.split import load_train
from creditrisk.fairness import report as fairness


@pytest.fixture(scope="module")
def out():
    train = load_train()
    rng = np.random.default_rng(0)  # made-up PDs: only the bookkeeping is checked here
    pds = pd.DataFrame(
        rng.uniform(0.05, 0.6, (len(train), 2)), train.index, ["lightgbm", "logistic"]
    )
    return fairness.fairness_report(train, pds, n_boot=5)


def test_groups_cover_every_account(out):
    for attribute, sizes in out["group_sizes"].items():
        assert sum(sizes.values()) == out["n_accounts"], attribute
    for model in ("lightgbm", "logistic"):
        for attribute, rows in out["models"][model]["groups"].items():
            assert sum(r["n"] for r in rows) == out["n_accounts"], attribute


def test_main_operating_point_flags_the_configured_share(out):
    share = out["settings"]["main_flag_share"]
    for model in ("lightgbm", "logistic"):
        assert out["models"][model]["overall"]["flag_rate"] == pytest.approx(share, abs=0.001)


def test_made_up_pds_cannot_tell_groups_apart(out):
    for model in ("lightgbm", "logistic"):
        for rows in out["models"][model]["groups"].values():
            for r in rows:
                if r["n"] > 1000:
                    assert r["auc"] == pytest.approx(0.5, abs=0.06)


def test_calibration_tests_are_adjusted_for_every_group_of_a_model(out):
    for model in ("lightgbm", "logistic"):
        rows = [r for rows in out["models"][model]["groups"].values() for r in rows]
        assert len(rows) == 13
        for r in rows:
            assert r["calibration_p"] <= r["calibration_p_holm"] <= 1


def test_proxy_checks_one_group_of_a_binary_attribute(out):
    assert list(out["proxy_auc"]["SEX"]) == ["female"]
    assert len(out["proxy_auc"]["EDUCATION"]) == 4
    assert sum(out["age_decade_sizes"].values()) == out["n_accounts"]


def test_the_report_does_not_touch_the_test_set():
    source = inspect.getsource(fairness)
    assert "load_test" not in source and "final_evaluation" not in source
