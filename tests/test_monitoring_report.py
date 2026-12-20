"""The Phase 11 reports must be consistent, and the test-set check must not read the outcome."""

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from creditrisk.data.split import load_train
from creditrisk.models import final_evaluation
from creditrisk.monitoring.report import stability_report, stress_report


@pytest.fixture(scope="module")
def train_and_pds():
    train = load_train()
    rng = np.random.default_rng(0)  # made-up PDs: only the arithmetic is checked here
    pds = pd.DataFrame(
        rng.uniform(0.05, 0.6, (len(train), 2)), train.index, ["lightgbm", "logistic"]
    )
    return train, pds


@pytest.fixture(scope="module")
def stability(train_and_pds):
    return stability_report(*train_and_pds, n_boot=20)


def test_development_scenario_is_stable_and_calibrated_to_itself(stability):
    dev = stability["scenarios"][0]
    assert dev["scenario"] == "development"
    assert dev["lightgbm"]["psi_pd"] == pytest.approx(0)
    assert dev["psi_band"] == pytest.approx(0)
    assert dev["lightgbm"]["auc"] == pytest.approx(stability["development_auc"]["lightgbm"])


def test_mix_scenarios_reach_their_segment_share(stability):
    multipliers = stability["scenario_settings"]["mix"]
    for row in stability["scenarios"]:
        if row["kind"] == "mix":
            m = multipliers[row["scenario"].removeprefix("mix_")]
            share = row["segment_share"]
            assert share["after"] == pytest.approx(min(1, m * share["before"]), abs=1e-4)


def test_outcome_scenarios_leave_the_features_and_pds_unchanged(stability):
    for row in stability["scenarios"]:
        if row["kind"].startswith("outcome"):
            assert row["lightgbm"]["psi_pd"] == pytest.approx(0)
            assert row["csi_top"][0]["csi"] == pytest.approx(0)
            assert (
                row["lightgbm"]["default_rate"]
                > stability["scenarios"][0]["lightgbm"]["default_rate"]
            )
        if row["kind"] == "outcome_at_random":
            assert row["segment_default_rate"]["after"] > row["segment_default_rate"]["before"]


def test_every_scenario_has_an_auc_interval_and_flags_for_both_models(stability):
    kinds = {row["kind"] for row in stability["scenarios"]}
    assert kinds == {"none", "mix", "outcome_by_risk", "outcome_at_random"}
    for row in stability["scenarios"]:
        for model in ("lightgbm", "logistic"):
            lower, upper = row[model]["auc_ci"]
            assert lower <= row[model]["auc"] <= upper
            assert set(row[model]["flags"]) == {"psi_score", "csi_max", "auc", "calibration"}


def test_stress_hits_the_target_means_and_migration_adds_up(train_and_pds):
    train, pds = train_and_pds
    out = stress_report(train, pds)
    for row in out["scenarios"]:
        for model in ("lightgbm", "logistic"):
            target = row["multiplier"] * pds[model].mean()
            assert row[model]["mean_pd"] == pytest.approx(target, rel=1e-8)
        assert np.array(row["migration"]).sum() == out["n_accounts"]
        assert sum(row["share_by_band"]) == pytest.approx(1)
        assert sum(b["el"] for b in row["bands"]) == pytest.approx(row["lightgbm"]["el_reference"])
    assert out["scenarios"][0]["lightgbm"]["el_reference_vs_base"] == pytest.approx(1)
    ranges = out["band_pd_range"]
    assert ranges[0]["pd_high"] == 1.0 and ranges[-1]["pd_low"] == 0.0
    for riskier, safer in zip(ranges[:-1], ranges[1:], strict=True):  # band 1 is the riskiest
        assert riskier["pd_low"] == pytest.approx(safer["pd_high"])
        assert safer["pd_low"] < safer["pd_high"]


def test_stability_on_test_never_reads_the_outcome():
    source = inspect.getsource(final_evaluation.stability_on_test)
    # The only mention of the outcome column is where it is dropped.
    assert source.count("TARGET") == 1 and "drop(columns=TARGET)" in source


def test_stability_on_test_refuses_other_models(tmp_path):
    out = final_evaluation.stability_on_test(metrics_dir=tmp_path)
    assert out["psi"]["pd_lightgbm"] < 0.1  # random split
    saved = json.loads((tmp_path / "stability_test.json").read_text(encoding="utf-8"))
    saved["metrics"]["gbm_fingerprint"] = "another model"
    (tmp_path / "stability_test.json").write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError):
        final_evaluation.stability_on_test(metrics_dir=tmp_path)
