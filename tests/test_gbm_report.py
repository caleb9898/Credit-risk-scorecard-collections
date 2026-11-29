"""Phase 6 report and challenger evaluation, run on training rows only.

The final evaluation is tested with ``load_test`` replaced by a slice of the training data and
with a temporary metrics folder, so the real test set and the real metrics are never touched.
"""

import json

import pytest

from creditrisk.data.split import load_train
from creditrisk.features.engineering import build_features
from creditrisk.features.selection import champion_specs
from creditrisk.models import final_evaluation as fe
from creditrisk.models import gbm_report as gr
from creditrisk.models import report as rp
from creditrisk.models.gbm import GbmModel, model_fingerprint
from creditrisk.reporting import save_metrics


@pytest.fixture(scope="module")
def train():
    return load_train()


@pytest.fixture(scope="module")
def small_report(train):
    return gr.gbm_train_report(train.iloc[:4000], n_configs=2, n_boot=20)


def test_gbm_report_structure(small_report):
    report, model, oof = small_report
    assert report["features"] == list(champion_specs())
    assert "STATUS_SEP" not in report["features"]
    assert len(report["search"]) == 2
    assert report["best_params"] == {
        k: report["search"][0][k] for k in report["best_params"]
    }  # the best row of the search is the one used
    assert report["fingerprint"] == model_fingerprint(model)
    assert abs(sum(report["feature_importance"].values()) - 1) < 1e-9
    assert len(oof) == 4000 and oof.notna().all()
    diff = report["cv"]["difference_challenger_minus_champion"]["auc"]
    assert diff["low"] <= diff["estimate"] <= diff["high"]


def test_gbm_report_is_reproducible(train, small_report):
    report, _, _ = small_report
    again, _, _ = gr.gbm_train_report(train.iloc[:4000], n_configs=2, n_boot=20)
    assert again["fingerprint"] == report["fingerprint"]
    assert again["best_params"] == report["best_params"]


@pytest.mark.parametrize(
    ("gain", "low", "citl", "slope", "expected"),
    [
        (0.03, 0.01, 0.0, 1.0, True),
        (0.019, 0.01, 0.0, 1.0, False),  # gain below 0.02
        (0.03, -0.001, 0.0, 1.0, False),  # interval touches zero
        (0.03, 0.01, 0.2, 1.0, False),  # PDs too low on average
        (0.03, 0.01, 0.0, 1.3, False),  # PDs too flat
    ],
)
def test_champion_rule(gain, low, citl, slope, expected):
    decision = fe.challenger_replaces_champion(
        {"estimate": gain, "low": low, "high": gain + 0.01},
        {"calibration_in_the_large": citl, "calibration_slope": slope},
    )
    assert decision["replaces_champion"] is expected


@pytest.fixture(scope="module")
def fitted(train):
    """Champion and challenger fitted once on part of train, with their frozen reports."""
    fit_rows = train.iloc[:8000]
    logistic_report, models, _ = rp.train_report(fit_rows, n_boot=20)
    gbm_report, challenger, _ = gr.gbm_train_report(fit_rows, n_configs=2, n_boot=20)
    return fit_rows, logistic_report, models["champion"], gbm_report, challenger


@pytest.fixture
def frozen_setup(train, fitted, tmp_path, monkeypatch):
    """Frozen reports in a temporary folder, and a slice of train standing in for the test set."""
    fit_rows, logistic_report, champion, gbm_report, challenger = fitted
    stand_in = train.iloc[8000:11000]
    monkeypatch.setattr(fe, "load_train", lambda: fit_rows)
    monkeypatch.setattr(fe, "load_test", lambda: stand_in)
    save_metrics(fe.CV_METRICS, logistic_report, "abc", metrics_dir=tmp_path)
    save_metrics(fe.GBM_CV_METRICS, gbm_report, "abc", metrics_dir=tmp_path)
    return challenger, champion, stand_in, tmp_path


def test_challenger_evaluation_saves_and_compares(frozen_setup):
    challenger, champion, stand_in, folder = frozen_setup
    out = fe.evaluate_challenger_on_test(challenger, champion, n_boot=20, metrics_dir=folder)
    assert out["n_test_rows"] == 3000
    assert (
        out["challenger"]["without_twins"]["n_rows"] == 3000 - out["n_test_rows_with_twin_in_train"]
    )
    assert set(out["difference_challenger_minus_champion"]["all_rows"]) == {"auc", "ks"}
    assert isinstance(out["decision"]["replaces_champion"], bool)
    saved = json.loads((folder / "pd_gbm_test.json").read_text(encoding="utf-8"))
    assert saved["metrics"]["frozen_fingerprint"] == model_fingerprint(challenger)
    # Same frozen model again: allowed, it reproduces the same evaluation.
    again = fe.evaluate_challenger_on_test(challenger, champion, n_boot=20, metrics_dir=folder)
    assert again == out


def test_challenger_evaluation_refuses_a_model_that_is_not_frozen(frozen_setup):
    challenger, champion, stand_in, folder = frozen_setup
    other = GbmModel(challenger.specs, challenger.params, seed=challenger.seed + 1).fit(
        build_features(stand_in), stand_in["DEFAULT"]
    )
    with pytest.raises(ValueError, match="not the frozen model"):
        fe.evaluate_challenger_on_test(other, champion, n_boot=20, metrics_dir=folder)


def test_challenger_evaluation_refuses_a_second_version(frozen_setup):
    challenger, champion, stand_in, folder = frozen_setup
    fe.evaluate_challenger_on_test(challenger, champion, n_boot=20, metrics_dir=folder)
    other = GbmModel(challenger.specs, challenger.params, seed=challenger.seed + 1).fit(
        build_features(stand_in), stand_in["DEFAULT"]
    )
    cv_path = folder / "pd_gbm_cv.json"
    cv = json.loads(cv_path.read_text(encoding="utf-8"))
    cv["metrics"]["fingerprint"] = model_fingerprint(other)  # pretend the search was redone
    cv_path.write_text(json.dumps(cv), encoding="utf-8")
    with pytest.raises(ValueError, match="already evaluated"):
        fe.evaluate_challenger_on_test(other, champion, n_boot=20, metrics_dir=folder)
