"""Phase 6 report and challenger evaluation, run on training rows only.

The final evaluation is tested with ``load_test`` replaced by a slice of the training data, and
with temporary folders for the metrics and the frozen challenger, so the real test set, metrics
and artifacts are never touched.
"""

import json

import pytest

from creditrisk.data.split import load_train
from creditrisk.features.engineering import build_features
from creditrisk.models import final_evaluation as fe
from creditrisk.models import gbm
from creditrisk.models import gbm_report as gr
from creditrisk.models import report as rp
from creditrisk.models.pipeline import WoeLogitModel
from creditrisk.reporting import save_metrics
from creditrisk.validation.metrics import auc


@pytest.fixture(scope="module")
def train():
    return load_train()


@pytest.fixture(scope="module")
def small_report(train):
    return gr.gbm_train_report(train.iloc[:4000], n_configs=2, n_boot=20)


def test_gbm_report_structure(small_report):
    report, model, oof = small_report
    assert report["features"] == list(gbm.challenger_specs())
    assert "STATUS_SEP" not in report["features"] and "STATUS_AUG" not in report["features"]
    assert len(report["search"]) == 2
    assert report["best_params"] == {k: report["search"][0][k] for k in report["best_params"]}
    assert report["fingerprint"] == gbm.model_fingerprint(model)
    assert abs(sum(report["feature_importance"].values()) - 1) < 1e-9
    assert all(share == 0.0 for share in report["monotonicity_check"].values())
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
        (0.02, 0.001, 0.0, 1.0, True),  # exactly the minimum gain
        (0.019, 0.01, 0.0, 1.0, False),  # gain below 0.02
        (0.03, -0.001, 0.0, 1.0, False),  # interval below zero
        (0.03, 0.0, 0.0, 1.0, False),  # interval touching zero
        (0.03, 0.01, 0.1, 1.0, True),  # calibration-in-the-large at the limit
        (0.03, 0.01, -0.1, 1.0, True),
        (0.03, 0.01, 0.11, 1.0, False),  # PDs too low on average
        (0.03, 0.01, -0.11, 1.0, False),  # PDs too high on average
        (0.03, 0.01, 0.0, 0.8, True),  # slope at the limits
        (0.03, 0.01, 0.0, 1.2, True),
        (0.03, 0.01, 0.0, 0.79, False),  # PDs too extreme
        (0.03, 0.01, 0.0, 1.21, False),  # PDs too flat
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
    """Champion and challenger fitted once on part of train, with their reports."""
    fit_rows = train.iloc[:8000]
    logistic_report, models, _ = rp.train_report(fit_rows, n_boot=20)
    gbm_report, challenger, _ = gr.gbm_train_report(fit_rows, n_configs=2, n_boot=20)
    return fit_rows, logistic_report, models["champion"], gbm_report, challenger


@pytest.fixture
def frozen_setup(train, fitted, tmp_path, monkeypatch):
    """Frozen challenger and reports in temporary folders, and a slice of train as the test set."""
    fit_rows, logistic_report, champion, gbm_report, challenger = fitted
    stand_in = train.iloc[8000:11000]
    monkeypatch.setattr(fe, "load_train", lambda: fit_rows)
    monkeypatch.setattr(fe, "load_test", lambda: stand_in)
    metrics_dir, frozen_dir = tmp_path / "metrics", tmp_path / "frozen"
    report = {**gbm_report, "frozen": gbm.freeze(challenger, frozen_dir)}
    save_metrics(fe.CV_METRICS, logistic_report, "abc", metrics_dir=metrics_dir)
    save_metrics(fe.GBM_CV_METRICS, report, "abc", metrics_dir=metrics_dir)
    return challenger, champion, stand_in, metrics_dir, frozen_dir


def _evaluate(champion, metrics_dir, frozen_dir):
    return fe.evaluate_challenger_on_test(
        champion, n_boot=20, metrics_dir=metrics_dir, frozen_dir=frozen_dir
    )


def test_challenger_evaluation_saves_and_compares(frozen_setup):
    challenger, champion, stand_in, metrics_dir, frozen_dir = frozen_setup
    out = _evaluate(champion, metrics_dir, frozen_dir)
    assert out["n_test_rows"] == 3000
    n_without = 3000 - out["n_test_rows_with_twin_in_train"]
    assert out["challenger"]["without_twins"]["n_rows"] == n_without
    # The paired difference is exactly the difference of the two AUCs on the same rows.
    X, y = build_features(stand_in), stand_in["DEFAULT"]
    expected = auc(y, challenger.predict_pd(X)) - auc(y, champion.predict_pd(X))
    diff = out["difference_challenger_minus_champion"]["all_rows"]["auc"]["estimate"]
    assert diff == pytest.approx(expected)
    assert out["decision"]["replaces_champion"] in (True, False)
    assert out["champion_matches_phase5"] is None  # no Phase 5 file in this temporary folder
    saved = json.loads((metrics_dir / "pd_gbm_test.json").read_text(encoding="utf-8"))
    assert saved["metrics"]["frozen_fingerprint"] == gbm.model_fingerprint(challenger)
    # Same frozen model again: allowed, it reproduces the same evaluation.
    assert _evaluate(champion, metrics_dir, frozen_dir) == out


def test_challenger_evaluation_refuses_another_frozen_file(frozen_setup):
    challenger, champion, stand_in, metrics_dir, frozen_dir = frozen_setup
    other = gbm.GbmModel(challenger.specs, challenger.params, seed=challenger.seed + 1).fit(
        build_features(stand_in), stand_in["DEFAULT"]
    )
    gbm.save_frozen(other, frozen_dir)  # someone overwrote the frozen trees
    with pytest.raises(ValueError, match="not the frozen model"):
        _evaluate(champion, metrics_dir, frozen_dir)


def test_challenger_evaluation_refuses_a_champion_that_is_not_frozen(frozen_setup):
    _, champion, stand_in, metrics_dir, frozen_dir = frozen_setup
    other = WoeLogitModel(champion.specs).fit(build_features(stand_in), stand_in["DEFAULT"])
    with pytest.raises(ValueError, match="champion is not the frozen"):
        _evaluate(other, metrics_dir, frozen_dir)


def test_challenger_evaluation_refuses_a_second_version(frozen_setup):
    challenger, champion, stand_in, metrics_dir, frozen_dir = frozen_setup
    _evaluate(champion, metrics_dir, frozen_dir)
    other = gbm.GbmModel(challenger.specs, challenger.params, seed=challenger.seed + 1).fit(
        build_features(stand_in), stand_in["DEFAULT"]
    )
    gbm.save_frozen(other, frozen_dir)
    cv_path = metrics_dir / "pd_gbm_cv.json"
    cv = json.loads(cv_path.read_text(encoding="utf-8"))
    cv["metrics"]["frozen"]["frozen_fingerprint"] = gbm.model_fingerprint(other)
    cv_path.write_text(json.dumps(cv), encoding="utf-8")  # pretend the search was redone
    with pytest.raises(ValueError, match="already evaluated"):
        _evaluate(champion, metrics_dir, frozen_dir)
