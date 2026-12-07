"""Phase 7 report on train, and the test confirmation with a slice of train as the test set."""

import numpy as np
import pytest

from creditrisk.data.split import has_twin_in, load_train
from creditrisk.features.engineering import build_features
from creditrisk.models import final_evaluation as fe
from creditrisk.models import scorecard as sc
from creditrisk.models import scorecard_report as sr
from creditrisk.reporting import save_metrics
from creditrisk.validation.metrics import auc


@pytest.fixture(scope="module")
def built():
    train = load_train()
    model = sr.frozen_champion(train)
    return train, model, *sr.scorecard_report(train, model)


def test_exact_points_reproduce_the_frozen_champion_on_all_of_train(built):
    train, model, report, table, _ = built
    implied = sc.project_scaling().pd_from_score(
        sc.score(table, build_features(train), "points_exact")
    )
    assert np.allclose(implied, model.predict_pd(build_features(train)), rtol=0, atol=1e-12)
    assert report["equivalence"]["max_abs_pd_gap_exact_points"] < 1e-12
    gap = report["equivalence"]
    assert gap["max_abs_score_gap"] <= gap["score_gap_bound"]


def test_bands_are_ordered_and_large_enough(built):
    _, _, report, _, edges = built
    assert report["bands_oof_ordered"]
    assert all(b["share"] >= report["settings"]["min_band_share"] for b in report["bands_oof"])
    assert len(report["bands_oof"]) == len(edges) + 1
    assert max(report["bands_oof_neighbour_p_values"]) <= report["settings"]["max_band_p_value"]


def test_a_different_model_is_refused():
    with pytest.raises(ValueError, match="not the frozen model"):
        sr.frozen_champion(load_train().iloc[:12000])


def test_committed_scorecard_is_the_one_the_code_builds(built):
    _, _, report, _, _ = built
    assert sc.same_card(sc.card_identity(*sc.load_scorecard()), report["card"])


def _save_phase5(folder, value):
    phase5 = {"models": {"champion": {"all_rows": {"auc": {"estimate": value}}}}}
    save_metrics(fe.TEST_METRICS, phase5, "abc", metrics_dir=folder)


@pytest.fixture
def stand_in(built, tmp_path, monkeypatch):
    """A slice of train as the test set, and temporary metrics and artifacts folders."""
    train, model, report, table, edges = built
    rows = train.iloc[:3000]
    monkeypatch.setattr(fe, "load_train", lambda: train.iloc[3000:])
    monkeypatch.setattr(fe, "load_test", lambda: rows)
    sc.save_scorecard(table, sc.project_scaling(), edges, tmp_path)
    save_metrics(fe.SCORECARD_METRICS, report, "abc", metrics_dir=tmp_path)
    _save_phase5(tmp_path, auc(rows["DEFAULT"], model.predict_pd(build_features(rows))))
    return train, rows, table, edges, report, tmp_path


def test_confirmation_matches_a_direct_calculation_and_can_be_repeated(stand_in):
    train, rows, table, edges, _, folder = stand_in
    out = fe.confirm_scorecard_on_test(folder, folder)
    first = sc.score(table, build_features(rows)) < edges[0]
    band = out["all_rows"]["bands"][0]
    assert band["n"] == first.sum()
    assert band["default_rate"] == rows["DEFAULT"][first].mean()
    assert sum(b["n"] for b in out["all_rows"]["bands"]) == 3000
    n_twins = int(has_twin_in(rows, train.iloc[3000:]).sum())
    assert n_twins > 0
    assert sum(b["n"] for b in out["without_twins"]["bands"]) == 3000 - n_twins
    assert fe.confirm_scorecard_on_test(folder, folder) == out


def test_confirmation_refuses_a_card_that_does_not_reproduce_phase_5(stand_in):
    folder = stand_in[-1]
    _save_phase5(folder, 0.5)
    with pytest.raises(ValueError, match="Phase 5"):
        fe.confirm_scorecard_on_test(folder, folder)


@pytest.mark.parametrize("change", ["edges", "scale", "bin limit"])
def test_confirmation_refuses_a_scorecard_changed_after_freezing(stand_in, change):
    _, _, table, edges, _, folder = stand_in
    table, scaling = table.copy(), sc.project_scaling()
    if change == "edges":
        edges = edges[:-1]
    elif change == "scale":
        scaling = sc.Scaling(600, 4, 20)
    else:
        table.loc[table["lower"] == 25000, "lower"] = 35000.0
    sc.save_scorecard(table, scaling, edges, folder)
    with pytest.raises(ValueError, match="not the one"):
        fe.confirm_scorecard_on_test(folder, folder)


def test_confirmation_refuses_a_second_scorecard(stand_in):
    _, _, table, edges, report, folder = stand_in
    fe.confirm_scorecard_on_test(folder, folder)
    sc.save_scorecard(table, sc.project_scaling(), edges[:-1], folder)
    changed = {**report, "card": sc.card_identity(table, sc.project_scaling(), edges[:-1])}
    save_metrics(fe.SCORECARD_METRICS, changed, "abc", metrics_dir=folder)
    with pytest.raises(ValueError, match="already used"):
        fe.confirm_scorecard_on_test(folder, folder)
