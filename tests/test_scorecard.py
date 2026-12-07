import numpy as np
import pandas as pd
import pytest

from creditrisk.models import scorecard as sc
from creditrisk.models.pipeline import WoeLogitModel

SCALING = sc.Scaling(base_score=600, base_odds=4, pdo=50)
SPECS = {
    "x": {"dtype": "numerical", "monotonic_trend": "ascending"},
    "z": {"dtype": "numerical", "monotonic_trend": "descending"},
}


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=6000), "z": rng.uniform(size=6000)})
    logit = -1.2 + X["x"] - 1.5 * X["z"]
    y = pd.Series((rng.random(6000) < 1 / (1 + np.exp(-logit))).astype(int))
    X.loc[:499, "z"] = np.nan  # a group with nothing recorded, as in the payment ratios
    model = WoeLogitModel(SPECS).fit(X, y)
    assert set(model.features_) == {"x", "z"}
    return X, y, model, sc.points_table(model, SCALING)


# --- scale --------------------------------------------------------------------------------------


def test_base_score_is_the_score_at_the_base_odds():
    assert SCALING.score_from_pd(0.2) == pytest.approx(600)  # odds 4:1


def test_pdo_points_double_the_odds():
    pd_650 = SCALING.pd_from_score(650)
    assert (1 - pd_650) / pd_650 == pytest.approx(8)
    pd_550 = SCALING.pd_from_score(550)
    assert (1 - pd_550) / pd_550 == pytest.approx(2)


def test_score_and_pd_are_inverse():
    p = np.array([0.01, 0.22, 0.5, 0.9])
    assert np.allclose(SCALING.pd_from_score(SCALING.score_from_pd(p)), p)


# --- points -------------------------------------------------------------------------------------


def test_exact_points_reproduce_the_model_pd(fitted):
    X, _, model, table = fitted
    implied = SCALING.pd_from_score(sc.score(table, X, "points_exact"))
    assert np.allclose(implied, model.predict_pd(X), rtol=0, atol=1e-12)


def test_integer_points_stay_within_the_rounding_bound(fitted):
    X, _, model, table = fitted
    assert pd.api.types.is_integer_dtype(table["points"])
    gap = (sc.score(table, X) - sc.score(table, X, "points_exact")).abs()
    assert gap.max() <= 0.5 * len(model.features_) + 1e-9


def test_riskier_bins_get_fewer_points(fitted):
    table = fitted[3]
    for _, bins in table.groupby("feature"):
        ordered = bins.sort_values("default_rate_train")
        assert ordered["points_exact"].is_monotonic_decreasing


def test_a_value_on_an_edge_belongs_to_the_upper_bin(fitted):
    table = fitted[3]
    bins = table[(table["feature"] == "x") & ~table["is_missing"]]
    edge = bins["lower"].iloc[1]
    X = pd.DataFrame({"x": [edge, np.nextafter(edge, -np.inf)], "z": [0.5, 0.5]})
    assert sc.points_by_feature(table, X)["x"].tolist() == bins["points"].iloc[[1, 0]].tolist()


def test_missing_values_need_their_own_bin(fitted):
    table = fitted[3]
    X = pd.DataFrame({"x": [0.0], "z": [np.nan]})
    missing = table.loc[(table["feature"] == "z") & table["is_missing"], "points"].iloc[0]
    assert sc.points_by_feature(table, X)["z"].iloc[0] == missing
    with pytest.raises(ValueError, match="x: missing"):
        sc.score(table, pd.DataFrame({"x": [np.nan], "z": [0.5]}))


def test_saved_scorecard_gives_identical_scores(fitted, tmp_path):
    X, _, _, table = fitted
    sc.save_scorecard(table, SCALING, [550, 600], tmp_path)
    loaded, scaling, edges = sc.load_scorecard(tmp_path)
    assert scaling == SCALING and edges == [550, 600]
    for column in ("points", "points_exact"):
        assert sc.score(loaded, X, column).equals(sc.score(table, X, column))


def test_same_card_notices_any_change(fitted):
    table = fitted[3]
    card = sc.card_identity(table, SCALING, [550, 600])
    assert sc.same_card(card, sc.card_identity(table.copy(), SCALING, [550, 600]))
    assert not sc.same_card(card, sc.card_identity(table, SCALING, [550, 601]))
    assert not sc.same_card(card, sc.card_identity(table, sc.Scaling(600, 4, 20), [550, 600]))
    for column in ("lower", "points", "points_exact"):
        changed = table.copy()
        changed.loc[1, column] += 1
        assert not sc.same_card(card, sc.card_identity(changed, SCALING, [550, 600])), column


# --- bands --------------------------------------------------------------------------------------


def test_assign_band_puts_an_edge_in_the_band_above():
    assert sc.assign_band([499, 500, 599, 600], [500, 600]).tolist() == [1, 2, 2, 3]


def _scores(rates, n=1000):
    """``n`` accounts at each score 100, 200, ... with the given default rates."""
    scores = np.repeat(100 * np.arange(1, len(rates) + 1), n)
    y = np.concatenate([np.r_[np.ones(int(r * n)), np.zeros(n - int(r * n))] for r in rates])
    return scores, y


def test_make_bands_keeps_bands_that_are_already_ordered():
    scores, y = _scores([0.5, 0.3, 0.2, 0.1])
    edges = sc.make_bands(scores, y, n_initial=4, min_share=0.05, max_p=0.05)
    assert sc.band_table(scores, y, edges, SCALING)["default_rate"].tolist() == [0.5, 0.3, 0.2, 0.1]


def test_make_bands_merges_an_inversion():
    scores, y = _scores([0.5, 0.2, 0.3, 0.1])
    edges = sc.make_bands(scores, y, n_initial=4, min_share=0.05, max_p=0.05)
    table = sc.band_table(scores, y, edges, SCALING)
    assert table["default_rate"].tolist() == [0.5, 0.25, 0.1]
    assert table["n"].tolist() == [1000, 2000, 1000]
    assert sc.rates_fall(table)


def test_make_bands_merges_neighbours_that_cannot_be_told_apart():
    scores, y = _scores([0.5, 0.21, 0.2, 0.1])  # 21% vs 20% with 1,000 accounts each: p = 0.58
    edges = sc.make_bands(scores, y, n_initial=4, min_share=0.05, max_p=0.05)
    assert sc.band_table(scores, y, edges, SCALING)["n"].tolist() == [1000, 2000, 1000]
    assert len(sc.make_bands(scores, y, n_initial=4, min_share=0.05, max_p=1.0)) == 3


def test_neighbour_p_value_known_answer():
    # 30/100 vs 20/100: pooled rate 0.25, z = 0.1 / sqrt(0.25 * 0.75 * 2 / 100) = 1.633, p = 0.1025
    assert sc.neighbour_p_values([100, 100], [30, 20])[0] == pytest.approx(0.1025, abs=1e-4)


def test_make_bands_respects_the_minimum_share():
    scores, y = _scores([0.5, 0.3, 0.2, 0.1])
    edges = sc.make_bands(scores, y, n_initial=4, min_share=0.4, max_p=0.05)
    assert (sc.band_table(scores, y, edges, SCALING)["share"] >= 0.4).all()


def test_make_bands_gives_one_band_when_the_score_is_useless():
    scores, y = _scores([0.1, 0.2, 0.3, 0.4])
    assert sc.make_bands(scores, y, n_initial=4, min_share=0.05, max_p=0.05) == []


def test_rates_fall_cannot_be_confirmed_with_an_empty_band():
    scores, y = _scores([0.5, 0.2])
    assert not sc.rates_fall(sc.band_table(scores, y, [150, 160], SCALING))


def test_rates_fall_detects_an_inversion():
    scores, y = _scores([0.5, 0.2, 0.3])
    assert not sc.rates_fall(sc.band_table(scores, y, [150, 250], SCALING))
