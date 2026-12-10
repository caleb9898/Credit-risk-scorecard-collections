"""Known-answer and edge-case tests for the additive explanations of Phase 9."""

import warnings

import numpy as np
import pandas as pd
import pytest
import shap

from creditrisk.data.split import load_train
from creditrisk.explain import contributions as ct
from creditrisk.features.engineering import build_features
from creditrisk.models.gbm import SEARCH_SPACE, GbmModel, load_frozen
from creditrisk.models.scorecard import score

STUMP = {
    "learning_rate": 0.1,
    "n_estimators": 1,
    "num_leaves": 2,
    "min_child_samples": 50,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 0.0,
}


@pytest.fixture(scope="module")
def stump():
    """One tree with a single split on the only feature, ``a``."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=2000)})
    y = (rng.uniform(size=2000) < np.where(X["a"] > 0, 0.6, 0.2)).astype(int)
    specs = {"a": {"dtype": "numerical", "monotonic_trend": None}}
    return GbmModel(specs, STUMP, seed=1).fit(X, y), X


def test_stump_contribution_is_output_minus_training_mean(stump):
    # With one feature every SHAP variant gives f(x) minus the average of f over the training rows
    # (each leaf weighted by the training rows that fell in it). This checks the base value and
    # the additivity against a hand computation, not what is specific to path-dependent TreeSHAP.
    model, X = stump
    contrib = model.contributions(X)
    raw = np.log(model.predict_pd(X) / (1 - model.predict_pd(X)))
    assert np.allclose(contrib["a"], raw - raw.mean(), atol=1e-9)
    assert np.allclose(contrib["base"], raw.mean(), atol=1e-9)


def test_frozen_model_contributions_add_up_to_its_output():
    model = load_frozen()
    X = build_features(load_train().iloc[:300])
    contrib = model.contributions(X)
    assert list(contrib.columns) == [*model.specs, "base"]
    pd_hat = model.predict_pd(X)
    assert np.allclose(contrib.sum(axis=1), np.log(pd_hat / (1 - pd_hat)), atol=1e-9)
    # The shap library gives the same numbers. It calls LightGBM's own routine, so this only checks
    # that both are called the same way.
    explainer = shap.TreeExplainer(model.booster_)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a notice about the output format
        values = explainer.shap_values(model._prepare(X))
    assert np.allclose(values, contrib[list(model.specs)].to_numpy(), atol=1e-12)


def test_gbm_params_cover_the_search_space():
    assert set(STUMP) == set(SEARCH_SPACE)


def test_by_family_sums_columns_and_keeps_the_total():
    contrib = pd.DataFrame({"x1": [1.0, -2.0], "x2": [0.5, 0.5], "z": [3.0, 0.0], "base": 1.0})
    out = ct.by_family(contrib, {"x1": "x", "x2": "x", "z": "z"})
    assert list(out.columns) == ["x", "z", "base"]
    assert out["x"].tolist() == [1.5, -1.5]
    assert np.allclose(out.sum(axis=1), contrib.sum(axis=1))


def test_by_family_refuses_a_feature_without_family():
    contrib = pd.DataFrame({"x1": [1.0], "base": [0.0]})
    with pytest.raises(KeyError, match="x1"):
        ct.by_family(contrib, {})


@pytest.fixture
def card():
    """A two-feature points table; ``f`` has a bin for missing values."""
    rows = [
        ("f", "(-inf, 1)", -np.inf, 1.0, False, 10.0, 10),
        ("f", "[1, inf)", 1.0, np.inf, False, 30.0, 30),
        ("f", "missing", np.nan, np.nan, True, 20.0, 20),
        ("g", "(-inf, 5)", -np.inf, 5.0, False, 50.0, 50),
        ("g", "[5, inf)", 5.0, np.inf, False, 40.0, 40),
    ]
    columns = ["feature", "bin", "lower", "upper", "is_missing", "points_exact", "points"]
    return pd.DataFrame(rows, columns=columns)


def test_shortfall_is_points_below_the_best_bin(card):
    X = pd.DataFrame({"f": [0.0, 2.0, np.nan], "g": [1.0, 9.0, 9.0]})
    short = ct.points_shortfall(card, X)
    assert short["f"].tolist() == [20, 0, 10]
    assert short["g"].tolist() == [0, 10, 10]


def test_reason_codes_order_ties_and_empty_reasons(card):
    X = pd.DataFrame({"f": [0.0, 2.0, np.nan, 2.0], "g": [9.0, 9.0, 9.0, 1.0]})
    reasons = ct.reason_codes(card, X, n=3)
    assert list(reasons.columns) == ["reason_1", "reason_2", "reason_3"]
    assert reasons.iloc[0].tolist() == ["f", "g", None]  # 20 before 10
    assert reasons.iloc[1].tolist() == ["g", None, None]  # f is at its best bin
    assert reasons.iloc[2].tolist() == ["f", "g", None]  # tie at 10: card order breaks it
    assert reasons.iloc[3].tolist() == [None, None, None]  # best bin everywhere


def test_shortfall_adds_up_to_the_gap_to_the_best_score(card):
    X = pd.DataFrame({"f": [0.0, 2.0, np.nan], "g": [1.0, 9.0, 9.0]})
    best = card.groupby("feature")["points"].max().sum()
    total = ct.points_shortfall(card, X).sum(axis=1)
    assert (total == best - score(card, X)).all()


def test_centred_points_have_zero_mean_on_the_reference(card):
    X = pd.DataFrame({"f": [0.0, 2.0, np.nan, 3.0], "g": [1.0, 9.0, 9.0, 2.0]})
    centred = ct.centred_points(card, X, reference=X)
    assert np.allclose(centred.mean(), 0)
    exact = score(card, X, "points_exact")
    assert np.allclose(centred.sum(axis=1), exact - exact.mean())


def test_reason_text_uses_the_missing_text_only_when_there_is_one():
    texts = {"f": {"text": "pago bajo", "missing": "sin estado de cuenta"}, "g": {"text": "límite"}}
    assert ct.reason_text("f", 0.1, texts) == "pago bajo"
    assert ct.reason_text("f", np.nan, texts) == "sin estado de cuenta"
    assert ct.reason_text("g", np.nan, texts) == "límite"


def test_rank_correlation_known_answers():
    assert ct.rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ct.rank_correlation([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_pick_examples_follows_the_declared_rules():
    pd_hat = pd.Series([0.1, 0.2, 0.25, 0.25, 0.5, 0.9], index=list("abcdef"))  # median 0.25
    risk_card = pd.Series([1, 2, 3, 4, 5, 0], index=list("abcdef"))  # f: riskiest for LightGBM only
    picked = ct.pick_examples(pd_hat, risk_card)
    assert picked["high_risk"] == "f"  # closest to the 95th percentile (0.8)
    assert picked["median"] == "c"  # c and d tie: the first one
    assert picked["disagreement"] == "f"
