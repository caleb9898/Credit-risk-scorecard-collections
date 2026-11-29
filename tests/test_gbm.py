import numpy as np
import pandas as pd
import pytest

from creditrisk.models import gbm

SPECS = {
    "up": {"dtype": "numerical", "monotonic_trend": "ascending"},
    "down": {"dtype": "numerical", "monotonic_trend": "descending"},
    "free": {"dtype": "numerical", "monotonic_trend": None},
    "cat": {"dtype": "categorical", "monotonic_trend": None},
}
SMALL = {
    "learning_rate": 0.1,
    "n_estimators": 50,
    "num_leaves": 8,
    "min_child_samples": 50,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 0.0,
}


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "up": rng.normal(size=n),
            "down": rng.normal(size=n),
            "free": rng.normal(size=n),
            "cat": rng.choice(["-1", "0", "2"], size=n),
        },
        index=np.arange(n) * 2,  # non-contiguous, like the training rows
    )
    X.loc[X.index[:100], "down"] = np.nan  # LightGBM handles missing values itself
    logit = -1.2 + 0.8 * X["up"] - 0.8 * X["down"].fillna(0) + np.where(X["cat"] == "2", 1.0, 0)
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), index=X.index)
    return X, y


def _folds(n, k=3, repeats=2):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(repeats):
        order = rng.permutation(n)
        for part in np.array_split(order, k):
            out.append((np.setdiff1d(np.arange(n), part), np.sort(part)))
    return out


def test_monotone_constraints_follow_the_declared_directions():
    assert gbm.monotone_constraints(SPECS) == [1, -1, 0, 0]


def test_predictions_do_not_depend_on_which_rows_are_scored_together():
    # Categories are coded as seen when fitting, so a subset with one category gets the same PD.
    X, y = _data()
    model = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X, y)
    subset = X[X["cat"] == "2"].iloc[:5]
    assert np.allclose(model.predict_pd(subset), model.predict_pd(X).loc[subset.index])
    unseen = model.predict_pd(subset.assign(cat="9"))
    assert unseen.notna().all()


def test_model_predicts_probabilities_and_is_deterministic():
    X, y = _data()
    first = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X, y)
    second = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X, y)
    p = first.predict_pd(X)
    assert list(p.index) == list(X.index)
    assert ((p > 0) & (p < 1)).all()
    assert gbm.model_fingerprint(first) == gbm.model_fingerprint(second)
    assert len(gbm.model_fingerprint(first)) == 64


def test_model_respects_the_monotone_constraints():
    X, y = _data()
    model = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X, y)
    grid = np.linspace(-3, 3, 41)
    base = X.iloc[[0] * len(grid)].copy()
    rising = model.predict_pd(base.assign(up=grid)).to_numpy()
    falling = model.predict_pd(base.assign(down=grid)).to_numpy()
    assert (np.diff(rising) >= 0).all()
    assert (np.diff(falling) <= 0).all()


def test_sample_configs_are_reproducible_distinct_and_inside_the_space():
    configs = gbm.sample_configs(10, seed=3)
    assert configs == gbm.sample_configs(10, seed=3)
    assert configs != gbm.sample_configs(10, seed=4)
    assert len({tuple(sorted(c.items())) for c in configs}) == 10
    for config in configs:
        assert set(config) == set(gbm.SEARCH_SPACE)
        for name, value in config.items():
            assert value in gbm.SEARCH_SPACE[name]


def test_cross_validation_predicts_every_row_once_per_repeat():
    X, y = _data()
    folds = _folds(len(X))
    cv = gbm.cross_validate_gbm(SPECS, SMALL, X, y, folds, n_folds=3, seed=1)
    assert list(cv["oof"].columns) == [1, 2]
    assert cv["oof"].notna().all().all()
    assert len(cv["fold_auc"]) == 6


def test_out_of_fold_predictions_land_on_the_right_rows():
    X, y = _data()
    folds = _folds(len(X), repeats=1)
    cv = gbm.cross_validate_gbm(SPECS, SMALL, X, y, folds, n_folds=3, seed=1)
    fit_rows, valid_rows = folds[1]
    model = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X.iloc[fit_rows], y.iloc[fit_rows])
    expected = model.predict_pd(X.iloc[valid_rows])
    assert np.allclose(cv["oof"].loc[expected.index, 1], expected)


def test_search_ranks_configurations_by_mean_fold_auc():
    X, y = _data(n=1500)
    folds = _folds(len(X), repeats=1)
    configs = [SMALL, {**SMALL, "n_estimators": 100, "num_leaves": 4}]
    table = gbm.search(SPECS, configs, X, y, folds, n_folds=3, seed=1)
    assert len(table) == 2
    assert table["mean_fold_auc"].is_monotonic_decreasing
    assert set(gbm.SEARCH_SPACE) <= set(table.columns)


def test_model_rejects_unknown_or_missing_settings():
    with pytest.raises(ValueError, match="settings"):
        gbm.GbmModel(SPECS, {**SMALL, "unknown": 1}, seed=1)
    with pytest.raises(ValueError, match="settings"):
        gbm.GbmModel(SPECS, {k: v for k, v in SMALL.items() if k != "num_leaves"}, seed=1)
