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


def test_challenger_features_leave_out_status_aug():
    specs = gbm.challenger_specs()
    assert "STATUS_AUG" not in specs
    assert "STATUS_SEP" not in specs and "AGE" not in specs and "EDUCATION" not in specs
    assert "MONTHS_SINCE_DELAY" in specs


def test_no_delay_is_coded_beyond_the_history_window():
    # MONTHS_SINCE_DELAY is missing when there was no delay; it must score like 6 months ago,
    # so the descending constraint makes "never delayed" at most as risky as "5 months ago".
    specs = {"MONTHS_SINCE_DELAY": {"dtype": "numerical", "monotonic_trend": "descending"}}
    rng = np.random.default_rng(0)
    months = rng.choice([1, 2, 3, 4, 5, np.nan], size=3000)
    risk = np.where(np.isnan(months), 0.1, 0.6 - 0.08 * np.nan_to_num(months))
    X = pd.DataFrame({"MONTHS_SINCE_DELAY": months})
    y = pd.Series((rng.random(3000) < risk).astype(int))
    model = gbm.GbmModel(specs, SMALL, seed=1).fit(X, y)
    assert gbm.NEVER_DELAYED == 6
    p = model.predict_pd(pd.DataFrame({"MONTHS_SINCE_DELAY": [5.0, np.nan, 6.0]}))
    assert p.iloc[1] == p.iloc[2]  # missing is exactly "6 months"
    assert p.iloc[1] <= p.iloc[0]


def test_frozen_model_round_trip_gives_identical_predictions(tmp_path):
    X, y = _data()
    model = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X, y)
    gbm.save_frozen(model, tmp_path)
    loaded = gbm.load_frozen(tmp_path)
    assert gbm.model_fingerprint(loaded) == gbm.model_fingerprint(model)
    assert np.array_equal(loaded.predict_pd(X).to_numpy(), model.predict_pd(X).to_numpy())


def test_freeze_never_overwrites(tmp_path):
    X, y = _data()
    first = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X, y)
    other = gbm.GbmModel(SPECS, SMALL, seed=2).fit(X, y)
    assert gbm.freeze(first, tmp_path) == {
        "frozen_fingerprint": gbm.model_fingerprint(first),
        "refit_matches_frozen": True,
    }
    assert gbm.freeze(other, tmp_path) == {
        "frozen_fingerprint": gbm.model_fingerprint(first),
        "refit_matches_frozen": False,
    }


def test_prediction_refuses_columns_in_another_order(tmp_path):
    X, y = _data()
    model = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X, y)
    model.specs = dict(reversed(list(SPECS.items())))  # as if the order had been lost on saving
    with pytest.raises(ValueError, match="order"):
        model.predict_pd(X)


def test_monotonicity_check_finds_no_violation_on_constrained_features():
    X, y = _data()
    model = gbm.GbmModel(SPECS, SMALL, seed=1).fit(X, y)
    check = gbm.monotonicity_check(model, X, n_rows=100)
    assert set(check) == {"up", "down"}  # unconstrained features are not checked
    assert all(share == 0.0 for share in check.values())


def test_search_mean_is_the_mean_of_the_fold_aucs():
    X, y = _data(n=1500)
    folds = _folds(len(X), repeats=1)
    table = gbm.search(SPECS, [SMALL], X, y, folds, n_folds=3, seed=1)
    cv = gbm.cross_validate_gbm(SPECS, SMALL, X, y, folds, n_folds=3, seed=1)
    assert table.loc[0, "mean_fold_auc"] == pytest.approx(np.mean(cv["fold_auc"]))
