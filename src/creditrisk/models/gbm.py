"""LightGBM challenger with monotone constraints and a documented random search (ADR-013).

The challenger uses the same candidate features as the champion (ADR-011), without WoE: LightGBM
works on the original values and handles missing values itself. Categorical features become
pandas categories. Numerical features keep the risk direction declared in Phase 4 as a monotone
constraint on the model's output (ascending = the PD can only rise as the feature rises).

Every fit is single-threaded and deterministic, so the same data and settings always give the same
model, whatever the machine; folds are run in parallel instead.
"""

from __future__ import annotations

import hashlib
import itertools

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from creditrisk.validation.metrics import auc

# The search space, declared before any search was run. Every combination is equally likely.
SEARCH_SPACE: dict[str, list] = {
    "learning_rate": [0.02, 0.05, 0.1],
    "n_estimators": [100, 200, 400, 800],
    "num_leaves": [4, 8, 16, 31],
    "min_child_samples": [50, 100, 200, 400],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_lambda": [0.0, 1.0, 10.0],
}
TREND_TO_CONSTRAINT = {"ascending": 1, "descending": -1, None: 0}


def monotone_constraints(specs: dict[str, dict]) -> list[int]:
    """LightGBM monotone constraint of every feature, in the order of ``specs``."""
    return [TREND_TO_CONSTRAINT[spec["monotonic_trend"]] for spec in specs.values()]


def sample_configs(n: int, seed: int) -> list[dict]:
    """``n`` distinct combinations of the search space, drawn at random with ``seed``."""
    grid = list(itertools.product(*SEARCH_SPACE.values()))
    chosen = np.random.default_rng(seed).choice(len(grid), size=n, replace=False)
    return [dict(zip(SEARCH_SPACE, grid[i], strict=True)) for i in chosen]


class GbmModel(BaseEstimator):
    """LightGBM classifier on the candidate features, with the declared monotone constraints.

    ``params`` must hold exactly the settings of ``SEARCH_SPACE``.
    """

    def __init__(self, specs: dict[str, dict], params: dict, seed: int):
        if set(params) != set(SEARCH_SPACE):
            raise ValueError(f"params must hold exactly these settings: {sorted(SEARCH_SPACE)}")
        self.specs = specs
        self.params = params
        self.seed = seed

    def fit(self, X: pd.DataFrame, y) -> GbmModel:
        self.categories_ = {
            name: sorted(X[name].astype(str).unique())
            for name, spec in self.specs.items()
            if spec["dtype"] == "categorical"
        }
        self.model_ = LGBMClassifier(
            objective="binary",
            monotone_constraints=monotone_constraints(self.specs),
            subsample_freq=1,
            deterministic=True,
            force_row_wise=True,
            n_jobs=1,
            random_state=self.seed,
            verbose=-1,
            **self.params,
        )
        self.model_.fit(self._prepare(X), np.asarray(y))
        return self

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Features in the form LightGBM needs: categorical ones as pandas categories, with the
        categories seen when fitting, so every subset of rows gets the same coding (unseen
        categories become missing values)."""
        out = X[list(self.specs)].copy()
        for name, categories in self.categories_.items():
            out[name] = pd.Categorical(X[name].astype(str), categories=categories)
        return out

    def predict_pd(self, X: pd.DataFrame) -> pd.Series:
        """Predicted probability of default for every row of ``X``."""
        check_is_fitted(self, "model_")
        p = self.model_.predict_proba(self._prepare(X))[:, 1]
        return pd.Series(p, index=X.index, name="pd")

    def feature_importance(self) -> pd.Series:
        """Total gain of the splits on each feature, as a share of the total (sums to 1)."""
        check_is_fitted(self, "model_")
        gain = self.model_.booster_.feature_importance(importance_type="gain")
        return pd.Series(gain / gain.sum(), index=list(self.specs), name="gain_share")


def model_fingerprint(model: GbmModel) -> str:
    """SHA-256 of the fitted trees: identifies the model exactly."""
    check_is_fitted(model, "model_")
    return hashlib.sha256(model.model_.booster_.model_to_string().encode("utf-8")).hexdigest()


def _fit_fold(specs, params, X, y, fit_rows, valid_rows, seed):
    model = GbmModel(specs, params, seed).fit(X.iloc[fit_rows], y.iloc[fit_rows])
    return model.predict_pd(X.iloc[valid_rows])


def cross_validate_gbm(
    specs: dict[str, dict],
    params: dict,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_folds: int,
    seed: int,
    n_jobs: int = -1,
) -> dict:
    """Fit the model in every fold and predict the rows it left out.

    Returns ``oof`` (out-of-fold PD, one column per repeat) and ``fold_auc`` (AUC of each fold).
    """
    predictions = Parallel(n_jobs=n_jobs)(
        delayed(_fit_fold)(specs, params, X, y, fit_rows, valid_rows, seed)
        for fit_rows, valid_rows in folds
    )
    n_repeats = len(folds) // n_folds
    oof = pd.DataFrame(np.nan, index=X.index, columns=range(1, n_repeats + 1))
    fold_auc = []
    for i, ((_, valid_rows), p) in enumerate(zip(folds, predictions, strict=True)):
        oof.iloc[valid_rows, i // n_folds] = p.to_numpy()
        fold_auc.append(auc(y.iloc[valid_rows], p))
    return {"oof": oof, "fold_auc": fold_auc}


def search(
    specs: dict[str, dict],
    configs: list[dict],
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    n_folds: int,
    seed: int,
) -> pd.DataFrame:
    """Cross-validate every configuration; one row per configuration, best mean fold AUC first."""
    rows = []
    for number, params in enumerate(configs, start=1):
        cv = cross_validate_gbm(specs, params, X, y, folds, n_folds, seed)
        rows.append(
            {
                "config": number,
                **params,
                "mean_fold_auc": float(np.mean(cv["fold_auc"])),
                "std_fold_auc": float(np.std(cv["fold_auc"])),
            }
        )
    table = pd.DataFrame(rows).sort_values("mean_fold_auc", ascending=False, kind="stable")
    return table.reset_index(drop=True)
