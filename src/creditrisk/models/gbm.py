"""LightGBM challenger with monotone constraints and a documented random search (ADR-013).

Inputs. The challenger uses the champion's candidate features (ADR-011) except ``STATUS_AUG``, on
their original values instead of WoE. Two fixed input rules, not fitted to data:

- ``MONTHS_SINCE_DELAY`` is missing for clients with no delay from August to April; it is coded as
  6, one month beyond the last month the history can see, so that the monotone constraint also
  covers those clients;
- categorical features become pandas categories, coded with the categories seen when fitting.

Monotone constraints. Each numerical feature keeps the risk direction declared in Phase 4
(ascending = the PD can only rise as the feature rises). The constraint does not cover missing
values (for example ``PAY_RATIO_*`` when there was nothing to pay) or categorical features.

Reproducibility. Every fit is single-threaded and deterministic: the same data, settings,
LightGBM version and platform give the same trees. Across platforms or versions the trees can
differ slightly, so the frozen challenger is saved as a file (``save_frozen``) and the test set is
scored with that file, never with a refit.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from creditrisk.config import REPO_ROOT
from creditrisk.features.engineering import HISTORY_MONTHS
from creditrisk.features.selection import champion_specs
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

# "No delay from August to April": one month beyond what the history can see.
NEVER_DELAYED = len(HISTORY_MONTHS) + 1
FILL_FOR_MISSING = {"MONTHS_SINCE_DELAY": NEVER_DELAYED}

# Left out of the challenger (ADR-013): an unconstrained category whose effect could not be
# defended (clients who paid duly in August came out as the riskiest group).
EXCLUDED_FROM_CHALLENGER = ["STATUS_AUG"]

FROZEN_DIR = REPO_ROOT / "artifacts" / "final"
FROZEN_NAME = "gbm_challenger"


def challenger_specs() -> dict[str, dict]:
    """Candidate features of the challenger: the champion's candidates minus the excluded ones."""
    return {k: v for k, v in champion_specs().items() if k not in EXCLUDED_FROM_CHALLENGER}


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
        model = LGBMClassifier(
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
        model.fit(self._prepare(X), np.asarray(y))
        self.booster_ = model.booster_
        return self

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """The model's input: fixed fill values, and categorical features coded with the
        categories seen when fitting (an unseen category becomes a missing value)."""
        out = X[list(self.specs)].copy()
        for name, value in FILL_FOR_MISSING.items():
            if name in out:
                out[name] = out[name].fillna(value)
        for name, categories in self.categories_.items():
            values = X[name].astype(str)
            out[name] = pd.Categorical(values.where(values.isin(categories)), categories=categories)
        return out

    def _model_input(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "booster_")
        prepared = self._prepare(X)
        # LightGBM reads columns by position, so check they are in the order it was fitted on.
        if list(prepared.columns) != self.booster_.feature_name():
            raise ValueError("Feature order does not match the order the model was fitted on")
        return prepared

    def predict_pd(self, X: pd.DataFrame) -> pd.Series:
        """Predicted probability of default for every row of ``X``."""
        return pd.Series(self.booster_.predict(self._model_input(X)), index=X.index, name="pd")

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """SHAP value of every feature for every row of ``X``, in log-odds of default.

        LightGBM's exact TreeSHAP (path-dependent: it weights each branch by the training rows
        that went through it). Column ``base`` is the same for all rows, and ``base`` plus the
        row's SHAP values equals the log-odds of its PD.
        """
        values = self.booster_.predict(self._model_input(X), pred_contrib=True)
        return pd.DataFrame(values, index=X.index, columns=[*self.specs, "base"])

    def feature_importance(self) -> pd.Series:
        """Total gain of the splits on each feature, as a share of the total (sums to 1)."""
        check_is_fitted(self, "booster_")
        gain = self.booster_.feature_importance(importance_type="gain")
        return pd.Series(gain / gain.sum(), index=list(self.specs), name="gain_share")


def model_fingerprint(model: GbmModel) -> str:
    """SHA-256 of the fitted trees: identifies the model exactly."""
    check_is_fitted(model, "booster_")
    return hashlib.sha256(model.booster_.model_to_string().encode("utf-8")).hexdigest()


def save_frozen(model: GbmModel, folder: Path = FROZEN_DIR) -> dict:
    """Write the trees and what is needed to use them; return the metadata that was written."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {
        "specs": model.specs,
        "params": model.params,
        "seed": model.seed,
        "categories": model.categories_,
        "fingerprint": model_fingerprint(model),
        "lightgbm_version": lightgbm.__version__,
    }
    (folder / f"{FROZEN_NAME}.txt").write_text(
        model.booster_.model_to_string(), encoding="utf-8", newline="\n"
    )
    (folder / f"{FROZEN_NAME}.json").write_text(
        # No key sorting: the order of the features is the order of the model's columns.
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return meta


def load_frozen(folder: Path = FROZEN_DIR) -> GbmModel:
    """The frozen challenger, rebuilt from its saved trees (no refit)."""
    folder = Path(folder)
    meta = json.loads((folder / f"{FROZEN_NAME}.json").read_text(encoding="utf-8"))
    model = GbmModel(meta["specs"], meta["params"], meta["seed"])
    model.categories_ = meta["categories"]
    model.booster_ = lightgbm.Booster(
        model_str=(folder / f"{FROZEN_NAME}.txt").read_text(encoding="utf-8")
    )
    if model_fingerprint(model) != meta["fingerprint"]:
        raise ValueError("The saved trees do not match the recorded fingerprint")
    return model


def freeze(model: GbmModel, folder: Path = FROZEN_DIR) -> dict:
    """Save the challenger the first time; afterwards never overwrite it.

    Returns the fingerprint of the frozen model and whether this refit reproduces it exactly
    (it may not on another platform or LightGBM version; the frozen file is what gets used).
    """
    folder = Path(folder)
    if not (folder / f"{FROZEN_NAME}.json").exists():
        save_frozen(model, folder)
    frozen = load_frozen(folder)
    return {
        "frozen_fingerprint": model_fingerprint(frozen),
        "refit_matches_frozen": model_fingerprint(model) == model_fingerprint(frozen),
    }


def monotonicity_check(model: GbmModel, X: pd.DataFrame, n_rows: int = 300) -> dict[str, float]:
    """Share of rows whose PD moves against the declared direction when one feature is swept.

    For each constrained feature, ``n_rows`` rows of ``X`` (the first ones) are scored on a grid
    of that feature's observed values (1st to 99th percentile); the result is the share of those
    rows where the PD ever moves the wrong way. 0 means the constraint holds on real rows.
    """
    rows = X.iloc[:n_rows]
    prepared = model._prepare(X)
    out = {}
    for name, constraint in zip(model.specs, monotone_constraints(model.specs), strict=True):
        if constraint == 0:
            continue
        grid = np.unique(np.nanquantile(prepared[name].astype(float), np.linspace(0.01, 0.99, 25)))
        pds = np.column_stack(
            [model.predict_pd(rows.assign(**{name: value})).to_numpy() for value in grid]
        )
        steps = np.diff(pds, axis=1) * constraint
        out[name] = float((steps < -1e-12).any(axis=1).mean())
    return out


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
