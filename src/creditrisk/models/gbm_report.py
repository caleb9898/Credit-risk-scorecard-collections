"""Phase 6 on training data: search and cross-validate the LightGBM challenger (ADR-013).

Nothing here touches the test set, and nothing is written to disk: freezing the challenger
(``creditrisk.models.gbm.freeze``) is a separate, explicit step. The search uses the 15 folds of
``make_cv`` to choose the settings, so the cross-validated AUC of the chosen settings is slightly
optimistic; the clean comparison with the champion is the one-time test evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.data.split import make_cv
from creditrisk.features.engineering import build_features
from creditrisk.features.selection import champion_specs
from creditrisk.models.evaluation import evaluate_predictions, records
from creditrisk.models.gbm import (
    SEARCH_SPACE,
    GbmModel,
    challenger_specs,
    cross_validate_gbm,
    model_fingerprint,
    monotone_constraints,
    monotonicity_check,
    sample_configs,
    search,
)
from creditrisk.models.pipeline import cross_validate
from creditrisk.validation.metrics import auc, ks_statistic, paired_bootstrap_diff

N_CONFIGS = 40  # random-search budget, declared before the search


def _python_value(name: str, value):
    """Cast a value from the search table back to the type of its setting (int or float)."""
    return type(SEARCH_SPACE[name][0])(value)


def gbm_train_report(
    train: pd.DataFrame, n_configs: int = N_CONFIGS, n_boot: int = 1000, seed: int | None = None
) -> tuple[dict, GbmModel, pd.Series]:
    """Search, cross-validate and fit the challenger on ``train``; compare it with the champion.

    Returns the JSON-friendly report, the fitted challenger and its out-of-fold PD (repeat 1).
    """
    config = load_config("project")
    seed = config["seed"] if seed is None else seed
    n_folds = config["split"]["cv_folds"]
    specs = challenger_specs()
    X, y = build_features(train), train[TARGET]
    folds = list(make_cv().split(np.zeros(len(y)), y))

    table = search(specs, sample_configs(n_configs, seed), X, y, folds, n_folds, seed)
    best = {name: _python_value(name, table.loc[0, name]) for name in SEARCH_SPACE}
    cv = cross_validate_gbm(specs, best, X, y, folds, n_folds, seed)
    model = GbmModel(specs, best, seed).fit(X, y)

    # The champion's out-of-fold predictions on the same folds, for a paired comparison.
    champion_oof = cross_validate(champion_specs(), X, y, folds, n_folds=n_folds)["oof"][1]
    gbm_oof = cv["oof"][1]
    differences = {}
    for name, metric in {"auc": auc, "ks": ks_statistic}.items():
        estimate, low, high = paired_bootstrap_diff(
            metric, y, gbm_oof, champion_oof, n_boot=n_boot, seed=seed
        )
        differences[name] = {"estimate": estimate, "low": low, "high": high}

    train_rate = float(y.mean())
    thresholds = (train_rate, 0.5)
    report = {
        "n_train_rows": int(len(train)),
        "train_default_rate": train_rate,
        "operating_thresholds": list(thresholds),
        "bootstrap_seed": seed,
        "n_boot": n_boot,
        "features": list(specs),
        "monotone_constraints": dict(zip(specs, monotone_constraints(specs), strict=True)),
        "search_space": SEARCH_SPACE,
        "n_configs": n_configs,
        "search": records(table),
        "best_params": best,
        "fingerprint": model_fingerprint(model),
        "categories": model.categories_,
        "monotonicity_check": monotonicity_check(model, X),
        "train_fit_auc": auc(y, model.predict_pd(X)),
        "feature_importance": model.feature_importance().to_dict(),
        "cv": {
            "repeat_1": evaluate_predictions(y, gbm_oof, n_boot, seed, thresholds=thresholds),
            "auc_by_repeat": {int(r): auc(y, cv["oof"][r]) for r in cv["oof"].columns},
            "fold_auc_min": float(min(cv["fold_auc"])),
            "fold_auc_max": float(max(cv["fold_auc"])),
            "champion_auc_repeat_1": auc(y, champion_oof),
            "difference_challenger_minus_champion": differences,
        },
    }
    return report, model, gbm_oof
