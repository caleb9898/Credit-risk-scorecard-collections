"""Final evaluation of frozen models on the hold-out test set (ADR-010, ADR-012, ADR-013).

This is the only library module that loads the test set (``tests/test_test_set_guard.py``). Each
model is evaluated once, after every modelling decision has been taken on training data, and
nothing is changed afterwards because of what the test shows.

- Phase 5, ``evaluate_on_test``: the logistic models must match, variable by variable and
  coefficient by coefficient, the frozen models of ``pd_logistic_cv.json``; the result goes to
  ``pd_logistic_test.json`` together with the models it scored.
- Phase 6, ``evaluate_challenger_on_test``: the LightGBM challenger is loaded from its saved trees
  and must match the fingerprint of ``pd_gbm_cv.json``; the result goes to ``pd_gbm_test.json``,
  with the champion rule of ADR-013 applied.
- Phase 7, ``confirm_scorecard_on_test``: the points table and bands are read from
  ``artifacts/final``; one table of default rates by band goes to ``scorecard_test.json``. It is not
  a new model but the champion written as points, and nothing is adjusted to it (ADR-014).

If a result file already exists for a different model, the function refuses to run, so the test
set can never be used to compare a second version of a model. Running it again on the same frozen
model (for example when a notebook is re-executed) reproduces the same evaluation.

Every model is reported on all test rows and, as fixed in ADR-010, on the test rows without a
twin in train. Operating points: the PD cut-offs fixed on training data (train default rate, 0.5
and the cut-offs that flagged 10%, 20% and 30% of the out-of-fold predictions), plus the capture
rate when the 10%, 20% or 30% of test accounts with the highest PD are flagged (a capacity rule,
which uses the ranking of the test scores but not their outcomes).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from creditrisk.config import load_config
from creditrisk.data.schema import TARGET
from creditrisk.data.split import has_twin_in, load_test, load_train
from creditrisk.features.engineering import build_features
from creditrisk.models.evaluation import evaluate_predictions, records
from creditrisk.models.gbm import FROZEN_DIR, load_frozen, model_fingerprint
from creditrisk.models.pipeline import WoeLogitModel, model_spec, same_spec
from creditrisk.models.scorecard import (
    ARTIFACTS_DIR,
    band_table,
    load_scorecard,
    rates_fall,
    score,
)
from creditrisk.reporting import METRICS_DIR, save_metrics
from creditrisk.validation.metrics import auc, ks_statistic, paired_bootstrap_diff

CV_METRICS = "pd_logistic_cv"
TEST_METRICS = "pd_logistic_test"


def _read_metrics(folder: Path, name: str) -> dict | None:
    path = folder / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]


def evaluate_on_test(
    models: dict[str, WoeLogitModel],
    compare: tuple[str, str],
    n_boot: int = 1000,
    seed: int | None = None,
    metrics_dir: Path | None = None,
) -> dict:
    """Check the models are the frozen ones, evaluate them on test once, save and return the result.

    ``compare`` names two models whose AUC difference (first minus second) gets a paired
    bootstrap interval, on all test rows and on the rows without a twin in train.
    """
    folder = METRICS_DIR if metrics_dir is None else Path(metrics_dir)
    config = load_config("project")
    seed = config["seed"] if seed is None else seed

    frozen = _read_metrics(folder, CV_METRICS)
    if frozen is None:
        raise FileNotFoundError(f"{CV_METRICS}.json not found: freeze the models first")
    specs = {name: model_spec(model) for name, model in models.items()}
    for name, spec in specs.items():
        if not same_spec(spec, frozen["models"][name]):
            raise ValueError(f"Model '{name}' is not the frozen model of {CV_METRICS}.json")
    previous = _read_metrics(folder, TEST_METRICS)
    if previous is not None:
        for name, spec in specs.items():
            if not same_spec(spec, previous["frozen_models"][name]):
                raise ValueError(
                    f"The test set was already evaluated with a different '{name}' model; "
                    "it cannot be used to evaluate a second version."
                )

    train, test = load_train(), load_test()
    twin = has_twin_in(test, train)
    X_test, y_test = build_features(test), test[TARGET]
    predictions = {name: model.predict_pd(X_test) for name, model in models.items()}

    results = {}
    for name, p in predictions.items():
        oof_points = frozen["models"][name]["cv"]["repeat_1"]["operating_points"]
        oof_cutoffs = [r["threshold"] for r in oof_points if r["point"].startswith("flag")]
        thresholds = (*frozen["operating_thresholds"], *oof_cutoffs)
        results[name] = {
            "all_rows": evaluate_predictions(y_test, p, n_boot, seed, thresholds=thresholds),
            "without_twins": evaluate_predictions(
                y_test[~twin], p[~twin], n_boot, seed, thresholds=thresholds
            ),
        }

    first, second = compare
    differences = {}
    for subset, rows in {"all_rows": np.ones(len(test), bool), "without_twins": ~twin}.items():
        estimate, low, high = paired_bootstrap_diff(
            auc,
            y_test[rows],
            predictions[first][rows],
            predictions[second][rows],
            n_boot=n_boot,
            seed=seed,
        )
        differences[subset] = {"estimate": estimate, "low": low, "high": high}

    out = {
        "n_test_rows": int(len(test)),
        "n_test_rows_with_twin_in_train": int(twin.sum()),
        "bootstrap_seed": seed,
        "n_boot": n_boot,
        "frozen_models": specs,
        "models": results,
        "auc_difference": {"first": first, "second": second, **differences},
    }
    # load_train() already checked the raw file against this hash.
    save_metrics(TEST_METRICS, out, config["data"]["raw_sha256"], metrics_dir=folder)
    return out


# --- Phase 6: the LightGBM challenger (ADR-013) -------------------------------------------------

GBM_CV_METRICS = "pd_gbm_cv"
GBM_TEST_METRICS = "pd_gbm_test"

# Champion rule, fixed before the challenger's test was opened (ADR-013): the challenger replaces
# the logistic champion only if its test AUC is higher by at least MIN_AUC_GAIN, with a paired 95%
# interval above zero, and its calibration on test is acceptable. Calibration-in-the-large is in
# log-odds: 0.1 is about 1.7 percentage points of PD at a 22% default rate.
MIN_AUC_GAIN = 0.02
MAX_ABS_CALIBRATION_IN_THE_LARGE = 0.1
CALIBRATION_SLOPE_RANGE = (0.8, 1.2)


def challenger_replaces_champion(auc_difference: dict, calibration: dict) -> dict:
    """Apply the champion rule of ADR-013; return the decision and each condition checked."""
    slope = calibration["calibration_slope"]
    checks = {
        "auc_gain_at_least_min": auc_difference["estimate"] >= MIN_AUC_GAIN,
        "auc_interval_above_zero": auc_difference["low"] > 0,
        "calibration_in_the_large_ok": abs(calibration["calibration_in_the_large"])
        <= MAX_ABS_CALIBRATION_IN_THE_LARGE,
        "calibration_slope_ok": CALIBRATION_SLOPE_RANGE[0] <= slope <= CALIBRATION_SLOPE_RANGE[1],
    }
    return {"replaces_champion": all(checks.values()), "checks": checks}


def evaluate_challenger_on_test(
    champion: WoeLogitModel,
    n_boot: int = 1000,
    seed: int | None = None,
    metrics_dir: Path | None = None,
    frozen_dir: Path | None = None,
) -> dict:
    """Evaluate the frozen challenger once on test and compare it with the frozen champion.

    The challenger is loaded from its saved trees (``creditrisk.models.gbm.load_frozen``), never
    refitted, and must have the fingerprint recorded in ``pd_gbm_cv.json``; the champion must
    match ``pd_logistic_cv.json``. The champion was evaluated in Phase 5: here its predictions are
    only recomputed for the paired comparison, and its test AUC is checked against Phase 5.
    The decision uses all test rows; the rows without a twin in train are a sensitivity.
    Saves ``pd_gbm_test.json``.
    """
    folder = METRICS_DIR if metrics_dir is None else Path(metrics_dir)
    config = load_config("project")
    seed = config["seed"] if seed is None else seed

    frozen_gbm = _read_metrics(folder, GBM_CV_METRICS)
    frozen_logistic = _read_metrics(folder, CV_METRICS)
    if frozen_gbm is None or frozen_logistic is None:
        raise FileNotFoundError("Freeze both models first (pd_gbm_cv.json and pd_logistic_cv.json)")
    challenger = load_frozen(FROZEN_DIR if frozen_dir is None else frozen_dir)
    fingerprint = model_fingerprint(challenger)
    if fingerprint != frozen_gbm["frozen"]["frozen_fingerprint"]:
        raise ValueError(f"The saved challenger is not the frozen model of {GBM_CV_METRICS}.json")
    if not same_spec(model_spec(champion), frozen_logistic["models"]["champion"]):
        raise ValueError(f"The champion is not the frozen model of {CV_METRICS}.json")
    previous = _read_metrics(folder, GBM_TEST_METRICS)
    if previous is not None and previous["frozen_fingerprint"] != fingerprint:
        raise ValueError(
            "The test set was already evaluated with a different challenger; "
            "it cannot be used to evaluate a second version."
        )

    train, test = load_train(), load_test()
    twin = has_twin_in(test, train)
    X_test, y_test = build_features(test), test[TARGET]
    p_gbm, p_champion = challenger.predict_pd(X_test), champion.predict_pd(X_test)

    # Integrity check: the champion scores test exactly as it did in Phase 5.
    champion_auc = auc(y_test, p_champion)
    phase5 = _read_metrics(folder, TEST_METRICS)
    champion_matches_phase5 = None
    if phase5 is not None:
        phase5_auc = phase5["models"]["champion"]["all_rows"]["auc"]["estimate"]
        champion_matches_phase5 = bool(np.isclose(champion_auc, phase5_auc, rtol=0, atol=1e-12))
        if not champion_matches_phase5:
            raise ValueError("The champion does not reproduce its Phase 5 test AUC")

    oof_points = frozen_gbm["cv"]["repeat_1"]["operating_points"]
    oof_cutoffs = [r["threshold"] for r in oof_points if r["point"].startswith("flag")]
    thresholds = (*frozen_gbm["operating_thresholds"], *oof_cutoffs)
    subsets = {"all_rows": np.ones(len(test), bool), "without_twins": ~twin}
    results, differences = {}, {}
    for subset, rows in subsets.items():
        results[subset] = evaluate_predictions(
            y_test[rows], p_gbm[rows], n_boot, seed, thresholds=thresholds
        )
        differences[subset] = {}
        for name, metric in {"auc": auc, "ks": ks_statistic}.items():
            estimate, low, high = paired_bootstrap_diff(
                metric, y_test[rows], p_gbm[rows], p_champion[rows], n_boot=n_boot, seed=seed
            )
            differences[subset][name] = {"estimate": estimate, "low": low, "high": high}

    out = {
        "n_test_rows": int(len(test)),
        "n_test_rows_with_twin_in_train": int(twin.sum()),
        "bootstrap_seed": seed,
        "n_boot": n_boot,
        "frozen_fingerprint": fingerprint,
        "champion_test_auc": champion_auc,
        "champion_matches_phase5": champion_matches_phase5,
        "challenger": results,
        "difference_challenger_minus_champion": differences,
        "champion_rule": {
            "min_auc_gain": MIN_AUC_GAIN,
            "max_abs_calibration_in_the_large": MAX_ABS_CALIBRATION_IN_THE_LARGE,
            "calibration_slope_range": list(CALIBRATION_SLOPE_RANGE),
            "decided_on": "all_rows",
        },
        "decision": challenger_replaces_champion(
            differences["all_rows"]["auc"], results["all_rows"]["calibration"]
        ),
    }
    save_metrics(GBM_TEST_METRICS, out, config["data"]["raw_sha256"], metrics_dir=folder)
    return out


# --- Phase 7: the score bands (ADR-014) ---------------------------------------------------------

SCORECARD_METRICS = "scorecard"
SCORECARD_TEST_METRICS = "scorecard_test"


def confirm_scorecard_on_test(
    metrics_dir: Path | None = None, artifacts_dir: Path | None = None
) -> dict:
    """Default rate by score band on test, with the saved scorecard and the bands set on train.

    Refuses to run if the saved points or bands are not those of ``scorecard.json``, if the exact
    points do not reproduce the champion's Phase 5 test AUC, or if the test was already used with
    another scorecard. Saves ``scorecard_test.json``.
    """
    folder = METRICS_DIR if metrics_dir is None else Path(metrics_dir)
    table, scaling, edges = load_scorecard(
        ARTIFACTS_DIR if artifacts_dir is None else artifacts_dir
    )
    card = {"points": [int(p) for p in table["points"]], "band_edges": edges}

    frozen = _read_metrics(folder, SCORECARD_METRICS)
    if frozen is None:
        raise FileNotFoundError(f"{SCORECARD_METRICS}.json not found: build the scorecard first")
    frozen_card = {
        "points": [row["points"] for row in frozen["points"]],
        "band_edges": frozen["band_edges"],
    }
    if card != frozen_card:
        raise ValueError(f"The saved scorecard is not the one of {SCORECARD_METRICS}.json")
    previous = _read_metrics(folder, SCORECARD_TEST_METRICS)
    if previous is not None and previous["scorecard"] != card:
        raise ValueError("The test set was already used with a different scorecard")

    train, test = load_train(), load_test()
    twin = has_twin_in(test, train)
    X_test, y_test = build_features(test), test[TARGET]
    exact_auc = auc(y_test, scaling.pd_from_score(score(table, X_test, "points_exact")))
    phase5 = _read_metrics(folder, TEST_METRICS)
    if phase5 is not None:
        phase5_auc = phase5["models"]["champion"]["all_rows"]["auc"]["estimate"]
        if not np.isclose(exact_auc, phase5_auc, rtol=0, atol=1e-6):
            raise ValueError("The scorecard does not reproduce the champion's Phase 5 test AUC")

    scores = score(table, X_test)
    bands = {
        "all_rows": band_table(scores, y_test, edges, scaling),
        "without_twins": band_table(scores[~twin], y_test[~twin], edges, scaling),
    }
    out = {
        "n_test_rows": int(len(test)),
        "scorecard": card,
        "auc_exact_points": exact_auc,
        "auc_integer_points": auc(y_test, -scores),
        "bands": {name: records(table_) for name, table_ in bands.items()},
        "ordered": {name: rates_fall(table_) for name, table_ in bands.items()},
    }
    raw_sha256 = load_config("project")["data"]["raw_sha256"]
    save_metrics(SCORECARD_TEST_METRICS, out, raw_sha256, metrics_dir=folder)
    return out
