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
- Phase 11, ``stability_on_test``: PSI and CSI of the test rows against train, for both frozen
  models. It reads the test features only, never the outcome, and it is a sanity check of the
  random split, not a stability test over time (ADR-018).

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
    assign_band,
    band_table,
    card_identity,
    load_scorecard,
    neighbour_p_values,
    rates_fall,
    same_card,
    score,
)
from creditrisk.monitoring.stability import csi_table, stability_index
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

    The table with all test rows is the main one; the one without twins is a sensitivity. Refuses
    to run if the saved card (scale, bins, points, bands) is not the one of ``scorecard.json``, if
    the test was already used with another card, or if the exact points do not reproduce the
    champion's Phase 5 test AUC. Saves ``scorecard_test.json``.
    """
    folder = METRICS_DIR if metrics_dir is None else Path(metrics_dir)
    table, scaling, edges = load_scorecard(
        ARTIFACTS_DIR if artifacts_dir is None else artifacts_dir
    )
    card = card_identity(table, scaling, edges)

    frozen = _read_metrics(folder, SCORECARD_METRICS)
    phase5 = _read_metrics(folder, TEST_METRICS)
    if frozen is None or phase5 is None:
        raise FileNotFoundError(f"{SCORECARD_METRICS}.json and {TEST_METRICS}.json are needed")
    if not same_card(card, frozen["card"]):
        raise ValueError(f"The saved scorecard is not the one of {SCORECARD_METRICS}.json")
    previous = _read_metrics(folder, SCORECARD_TEST_METRICS)
    if previous is not None and not same_card(card, previous["card"]):
        raise ValueError("The test set was already used with a different scorecard")

    train, test = load_train(), load_test()
    twin = has_twin_in(test, train)
    X_test, y_test = build_features(test), test[TARGET]
    card_auc = auc(y_test, -score(table, X_test, "points_exact"))
    phase5_auc = phase5["models"]["champion"]["all_rows"]["auc"]["estimate"]
    if not np.isclose(card_auc, phase5_auc, rtol=0, atol=1e-6):
        raise ValueError("The scorecard does not reproduce the champion's Phase 5 test AUC")

    scores = score(table, X_test)
    out = {"n_test_rows": int(len(test)), "card": card, "matches_phase5_auc": True}
    for name, rows in {"all_rows": np.ones(len(test), bool), "without_twins": ~twin}.items():
        bands = band_table(scores[rows], y_test[rows], edges, scaling)
        out[name] = {
            "bands": records(bands),
            "ordered": rates_fall(bands),
            "neighbour_p_values": neighbour_p_values(bands["n"], bands["defaults"]).tolist(),
        }
    raw_sha256 = load_config("project")["data"]["raw_sha256"]
    save_metrics(SCORECARD_TEST_METRICS, out, raw_sha256, metrics_dir=folder)
    return out


# --- Phase 11: train against test stability, without the outcome (ADR-018) ---------------------

STABILITY_TEST_METRICS = "stability_test"


def _shares(values, labels) -> list[float]:
    return [float(np.mean(np.asarray(values) == g)) for g in labels]


def stability_on_test(metrics_dir: Path | None = None, artifacts_dir: Path | None = None) -> dict:
    """PSI of both models' outputs and CSI of their features, test rows against train rows.

    The outcome column is dropped from the test rows as soon as they are loaded. Both models are
    the frozen ones (LightGBM file and published scorecard); the logistic PD is the one of the
    exact scorecard points. Refuses to run if ``stability_test.json`` was made with another model.
    The split is random, so values near zero are expected: this checks the code and the split, it
    says nothing about stability over time. Saves ``stability_test.json``.
    """
    folder = METRICS_DIR if metrics_dir is None else Path(metrics_dir)
    model = load_frozen()
    table, scaling, edges = load_scorecard(
        ARTIFACTS_DIR if artifacts_dir is None else artifacts_dir
    )
    identity = {
        "gbm_fingerprint": model_fingerprint(model),
        "card": card_identity(table, scaling, edges),
    }
    previous = _read_metrics(folder, STABILITY_TEST_METRICS)
    if previous is not None and (
        previous["gbm_fingerprint"] != identity["gbm_fingerprint"]
        or not same_card(identity["card"], previous["card"])
    ):
        raise ValueError("The test set was already used for stability with different models")

    test = load_test().drop(columns=TARGET)
    X = {"train": build_features(load_train()), "test": build_features(test)}
    pd_gbm = {part: model.predict_pd(X[part]) for part in X}
    points = {part: score(table, X[part]) for part in X}
    pd_card = {part: scaling.pd_from_score(score(table, X[part], "points_exact")) for part in X}
    gbm_band = {
        part: assign_band(np.rint(scaling.score_from_pd(pd_gbm[part])), edges) for part in X
    }
    card_band = {part: assign_band(points[part], edges) for part in X}
    bands = list(range(1, len(edges) + 2))

    features = list(model.specs)
    csi = csi_table(X["train"], X["test"], features)
    out = {
        **identity,
        "n_train_rows": int(len(X["train"])),
        "n_test_rows": int(len(X["test"])),
        "psi": {
            "pd_lightgbm": stability_index(pd_gbm["train"], pd_gbm["test"]),
            "pd_logistic": stability_index(pd_card["train"], pd_card["test"]),
            "scorecard_points": stability_index(points["train"], points["test"]),
            "band_lightgbm": stability_index(gbm_band["train"], gbm_band["test"]),
            "band_scorecard": stability_index(card_band["train"], card_band["test"]),
        },
        "csi": records(csi),
        "csi_max": float(csi["csi"].max()),
        "band_shares": {
            "lightgbm": {part: _shares(gbm_band[part], bands) for part in X},
            "scorecard": {part: _shares(card_band[part], bands) for part in X},
        },
        "mean_pd": {
            "lightgbm": {part: float(pd_gbm[part].mean()) for part in X},
            "logistic": {part: float(np.mean(pd_card[part])) for part in X},
        },
    }
    raw_sha256 = load_config("project")["data"]["raw_sha256"]
    save_metrics(STABILITY_TEST_METRICS, out, raw_sha256, metrics_dir=folder)
    return out
