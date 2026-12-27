"""Run the Spark stage on the training data and save the parity results (ADR-022).

    python -m creditrisk.spark.run

Builds the features and the scorecard scores with pandas and with a local Spark session, compares
them, and writes:
- ``reports/metrics/spark_parity.json``: the parity results (deterministic, with provenance);
- ``docs/evidence/spark_local_run.json``: the run log (versions, master, row counts, timings).

Only the training rows are used: the hold-out is not needed to show that the code is portable.
Exits with status 1 if the parity fails.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np

from creditrisk.config import REPO_ROOT, load_config
from creditrisk.data.schema import SENSITIVE_COLS, TARGET
from creditrisk.data.split import load_train
from creditrisk.features.engineering import build_features
from creditrisk.models.scorecard import assign_band, load_scorecard, score
from creditrisk.reporting import provenance, save_metrics
from creditrisk.spark.features import build_features_spark
from creditrisk.spark.parity import compare_frames, parity_passed
from creditrisk.spark.scoring import score_spark
from creditrisk.spark.session import from_pandas, local_session, to_pandas

RTOL = 1e-12  # fixed in the code before the saved run (ADR-022)
EVIDENCE_FILE = REPO_ROOT / "docs" / "evidence" / "spark_local_run.json"


def main() -> int:
    train = load_train()
    table, _, edges = load_scorecard()

    expected = build_features(train)
    expected_score = score(table, expected).to_numpy()
    expected_band = assign_band(expected_score, edges)

    # Spark gets only the inputs of the features: not the target, not the sensitive attributes.
    inputs = train.drop(columns=[TARGET, *SENSITIVE_COLS])
    timings = {}
    started = time.perf_counter()
    with local_session("creditrisk-parity") as spark:
        timings["session_start_s"] = time.perf_counter() - started
        sdf = from_pandas(spark, inputs)
        features = build_features_spark(sdf).cache()

        # Includes moving the rows into Spark (from_pandas is lazy) and collecting the result.
        t = time.perf_counter()
        got = to_pandas(features)
        timings["features_incl_transfer_s"] = time.perf_counter() - t

        t = time.perf_counter()
        scored = to_pandas(score_spark(features, table, edges))
        timings["scoring_s"] = time.perf_counter() - t

        environment = {
            "spark_version": spark.version,
            "java_version": spark.sparkContext._jvm.java.lang.System.getProperty("java.version"),
            "master": spark.sparkContext.master,
            "default_parallelism": spark.sparkContext.defaultParallelism,
            "ansi_mode": spark.conf.get("spark.sql.ansi.enabled"),
        }
        n_rows_spark = sdf.count()

    features_result = compare_frames(expected, got, rtol=RTOL)
    score_diff = np.abs(scored["score"].to_numpy() - expected_score)
    scores = {
        "n_rows": len(scored),
        "scores_equal": bool((score_diff == 0).all()),
        "max_abs_score_diff": int(score_diff.max()),
        "bands_equal": bool(np.array_equal(scored["band"].to_numpy(), expected_band)),
    }
    passed = parity_passed(features_result) and scores["scores_equal"] and scores["bands_equal"]
    metrics = {
        "data": "training rows only (ADR-022)",
        "n_rows": len(train),
        "n_features": len(expected.columns),
        "features": features_result,
        "scores": scores,
        "parity_passed": passed,
        "spark_version": environment["spark_version"],
    }
    data_sha256 = load_config("project")["data"]["raw_sha256"]
    path = save_metrics("spark_parity", metrics, data_sha256)

    floats = [c for c in features_result["columns"].values() if c["kind"] == "float"]
    evidence = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        **environment,
        "rows_in_pandas": len(train),
        "rows_in_spark": n_rows_spark,
        "rows_compared": features_result["n_rows"],
        "n_features": len(expected.columns),
        "columns_equal": sum(c["equal"] for c in features_result["columns"].values()),
        "max_rel_diff_float_columns": max(c["max_rel_diff"] for c in floats),
        "scores_equal": scores["scores_equal"],
        "bands_equal": scores["bands_equal"],
        "parity_passed": passed,
        "timings_seconds": {k: round(v, 2) for k, v in timings.items()},
        "note": "Local mode on one machine; timings describe this run only, not performance "
        "at scale.",
        "metrics_file": path.relative_to(REPO_ROOT).as_posix(),
        "provenance": provenance(data_sha256),
    }
    EVIDENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_FILE.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"parity passed: {passed}; saved {path.name} and {EVIDENCE_FILE.name}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
