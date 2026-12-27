"""Parity of the Spark feature pipeline and batch scoring with the pandas code (ADR-022).

Needs a local Spark session and Java: run with ``pytest -m spark``.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

from creditrisk.data.schema import BILL_COLS, PAY_COLS, PAYAMT_COLS  # noqa: E402
from creditrisk.data.split import load_train  # noqa: E402
from creditrisk.features.engineering import build_features  # noqa: E402
from creditrisk.models.scorecard import assign_band, load_scorecard, score  # noqa: E402
from creditrisk.spark import features as spark_features  # noqa: E402
from creditrisk.spark import scoring as spark_scoring  # noqa: E402
from creditrisk.spark.parity import compare_frames, parity_passed  # noqa: E402
from creditrisk.spark.session import from_pandas, local_session, to_pandas  # noqa: E402

pytestmark = pytest.mark.spark
RTOL = 1e-12


@pytest.fixture(scope="module")
def spark():
    with local_session("creditrisk-tests") as session:
        yield session


def client(**changes):
    """One cleaned row with no delays, nothing billed and nothing paid, then ``changes``."""
    row = {"LIMIT_BAL": 50_000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 30}
    row |= dict.fromkeys(PAY_COLS, 0) | dict.fromkeys(BILL_COLS, 0) | dict.fromkeys(PAYAMT_COLS, 0)
    return row | changes | {"DEFAULT": 0}


def spark_features_of(spark, rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    return to_pandas(spark_features.build_features_spark(from_pandas(spark, df)))


def check_parity(spark, rows: list[dict]):
    df = pd.DataFrame(rows)
    result = compare_frames(build_features(df), spark_features_of(spark, rows), rtol=RTOL)
    assert parity_passed(result), result


def test_edge_cases_match_pandas(spark):
    rows = [
        client(),  # inactive: every amount is zero
        client(BILL_AMT2=-500, PAY_AMT1=100),  # credit balance: nothing to pay
        client(BILL_AMT2=1_000, PAY_AMT1=2_500, BILL_AMT1=60_000),  # paid more; above the limit
        client(PAY_1=-2, PAY_2=-1, PAY_3=0),  # codes that are not delays
        client(PAY_2=0, PAY_3=2, PAY_5=5),  # delays in July and May, worst 5 months
        client(PAY_1=4, PAY_2=3),  # 3+ grouping
        client(EDUCATION=4, BILL_AMT3=10_000, PAY_AMT2=0, BILL_AMT6=7, PAY_AMT5=7),
    ]
    check_parity(spark, rows)


def test_known_values(spark):
    got = spark_features_of(
        spark,
        [
            client(PAY_2=0, PAY_3=2, PAY_5=5, BILL_AMT2=1_000, PAY_AMT1=250, PAY_1=7),
            client(),
        ],
    )
    first, inactive = got.iloc[0], got.iloc[1]
    assert first["N_DELAY_MONTHS"] == 2
    assert first["MAX_DELAY"] == 5
    assert first["MONTHS_SINCE_DELAY"] == 2  # July is the second month back from September
    assert first["PAY_RATIO_1"] == pytest.approx(0.25)
    assert first["PAY_RATIO_MEAN"] == pytest.approx(0.25)  # the other months had nothing to pay
    assert first["STATUS_SEP"] == "3+"
    assert first["INACTIVE"] == 0
    assert inactive["INACTIVE"] == 1
    assert pd.isna(inactive["MONTHS_SINCE_DELAY"])
    assert pd.isna(inactive["PAY_RATIO_MEAN"])


def test_columns_follow_the_pandas_order(spark):
    got = spark_features_of(spark, [client()])
    assert list(got.columns) == list(build_features(pd.DataFrame([client()])).columns)


def test_full_training_data_matches_pandas(spark):
    train = load_train()
    got = to_pandas(spark_features.build_features_spark(from_pandas(spark, train)))
    result = compare_frames(build_features(train), got, rtol=RTOL)
    assert parity_passed(result), result
    assert result["n_rows"] == len(train)


def test_batch_score_and_band_match_the_published_card(spark):
    table, _, edges = load_scorecard()
    train = load_train()
    expected_score = score(table, build_features(train)).to_numpy()
    features = spark_features.build_features_spark(from_pandas(spark, train))
    scored = to_pandas(spark_scoring.score_spark(features, table, edges))
    assert np.array_equal(scored["score"].to_numpy(), expected_score)
    assert np.array_equal(scored["band"].to_numpy(), assign_band(expected_score, edges))


def test_scoring_handles_missing_ratios_and_bin_edges(spark):
    table, _, edges = load_scorecard()
    # A limit exactly on a bin edge (45,000 starts a bin) and every payment ratio missing.
    rows = [client(LIMIT_BAL=45_000), client(LIMIT_BAL=44_999, BILL_AMT2=100, PAY_AMT1=100)]
    df = pd.DataFrame(rows)
    expected = score(table, build_features(df)).to_numpy()
    features = spark_features.build_features_spark(from_pandas(spark, df))
    got = to_pandas(spark_scoring.score_spark(features, table, edges))
    assert np.array_equal(got["score"].to_numpy(), expected)
