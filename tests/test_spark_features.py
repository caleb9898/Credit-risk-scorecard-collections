"""Parity of the Spark feature pipeline and batch scoring with the pandas code (ADR-022).

Needs a local Spark session and Java: run with ``pytest -m spark``.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

from creditrisk.data.schema import (  # noqa: E402
    BILL_COLS,
    PAY_COLS,
    PAYAMT_COLS,
    SENSITIVE_COLS,
    TARGET,
)
from creditrisk.data.split import load_train  # noqa: E402
from creditrisk.features.engineering import build_features  # noqa: E402
from creditrisk.models.scorecard import assign_band, load_scorecard, score  # noqa: E402
from creditrisk.spark import features as spark_features  # noqa: E402
from creditrisk.spark import scoring as spark_scoring  # noqa: E402
from creditrisk.spark.parity import compare_frames, parity_passed  # noqa: E402
from creditrisk.spark.session import from_pandas, local_session, to_pandas  # noqa: E402

pytestmark = pytest.mark.spark
RTOL = 1e-12
TEXT_COLUMNS = {"EDUCATION", "STATUS_SEP", "STATUS_AUG"}
INTEGER_COLUMNS = {"LIMIT_BAL", "AGE", "N_DELAY_MONTHS", "MAX_DELAY", "INACTIVE"}


def train_inputs() -> pd.DataFrame:
    """Training rows without the target and the sensitive attributes, as in the Spark stage."""
    return load_train().drop(columns=[TARGET, *SENSITIVE_COLS])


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


def test_spark_column_types(spark):
    from pyspark.sql import types as T

    df = pd.DataFrame([client()])
    schema = {
        f.name: f.dataType
        for f in spark_features.build_features_spark(from_pandas(spark, df)).schema
    }
    for name, kind in schema.items():
        if name in TEXT_COLUMNS:
            assert isinstance(kind, T.StringType), name
        elif name in INTEGER_COLUMNS or name == "ROW_ID":
            assert isinstance(kind, T.LongType), name
        else:
            assert isinstance(kind, T.DoubleType), name


def test_full_training_data_matches_pandas(spark):
    train = train_inputs()
    got = to_pandas(spark_features.build_features_spark(from_pandas(spark, train)))
    result = compare_frames(build_features(train), got, rtol=RTOL)
    assert parity_passed(result), result
    assert result["n_rows"] == len(train)


def test_batch_score_and_band_match_the_published_card(spark):
    table, _, edges = load_scorecard()
    train = train_inputs()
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
    assert np.array_equal(got["band"].to_numpy(), assign_band(expected, edges))


def test_band_edges_belong_to_the_band_above(spark):
    from pyspark.sql import functions as F

    _, _, edges = load_scorecard()
    scores = sorted({s for e in edges for s in (e - 1, e)} | {0, 1000})
    sdf = spark.createDataFrame([(s, s) for s in scores], "ROW_ID long, score long")
    got = to_pandas(sdf.select("ROW_ID", spark_scoring.band_column(F.col("score"), edges)))
    assert np.array_equal(got.iloc[:, 0].to_numpy(), assign_band(scores, edges))


def test_missing_value_without_a_missing_bin_stops_the_job(spark):
    table, _, edges = load_scorecard()
    no_missing_bin = table[~(table["feature"].eq("PAY_RATIO_1") & table["is_missing"])]
    df = pd.DataFrame([client()])  # nothing billed: PAY_RATIO_1 is missing
    features = spark_features.build_features_spark(from_pandas(spark, df))
    with pytest.raises(Exception, match="no missing bin"):
        to_pandas(spark_scoring.score_spark(features, no_missing_bin, edges))


def test_session_refuses_to_reuse_an_active_one(spark):
    with pytest.raises(RuntimeError, match="already active"), local_session("second"):
        pass
