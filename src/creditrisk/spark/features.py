"""The candidate features of ``creditrisk.features.engineering.build_features`` in Spark (ADR-022).

Same definitions, same column order (see that module and ADR-011). Only built-in Spark functions
are used, no Python UDFs, so Spark can optimise the whole query. Every feature depends only on the
client's own row: nothing is fitted, so the job can run on any set of rows.

Spark 4 runs in ANSI mode by default, where dividing by zero raises an error instead of returning
null, so the payment ratios divide only when the previous month's statement is positive (null
otherwise, like pandas NaN). The utilisation divides by ``LIMIT_BAL``: a zero limit would stop the
job where pandas gives inf, but the smallest limit in the file is 10,000 (data-quality report).
"""

from __future__ import annotations

from functools import reduce

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from creditrisk.data.schema import BILL_COLS, N_MONTHS, PAYAMT_COLS
from creditrisk.features.engineering import FEATURE_SPECS, HISTORY_MONTHS
from creditrisk.spark.session import ROW_ID


def _mean(columns: list[Column]) -> Column:
    """Mean of the non-null values, null if all are null (like pandas ``mean(axis=1)``)."""
    total = reduce(lambda a, b: a + b, [F.coalesce(c, F.lit(0.0)) for c in columns])
    count = reduce(lambda a, b: a + b, [c.isNotNull().cast("int") for c in columns])
    return F.when(count > 0, total / count)


def _status_group(name: str) -> Column:
    """Repayment status as text: -2, -1, 0, 1, 2 and "3+"."""
    return F.when(F.col(name) >= 3, F.lit("3+")).otherwise(F.col(name).cast("string"))


def build_features_spark(df: DataFrame) -> DataFrame:
    """All candidate features of every row of the cleaned data ``df`` (and ``ROW_ID``)."""
    util = {
        f"UTIL_{k}": F.greatest(F.col(f"BILL_AMT{k}"), F.lit(0)) / F.col("LIMIT_BAL")
        for k in range(1, N_MONTHS + 1)
    }
    ratios = {
        f"PAY_RATIO_{k}": F.when(
            F.col(f"BILL_AMT{k + 1}") > 0, F.col(f"PAY_AMT{k}") / F.col(f"BILL_AMT{k + 1}")
        )
        for k in range(1, N_MONTHS)
    }
    history = [F.col(f"PAY_{k}") for k in HISTORY_MONTHS]
    features = {
        "LIMIT_BAL": F.col("LIMIT_BAL"),
        "AGE": F.col("AGE"),
        "EDUCATION": F.col("EDUCATION").cast("string"),
        **util,
        "UTIL_MEAN": _mean(list(util.values())),
        "UTIL_MAX": F.greatest(*util.values()),
        "UTIL_TREND": util["UTIL_1"] - util[f"UTIL_{N_MONTHS}"],
        **ratios,
        "PAY_RATIO_MEAN": _mean(list(ratios.values())),  # skips months with nothing to pay
        "N_DELAY_MONTHS": reduce(lambda a, b: a + b, [(c >= 1).cast("long") for c in history]),
        "MAX_DELAY": F.greatest(*[F.greatest(c, F.lit(0)) for c in history]),
        # Months between September and the latest delay (1 = August); null with no delay.
        "MONTHS_SINCE_DELAY": F.coalesce(
            *[F.when(F.col(f"PAY_{k}") >= 1, F.lit(float(k - 1))) for k in HISTORY_MONTHS]
        ),
        "STATUS_SEP": _status_group("PAY_1"),
        "STATUS_AUG": _status_group("PAY_2"),
        "INACTIVE": reduce(
            lambda a, b: a & b, [F.col(c) == 0 for c in BILL_COLS + PAYAMT_COLS]
        ).cast("long"),
    }
    keep = [F.col(ROW_ID)] if ROW_ID in df.columns else []
    return df.select(*keep, *[features[name].alias(name) for name in FEATURE_SPECS])
