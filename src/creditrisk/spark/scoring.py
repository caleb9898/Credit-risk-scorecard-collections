"""Batch scoring with the published scorecard in Spark (ADR-022).

The points table has 33 rows, so it is written into the query as one CASE expression per feature
instead of joined: the effect is similar to broadcasting a small table (every task gets the points
inside the query), with no shuffle and no range join. The rules follow
``creditrisk.models.scorecard``: a bin holds ``lower <= value < upper``, missing values take the
missing bin, and a band edge belongs to the band above it.
"""

from __future__ import annotations

from functools import reduce

import pandas as pd
from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from creditrisk.spark.session import ROW_ID


def _points(name: str, bins: pd.DataFrame) -> Column:
    """Published points of feature ``name`` for every row."""
    regular = bins[~bins["is_missing"]].sort_values("lower")
    missing = bins.loc[bins["is_missing"], "points"]
    value = F.col(name)
    # Without a missing bin a null would get no points; raise_error stops the job instead.
    expr = F.when(
        value.isNull(),
        F.lit(int(missing.iloc[0]))
        if len(missing)
        else F.raise_error(F.lit(f"{name}: missing value, but no missing bin")),
    )
    for upper, points in zip(regular["upper"].iloc[:-1], regular["points"].iloc[:-1], strict=True):
        expr = expr.when(value < F.lit(float(upper)), F.lit(int(points)))
    return expr.otherwise(F.lit(int(regular["points"].iloc[-1])))


def score_spark(features: DataFrame, table: pd.DataFrame, edges: list[int]) -> DataFrame:
    """Score (higher = safer) and band (1 = riskiest) of every row, plus ``ROW_ID`` if present."""
    points = [_points(name, bins) for name, bins in table.groupby("feature", sort=False)]
    total = reduce(lambda a, b: a + b, points)
    keep = [F.col(ROW_ID)] if ROW_ID in features.columns else []
    scored = features.select(*keep, total.alias("score"))
    return scored.withColumn("band", band_column(F.col("score"), edges))


def band_column(score: Column, edges: list[int]) -> Column:
    """Band of every score (1 = riskiest): one plus the number of edges at or below the score."""
    return reduce(lambda a, b: a + b, [(score >= e).cast("int") for e in edges]) + 1
