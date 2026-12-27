"""Local Spark session and conversions between pandas and Spark (ADR-006, ADR-022).

Spark runs in local mode on one machine: this stage shows that the pipeline is portable to Spark,
not how it performs at scale. Data moves between pandas and Spark as plain Python rows with an
explicit schema, which avoids depending on PySpark's pandas conversion (it does not fully support
pandas 3 yet, as PySpark 4.3 itself warns) and the job saves no results to disk (on Windows,
writing with Spark needs Hadoop's ``winutils`` binaries).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import types as T

# Column carrying the pandas index through Spark, so rows can be matched after the round trip.
ROW_ID = "ROW_ID"


@contextmanager
def local_session(app_name: str = "creditrisk", cores: int | str = "*") -> Iterator[SparkSession]:
    """A new local Spark session that is always stopped, even if the code inside fails.

    Refuses to start if another session is active: ``getOrCreate`` would silently reuse it, ignore
    these settings and then stop it on exit. Sets ``PYSPARK_PYTHON`` and ``PYSPARK_DRIVER_PYTHON``
    for the rest of the process, so Spark's Python workers use the project's interpreter.
    """
    if SparkSession.getActiveSession() is not None:
        raise RuntimeError("a Spark session is already active; stop it first")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    session = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName(app_name)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")  # 24,000 rows: the default 200 is wasteful
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    try:
        yield session
    finally:
        session.stop()


def from_pandas(spark: SparkSession, df: pd.DataFrame) -> DataFrame:
    """Spark copy of an all-integer pandas frame (the cleaned data), index as ``ROW_ID``."""
    if not all(pd.api.types.is_integer_dtype(t) for t in df.dtypes):
        raise ValueError("from_pandas expects the cleaned data, where every column is an integer")
    schema = T.StructType(
        [T.StructField(ROW_ID, T.LongType(), False)]
        + [T.StructField(name, T.LongType(), False) for name in df.columns]
    )
    rows = [
        (int(index), *map(int, values))
        for index, values in zip(df.index, df.itertuples(index=False), strict=True)
    ]
    return spark.createDataFrame(rows, schema)


def to_pandas(sdf: DataFrame) -> pd.DataFrame:
    """Collect a Spark frame that has ``ROW_ID``; rows sorted by it and ``ROW_ID`` as the index.

    Spark nulls come back as None. Only for small results: in a real job the output would be
    written to storage, not collected on the driver.
    """
    columns = [c for c in sdf.columns if c != ROW_ID]
    rows = sdf.orderBy(ROW_ID).collect()
    index = pd.Index([row[ROW_ID] for row in rows], dtype="int64")
    return pd.DataFrame([[row[c] for c in columns] for row in rows], index=index, columns=columns)
