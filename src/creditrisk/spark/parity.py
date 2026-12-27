"""Compare the output of the Spark pipeline with the pandas one, column by column (ADR-022).

Pure pandas, so it is tested without Spark. The criterion was fixed before running Spark:
- integer and text columns must be exactly equal;
- missing cells (pandas NaN, Spark null read back as None) must be the same cells;
- float columns may differ by at most ``rtol`` relative to the pandas value (the order of a sum
  can change the last digit); the largest difference is reported as it is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _column(expected: pd.Series, got: pd.Series, rtol: float) -> dict:
    missing_expected = expected.isna().to_numpy()
    missing_got = got.isna().to_numpy()
    same_missing = bool(np.array_equal(missing_expected, missing_got))
    if pd.api.types.is_float_dtype(expected):
        both = ~(missing_expected | missing_got)
        a = expected.to_numpy(dtype=float)[both]
        b = got.to_numpy(dtype=float)[both]
        abs_diff = np.abs(a - b)
        scale = np.abs(a)
        rel_diff = np.divide(abs_diff, scale, out=abs_diff.copy(), where=scale > 0)
        max_abs = float(abs_diff.max()) if abs_diff.size else 0.0
        max_rel = float(rel_diff.max()) if rel_diff.size else 0.0
        return {
            "kind": "float",
            "same_missing": same_missing,
            "n_missing": int(missing_expected.sum()),
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "equal": same_missing and max_rel <= rtol,
        }
    present = ~missing_expected
    values_equal = bool(
        np.array_equal(
            expected.to_numpy()[present].astype(str), got.to_numpy()[present].astype(str)
        )
    )
    return {
        "kind": "exact",
        "same_missing": same_missing,
        "n_missing": int(missing_expected.sum()),
        "equal": same_missing and values_equal,
    }


def compare_frames(expected: pd.DataFrame, got: pd.DataFrame, rtol: float) -> dict:
    """Per-column comparison of ``got`` (Spark) against ``expected`` (pandas).

    Both frames must have the same columns in the same order and the same index (row keys).
    Exact columns are compared as text, so 1 and "1" would count as equal: the column types are
    checked separately by the tests that build the Spark schema.
    """
    if list(expected.columns) != list(got.columns):
        raise ValueError(f"columns differ: {list(expected.columns)} vs {list(got.columns)}")
    if len(expected) != len(got) or not expected.index.equals(got.index):
        raise ValueError(f"rows differ: {len(expected)} vs {len(got)} or different row keys")
    columns = {name: _column(expected[name], got[name], rtol) for name in expected.columns}
    return {"n_rows": len(expected), "rtol": rtol, "columns": columns}


def parity_passed(result: dict) -> bool:
    """True when every column meets the criterion."""
    return all(column["equal"] for column in result["columns"].values())
