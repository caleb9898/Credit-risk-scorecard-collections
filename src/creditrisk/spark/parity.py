"""Compare the output of the Spark pipeline with the pandas one, column by column (ADR-022).

Pure pandas, so it is tested without Spark. The criterion (fixed in the code before the saved run):
- every present cell must hold the same kind of value (integer, float or text), so the number 1
  and the text "1" do not count as equal;
- integer and text columns must be exactly equal;
- missing cells (pandas NaN, Spark null read back as None) must be the same cells;
- float columns may differ by at most ``rtol`` relative to the pandas value (the order of a sum
  can change the last digit); the largest difference is reported as it is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _kind(value) -> str:
    """Kind of a present cell: "int", "float", "text" or "bool" (numpy and Python types alike)."""
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if isinstance(value, (int, np.integer)):
        return "int"
    if isinstance(value, (float, np.floating)):
        return "float"
    if isinstance(value, str):
        return "text"
    return type(value).__name__


def _column(expected: pd.Series, got: pd.Series, rtol: float) -> dict:
    missing_expected = expected.isna().to_numpy()
    missing_got = got.isna().to_numpy()
    same_missing = bool(np.array_equal(missing_expected, missing_got))
    both = ~(missing_expected | missing_got)
    same_kinds = [_kind(v) for v in expected.to_numpy()[both]] == [
        _kind(v) for v in got.to_numpy()[both]
    ]
    if pd.api.types.is_float_dtype(expected):
        a = expected.to_numpy(dtype=float)[both]
        b = got.to_numpy(dtype=float)[both]
        abs_diff = np.abs(a - b)
        scale = np.abs(a)
        rel_diff = np.divide(abs_diff, scale, out=abs_diff.copy(), where=scale > 0)
        max_abs = float(abs_diff.max()) if abs_diff.size else 0.0
        max_rel = float(rel_diff.max()) if rel_diff.size else 0.0
        return {
            "kind": "float",
            "same_kinds": same_kinds,
            "same_missing": same_missing,
            "n_missing": int(missing_expected.sum()),
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
            "equal": same_kinds and same_missing and max_rel <= rtol,
        }
    present = ~missing_expected
    values_equal = bool(
        np.array_equal(
            expected.to_numpy()[present].astype(str), got.to_numpy()[present].astype(str)
        )
    )
    return {
        "kind": "exact",
        "same_kinds": same_kinds,
        "same_missing": same_missing,
        "n_missing": int(missing_expected.sum()),
        "equal": same_kinds and same_missing and values_equal,
    }


def compare_frames(expected: pd.DataFrame, got: pd.DataFrame, rtol: float) -> dict:
    """Per-column comparison of ``got`` (Spark) against ``expected`` (pandas).

    Both frames must have the same columns in the same order and the same index (row keys).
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
