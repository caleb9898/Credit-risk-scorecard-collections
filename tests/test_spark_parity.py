"""Known-answer tests for the pandas-vs-Spark parity check (they run without Spark)."""

import numpy as np
import pandas as pd
import pytest

from creditrisk.spark.parity import compare_frames, parity_passed


def frames():
    expected = pd.DataFrame(
        {
            "n": [1, 2, 3],
            "cat": ["a", "b", "3+"],
            "x": [0.1, np.nan, 1 / 3],
        }
    )
    return expected, expected.copy()


def test_identical_frames_pass():
    expected, got = frames()
    result = compare_frames(expected, got, rtol=1e-12)
    assert parity_passed(result)
    assert result["columns"]["x"] == {
        "kind": "float",
        "same_kinds": True,
        "same_missing": True,
        "n_missing": 1,
        "max_abs_diff": 0.0,
        "max_rel_diff": 0.0,
        "equal": True,
    }
    assert result["columns"]["n"]["kind"] == "exact"
    assert result["n_rows"] == 3


def test_float_difference_within_tolerance_passes_and_is_reported():
    expected, got = frames()
    got.loc[2, "x"] = 1 / 3 * (1 + 1e-14)
    result = compare_frames(expected, got, rtol=1e-12)
    assert result["columns"]["x"]["equal"]
    assert result["columns"]["x"]["max_rel_diff"] == pytest.approx(1e-14, rel=1e-2)


def test_float_difference_beyond_tolerance_fails():
    expected, got = frames()
    got.loc[0, "x"] = 0.1 + 1e-6
    assert not parity_passed(compare_frames(expected, got, rtol=1e-12))


def test_missing_in_different_cells_fails():
    expected, got = frames()
    got.loc[1, "x"] = 0.0
    result = compare_frames(expected, got, rtol=1e-12)
    assert not result["columns"]["x"]["same_missing"]
    assert not parity_passed(result)


def test_none_counts_as_missing_like_nan():
    # Spark returns None for null; pandas uses NaN. Both mean "missing".
    expected, got = frames()
    got["x"] = got["x"].astype(object)
    got.loc[1, "x"] = None
    assert parity_passed(compare_frames(expected, got, rtol=1e-12))


def test_exact_columns_must_match_exactly():
    expected, got = frames()
    got.loc[2, "cat"] = "3"
    assert not parity_passed(compare_frames(expected, got, rtol=1e-12))
    expected, got = frames()
    got.loc[0, "n"] = 9
    assert not parity_passed(compare_frames(expected, got, rtol=1e-12))


def test_different_columns_or_rows_are_rejected():
    expected, got = frames()
    with pytest.raises(ValueError, match="columns"):
        compare_frames(expected, got.drop(columns="x"), rtol=1e-12)
    with pytest.raises(ValueError, match="rows"):
        compare_frames(expected, got.iloc[:2], rtol=1e-12)


def test_a_number_and_the_same_number_as_text_are_not_equal():
    expected, got = frames()
    got["n"] = got["n"].astype(str)  # 1 -> "1"
    result = compare_frames(expected, got, rtol=1e-12)
    assert not result["columns"]["n"]["same_kinds"]
    assert not parity_passed(result)


def test_integers_in_a_float_column_are_a_different_kind():
    expected = pd.DataFrame({"x": [1.0, 2.0]})
    got = pd.DataFrame({"x": pd.Series([1, 2], dtype=object)})
    assert not parity_passed(compare_frames(expected, got, rtol=1e-12))
