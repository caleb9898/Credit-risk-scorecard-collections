"""The Phase 10 report must add up: transitions, buckets, capture and simulation agree."""

import numpy as np
import pandas as pd
import pytest

from creditrisk.data.split import load_train
from creditrisk.strategy.report import collections_report


@pytest.fixture(scope="module")
def out():
    train = load_train()
    rng = np.random.default_rng(0)  # made-up PDs: only the arithmetic is checked here
    pds = pd.DataFrame(
        rng.uniform(0.05, 0.6, (len(train), 2)), train.index, ["lightgbm", "logistic"]
    )
    return collections_report(train, pds, n_boot=20)


def test_transitions_add_up(out):
    for name, block in out["EMPIRICAL"]["transitions"].items():
        pooled = np.array(block["periods"]["apr_aug"]["counts"])
        months = sum(
            np.array(block["by_month"][m]["counts"])
            for m in ("apr_may", "may_jun", "jun_jul", "jul_aug")
        )
        assert np.array_equal(pooled, months), name
        assert pooled.sum() == 4 * out["n_accounts"]
        shares = np.array(block["periods"]["apr_aug"]["shares"], dtype=float)
        assert np.allclose(shares.sum(axis=1), 1)


def test_merging_the_current_codes_does_not_change_the_cure_rate(out):
    # Cure = moving to any current state, so it cannot depend on how the current codes are split.
    rates = {
        name: {r["state"]: r for r in block["periods"]["apr_aug"]["rates"]}
        for name, block in out["EMPIRICAL"]["transitions"].items()
    }
    for state in out["ASSUMPTIONS"]["late_states"]:
        assert rates["main"][state]["to_current"] == pytest.approx(
            rates["current_merged"][state]["to_current"]
        )


def test_roll_to_default_covers_every_account(out):
    for months in out["EMPIRICAL"]["roll_to_default"].values():
        for rows in months.values():
            assert sum(r["n"] for r in rows) == out["n_accounts"]
            assert sum(r["defaults"] for r in rows) == out["n_defaults"]


def test_capture_rates_are_consistent(out):
    capture = out["EMPIRICAL"]["capture"]
    assert capture["rules"]["random"]["capture"] == pytest.approx(capture["capacities"])
    for rule in capture["rules"].values():
        assert all(0 <= v <= 1 for v in rule["capture"])
    for name, curve in capture["curves"].items():
        if name != "capacities":
            assert np.all(np.diff(curve) >= -1e-12) and curve[-1] == pytest.approx(1)


def test_segmentation_covers_every_account(out):
    seg = out["EMPIRICAL"]["segmentation"]
    assert sum(c["n"] for c in seg["cells"]) == out["n_accounts"]
    assert sum(b["n"] for b in seg["bands"]) == out["n_accounts"]
    assert sum(t["share_accounts"] for t in seg["treatments"]) == pytest.approx(1)
    assert sum(t["share_defaulters"] for t in seg["treatments"]) == pytest.approx(1)


def test_simulation_is_zero_without_uplift_and_break_even_divides_by_contacts(out):
    for row in out["SIMULATION"]["grid"]:
        if row["uplift"] == 0:
            assert row["avoided_loss"] == 0
        assert row["break_even_cost"] == pytest.approx(row["avoided_loss"] / row["contacted"])


def test_incremental_break_even_starts_at_the_average(out):
    grid, steps = out["SIMULATION"]["grid"], out["SIMULATION"]["incremental_break_even"]
    first = min(r["capacity"] for r in grid)
    for step in steps:
        if step["capacity"] == first:
            row = [
                r
                for r in grid
                if (r["rule"], r["capacity"], r["uplift"]) == (step["rule"], first, step["uplift"])
            ][0]
            assert step["break_even"] == pytest.approx(row["break_even_cost"])
