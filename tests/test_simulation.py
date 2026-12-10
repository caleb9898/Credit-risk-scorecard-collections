import numpy as np
import pytest

from creditrisk.strategy import simulation as sim

Y = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
PRIORITY = np.linspace(1, 0, 10)
EAD = np.array([100.0, 300.0, 50, 50, 200, 50, 50, 50, 50, 50])


def test_simulation_known_answer():
    # Capacity 30%: the first three accounts, two of which default with EAD 100 + 300.
    out = sim.simulate(Y, PRIORITY, EAD, capacity=0.3, uplift=0.1, lgd=0.5)
    assert out["contacted"] == 3
    assert out["captured_defaults"] == pytest.approx(2)
    assert out["prevented_defaults"] == pytest.approx(0.2)
    assert out["avoided_loss"] == pytest.approx(0.1 * 0.5 * 400)
    assert out["break_even_cost"] == pytest.approx(20 / 3)


def test_no_uplift_means_no_benefit():
    out = sim.simulate(Y, PRIORITY, EAD, capacity=0.5, uplift=0.0, lgd=0.55)
    assert out["prevented_defaults"] == 0 and out["break_even_cost"] == 0


def test_benefit_is_linear_in_uplift_and_lgd():
    a = sim.simulate(Y, PRIORITY, EAD, capacity=0.5, uplift=0.05, lgd=0.4)
    b = sim.simulate(Y, PRIORITY, EAD, capacity=0.5, uplift=0.10, lgd=0.8)
    assert b["avoided_loss"] == pytest.approx(4 * a["avoided_loss"])


@pytest.mark.parametrize("name, value", [("uplift", 1.5), ("lgd", -0.1), ("capacity", 0.0)])
def test_inputs_outside_range_are_rejected(name, value):
    kwargs = {"capacity": 0.3, "uplift": 0.1, "lgd": 0.5, name: value}
    with pytest.raises(ValueError):
        sim.simulate(Y, PRIORITY, EAD, **kwargs)


def test_ties_at_the_cut_off_are_shared_in_expectation():
    # All four accounts tie; two contacts take half of each in expectation.
    y = np.array([1, 0, 1, 0])
    ead = np.array([100.0, 50, 300, 50])
    out = sim.simulate(y, np.zeros(4), ead, capacity=0.5, uplift=1.0, lgd=1.0)
    assert out["captured_defaults"] == pytest.approx(1.0)
    assert out["avoided_loss"] == pytest.approx(200.0)


def test_incremental_break_even_known_answer():
    rows = [
        {"contacted": 10, "avoided_loss": 100.0},
        {"contacted": 30, "avoided_loss": 160.0},
    ]
    # First step: 100 / 10; second: (160 - 100) / (30 - 10).
    assert sim.incremental_break_even(rows) == pytest.approx([10.0, 3.0])
