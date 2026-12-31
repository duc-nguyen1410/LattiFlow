"""The warning for a large constant part in a force formula (reactions.constant_force): on the lattice the pressure
that holds it is a density difference."""
import warnings

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import reactions

GRIDS = [pytest.param({}, id="regular"), pytest.param(dict(refine=[]), id="refined")]


def simulation(formula, speed=0.1, periodic=(True, False), **grid):
    """Water between two plates, warm below, with the buoyancy ``formula``."""
    sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.05, lattice_velocity=speed,
                        periodic=periodic, device="cpu", **grid)
    sim.add_scalar(0.05, name="T")
    sim.set_body_force_field(acceleration=lf.formula(formula))
    sim.set_velocity(lambda x, y: (0.0 * x, 0.0 * y))
    sim.set_scalar(lambda x, y: 1 - y, "T")
    return sim


def warned(sim):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sim.run(steps=1)
        sim.run(steps=1)
    return [str(w.message) for w in record if "large constant part" in str(w.message)]


@pytest.mark.parametrize("grid", GRIDS)
def test_warns_once_and_names_the_number_to_subtract(grid):
    sim = simulation(lambda T: (0.0, T - 10.5), **grid)     # mean -10: density 3 * 0.1^2 * 10 = 0.3
    text, = warned(sim)
    assert "subtract -10 from the y component" in text
    assert [f.check for f in lf.check(sim)].count("constant_force") == 1
    sim = simulation(lambda T: (0.0, T - 0.5), **grid)
    assert not warned(sim)
    assert "constant_force" not in [f.check for f in lf.check(sim)]


@pytest.mark.parametrize("grid", GRIDS)
def test_the_estimate_is_the_density_difference_of_the_run(grid):
    sim = simulation(lambda T: (0.0, 0.0 * T - 5.0), **grid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.run(steps=1)                            # a refined grid has its values from here on
        expected, axis, mean = reactions.constant_force(sim.solver)
        sim.run(time=10.0)
    assert (axis, mean) == (1, pytest.approx(-5.0))
    assert np.ptp(sim.density()) == pytest.approx(expected, rel=0.1)     # 15 of 16 distances between centres


def test_no_warning_where_the_constant_part_drives_the_flow():
    assert not warned(simulation(lambda T: (20.0 + 0.0 * T, 0.0)))       # along the periodic axis
    a = 100.0
    sim = simulation(lambda T, u, v: (0.0 * T, -a * (v - 0.001)))        # the drag itself is no constant part
    assert reactions.constant_force(sim.solver)[2] == pytest.approx(0.1)


def test_ice_has_no_part_in_the_mean_but_in_the_height():
    sim = simulation(lambda T: (0.0, T - 0.5))
    sim.set_scalar(lambda x, y: np.where(y < 0.5, 1.0, 0.0), "T")
    sim.add_ice(lambda x, y: y > 0.5, temperature="T", latent_heat=80.0)
    density, axis, mean = reactions.constant_force(sim.solver)
    assert (axis, mean) == (1, pytest.approx(0.5))
    assert density == pytest.approx(3 * 0.1**2 * 0.5)   # over the whole height: the ice can melt
