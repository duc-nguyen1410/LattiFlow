"""The warning for a drag in a force formula that the time step does not hold (reactions.drag_limit)."""
import warnings

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import reactions, runner

GRIDS = [pytest.param({}, id="regular"), pytest.param(dict(refine=[]), id="refined")]
# collision, tau, the k that a run holds, the k that it does not (measured by runs; "les": plain BGK with an eddy
# viscosity, which a weak flow does not have)
LIMITS = [("bgk", 0.8, 0.30, 0.40), ("bgk", 0.51, 0.015, 0.03), ("trt", 0.51, 0.30, 0.40), ("trt", 0.8, 0.30, 0.40),
          ("bgk", 2.0, 0.18, 0.24), ("trt", 0.501, 0.23, 0.27), ("mrt", 0.502, 0.27, 0.31), ("les", 0.51, 0.015, 0.15),
          ("hrr", 0.501, 0.30, 0.40)]


def solver(k, collision="bgk", tau=0.8, n=32, **grid):
    if collision == "les":
        collision, grid["smagorinsky"] = "bgk", 0.16
    s = lf.Solver((n, n), tau=tau, collision=collision, device="cpu", precision="double", **grid)
    s.set_body_force_field(lf.formula(lambda u, v: (-k * u, -k * v)))
    return s


def drags(record):
    return [str(w.message) for w in record if "velocity away per time step" in str(w.message)]


@pytest.mark.parametrize("grid", GRIDS)
@pytest.mark.parametrize("collision, tau, holds, fails", LIMITS)
def test_the_warning_comes_where_the_run_blows_up(grid, collision, tau, holds, fails):
    rng = np.random.default_rng(0)
    u0 = 1e-3 * rng.standard_normal((2, 32, 32))
    for k, stable in ((holds, True), (fails, False)):
        s = solver(k, collision, tau, **grid)
        s.set_fields(np.ones((32, 32)), u0)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            s.run(1)
            s.run(6000)
        assert len(drags(record)) == (0 if stable else 1)  # once
        largest = np.abs(np.nan_to_num(s.velocity(), nan=1e9, posinf=1e9)).max()
        assert largest < 1e-3 if stable else largest > 1e-2
        assert [f.check for f in lf.check(s)].count("drag") == (0 if stable else 1)


def test_a_drag_that_grows_with_the_speed_and_one_with_a_scalar():
    sim = lf.Simulation(size=(1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.05, device="cpu")
    dt = sim.units.dt
    sim.add_scalar(0.05, name="c")
    sim.set_scalar(1.0, "c")

    def rate(formula):
        sim.set_body_force_field(acceleration=lf.formula(formula))
        return reactions.drag_rate(sim.solver)

    a = 0.5 / dt
    assert rate(lambda u, v: (-a * u, 0.0 * v)) == pytest.approx(0.5, rel=1e-6)
    assert rate(lambda u, v, c: (-a * c * u, -2 * a * c * v)) == pytest.approx(1.0, rel=1e-6)
    # quadratic: 2 a |u| at the largest speed expected, which is ref_velocity and not that of the flow at rest
    assert rate(lambda u, v: (-a * u * abs(u), 0.0 * v)) == pytest.approx(1.0, rel=2e-3)
    assert rate(lambda u, v: (a * u, 0.0 * v)) == 0.0  # a push, not a drag
    assert rate(lambda x, y: (x, y)) == 0.0
    assert rate(lambda u, v: (a * v, -a * u)) == 0.0  # a rotation


def test_runner_and_simulation_warn():
    sim = lf.Simulation(size=(1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=0.05, device="cpu")
    a = 0.5 / sim.units.dt
    sim.set_body_force_field(acceleration=lf.formula(lambda u, v: (-a * u, -a * v)))
    with pytest.warns(UserWarning, match="velocity away per time step"):
        runner.Runner(sim, stop_step=2, progress=None, check=None).run()
