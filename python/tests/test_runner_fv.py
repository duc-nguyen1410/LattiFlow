"""Runner with finite-volume scalars: the result does not depend on the speed of the computer."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import runner


def case(scheme, grid):
    n = 128
    sim = lf.Simulation(size=(1.0, 1.0), ref_length=1.0, cells=n, ref_velocity=1.0, viscosity=0.01, device="cpu", **grid)
    sim.add_scalar(1e-3, scheme=scheme)
    sim.set_velocity(lambda x, y: (np.sin(2 * np.pi * y), np.sin(2 * np.pi * x)))
    sim.set_scalar(lambda x, y: np.sin(2 * np.pi * x), 0)
    return sim


@pytest.mark.parametrize("grid", [pytest.param({}, id="regular"), pytest.param(dict(refine=[]), id="refined")])
@pytest.mark.parametrize("scheme", ["lattice", "fv", "weno5"])
def test_the_pieces_do_not_follow_the_clock(scheme, grid, monkeypatch):
    """The time limit asks the clock before every piece. A clock that runs ten times faster changes the measured
    speed, so it changed the pieces."""
    out, sizes = [], []
    for factor in (1.0, 10.0):
        sim, pieces = case(scheme, grid), []
        run = sim.solver.run
        monkeypatch.setattr(sim.solver, "run", lambda n, run=run: (pieces.append(int(n)), run(n))[1], raising=False)
        monkeypatch.setattr(runner, "_time", Clock(factor))
        runner.Runner(sim, stop_step=150, check=None, progress=1e-3 * factor, wall_time_limit=1e6).run()
        out.append(sim.scalar(0))
        sizes.append(pieces)
    assert sum(sizes[0]) == sum(sizes[1]) == 150
    assert np.array_equal(*out)
    if scheme != "lattice":
        assert sizes[0] == sizes[1]


class Clock:
    """The time module with another speed of its clock."""

    def __init__(self, factor):
        import time
        self.time, self.factor = time, factor

    def perf_counter(self):
        return self.factor * self.time.perf_counter()

    def __getattr__(self, name):
        return getattr(self.time, name)


def test_the_time_limit_still_stops_a_run(monkeypatch):
    """With a clock of 1 ms per step the limit of 7 s falls on step 7000, inside the second piece of 6103 steps."""
    sim = case("fv", {})
    clock = Clock(1.0)
    monkeypatch.setattr(clock, "perf_counter", lambda: 1e-3 * sim.solver.time_step, raising=False)
    monkeypatch.setattr(runner, "_time", clock)
    r = runner.Runner(sim, check=None, progress=None, wall_time_limit=7.0).run()
    assert r.stop_reason == "wall_time_limit" and 7000 <= r.step <= 7001
