"""A slip wall holds the scalar value it is given, as a no-slip wall does."""

import numpy as np
import pytest

import lattiflow as lf


@pytest.mark.parametrize("kind", ["wall", "free_slip", "partial_slip"])
def test_wall_holds_the_scalar_value(kind):
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=0.1, viscosity=0.01,
                        periodic=(True, False))
    T = sim.add_scalar(0.01)
    sim.set_boundary("y-", kind, scalar=1.0)
    sim.set_boundary("y+", kind, scalar=0.0)
    y = sim.coordinates()[1]
    sim.set_scalar(np.broadcast_to(1.0 - y, sim.shape), T)     # conduction: steady
    sim.run(time=50.0)
    assert np.allclose(sim.scalar(T), 1.0 - y, atol=1e-6)


def test_slip_wall_without_a_value_is_insulated():
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=0.1, viscosity=0.01,
                        periodic=(True, False))
    T = sim.add_scalar(0.01)
    sim.set_boundary("y-", "free_slip")
    sim.set_boundary("y+", "free_slip")
    y = sim.coordinates()[1]
    sim.set_scalar(np.broadcast_to(1.0 - y, sim.shape), T)
    sim.run(time=1000.0)
    assert np.allclose(sim.scalar(T), 0.5, atol=1e-3)          # mixed, nothing lost
