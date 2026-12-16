"""Simulation(ref_length=, ref_velocity=) are length= and velocity=; the density is 1 by default."""
import numpy as np
import pytest

import lattiflow

BOX = dict(x=(-2, 4), y=(-1.5, 1.5), cells=8, viscosity=0.01, periodic=(False, False),
           device="cpu")


def wake(**kw):
    sim = lattiflow.Simulation(**BOX, **kw)
    sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    sim.set_boundary("x+", "pressure", pressure=0.0)
    sim.set_velocity((1.0, 0.05))
    cylinder = sim.add_geometry(lattiflow.circle(centre=(0.0, 0.0), radius=0.5))
    sim.run(time=0.5)
    return sim, np.array(sim.force(cylinder))


@pytest.mark.parametrize("refine", [None, [((-1.0, -1.0), (1.5, 1.0), 1)]])
def test_same_run_as_the_older_names(refine):
    kw = {} if refine is None else dict(refine=refine)
    new, f_new = wake(ref_length=1.0, ref_velocity=1.0, **kw)
    old, f_old = wake(length=1.0, velocity=1.0, density=1.0, **kw)
    assert np.array_equal(new.velocity(), old.velocity())
    assert np.array_equal(f_new, f_old)


def test_density_scales_the_force_only():
    one, f_one = wake(ref_length=1.0, ref_velocity=1.0)
    water, f_water = wake(ref_length=1.0, ref_velocity=1.0, density=1000.0)
    assert np.array_equal(one.velocity(), water.velocity())
    assert f_water == pytest.approx(1000.0 * f_one, rel=1e-12)


def test_errors():
    with pytest.raises(TypeError, match="ref_length or length, not both"):
        lattiflow.Simulation(**BOX, length=1.0, ref_length=1.0, ref_velocity=1.0)
    with pytest.raises(TypeError, match="ref_velocity or velocity, not both"):
        lattiflow.Simulation(**BOX, ref_length=1.0, velocity=1.0, ref_velocity=1.0)
    with pytest.raises(TypeError, match="needs ref_length, ref_velocity"):
        lattiflow.Simulation(**BOX)
