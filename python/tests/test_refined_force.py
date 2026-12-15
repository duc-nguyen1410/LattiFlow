"""Force and torque on bounce-back walls of the block-refined solver (Python API)."""
import numpy as np
import pytest

import lattiflow


def channel_with_cylinder(x, y, wall, cyl, ny=32, centre=(20.3, 14.6), radius=4.2):
    ids = np.where((y < 1) | (y > ny - 1), wall, 0)
    return np.where(np.hypot(x - centre[0], y - centre[1]) < radius, cyl, ids)


def test_one_level_equals_solver():
    """No refinement: the momentum-exchange force of Solver (round-off)."""
    reg = lattiflow.Solver((64, 32), tau=0.8, device="cpu")
    ref = lattiflow.RefinedSolver((64, 32), tau=0.8, device="cpu")
    wall, cyl = reg.add_boundary("wall"), reg.add_boundary("wall")
    assert (ref.add_boundary("wall"), ref.add_boundary("wall")) == (wall, cyl)
    x, y = np.meshgrid(np.arange(64) + 0.5, np.arange(32) + 0.5, indexing="ij")
    reg.geometry = channel_with_cylinder(x, y, wall, cyl)
    ref.build(geometry=lambda x, y: channel_with_cylinder(x, y, wall, cyl))
    reg.body_force = ref.body_force = (2e-5, 0)
    reg.run(200)
    ref.run(200)
    for id in (wall, cyl):
        (f1, t1), (f2, t2) = reg.boundary_force(id, (20.3, 14.6)), ref.boundary_force(id, (20.3, 14.6))
        assert f2.shape == (2,) and np.ndim(t2) == 0  # the shape Solver returns
        assert np.allclose(f1, f2, rtol=0, atol=1e-12 * np.linalg.norm(f1))
        assert t2 == pytest.approx(t1, rel=1e-12)


@pytest.mark.parametrize("lattice, shape, lo, hi", [
    ("D2Q9", (32, 32), (0, 0), (32, 16)),
    ("D3Q19", (16, 32, 16), (0, 0, 0), (16, 16, 16)),
])
def test_pressure_on_walls_of_two_levels(lattice, shape, lo, hi):
    """Fluid at rest: rho / 3 per unit area on a wall of level 1 and of level 0."""
    s = lattiflow.RefinedSolver(shape, lattice=lattice, tau=0.8, device="cpu")
    bottom, top = s.add_boundary("wall"), s.add_boundary("wall")
    s.build(geometry=lambda x, y, z=None: np.where(y < 1, bottom, np.where(y > 31, top, 0)),
            refine=[(lo, hi, 1)])
    assert s.num_levels == 2
    s.run(2)
    area = np.prod(shape) / 32
    for id, sign in ((bottom, -1), (top, 1)):
        force, torque = s.boundary_force(id)
        expect = np.zeros(len(shape))
        expect[1] = sign * area / 3
        assert force.shape == (len(shape),) and np.shape(torque) == (() if len(shape) == 2 else (3,))
        np.testing.assert_allclose(force, expect, rtol=0, atol=1e-12 * area)
        tz = torque if len(shape) == 2 else torque[2]
        assert tz == pytest.approx(expect[1] * shape[0] / 2, rel=1e-12)


def test_errors():
    s = lattiflow.RefinedSolver((32, 32), device="cpu")
    wall = s.add_boundary("wall")
    s.build()
    force, torque = s.boundary_force(wall)  # registered, no cell marked
    assert np.all(force == 0) and torque == 0
    with pytest.raises(ValueError, match="boundary_force"):
        s.boundary_force(wall + 1)  # not registered
    for id in (0, 200):  # the fluid id, a porous id
        with pytest.raises(ValueError):
            s.boundary_force(id)
