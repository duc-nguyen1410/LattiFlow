"""Porous zones (Guo & Zhao Brinkman-Forchheimer model) through the Python API."""
import numpy as np
import pytest

import lattiflow


@pytest.mark.parametrize("cls", ["Solver", "RefinedSolver"])
def test_darcy_flow(cls):
    # uniform porous medium, body force G: superficial velocity G K / nu
    eps, K, G, tau = 0.5, 4.0, 1e-5, 0.8
    nu = (tau - 0.5) / 3
    s = getattr(lattiflow, cls)((32, 16), tau=tau, device="cpu")
    z = s.add_porous(eps, K, forchheimer=0)
    assert 128 <= z <= 255
    if cls == "Solver":
        s.geometry = np.full(s.shape, z, np.uint8)
    else:
        s.build(geometry=lambda x, y: np.full(x.shape, z))
    s.body_force = (G, 0)
    s.run(2000)
    np.testing.assert_allclose(s.velocity()[0], G * K / nu, rtol=1e-6)
    # update_porous changes the permeability in place
    s.update_porous(z, eps, K / 2, forchheimer=0)
    s.run(2000)
    np.testing.assert_allclose(s.velocity()[0], G * K / 2 / nu, rtol=1e-6)


def test_ids_and_errors():
    s = lattiflow.Solver((16, 16), device="cpu")
    wall = s.add_boundary("wall")
    z = s.add_porous(0.4, 1.0)
    assert wall < 128 <= z
    with pytest.raises(ValueError):
        s.add_porous(1.5, 1.0)  # porosity > 1
    with pytest.raises(ValueError):
        s.add_porous(0.5, 0.0)  # permeability must be > 0
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = wall
    ids[:, 8:] = z  # porous cells are fluid cells
    s.geometry = ids
    assert s.num_fluid_cells == 16 * 15
    with pytest.raises(ValueError):
        s.geometry = np.full(s.shape, 200, np.uint8)  # unregistered porous id
