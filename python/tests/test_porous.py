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


def test_bed_in_a_channel_on_two_levels():
    """A bed under clear fluid against the exact Brinkman solution of
    examples/porous_channel.py. The bed (a quarter of the height) lies inside
    the fine level, the coarse level begins in the clear fluid at mid-height."""
    Da, eps, a = 1e-3, 0.6, 0.25
    r = (eps / Da) ** 0.5
    B, C = np.linalg.solve([[np.sinh(r * a), 1 - a], [r * np.cosh(r * a), -1]],
                           [(1 - a * a) / 2 - Da * (1 - np.cosh(r * a)), -a + Da * r * np.sinh(r * a)])

    def exact(y):
        return np.where(y < a, Da * (1 - np.cosh(r * y)) + B * np.sinh(r * y), (1 - y**2) / 2 + C * (y - 1))

    def channel(cells, **options):
        nu, length = 1 / cells, 16 / 30                    # lengths in H, velocities in G H^2 / nu
        sim = lattiflow.Simulation((length, 1.0), ref_length=1.0, cells=cells, ref_velocity=0.5, viscosity=nu,
                                   periodic=(True, False), collision="trt", device="cpu", **options)
        sim.add_geometry(np.array([(0, 0), (length, 0), (length, a), (0, a)]), porosity=eps,
                         permeability=Da, forchheimer=0)
        sim.set_body_force(acceleration=(nu, 0.0))
        sim.run(time=1.0 / nu)
        return sim

    top = exact(np.linspace(0, 1, 1001)).max()
    y = (np.arange(60) + 0.5) / 60
    uniform = np.abs(channel(60).velocity()[0, 0] - exact(y)).max() / top
    sim = channel(30, refine=[((0, 0), (16 / 30, 0.45), 1)])
    y0, y1 = (np.arange(32) - 0.5) / 30, (np.arange(64) - 1.5) / 60       # with the cells of the walls
    level = [sim.solver.level_map(level=k)[0] == k for k in (0, 1)]
    u = [sim.solver.velocity(level=k)[0, 0] * sim.units.factor("velocity") for k in (0, 1)]
    coarse = np.abs(u[0] - exact(y0))[level[0] & (y0 < 1)].max() / top
    fine = np.abs(u[1] - exact(y1))[level[1] & (y1 > 0)].max() / top
    assert y1[level[1]].max() < 0.5 < y0[level[0]].min()                  # the level face is at 0.5
    assert uniform < 2e-3                                                 # measured 1.80e-3
    assert fine < 1.05 * uniform                                          # measured 1.82e-3
    assert coarse < fine                                                  # measured 9.0e-4
