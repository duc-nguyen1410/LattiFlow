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


def bed_across(device, refined=False, dim=2, eps=0.4, K=10.0, F=0.0, steps=8000):
    """A bed of 24 cells across a channel without side walls, between an inlet and an outlet at density 1."""
    n, a, b, tau, u = 64, 20, 44, 0.8, 0.002
    shape = (n,) + (16,) * (dim - 1) if refined else (n,) + (4,) * (dim - 1)
    s = (lattiflow.RefinedSolver if refined else lattiflow.Solver)(shape, tau=tau, device=device)
    z = s.add_porous(eps, K, forchheimer=F)
    vel = (u,) + (0.0,) * (dim - 1)
    inlet, outlet = s.add_boundary("velocity", velocity=vel), s.add_boundary("pressure", density=1.0)

    def ids(x, *_):
        i = np.floor(x)
        return np.select([i == 0, i == n - 1, (i >= a) & (i < b)], [inlet, outlet, z], 0)
    if refined:
        s.build(geometry=ids)
        s.set_fields(1.0, lambda x, *_: vel)
    else:
        s.geometry = ids(np.arange(n)[(slice(None),) + (None,) * (dim - 1)] * np.ones(shape)).astype(np.uint8)
        s.set_uniform(1.0, vel)
    s.run(steps)
    line = (slice(None),) + (1,) * (dim - 1)
    p = (s.density()[line] - 1) / 3
    drop = p[a - 3] - p[b + 2]
    v = s.velocity()[0][line][32]
    exact = ((tau - 0.5) / 3 / K * v + F / K**0.5 * v * v) * (b - a)
    return s, z, drop, exact, drop * np.prod(shape[1:])


@pytest.mark.parametrize("device", ["cpu"] + (["gpu"] if lattiflow.gpu_available() else []))
@pytest.mark.parametrize("dim,refined", [(2, False), (2, True), (3, False)])
def test_pressure_drop_of_a_bed_across_a_channel(device, dim, refined):
    """Darcy's law from one side of the bed to the other (without the pressure on the solid part at the
    surface: 0.40 of it), and the force on the bed is the pressure drop times the cross section."""
    s, z, drop, exact, force = bed_across(device, refined, dim)
    assert abs(drop / exact - 1) < 0.03                   # half a cell of the length of 24
    np.testing.assert_allclose(s.boundary_force(z)[0][0], force, rtol=0.01)


def test_pressure_drop_with_the_quadratic_term():
    s, z, drop, exact, force = bed_across("cpu", eps=0.8, F=0.5)
    assert abs(drop / exact - 1) < 0.01


@pytest.mark.parametrize("device", ["cpu"] + (["gpu"] if lattiflow.gpu_available() else []))
@pytest.mark.parametrize("cls", ["Solver", "RefinedSolver"])
def test_uniform_pressure_at_rest(device, cls):
    """A bed in a closed periodic box: a uniform pressure stays at rest, and the mass is kept in a flow."""
    n, eps = 32, 0.3
    s = getattr(lattiflow, cls)((n, n), tau=0.8, device=device)
    z = s.add_porous(eps, 5.0)
    bed = lambda x, y: (np.abs(x - n / 2) < 6) & (np.abs(y - n / 2) < 5)
    X, Y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    p = 0.002
    if cls == "Solver":
        s.geometry = np.where(bed(X, Y), z, 0).astype(np.uint8)
        s.set_fields(1 + 3 * p * np.where(bed(X, Y), eps, 1.0), np.zeros((2, n, n)))
    else:
        s.build(geometry=lambda x, y: np.where(bed(x, y), z, 0))
        s.set_fields(lambda x, y: 1 + 3 * p * np.where(bed(x, y), eps, 1.0), (0.0, 0.0))
    mass = s.density().sum()
    s.run(200)
    assert np.abs(s.velocity()).max() < 1e-14
    s.body_force = (1e-5, 0)
    s.run(500)
    assert np.abs(s.velocity()).max() > 1e-4
    np.testing.assert_allclose(s.density().sum(), mass, rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu"] + (["gpu"] if lattiflow.gpu_available() else []))
@pytest.mark.parametrize("cls", ["Solver", "RefinedSolver"])
@pytest.mark.parametrize("eps,tau", [(0.4, 0.5001), (0.1, 0.501), (0.4, 0.55), (0.8, 0.505)])
def test_surface_of_a_bed_is_stable_at_low_viscosity(device, cls, eps, tau):
    """Small disturbances around a disc and a layer of porous material do not grow, down to tau = 1/2."""
    n = 32
    s = getattr(lattiflow, cls)((n, n), tau=tau, device=device, precision="double")
    z = s.add_porous(eps, 100.0)
    bed = lambda x, y: ((x - 10.2) ** 2 + (y - 15.7) ** 2 < 36) | ((x > 20) & (x < 27))
    X, Y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    if cls == "Solver":
        s.geometry = np.where(bed(X, Y), z, 0).astype(np.uint8)
    else:
        s.build(geometry=lambda x, y: np.where(bed(x, y), z, 0))
    rng = np.random.default_rng(3)
    rho, u = 1 + 1e-6 * rng.standard_normal((n, n)), 1e-6 * rng.standard_normal((2, n, n))
    at = lambda a: a if cls == "Solver" else lambda x, y: a[np.floor(x).astype(int) % n, np.floor(y).astype(int) % n]
    s.set_fields(at(rho), u if cls == "Solver" else lambda x, y: (at(u[0])(x, y), at(u[1])(x, y)))
    s.run(4000)
    assert np.abs(s.velocity()).max() < 5e-6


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
    assert uniform < 2e-3                                                 # measured 1.67e-3
    assert fine < 1.10 * uniform                                          # measured 1.78e-3
    assert coarse < fine                                                  # measured 9.0e-4
