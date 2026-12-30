"""The calls of Simulation that replace sim.solver: each against a value known in SI units.

The domain does not start at zero and one lattice unit is 1 of nothing, so a forgotten factor or shift shows.
"""
import numpy as np
import pytest

import lattiflow as lf

GRIDS = pytest.mark.parametrize("grid", ["uniform", "refined"])
U, H, NU, RHO = 0.3, 2.0, 0.05, 7.0


def simulation(grid="uniform", periodic=(True, False), cells=16, x=(1.0, 3.0), y=(-1.0, 1.0), **options):
    if grid == "refined":  # finer in the lower half
        options["refine"] = [((x[0], y[0]), (x[1], 0.5 * (y[0] + y[1])), 1)]
        cells = 32
    return lf.Simulation(x=x, y=y, ref_length=H, cells=cells, ref_velocity=U, viscosity=NU, density=RHO,
                         periodic=periodic, device="cpu", **options)


def shear(x, y):
    """Couette flow between resting and moving wall."""
    return U * (y + 1.0) / H, 0.0 * x


def couette(grid="uniform", **options):
    sim = simulation(grid, **options)
    sim.set_boundary("y+", velocity=(U, 0.0))
    sim.set_velocity(shear)
    return sim


@GRIDS
def test_numbers_of_the_run(grid):
    sim = couette(grid)
    assert sim.steps == 0
    sim.run(steps=8)
    assert sim.steps == 8 and sim.time == pytest.approx(8 * sim.units.dt)
    assert sim.num_cells >= sim.num_fluid_cells > 0
    if grid == "uniform":
        assert sim.num_fluid_cells == 16 * 16
    assert sim.device == "cpu" and sim.precision == "double"
    assert sim.mlups > 0 and sim.run_seconds > 0
    assert sim.mass() == pytest.approx(RHO * 2.0 * H, rel=1e-3)


@GRIDS
def test_derived_quantities_of_couette_flow(grid):
    sim = couette(grid)
    sim.run(steps=20)
    rate = U / H
    inside = np.s_[4:-4, 4:-4]
    np.testing.assert_allclose(sim.vorticity()[inside], -rate, rtol=2e-3)
    np.testing.assert_allclose(sim.dissipation()[inside], NU * rate**2, rtol=4e-3)
    assert sim.kinetic_energy() == pytest.approx(RHO * 0.5 * U**2 / 3 * 2.0 * H, rel=1e-2)
    assert sim.enstrophy() == pytest.approx(0.5 * rate**2 * 2.0 * H, rel=5e-2)
    assert sim.vorticity().shape == sim.velocity()[0].shape


def test_vorticity_on_a_level():
    sim = couette("refined")
    sim.run(steps=4)
    assert sim.vorticity(level=0).shape == sim.velocity(level=0)[0].shape == sim.shape
    np.testing.assert_allclose(sim.vorticity(level=0)[4:-4, 4:-4], -U / H, rtol=5e-3)


@GRIDS
def test_averages(grid):
    sim = simulation(grid, periodic=(True, True))
    sim.add_scalar(0.02, initial=3.0, name="T")
    sim.set_body_force((0.4, 0.0))  # u = U + 0.4 t
    sim.set_velocity((U, 0.0))
    dt = sim.units.dt
    sim.start_averaging(("velocity", "pressure", "density", "T"), every=2 * dt)
    sim.run(steps=8)  # samples after 2, 4, 6 and 8 steps
    sim.stop_averaging()
    sim.run(steps=8)
    t = dt * np.array([2, 4, 6, 8])
    u = sim.time_average()
    assert u.shape == sim.velocity().shape
    np.testing.assert_allclose(u[0], U + 0.4 * t.mean(), rtol=1e-6)
    np.testing.assert_allclose(sim.time_average("pressure"), 0.0, atol=1e-6)
    np.testing.assert_allclose(sim.time_average("density"), RHO, rtol=1e-9)
    np.testing.assert_allclose(sim.time_average("T"), 3.0, rtol=1e-9)
    stress = sim.reynolds_stress()
    assert stress.shape == (2, 2) + u.shape[1:]
    np.testing.assert_allclose(stress[0, 0], (0.4 * t).var(), rtol=1e-4)
    np.testing.assert_allclose(stress[1, 1], 0.0, atol=1e-10)
    with pytest.raises(ValueError, match="every"):
        sim.start_averaging("velocity", every=0.1 * dt)


@GRIDS
def test_update_boundary_keeps_what_is_not_named(grid):
    sim = simulation(grid)
    sim.add_scalar(0.05, name="T")
    top = sim.set_boundary("y+", velocity=(U, 0.0), scalar={"T": 2.0})
    sim.set_boundary("y-", scalar={"T": 0.0})
    sim.update_boundary(top, velocity=(0.5 * U, 0.0))
    other = simulation(grid)
    other.add_scalar(0.05, name="T")
    other.set_boundary("y+", velocity=(0.5 * U, 0.0), scalar={"T": 2.0})
    other.set_boundary("y-", scalar={"T": 0.0})
    for s in (sim, other):
        s.run(steps=50)
    np.testing.assert_array_equal(sim.velocity(), other.velocity())
    np.testing.assert_array_equal(sim["T"], other["T"])
    assert sim["T"].max() > 0.5
    with pytest.raises(TypeError, match="speed"):
        sim.update_boundary(top, speed=1.0)
    with pytest.raises(ValueError, match="not a boundary"):
        sim.update_boundary(99, velocity=(0.0, 0.0))


@GRIDS
def test_boundary_changes_with_a_body(grid):
    """The cells of a face stay as they are, so its values can change after a body was added."""
    sim = simulation(grid)
    top = sim.set_boundary("y+", velocity=(U, 0.0))
    sim.set_boundary("y-")
    sim.add_geometry(lf.circle((2.0, 0.0), 0.3))
    sim.run(steps=50)
    fast = np.abs(sim.velocity()).max()
    sim.update_boundary(top, velocity=(0.0, 0.0))
    sim.run(steps=50)
    assert 0.0 < np.abs(sim.velocity()).max() < 0.8 * fast


@GRIDS
def test_boundary_inside_the_domain(grid):
    """Marked cells act as the same walls at the faces; a new velocity reaches them."""
    sim = simulation(grid)
    wall = sim.add_boundary("wall", velocity=(U, 0.0))
    ids = np.zeros(sim.shape, dtype=int)
    n = sim.shape[1] // 4  # the upper quarter is solid and moves
    ids[:, -n:] = wall
    sim.set_geometry(ids)
    np.testing.assert_array_equal(sim.geometry(), ids)
    sim.run(20.0)
    gap = 0.75 * H
    y = sim.coordinates()[1]
    fluid = y < -1.0 + gap
    exact = U * (y[fluid] + 1.0) / gap
    np.testing.assert_allclose(sim.velocity()[0][:, fluid], np.broadcast_to(exact, (len(ids) * (
        2 if grid == "refined" else 1), fluid.sum())), atol=0.02 * U)
    assert sim.force(wall)[0] == pytest.approx(-RHO * NU * U / gap * 2.0, rel=0.03)
    sim.update_boundary(wall, velocity=(0.0, 0.0))
    sim.run(40.0)
    assert np.abs(sim.velocity()).max() < 0.02 * U
    with pytest.raises(ValueError, match="function of time"):
        sim.add_boundary("wall", velocity=lambda t: (t, 0.0))


def test_set_geometry_errors():
    sim = simulation()
    wall = sim.add_boundary("wall")
    with pytest.raises(ValueError, match="shape"):
        sim.set_geometry(np.zeros((3, 3), dtype=int))
    with pytest.raises(ValueError, match="integers"):
        sim.set_geometry(np.zeros(sim.shape))
    ids = np.zeros(sim.shape, dtype=int)
    ids[3, 3] = wall
    sim.set_geometry(ids)
    with pytest.raises(RuntimeError, match="before set_geometry"):
        sim.set_boundary("y+", velocity=(U, 0.0))
    sim.add_geometry(lf.circle((2.0, 0.0), 0.3))
    with pytest.raises(RuntimeError, match="before add_geometry"):
        sim.set_geometry(ids)


def test_porous_medium():
    """Darcy flow: u = K / nu * acceleration, also after the medium changes."""
    sim = simulation(periodic=(True, True))
    K, g = 4e-4, 0.5
    medium = sim.add_porous(0.8, K, forchheimer=0.0)
    sim.set_geometry(np.full(sim.shape, medium))
    sim.set_body_force((g, 0.0))
    sim.run(1.0)
    np.testing.assert_allclose(sim.velocity()[0], K / NU * g, rtol=1e-3)
    sim.update_porous(medium, 0.8, 2 * K, forchheimer=0.0)
    sim.run(1.0)
    np.testing.assert_allclose(sim.velocity()[0], 2 * K / NU * g, rtol=1e-3)


@GRIDS
def test_torque_about_a_point(grid):
    """The torque changes with the point as torque(b) = torque(a) + (a - b) x force."""
    sim = simulation(grid, periodic=(True, True))
    body = sim.add_geometry(lf.circle((2.0, -0.5), 0.25), method="staircase")
    sim.set_velocity((U, 0.4 * U))
    sim.run(steps=40)
    f = sim.force(body)
    a, b = np.array([2.0, -0.5]), np.array([1.2, 0.7])
    d = a - b
    assert abs(d[0] * f[1] - d[1] * f[0]) > 1e-3 * np.abs(f).max()
    assert sim.torque(body, b) == pytest.approx(sim.torque(body, a) + d[0] * f[1] - d[1] * f[0], rel=1e-6)
    assert sim.torque(body) == pytest.approx(sim.torque(body, (0.0, 0.0)))


@GRIDS
def test_checkpoint(grid, tmp_path):
    a, b = couette(grid), couette(grid)
    a.run(steps=10)
    a.save_checkpoint(tmp_path / "state.chk")
    b.load_checkpoint(tmp_path / "state.chk")
    assert b.steps == 10 and b.time == pytest.approx(a.time)
    a.run(steps=5)
    b.run(steps=5)
    np.testing.assert_array_equal(a.velocity(), b.velocity())


@GRIDS
def test_nusselt_of_pure_conduction(grid):
    sim = simulation(grid)
    sim.add_scalar(0.05, name="S")
    T = sim.add_scalar(0.05, name="T", buoyancy=(0.0, 1e-6))
    sim.set_boundary("y-", scalar={"T": 1.0, "S": 0.0})
    sim.set_boundary("y+", scalar={"T": 0.0, "S": 0.0})
    sim.set_scalar(lambda x, y: 0.5 * (1.0 - y), T)
    sim.run(steps=20)
    nu = sim.nusselt("T")
    assert nu["wall"] == pytest.approx(1.0, rel=1e-2)
    assert nu["volume"] == pytest.approx(1.0, rel=1e-2)
    assert nu["height"] == pytest.approx(H) and nu["delta"] == pytest.approx(1.0)
    assert sim.nusselt("T", height=2 * H)["wall"] == pytest.approx(2 * nu["wall"])
