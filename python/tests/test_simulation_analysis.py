"""The results that Simulation gives in SI units: reductions, derivatives, statistics, probes and
files for ParaView, each against a value known in SI units, on a regular and on a refined grid.

The domain does not start at zero and one lattice unit is 1 of nothing, so a forgotten factor or shift shows.
"""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import runner
from test_simulation_complete import GRIDS, H, NU, RHO, U, couette, simulation
from test_vtk import read_vti


def grid_of(sim, level=None):
    return np.meshgrid(*sim.coordinates(level), indexing="ij")


def box(dim=2, **options):
    """A resting fluid between walls on every side, 2 m wide."""
    return lf.Simulation(size=(2.0,) * dim, ref_length=2.0, cells=12, ref_velocity=U, viscosity=NU, density=RHO,
                         periodic=(False,) * dim, device="cpu", **options)


# ---- reductions ----------------------------------------------------------------------
@GRIDS
def test_integrals_means_and_norms_of_an_array(grid):
    sim = simulation(grid)                      # x from 1 to 3, y from -1 to 1
    x, y = grid_of(sim)
    h = x[1, 0] - x[0, 0]
    assert sim.integrate(np.ones_like(x)) == pytest.approx(4.0)
    assert sim.integrate(x) == pytest.approx(8.0)
    np.testing.assert_allclose(sim.integrate(np.stack([x, 0 * y])), (8.0, 0.0), atol=1e-12)
    assert sim.mean(x) == pytest.approx(2.0)
    assert sim.rms(y) == pytest.approx(np.sqrt(np.mean(y**2)))
    assert sim.norm(x, 1) == pytest.approx(8.0)
    assert sim.norm(x) == pytest.approx(np.sqrt((x**2).sum() * h**2))
    assert sim.norm(x, np.inf) == pytest.approx(3.0 - h / 2)
    value, place = sim.max(x + 2 * y)
    assert value == pytest.approx(5.0 - 1.5 * h) and place == pytest.approx((3 - h / 2, 1 - h / 2))
    value, place = sim.min(x + 2 * y)
    assert value == pytest.approx(-1.0 + 1.5 * h) and place == pytest.approx((1 + h / 2, -1 + h / 2))


@GRIDS
def test_regions(grid):
    sim = simulation(grid)
    x, y = grid_of(sim)
    one = np.ones_like(x)
    assert sim.integrate(one, region=((1.5, None), (2.5, 0.0))) == pytest.approx(1.0)
    assert sim.integrate(one, region=(x > 2.0) & (y > 0.0)) == pytest.approx(1.0)
    assert sim.mean(x, region=((2.0, -1.0), (3.0, 1.0))) == pytest.approx(2.5)
    if grid == "refined":
        assert sim.integrate(np.ones(sim.shape), region=((1.5, None), (2.5, 0.0)), level=0) == pytest.approx(1.0)


@GRIDS
def test_fields_by_name(grid):
    sim = couette(grid)
    sim.add_scalar(0.02, initial=3.0, name="T")
    sim.run(steps=4)
    u, y = sim.velocity(), sim.coordinates()[1]
    np.testing.assert_allclose(sim.mean("velocity"), u.mean((1, 2)), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(sim.mean("u"), sim.mean("velocity"))
    assert sim.mean("density") == pytest.approx(sim.density().mean(), rel=1e-12)
    assert sim.mean("pressure") == pytest.approx(sim.pressure().mean(), rel=1e-6, abs=1e-9)
    assert sim.mean("T") == sim.mean(0) == pytest.approx(3.0)
    assert sim.integrate("kinetic_energy_density") * RHO == pytest.approx(sim.kinetic_energy())
    assert sim.integrate("enstrophy_density") == pytest.approx(sim.enstrophy())
    assert sim.mean("dissipation") == pytest.approx(sim.dissipation().mean())
    profile = sim.plane_average("velocity", 1)
    assert profile.shape == (2, len(y))
    if grid == "uniform":                       # else velocity() repeats the coarse cells, plane_average is linear there
        np.testing.assert_allclose(profile[0], u[0].mean(0), rtol=1e-9)
    np.testing.assert_allclose(profile[0], U * (y + 1) / H, rtol=0.05, atol=0.01 * U)
    assert sim.flux_through(0, 2.0) == pytest.approx(U * H / 2, rel=1e-2)        # m^2/s
    assert sim.flux_through(1, 0.0) == pytest.approx(0.0, abs=1e-4)
    np.testing.assert_allclose(sim.surface_integral("velocity", 0, 2.0), (U * H / 2, 0.0), rtol=1e-2, atol=1e-4)
    assert sim.surface_integral("T", 1, -1.0) == pytest.approx(3.0 * 2.0)
    assert sim.reynolds_number(H) == pytest.approx(sim.rms("velocity") * H / NU)
    assert sim.rms("velocity") == pytest.approx(U / 3**0.5, rel=1e-2)


# ---- derivatives and vortices --------------------------------------------------------
@pytest.mark.parametrize("grid", ["uniform", "refined"])
def test_derivatives_of_a_quadratic(grid):
    sim = simulation(grid, periodic=(False, False))
    x, y = grid_of(sim)
    f = x**2 + 3 * x * y
    np.testing.assert_allclose(sim.grad(f), (2 * x + 3 * y, 3 * x), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(sim.laplacian(f), 2.0, rtol=1e-8)
    u = np.stack([x * y, y**2])
    np.testing.assert_allclose(sim.grad(u), ((y, x), (0 * y, 2 * y)), atol=1e-9)
    np.testing.assert_allclose(sim.div(u), 3 * y, atol=1e-9)
    np.testing.assert_allclose(sim.curl(u), -x, rtol=1e-9)
    if grid == "refined":
        x0, y0 = grid_of(sim, 0)
        np.testing.assert_allclose(sim.grad(x0**2, level=0)[0], 2 * x0, rtol=1e-9)


@GRIDS
def test_vortex_criteria_of_a_rigid_rotation(grid):
    sim, w = simulation(grid, periodic=(False, False)), 0.7       # rad/s
    x, y = grid_of(sim)
    u = np.stack([-w * y, w * x])
    np.testing.assert_allclose(sim.strain_rate(u), 0.0, atol=1e-9)
    np.testing.assert_allclose(sim.q_criterion(u), w**2, rtol=1e-8)
    np.testing.assert_allclose(sim.delta_criterion(u), w**6 / 27, rtol=1e-8)
    np.testing.assert_allclose(sim.liutex(u), 2 * w, rtol=1e-6)
    np.testing.assert_allclose(sim.liutex_magnitude(-u), 2 * w, rtol=1e-6)
    np.testing.assert_allclose(sim.omega_criterion(u), 1.0, rtol=2e-3)
    np.testing.assert_allclose(sim.liutex_omega(u), 1.0, rtol=2e-3)
    shear = sim.strain_rate(np.stack([0.4 * y, 0 * x]))
    np.testing.assert_allclose(shear[0, 1], 0.2, rtol=1e-9)
    np.testing.assert_allclose(shear[0, 0], 0.0, atol=1e-9)


def test_vortices_in_3d():
    sim, w = box(3), 0.7
    x, y, z = grid_of(sim)
    u = np.stack([-w * y, w * x, 0 * z])
    np.testing.assert_allclose(sim.lambda2(u), -(w**2), rtol=1e-8)
    np.testing.assert_allclose(sim.liutex(u)[2], 2 * w, rtol=1e-6)
    np.testing.assert_allclose(sim.curl(u)[2], 2 * w, rtol=1e-9)
    assert sim.q_criterion().shape == sim.shape


@GRIDS
def test_the_flow_by_its_name(grid):
    """The default field is the velocity: Couette flow with the shear rate U / H."""
    sim = couette(grid)
    sim.run(steps=20)
    y = sim.coordinates()[1]
    inside, rate = np.s_[4:-4, 4:-4], U / H
    np.testing.assert_allclose(sim.curl()[inside], sim.vorticity()[inside], rtol=1e-9)
    np.testing.assert_allclose(sim.grad("velocity")[0, 1][inside], rate, rtol=2e-3)
    np.testing.assert_allclose(sim.strain_rate()[0, 1][inside], rate / 2, rtol=2e-3)
    np.testing.assert_allclose(sim.q_criterion()[inside], 0.0, atol=1e-3 * rate**2)
    psi = sim.stream_function()
    assert psi[0, 0] == 0.0
    np.testing.assert_allclose((psi[0] - psi[0, 5])[6:-1], (U / (2 * H) * ((y + 1) ** 2 - (y[5] + 1) ** 2))[6:-1],
                               rtol=1e-2)
    tau = sim.wall_shear_stress()                # Pa: the fluid pulls the lower wall along
    np.testing.assert_allclose(tau[0][4:-4, 0], RHO * NU * rate, rtol=1e-2)
    np.testing.assert_allclose(tau[0][4:-4, -1], -RHO * NU * rate, rtol=1e-2)
    np.testing.assert_allclose(tau[:, 4:-4, 4:-4], 0.0)


# ---- heat ----------------------------------------------------------------------------
@GRIDS
def test_heat(grid):
    sim = simulation(grid, periodic=(True, False))
    k, g = 0.02, 0.3
    T = sim.add_scalar(k, buoyancy=(0.0, g), name="T")
    sim.set_boundary("y-", scalar=1.0)
    sim.set_boundary("y+", scalar=0.0)
    sim.set_scalar(lambda x, y: (1 - y) / 2, "T")
    sim.set_velocity(lambda x, y: (0 * x, 0.1 * np.sin(np.pi * x)))
    np.testing.assert_allclose(sim.thermal_dissipation("T")[2:-2, 4:-4], k * 0.25, rtol=1e-6)
    np.testing.assert_allclose(sim.thermal_dissipation(T), sim.thermal_dissipation("T"))
    assert abs(sim.buoyancy_flux()) < 1e-12      # as much warm fluid goes down as up
    sim.set_scalar(lambda x, y: (1 - y) / 2 + 0.1 * np.sin(np.pi * x), "T")
    assert sim.buoyancy_flux() == pytest.approx(g * 0.1 * 0.1 / 2, rel=5e-3)     # measured 0.997, 0.9996 refined
    sim.set_velocity(lambda x, y: (0 * x, 0.1 + 0 * x))
    assert sim.buoyancy_flux() == pytest.approx(g * 0.1 * 0.5, rel=1e-6)
    assert sim.sherwood("T") == sim.nusselt("T")
    assert sim.sherwood("T", delta=2.0, height=1.0)["wall"] == pytest.approx(0.25, rel=1e-9)   # a slope of 1/2 per m


# ---- statistics ----------------------------------------------------------------------
@GRIDS
def test_distributions(grid):
    sim = simulation(grid)
    x, y = grid_of(sim)
    centres, density = sim.pdf(x, bins=4, range=(1, 3))
    np.testing.assert_allclose(centres, (1.25, 1.75, 2.25, 2.75))
    np.testing.assert_allclose(density, 0.5)
    a, b, joint = sim.joint_pdf(x, y, bins=2, range=((1, 3), (-1, 1)))
    np.testing.assert_allclose(joint, 0.25)
    assert sim.skewness(x) == pytest.approx(0.0, abs=1e-12)
    n = len(x)                                                             # n equally spaced values
    assert sim.flatness(x) == pytest.approx(0.6 * (3 * n**2 - 7) / (n**2 - 1))
    n //= 2
    assert sim.flatness(x, region=((1.0, -1.0), (2.0, 1.0))) == pytest.approx(0.6 * (3 * n**2 - 7) / (n**2 - 1))


@GRIDS
def test_spectra(grid):
    sim = simulation(grid, periodic=(True, False))
    sim.add_scalar(0.02, name="T")
    sim.set_scalar(lambda x, y: 5.0 + 0.4 * np.cos(2 * np.pi * x), "T")
    sim.set_velocity(lambda x, y: (0 * x, U * np.sin(np.pi * x)))           # one wave in 2 m
    k, e = sim.energy_spectrum()
    assert k[np.argmax(e)] == pytest.approx(np.pi)                         # rad/m
    assert e.sum() * (k[1] - k[0]) == pytest.approx(U**2 / 4, rel=1e-3)    # half the mean of u^2
    k, e = sim.scalar_spectrum("T", axis=0)
    assert k[np.argmax(e)] == pytest.approx(2 * np.pi)
    # refined: the values between the centres of the coarse cells are interpolated
    assert e.sum() * (k[1] - k[0]) == pytest.approx(0.4**2 / 4, rel=1e-3 if grid == "uniform" else 5e-3)
    with pytest.raises(ValueError, match="periodic"):
        box().energy_spectrum()


@GRIDS
def test_fluctuations_in_time(grid):
    sim = simulation(grid, periodic=(True, True))
    sim.add_scalar(0.02, initial=3.0, name="T")
    sim.set_scalar_source("T", 2.0)               # T = 3 + 2 t
    sim.set_body_force((0.4, 0.0))                # u = U + 0.4 t
    sim.set_velocity((U, 0.0))
    dt = sim.units.dt
    sim.start_averaging(("velocity", "pressure", "T"))
    sim.run(steps=8)
    t = dt * np.arange(1, 9)
    np.testing.assert_allclose(sim.time_rms()[0], 0.4 * t.std(), rtol=1e-4)
    np.testing.assert_allclose(sim.time_rms("T"), 2.0 * t.std(), rtol=1e-3)
    np.testing.assert_allclose(sim.time_covariance("velocity", "T")[0, 0], 0.8 * t.var(), rtol=1e-3)
    assert sim.mean("avg:velocity")[0] == pytest.approx(U + 0.4 * t.mean(), rel=1e-6)
    assert sim.mean("rms:velocity")[0] == pytest.approx(0.4 * t.std(), rel=1e-4)
    assert sim.mean("avg:T") == sim.mean("avg:0") == pytest.approx(sim.time_average("T").mean())
    assert sim.mean("avg:pressure") == pytest.approx(sim.time_average("pressure").mean(), abs=1e-9)
    np.testing.assert_allclose(sim.strain_rate("avg:velocity"), 0.0, atol=1e-9)


# ---- values at points ----------------------------------------------------------------
@GRIDS
def test_probes(grid):
    sim = simulation(grid, periodic=(True, False))
    sim.add_scalar(0.02, name="T")
    sim.set_scalar(lambda x, y: x + 10 * y, "T")
    sim.set_velocity(lambda x, y: (0.1 * np.sin(np.pi * x), 0 * y))
    sim.run(steps=3)
    x, y = sim.coordinates()
    h = x[1] - x[0]
    points = [(1.3, -0.4), (2.99, 0.9), (1.0, 1.0)]
    cells = [(int((a - 1.0) / h), min(int((b + 1.0) / h), len(y) - 1)) for a, b in points]
    p = sim.probe(points)
    for n, c in enumerate(cells):
        np.testing.assert_allclose(p["velocity"][:, n], sim.velocity()[(slice(None), *c)], rtol=1e-12, atol=1e-15)
        assert p["pressure"][n] == pytest.approx(sim.pressure()[c], rel=1e-9, abs=1e-12)
        assert p["density"][n] == pytest.approx(sim.density()[c], rel=1e-12)
        assert p["scalar"][0, n] == pytest.approx(sim.scalar("T")[c], rel=1e-12)
    assert sim.probe((1.3, -0.4))["velocity"].shape == (2, 1)
    with pytest.raises(ValueError, match="outside the domain"):
        sim.probe((0.5, 0.0))
    dt, start = sim.units.dt, sim.time
    out = sim.run_probes(6 * dt, points, every=2 * dt)
    np.testing.assert_allclose(out["time"], start + dt * np.array([2, 4, 6]))
    assert out["velocity"].shape == (3, 2, 3)
    np.testing.assert_allclose(out["velocity"][-1], sim.probe(points)["velocity"], rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="every"):
        sim.run_probes(dt, points, every=0.1 * dt)


# ---- files ---------------------------------------------------------------------------
def header(path):
    import re
    text = open(path, "rb").read(2000).decode("latin-1")
    return [np.array(re.search(name + r'="([^"]+)"', text).group(1).split(), float) for name in ("Origin", "Spacing")]


def flow_with_a_scalar(grid):
    sim = couette(grid)
    sim.add_scalar(0.02, name="T")
    sim.set_scalar(lambda x, y: x + 10 * y, "T")
    sim.add_scalar(0.02, initial=2.0)
    sim.start_averaging(("velocity", "pressure"))
    sim.run(steps=4)
    return sim


def test_file_of_a_regular_grid(tmp_path):
    sim = flow_with_a_scalar("uniform")
    path = sim.write_vtk(tmp_path / "flow", ("velocity", "pressure", "density", "scalar", "cell_id"), "double",
                         ("vorticity", "avg:pressure", "wall_shear_stress"))
    a, n, time = read_vti(path)
    assert time == pytest.approx(sim.time)
    origin, spacing = header(path)
    x, y = sim.coordinates()
    h = sim.units.dx
    np.testing.assert_allclose(spacing[:2], h)
    np.testing.assert_allclose(origin[:2], (x[0], y[0] - h))              # a layer of wall cells below y = -1
    cut = np.s_[..., :, 1:-1, 0]
    np.testing.assert_allclose(a["velocity"][:2][cut], sim.velocity(), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a["pressure"][cut], sim.pressure(), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(a["density"][cut], sim.density(), rtol=1e-12)
    np.testing.assert_allclose(a["T"][cut], sim.scalar("T"), rtol=1e-12)
    np.testing.assert_allclose(a["scalar1"][cut], 2.0, rtol=1e-9)
    np.testing.assert_allclose(a["vorticity"][cut], sim.vorticity(), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a["avg_pressure"][cut], sim.time_average("pressure"), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(a["wall_shear_stress"][:2][cut], sim.wall_shear_stress(), rtol=1e-12, atol=1e-15)
    assert (a["cell_id"][cut] == 0).all() and (a["cell_id"][:, 0] > 0).all()
    small = read_vti(sim.write_vtk(tmp_path / "small"))[0]
    assert set(small) == {"velocity", "pressure", "cell_id", "T", "scalar1"}
    np.testing.assert_allclose(small["velocity"][:2][cut], sim.velocity(), rtol=1e-6, atol=1e-7)
    with pytest.raises(KeyError, match="nonsense"):
        sim.write_vtk(tmp_path / "bad", extra="nonsense")


def test_file_of_a_refined_grid(tmp_path):
    sim = flow_with_a_scalar("refined")
    assert sim.write_vtk(tmp_path / "flow", precision="double", extra="vorticity").endswith("flow.vtm")
    for level in range(sim.levels):
        a, n, time = read_vti(tmp_path / "flow" / f"level_{level}.vti", ext := [0] * 6)
        origin, spacing = header(tmp_path / "flow" / f"level_{level}.vti")
        assert time == pytest.approx(sim.time)
        h = sim.units.dx / 2**level
        np.testing.assert_allclose(spacing[:2], h)
        x, y = sim.coordinates(level)
        # the cells of the file that this level owns, inside the domain
        i, j = (np.round((origin[k] + (np.arange(n[k]) + ext[2 * k] + 0.5) * h - c[0]) / h).astype(int)
                for k, c in enumerate((x, y)))
        own = (a["vtkGhostType"][..., 0] == 0) & (a["cell_id"][..., 0] == 0)
        own &= ((i >= 0) & (i < len(x)))[:, None] & ((j >= 0) & (j < len(y)))
        assert own.any()
        p, q = np.nonzero(own)
        at = np.s_[..., i[p], j[q]]
        np.testing.assert_allclose(a["velocity"][:2, p, q, 0], sim.velocity(level)[at], rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(a["T"][p, q, 0], sim.scalar("T", level)[at], rtol=1e-12)
        np.testing.assert_allclose(a["pressure"][p, q, 0], sim.pressure(level)[at], rtol=1e-9, atol=1e-12)


@GRIDS
def test_series_of_files(tmp_path, grid):
    sim = flow_with_a_scalar(grid)
    out = sim.vtk_series(tmp_path / "run", extra="q_criterion")
    out.write(sim)
    dt, start = sim.units.dt, sim.time
    run = runner.Runner(sim, stop_step=sim.steps + 4)
    run.add_output(out, runner.EverySteps(2))
    run.run()
    assert len(out) == 3
    import re
    times = [float(t) for t in re.findall(r'timestep="([^"]+)"', (tmp_path / "run.pvd").read_text())]
    np.testing.assert_allclose(times, start + dt * np.array([0, 2, 4]))
    if grid == "uniform":
        a = read_vti(tmp_path / f"run_{sim.steps:06d}.vti")[0]
        np.testing.assert_allclose(a["velocity"][:2, :, 1:-1, 0], sim.velocity(), rtol=1e-6, atol=1e-7)


@GRIDS
def test_two_fluids(tmp_path, grid):
    options = {"refine": [((0.5, 0.5), (1.5, 1.5), 1)]} if grid == "refined" else {}
    sim = lf.Simulation(size=(2.0, 2.0), ref_length=2.0, cells=64, ref_velocity=0.1, viscosity=0.01, density=1.0,
                        periodic=(True, True), device="cpu", **options)
    sim.add_phase_field(density=(0.5, 1.0), viscosity=(0.01, 0.01), surface_tension=1e-3)
    sim.set_phase(distance=lambda x, y: np.hypot(x - 1, y - 1) - 0.2)
    sim.run(steps=2)
    assert sim.mean("phase") == sim.mean("phi") == pytest.approx(sim.phase().mean())
    assert sim.integrate("density") == pytest.approx(sim.mass(), rel=1e-6)
    path = sim.write_vtk(tmp_path / "two", precision="double")
    if grid == "uniform":
        a = read_vti(path)[0]
        assert set(a) == {"velocity", "pressure", "cell_id", "phase"}
        np.testing.assert_allclose(a["phase"][..., 0], sim.phase(), rtol=1e-12)
        np.testing.assert_allclose(a["pressure"][..., 0], sim.pressure(), rtol=1e-9, atol=1e-12)


# ---- the same numbers as the solver, and errors ---------------------------------------
def test_wrong_arguments():
    sim = couette()
    with pytest.raises(KeyError, match="no field 'nonsense'"):
        sim.mean("nonsense")
    with pytest.raises(ValueError, match="must have shape"):
        sim.mean(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="outside the domain"):
        sim.flux_through(0, 7.0)
    sim.add_scalar(0.02, buoyancy=lambda x, y: (0 * x, y))
    with pytest.raises(NotImplementedError, match="buoyancy_flux"):
        sim.buoyancy_flux()
