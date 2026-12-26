"""Body force per cell: set_body_force_field of Solver, RefinedSolver and Simulation."""
import numpy as np
import pytest

import lattiflow

pytestmark = pytest.mark.filterwarnings("ignore")

CPU = dict(device="cpu")


def two_levels(shape, **options):
    """Periodic solver with its middle refined once."""
    sim = lattiflow.RefinedSolver(shape, **CPU, **options)
    sim.build(refine=[([n // 4 for n in shape], [3 * n // 4 for n in shape], 1)])
    return sim


# ---- a constant field is the uniform body force ------------------------------------
@pytest.mark.parametrize("options", [dict(collision="bgk"), dict(collision="trt"),
                                     dict(collision="mrt"), dict(collision="hrr"),
                                     dict(collision="bgk", smagorinsky=0.1)])
def test_constant_field_is_the_uniform_force_on_the_solver(options):
    f = (2e-5, -1e-5)
    runs = []
    for per_cell in (False, True):
        sim = lattiflow.Solver((12, 10), tau=0.7, **CPU, **options)
        wall = sim.add_boundary("wall")
        ids = np.zeros(sim.shape, int)
        ids[:, 0] = ids[:, -1] = wall
        sim.geometry = ids
        sim.add_scalar(0.05)
        sim.set_buoyancy(0, 0.1)
        sim.gravity = (0.0, -1e-3)
        if per_cell:
            sim.body_force = (0.5 * f[0], 0.0)  # the two add up
            sim.set_body_force_field(np.ones((2, 12, 10)) * [[[0.5 * f[0]]], [[f[1]]]])
        else:
            sim.body_force = f
        x, y = np.meshgrid(np.arange(12), np.arange(10), indexing="ij")
        sim.set_fields(1.0, 0.02 * np.array([np.sin(2 * np.pi * y / 10), np.cos(2 * np.pi * x / 12)]))
        sim.set_scalar(np.cos(2 * np.pi * x / 12))
        start = sim.velocity()
        sim.run(60)
        runs.append((start, sim.velocity(), sim.density(), sim.scalar()))
    for a, b in zip(*runs):
        assert np.abs(a - b).max() < 1e-14


@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt", "hrr"])
@pytest.mark.parametrize("as_array", [False, True])
def test_constant_field_is_the_uniform_force_on_two_levels(collision, as_array):
    f = (2e-5, -1e-5)
    runs = []
    for per_cell in (False, True):
        sim = two_levels((64, 64), tau=0.7, collision=collision)
        sim.add_scalar(0.05)
        sim.set_buoyancy(0, 0.1)
        sim.gravity = (0.0, -1e-3)
        if per_cell:
            sim.set_body_force_field(np.ones((2, 64, 64)) * [[[f[0]]], [[f[1]]]] if as_array
                                     else lambda x, y: f)
        else:
            sim.body_force = f
        k = 2 * np.pi / 64
        sim.set_fields(1.0, lambda x, y: (0.02 * np.sin(k * y), 0.02 * np.cos(k * x)))
        sim.set_scalar(lambda x, y: np.cos(k * x))
        start = sim.velocity()
        sim.run(40)
        runs.append((start, sim.velocity(), sim.density(), sim.scalar()))
    for a, b in zip(*runs):
        assert np.abs(a - b).max() < 1e-14


# ---- analytic steady flow ----------------------------------------------------------
def vortex_error(n, collision, refined):
    """Largest relative error of the steady vortices u = U (sin kx cos ky,
    -cos kx sin ky), held by F = 2 nu k^2 u, on n x n cells (U ~ 1/n)."""
    nu, u0, k = 0.1, 0.8 / n, 2 * np.pi / n

    def flow(x, y):
        return u0 * np.sin(k * x) * np.cos(k * y), -u0 * np.cos(k * x) * np.sin(k * y)

    def force(x, y):
        return [2 * nu * k**2 * c for c in flow(x, y)]

    if refined:
        sim = two_levels((n, n), tau=0.5 + 3 * nu, collision=collision)
        field, start = force, flow
        fine = np.meshgrid(*[(np.arange(2 * n) + 0.5) / 2] * 2, indexing="ij")
        exact = np.array(flow(*fine))
    else:
        sim = lattiflow.Solver((n, n), tau=0.5 + 3 * nu, collision=collision, **CPU)
        x = np.meshgrid(*[np.arange(n) + 0.5] * 2, indexing="ij")
        exact = np.array(flow(*x))
        field, start = np.array(force(*x)), exact
    sim.set_body_force_field(field)
    sim.set_fields(1.0, start)
    sim.run(int(6 / (2 * nu * k**2)))  # the start error decays as exp(-2 nu k^2 t)
    u = sim.velocity()
    if refined:  # outside the fine level compare at the coarse centres
        coarse = np.asarray(sim.level_map()) == 0
        c = (np.floor(fine[0]) + 0.5, np.floor(fine[1]) + 0.5)
        exact = np.where(coarse, np.array(flow(*c)), exact)
    return np.abs(u - exact).max() / u0


@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt", "hrr"])
@pytest.mark.parametrize("refined, sizes", [(False, (16, 32)), (True, (64, 128))])
def test_steady_vortices_converge_with_second_order(collision, refined, sizes):
    coarse, fine = (vortex_error(n, collision, refined) for n in sizes)
    order = np.log2(coarse / fine)
    print(f"{collision} refined={refined}: errors {coarse:.3e} {fine:.3e} order {order:.2f}")
    assert order > 1.8


# ---- the calls ----------------------------------------------------------------------
def test_removed_field_and_wrong_shapes():
    sim = lattiflow.Solver((8, 8), tau=0.8, **CPU)
    with pytest.raises(ValueError, match="shape"):
        sim.set_body_force_field(np.zeros((8, 8)))
    with pytest.raises(ValueError, match="finite"):
        sim.set_body_force_field(np.full((2, 8, 8), np.nan))
    sim.set_body_force_field(np.ones((2, 8, 8)) * 1e-4)
    sim.set_body_force_field(None)
    sim.set_uniform(1.0, (0.0, 0.0))
    sim.run(5)
    assert np.abs(sim.velocity()).max() == 0.0
    fine = two_levels((64, 64), tau=0.8)
    with pytest.raises(ValueError, match="shape"):
        fine.set_body_force_field(np.zeros((64, 64)))
    fine.set_body_force_field(lambda x, y: (1e-4, 0.0))
    fine.set_body_force_field(None)
    never = two_levels((64, 64), tau=0.8)
    for sim in (fine, never):
        sim.set_uniform(1.0, (0.0, 0.0))
        sim.run(2)
    assert np.array_equal(fine.velocity(), never.velocity())


def test_velocity_keeps_the_field_of_the_last_step():
    for make, field in ((lambda: lattiflow.Solver((8, 8), tau=0.8, **CPU), np.ones((2, 8, 8)) * 1e-4),
                        (lambda: two_levels((64, 64), tau=0.8), lambda x, y: (1e-4, 1e-4))):
        sim, uniform = make(), make()
        sim.set_body_force_field(field)
        uniform.body_force = (1e-4, 1e-4)
        for s in (sim, uniform):
            s.set_uniform(1.0, (0.0, 0.0))
            s.run(4)
        before = sim.velocity()
        sim.set_body_force_field(None)
        assert np.array_equal(sim.velocity(), before)
        assert np.abs(before - uniform.velocity()).max() < 1e-15


def test_moving_body_with_a_constant_field():
    """Immersed (IBM) bodies: as with the uniform force, also on a refined grid."""
    angle = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = np.stack([20 + 5 * np.cos(angle), 20 + 5 * np.sin(angle)], axis=1)
    out = []
    for per_cell in (False, True):
        sim = lattiflow.Solver((40, 40), tau=0.8, **CPU)
        sim.add_geometry(circle, method="ibm")
        if per_cell:
            sim.set_body_force_field(np.ones((2, 40, 40)) * [[[1e-5]], [[0.0]]])
        else:
            sim.body_force = (1e-5, 0.0)
        sim.set_uniform(1.0, (0.0, 0.0))
        sim.run(50)
        out.append(sim.velocity())
    assert np.abs(out[0] - out[1]).max() < 1e-14
    out = []
    for per_cell in (False, True):
        fine = two_levels((64, 64), tau=0.8)
        fine.add_geometry(circle + 12, method="ibm")
        if per_cell:
            fine.set_body_force_field(lambda x, y: (1e-5, 0.0))
        else:
            fine.body_force = (1e-5, 0.0)
        fine.set_uniform(1.0, (0.0, 0.0))
        fine.run(50)
        out.append(fine.velocity())
    assert np.abs(out[0] - out[1]).max() < 1e-14


def test_refused_with_the_adjoint_and_a_phase_field():
    field = np.ones((2, 16, 16)) * 1e-5
    sim = lattiflow.Solver((16, 16), tau=0.8, **CPU)
    sim.set_brinkman(np.full(sim.shape, 0.01))
    sim.set_body_force_field(field)
    with pytest.raises(RuntimeError, match="set_body_force_field"):
        sim.run(1)
    sim = lattiflow.Solver((16, 16), tau=0.8, **CPU)
    sim.add_phase_field(1.0, 2.0, 0.1, 0.1, 1e-3)
    sim.set_phase(np.zeros(sim.shape))
    sim.set_body_force_field(field)
    with pytest.raises(RuntimeError, match="set_body_force_field"):
        sim.run(1)


# ---- Simulation (SI units) ---------------------------------------------------------
@pytest.mark.parametrize("refine", [None, [((0.0, -0.5), (2.0, 0.5), 1)]])
@pytest.mark.parametrize("form", ["acceleration", "pressure_gradient", "array"])
def test_simulation_force_field_in_si_units(refine, form):
    """u = A / (nu k^2) sin(k y) between periodic sides, density 1000 kg/m3."""
    nu, k, rho = 1e-2, np.pi, 1000.0
    a = 0.1 * nu * k**2  # for a speed of 0.1 m/s
    sim = lattiflow.Simulation(x=(0, 2), y=(-1, 1), length=2.0, cells=64, velocity=0.1,
                               viscosity=nu, density=rho, periodic=(True, True), refine=refine, **CPU)
    if form == "acceleration":
        sim.set_body_force_field(acceleration=lambda x, y: (a * np.sin(k * y), 0.0))
    elif form == "pressure_gradient":
        sim.set_body_force_field(pressure_gradient=lambda x, y: (rho * a * np.sin(k * y), 0.0))
    else:
        x, y = np.meshgrid(*(sim.coordinates(level=0) if refine else sim.coordinates()),
                           indexing="ij")
        sim.set_body_force_field(acceleration=np.array([a * np.sin(k * y), 0 * y]))
    sim.set_velocity(lambda x, y: (0.1 * np.sin(k * y), 0.0))
    sim.run(1.0)
    y = np.meshgrid(*sim.coordinates(), indexing="ij")[1]
    if refine:
        r = 2 ** (1 - np.asarray(sim.level_map()))
        h = sim.cell_size()
        y = -1 + (np.arange(y.shape[1])[None, :] // r + 0.5) * r * h
    assert np.abs(sim.velocity()[0] - 0.1 * np.sin(k * y)).max() < 5e-4


def test_simulation_takes_one_kind_of_force_field():
    sim = lattiflow.Simulation(x=(0, 1), y=(0, 1), length=1.0, cells=16, velocity=0.1,
                               viscosity=1e-2, density=1.0, periodic=(True, True), **CPU)
    with pytest.raises(ValueError, match="one of"):
        sim.set_body_force_field(acceleration=lambda x, y: (x, y), pressure_gradient=lambda x, y: (x, y))
    with pytest.raises(ValueError, match="shape"):
        sim.set_body_force_field(acceleration=np.zeros((16, 16)))
