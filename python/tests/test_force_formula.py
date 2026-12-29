"""Body force, scalar source and buoyancy from formulas (lattiflow.formula)."""
import math

import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def test_drag_is_second_order_in_time(device):
    """du/dt = -a u: the force reads the velocity."""
    errors = []
    for steps in (20, 40, 80):
        a = 1.0 / steps
        s = lf.Solver((6, 4), tau=0.8, device=device)
        s.set_uniform(1.0, (0.02, -0.01))
        s.set_body_force_field(lf.formula(lambda u, v: (-a * u, -a * v)))
        np.testing.assert_allclose(s.velocity()[0], 0.02, rtol=1e-12)  # the start stays
        s.run(steps)
        u = s.velocity()
        np.testing.assert_allclose(u[1], -0.5 * u[0], rtol=1e-10)
        errors.append(abs(u[0, 0, 0] / 0.02 - math.exp(-1.0)))
    assert errors[2] < 1e-4
    assert math.log2(errors[0] / errors[1]) > 1.8 and math.log2(errors[1] / errors[2]) > 1.9


@pytest.mark.parametrize("dim,refined", [(2, False), (3, False), (2, True)])
def test_a_drag_damps_noise(device, dim, refined):
    """The momentum of a lattice can change its sign every step, and viscosity does not damp it: a drag
    formula has to. With a force extrapolated from the last two steps this noise grew with three times
    the rate of the drag, to NaN."""
    shape, a, noise = (16,) * dim, 0.01, 1e-8
    r = np.random.default_rng(1)
    u = noise * r.standard_normal((dim, *shape))
    if refined:
        s = lf.RefinedSolver(shape, tau=0.6, device=device)
        s.build(refine=[((0,) * dim, (8,) * dim, 1)])
        cell = lambda *x: tuple(np.floor(v).astype(int) % 16 for v in np.broadcast_arrays(*x))
        s.set_fields(1.0, lambda *x: tuple(u[k][cell(*x)] for k in range(dim)))
    else:
        s = lf.Solver(shape, tau=0.6, device=device)
        s.set_fields(np.ones(shape), u)
    drag = {2: lambda u, v: (-a * u, -a * v), 3: lambda u, v, w: (-a * u, -a * v, -a * w)}[dim]
    s.set_body_force_field(lf.formula(drag))
    s.run(1000)                                           # exp(-10) of the noise, before exp(+30)
    assert np.abs(s.velocity()).max() < 1e-3 * noise


def test_a_force_across_the_flow_and_a_quadratic_drag_stay_bounded(device):
    shape, r = (16, 16), np.random.default_rng(2)
    for force, bound in ((lambda u, v: (1e-3 * v, -1e-3 * u), 1.0),
                         (lambda u, v: (-0.2 * (u * u + v * v)**0.5 * u, -0.2 * (u * u + v * v)**0.5 * v), 1.0)):
        s = lf.Solver(shape, tau=0.6, device=device)
        s.set_fields(np.ones(shape), 0.02 + 1e-4 * r.standard_normal((2, *shape)))
        start = np.abs(s.velocity()).max()
        s.set_body_force_field(lf.formula(force))
        s.run(5000)
        u = s.velocity()
        assert np.abs(u).max() < 1.5 * bound * start
        assert np.abs(u - u.mean(axis=(1, 2), keepdims=True)).max() < 1e-4


@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
@pytest.mark.parametrize("field", [False, True])
def test_a_scalar_set_last(device, scheme, field):
    """The scalar that the force reads is set after the velocity: the flow gains one step of the force in each step."""
    s = lf.Solver((16, 16), tau=0.7, device=device)
    s.add_scalar(0.05, scheme=scheme)
    if field:
        s._set_buoyancy_field(0, np.stack([np.full((16, 16), 1e-3), np.zeros((16, 16))]), 0.0)
    else:
        s.set_body_force_field(lf.formula(lambda c0: (1e-3 * c0, 0 * c0)))
    s.set_uniform(1.0, (0.02, 0.0))
    s.set_scalar(1.0)
    np.testing.assert_allclose(s.velocity()[0], 0.02, rtol=1e-12)
    for steps in (1, 2, 3):
        s.run(1)
        np.testing.assert_allclose(s.velocity()[0], 0.02 + 1e-3 * steps, rtol=1e-9)


def test_order_of_the_calls(device):
    out = []
    for first in (True, False):
        s = lf.Solver((6, 4), tau=0.8, device=device)
        force = lf.formula(lambda x, u, v: (1e-3 * x - 0.1 * u, -0.1 * v))
        if first:
            s.set_body_force_field(force)
        s.set_uniform(1.0, (0.02, -0.01))
        if not first:
            s.set_body_force_field(force)
        s.run(20)
        out.append(s.velocity())
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-14)


def simulation(device, **kw):
    return lf.Simulation((0.2, 0.1), ref_length=0.1, cells=16, ref_velocity=0.05, viscosity=1e-4,
                         periodic=(True, True), device=device, **kw)


@pytest.mark.parametrize("frame", [False, True])
def test_same_as_the_python_function(device, frame):
    """f(x, y, t) evaluated by the solver and by Python, also next to the force of a background."""
    k, om, A = 2 * np.pi / 0.1, 3.0, 0.02
    out = []
    for mark in (lf.formula, lambda f: f):
        kw = dict(background_velocity=lambda x, y: (0.01 * np.sin(k * y), 0.0 * y)) if frame else {}
        sim = simulation(device, **kw)
        sim.set_body_force_field(acceleration=mark(
            lambda x, y, t: (A * np.sin(k * y - om * t), A * np.cos(k * x) * np.cos(om * t))))
        sim.run(steps=60)
        out.append(sim.velocity())
    assert np.abs(out[0]).max() > 1e-4
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
def test_force_of_a_named_scalar(device, scheme):
    """Drag and lift that a scalar gives, in SI units: uniform fields, so an ODE."""
    sim = simulation(device)
    sim.add_scalar(1e-4, initial=0.5, name="smoke", scheme=scheme)
    sim.set_velocity((0.02, 0.0))
    sim.set_body_force_field(acceleration=lf.formula(lambda u, v, smoke: (-4.0 * smoke * u, 0.1 * smoke)))
    T = 0.25
    sim.run(time=T)
    t = sim.solver.time_step * sim.units.dt
    np.testing.assert_allclose(sim.velocity()[0], 0.02 * math.exp(-2.0 * t), rtol=1e-3)
    np.testing.assert_allclose(sim.velocity()[1], 0.05 * t, rtol=1e-3)


@pytest.mark.parametrize("force", ["formula", "formula with the velocity", "buoyancy field"])
@pytest.mark.parametrize("refined", [False, True])
def test_finite_volume_scalar_drives_the_flow(device, force, refined):
    """dv/dt = w c, dc/dt = -w v: uniform fields that oscillate as in a stable stratification. The scalar moves
    in windows of up to 16 steps, the flow in every step: second order in time."""
    errors = []
    for steps in (160, 320, 640):
        w = 2 * np.pi / steps
        if refined:
            s = lf.RefinedSolver((32, 32), tau=0.8, device=device)
            s.build(refine=[((0, 0), (16, 16), 1)])
        else:
            s = lf.Solver((6, 4), tau=0.8, device=device)
        s.gravity = (0.0, -1.0)
        s.add_scalar(1e-4, scheme="weno5")
        s.set_scalar_source(0, velocity=(0.0, -w))
        if force == "formula":
            s.set_body_force_field(lf.formula(lambda c0: (0.0 * c0, w * c0)))
        elif force == "formula with the velocity":
            s.set_body_force_field(lf.formula(lambda v, c0: (0.0 * c0, w * c0 + 1e-12 * v)))
        elif force == "buoyancy field":
            b = lambda x, y: (0.0 * x, w + 0.0 * y)
            s._set_buoyancy_field(0, b if refined else np.stack(b(*np.ones((2, 6, 4)))), 0.0)
        s.set_uniform(1.0, (0.0, 0.01))
        s.set_scalar(0.0)
        s.run(5 * steps // 4)
        errors.append(np.maximum(np.abs(s.velocity()).max(), np.abs(s.scalar() + 0.01).max()) / 0.01)
    assert errors[2] < (4e-3 if refined else 0.04)  # 0.0027 and 0.034; the windows of a refined grid are shorter
    assert math.log2(errors[0] / errors[1]) > 1.9 and math.log2(errors[1] / errors[2]) > 1.9


def test_restart_is_exact(device, tmp_path):
    def build():
        s = lf.Solver((12, 8), tau=0.7, device=device)
        s.add_scalar(0.05)
        s.set_scalar(0.3)
        s.set_body_force_field(lf.formula(
            lambda x, y, t, u, v, c0: (1e-4 * np.sin(0.7 * y - 0.1 * t) - 0.02 * u * c0, 1e-5 * x - 0.01 * v)))
        s.set_uniform(1.0, (0.01, 0.0))
        return s
    s = build()
    s.run(30)
    s.save_checkpoint(tmp_path / "a.lf")
    u = s.velocity()
    s.run(30)
    t = build()
    t.load_checkpoint(tmp_path / "a.lf")
    np.testing.assert_array_equal(t.velocity(), u)
    t.run(30)
    np.testing.assert_array_equal(t.velocity(), s.velocity())


def test_3d_is_2d(device):
    """Uniform along y: D3Q19 summed along y is D2Q9."""
    out = []
    for dim in (2, 3):
        s = lf.Solver((8, 10) if dim == 2 else (8, 3, 10), tau=0.7, device=device)
        if dim == 2:
            f = lf.formula(lambda x, y, t, u, v: (1e-4 * np.sin(0.7 * y - 0.1 * t) - 0.02 * u, 1e-5 * x - 0.01 * v))
        else:
            f = lf.formula(lambda x, z, t, u, w: (1e-4 * np.sin(0.7 * z - 0.1 * t) - 0.02 * u, 0.0, 1e-5 * x - 0.01 * w))
        s.set_uniform(1.0, (0.01, 0.0) if dim == 2 else (0.01, 0.0, 0.0))
        s.set_body_force_field(f)
        s.run(40)
        u = s.velocity()
        out.append(u if dim == 2 else u[[0, 2], :, 1])
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=1e-13)


def test_source_of_time_is_second_order(device):
    errors = []
    for steps in (20, 40, 80):
        om = 2.0 / steps
        s = lf.Solver((6, 4), tau=0.8, device=device)
        s.set_uniform(1.0, (0.02, 0.0))
        s.add_scalar(0.05)
        s.set_scalar(1.0)
        s._c.set_scalar_source_formula(0, *lf.reactions.record(
            lambda t: 0.5 * om * np.cos(om * t), None, None, [], {}, 1.0, "source", {"t": ("Time", 1.0)}))
        np.testing.assert_allclose(s.scalar(), 1.0, rtol=1e-13)  # no jump
        s.run(steps)
        errors.append(np.abs(s.scalar() - 1.0 - 0.5 * math.sin(2.0)).max())
    assert errors[2] < 1e-3
    assert math.log2(errors[0] / errors[1]) > 1.8 and math.log2(errors[1] / errors[2]) > 1.9


def test_source_field_as_the_python_function(device):
    out = []
    for mark in (lf.formula, lambda f: f):
        sim = simulation(device)
        sim.add_scalar(1e-4, name="c", source=mark(lambda x, y: 0.5 * np.exp(-((x - 0.1) / 0.03) ** 2) * y / 0.1))
        sim.run(steps=50)
        out.append(sim.scalar("c"))
    assert out[0].max() > 1e-3
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-12)


def test_source_formula_is_replaced(device):
    sim = simulation(device)
    sim.add_scalar(1e-4, name="c", source=lf.formula(lambda t: 1.0 + 0.0 * t))
    sim.set_scalar_source("c")
    sim.run(steps=20)
    np.testing.assert_allclose(sim.scalar("c"), 0.0, atol=1e-14)


def centred(device, buoyancy, steps):
    sim = lf.Simulation(x=(-1.0, 1.0), y=(-1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0,
                        viscosity=0.01, periodic=(False, False), device=device)
    sim.add_scalar(0.01, name="T", buoyancy=buoyancy)
    sim.set_scalar(lambda x, y: np.exp(-(x**2 + y**2) / 0.1), "T")
    sim.run(steps=steps)
    return np.abs(sim.velocity()).max()


def test_radial_buoyancy_of_a_radial_scalar_stays_at_rest(device):
    def outwards(x, y):
        r = np.sqrt(x**2 + y**2)
        return x / r, y / r
    assert centred(device, outwards, 1500) < 0.02 * centred(device, (0.0, 1.0), 1500)


@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
def test_buoyancy_function_is_the_vector(device, scheme):
    """The same direction everywhere: as buoyancy=(0, b), to first order in the time step."""
    out = []
    for b in ((0.0, 0.2), lambda x, y: (0.0 * x, 0.2 + 0.0 * y)):
        sim = simulation(device)
        sim.add_scalar(1e-4, name="T", buoyancy=b, reference=0.1, scheme=scheme)
        sim.set_scalar(lambda x, y: 0.1 + 0.1 * np.sin(2 * np.pi * x / 0.2), "T")
        sim.run(steps=200)
        out.append(sim.velocity())
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=0.01 * np.abs(out[0]).max())


def test_removal(device):
    s = lf.Solver((6, 4), tau=0.8, device=device)
    s.set_uniform(1.0, (0.0, 0.0))
    s.set_body_force_field(lf.formula(lambda x: (1e-4 + 0 * x, 0.0)))
    s.run(10)
    u = s.velocity()
    s.set_body_force_field(None)
    s.run(10)
    np.testing.assert_allclose(s.velocity(), u + np.array([0.5e-4, 0.0])[:, None, None], rtol=0, atol=1e-13)


def test_errors(device):
    s = lf.Solver((6, 4), tau=0.8, device=device)
    with pytest.raises(ValueError, match="2 components"):
        s.set_body_force_field(lf.formula(lambda u: -u))
    with pytest.raises(ValueError, match="'w'"):
        s.set_body_force_field(lf.formula(lambda u, w: (u, w)))
    sim = simulation(device)
    sim.add_scalar(1e-4, name="c")
    with pytest.raises(ValueError, match="argument 'c'"):
        sim.set_scalar_source("c", field=lf.formula(lambda c: -c))
    with pytest.raises(ValueError, match="every"):
        sim.set_body_force_field(acceleration=lf.formula(lambda t: (t, t)), every=0.1)
    with pytest.raises(ValueError, match="finite"):
        sim.add_scalar(1e-4, buoyancy=lambda x, y: (x / 0.0, y))


@pytest.mark.parametrize("extra", ["nothing", "sponge", "porous"])
def test_velocity_next_to_other_forces(device, extra):
    """The formula reads the velocity of velocity(), also in a sponge layer or a porous zone: its first
    step is that with the array 0.01 velocity()."""
    out = []
    for formula in (True, False):
        s = lf.Solver((16, 12), tau=0.7, device=device)
        if extra == "sponge":
            s.set_sponge(np.full((16, 12), 0.05))
        elif extra == "porous":
            ids = np.zeros((16, 12), dtype=np.uint8)
            ids[4:9] = s.add_porous(porosity=0.6, permeability=2.0)
            s.geometry = ids
        s.set_uniform(1.0, (0.02, -0.01))
        s.run(5)
        u = s.velocity()
        s.set_body_force_field(lf.formula(lambda u, v: (0.01 * u, 0.01 * v)) if formula else 0.01 * u)
        s.run(1)
        out.append(s.velocity())
    assert np.abs(out[0] - u).max() > 1e-5
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-14)
