"""Viscosity of each cell from a formula (set_viscosity)."""
import warnings

import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def walls(s, low, high):
    ids = np.zeros(s.shape, dtype=np.uint8)
    ids[:, 0], ids[:, -1] = low, high
    s.geometry = ids


def channel(device, n, tau=0.8, collision="trt", force=0.0):
    """Walls below and above n cells, periodic along x."""
    s = lf.Solver((4, n + 2), tau=tau, collision=collision, device=device)
    wall = s.add_boundary("wall")
    walls(s, wall, wall)
    s.body_force = (force, 0.0, 0.0)
    s.set_uniform(1.0, (0.0, 0.0))
    return s


def steady_profile(nu_of_stress, force, n):
    """u at the cell centres of a channel with half width n / 2 and stress force * distance from the
    middle; nu_of_stress gives du/dy of a stress."""
    y = np.linspace(0.0, n / 2, 40 * n + 1)  # from the middle to the wall
    g = nu_of_stress(force * y)
    u = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1])) * (y[1] - y[0])])
    u = u[-1] - u
    centres = np.arange(n) + 0.5
    return np.interp(np.abs(centres - n / 2), y, u)


def carreau(g, high, low, k, p):
    return low + (high - low) * (1 + (k * g) ** 2) ** p


@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
def test_constant_formula_is_the_viscosity(device, collision):
    out = []
    for formula in (None, lambda x: 0.1 + 0.0 * x):
        s = channel(device, 12, collision=collision, force=1e-5)
        s.set_viscosity(formula)
        s.run(300)
        out.append(s.velocity())
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(s.viscosity_field(), 0.1, rtol=1e-12)


def test_viscosity_of_the_position(device):
    """nu = a + b y between two walls that move: the stress is uniform. Second order in space."""
    errors = []
    for n in (16, 32):
        a, U = 0.05, 0.02 * 16 / n
        b = 3 * a / n
        s = lf.Solver((4, n + 2), tau=0.8, collision="trt", device=device)
        walls(s, s.add_boundary("wall"), s.add_boundary("wall", velocity=(U, 0.0, 0.0)))
        s.set_uniform(1.0, (0.0, 0.0))
        s.set_viscosity(lambda y: a + b * (y - 0.5))
        s.run(40 * n * n)
        y = np.arange(n) + 0.5
        exact = U * np.log1p(b * y / a) / np.log1p(b * n / a)
        errors.append(np.abs(s.velocity()[0, 0, 1:-1] - exact).max() / U)
    assert errors[0] < 5e-3 and errors[1] < errors[0] / 3


def test_carreau_channel(device):
    """Pressure-driven channel of a shear-thinning fluid against the integrated profile."""
    errors = []
    for n in (16, 32):
        high, low, p = 0.2, 0.02, -0.3
        k = 3000.0 * (n / 16) ** 2  # the same dimensionless flow
        force = 2e-5 * (16 / n) ** 3
        s = channel(device, n, force=force)
        s.set_viscosity(lambda shear_rate: low + (high - low) * (1 + (k * shear_rate) ** 2) ** p)
        s.run(60 * n * n)
        g = np.linspace(0.0, 0.1, 400001) * (16 / n) ** 2
        profile = steady_profile(lambda stress: np.interp(stress, carreau(g, high, low, k, p) * g, g),
                                 force, n)
        u = s.velocity()[0, 0, 1:-1]
        errors.append(np.abs(u - profile).max() / profile.max())
        nu = s.viscosity_field()[0, 1:-1]
        assert nu.min() < 0.6 * nu.max()  # the shear thinning is strong
    assert errors[0] < 2e-2 and errors[1] < errors[0] / 3


def test_viscosity_of_a_scalar(device):
    """Couette flow with the viscosity of a linear temperature: the stress is uniform."""
    n, U = 32, 0.02
    s = lf.Solver((4, n + 2), tau=0.8, collision="trt", device=device)
    walls(s, s.add_boundary("wall", scalar=0.0), s.add_boundary("wall", velocity=(U, 0.0, 0.0), scalar=1.0))
    s.set_uniform(1.0, (0.0, 0.0))
    s.add_scalar(0.1)
    s.set_viscosity(lambda c0: 0.2 * np.exp(-1.5 * c0))
    s.run(40 * n * n)
    y = (np.arange(n) + 0.5) / n
    exact = U * np.expm1(1.5 * y) / np.expm1(1.5)
    np.testing.assert_allclose(s.velocity()[0, 0, 1:-1], exact, rtol=0, atol=3e-3 * U)
    np.testing.assert_allclose(s.viscosity_field()[0, 1:-1], 0.2 * np.exp(-1.5 * y), rtol=1e-3)


@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_3d_is_2d(device, lattice):
    """Uniform along y: D3Q19 and D3Q27 summed along y are D2Q9."""
    n, out = 12, []
    for shape in ((4, n + 2), (4, 3, n + 2)):
        s = lf.Solver(shape, tau=0.8, collision="trt", device=device,
                      **({} if len(shape) == 2 else {"lattice": lattice}))
        wall = s.add_boundary("wall")
        ids = np.zeros(shape, dtype=np.uint8)
        ids[..., 0] = ids[..., -1] = wall
        s.geometry = ids
        s.body_force = (2e-5, 0.0, 0.0)
        s.set_uniform(1.0, (0.0,) * len(shape))
        s.set_viscosity(lambda shear_rate: 0.02 + 0.2 / (1 + 2000 * shear_rate))
        s.run(400)
        out.append(s.velocity()[0].reshape(4, -1, n + 2)[:, 0])
    np.testing.assert_allclose(out[1], out[0], rtol=0, atol=1e-6 * out[0].max())


def test_restart_is_exact(device, tmp_path):
    def build():
        s = channel(device, 12, force=2e-5)
        s.set_viscosity(lambda shear_rate: 0.02 + 0.2 / (1 + 2000 * shear_rate))
        return s
    s = build()
    s.run(100)
    s.save_checkpoint(tmp_path / "a.lf")
    s.run(100)
    t = build()
    t.load_checkpoint(tmp_path / "a.lf")
    t.run(100)
    np.testing.assert_array_equal(t.velocity(), s.velocity())
    with pytest.raises(RuntimeError, match="viscosity"):
        channel(device, 12).load_checkpoint(tmp_path / "a.lf")


def test_first_step_uses_the_shear_of_the_start(device):
    s = lf.Solver((4, 32), tau=0.8, device=device)
    y = np.arange(32)[None, :] * np.ones((4, 1))
    k, U = 2 * np.pi / 32, 0.02
    s.set_fields(np.ones((4, 32)), np.stack([U * np.sin(k * y), 0 * y]))
    s.set_viscosity(lambda shear_rate: 0.01 + shear_rate)
    np.testing.assert_allclose(s.viscosity_field(), 0.01 + U * k * np.abs(np.cos(k * y)), atol=1e-4)


def test_outputs_use_the_viscosity_of_the_cell(device):
    s = channel(device, 16, force=1e-5)
    s.set_viscosity(lambda y: 0.05 + 0.01 * y)
    s.run(200)
    S = s.derived("strain_rate")
    nu = s.viscosity_field()
    expect = 2 * nu * (S ** 2).sum((0, 1))
    np.testing.assert_allclose(s.derived("dissipation")[:, 1:-1], expect[:, 1:-1], rtol=1e-10)


def test_limits_and_warning(device):
    s = channel(device, 12)
    s.set_viscosity(lambda y: 1e-4 * y)
    with pytest.warns(UserWarning, match="outside the limits"):
        s.run(1)
    assert s.viscosity_field()[0, 1:-1].min() == pytest.approx(1 / 600)
    s.set_viscosity(lambda y: 1e-4 * y, lowest=0.01, highest=0.02)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.run(1)
    np.testing.assert_allclose(s.viscosity_field()[0, 1:-1], 0.01)
    s.set_viscosity(None)
    np.testing.assert_allclose(s.viscosity_field(), 0.1)


def test_errors(device):
    s = channel(device, 12)
    with pytest.raises(ValueError, match="shear_rate"):
        s.set_viscosity(lambda q: q)
    with pytest.raises(TypeError, match="viscosity"):
        s.set_viscosity(lf.reactions.decay(0.1))
    s.add_scalar(0.1)
    with pytest.raises(ValueError, match="argument"):
        s.set_reaction(0, lambda shear_rate: shear_rate)
    for kw in (dict(smagorinsky=0.1), dict(collision="hrr")):
        t = lf.Solver((8, 8), tau=0.8, device=device, **kw)
        with pytest.raises(RuntimeError, match="set_viscosity"):
            t.set_viscosity(lambda x: 0.1 + 0 * x)


def test_simulation_units(device):
    """SI: x, y in m, the shear rate in 1/s, the viscosity in m^2/s."""
    sim = lf.Simulation((0.1, 0.1), ref_length=0.1, cells=20, ref_velocity=0.01, viscosity=1e-5,
                        periodic=(True, True), device=device)
    sim.set_viscosity(lambda y: 1e-5 * (1 + y / 0.1))
    x, y = sim.coordinates()
    np.testing.assert_allclose(sim.viscosity_field()[0], 1e-5 * (1 + y / 0.1), rtol=1e-9)
    k = 2 * np.pi / 0.1
    sim.set_velocity(lambda x, y: (0.01 * np.sin(k * y), 0.0 * y))
    sim.set_viscosity(lambda shear_rate: 1e-5 + 1e-5 * shear_rate)
    np.testing.assert_allclose(sim.viscosity_field()[0], 1e-5 * (1 + 0.01 * k * np.abs(np.cos(k * y))), rtol=0.02)
