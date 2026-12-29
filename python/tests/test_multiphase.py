"""Two-phase flow (conservative phase field) through the Python API."""
import numpy as np
import pytest

import lattiflow

both_schemes = pytest.mark.parametrize("scheme", ["lattice", "weno5"])  # how the phase is moved


def droplet(n, R, W=4.0):
    x, y = np.indices((n, n)) + 0.5 - n / 2
    return 0.5 + 0.5 * np.tanh(2 * (R - np.hypot(x, y)) / W)


@both_schemes
@pytest.mark.parametrize("ratio", [1, 1000])
def test_laplace_and_mass(ratio, scheme):
    # static droplet: pressure jump sigma / R, phase mass conserved
    n, R, sigma = 64, 12, 1e-3
    s = lattiflow.Solver((n, n), device="cpu", precision="double")
    s.add_phase_field(1.0, float(ratio), 0.1, 0.1, sigma, 4.0, 0.02, scheme)
    phi0 = droplet(n, R)
    s.set_phase(phi0)
    s.run(4000)
    phi, p = s.phase(), s.pressure()
    assert abs(phi.sum() / phi0.sum() - 1) < (1e-10 if scheme == "lattice" else 1e-13)
    r = np.hypot(*(np.indices((n, n)) + 0.5 - n / 2))
    dp = p[r < R - 8].mean() - p[r > R + 8].mean()
    assert abs(dp * R / sigma - 1) < 0.02  # -7 and -6 % with beta = 12 sigma / W as it is
    u = np.hypot(*s.velocity())
    assert u.max() < 1e-4  # spurious currents


def layers(ratio, scheme, pressure=0.0):
    """A heavy layer (64 cells) in a light fluid, periodic, the interfaces across x."""
    s = lattiflow.Solver((128, 4), device="cpu", precision="double")
    s.add_phase_field(1.0, float(ratio), 0.1, 0.1, 1e-3, 4.0, 0.02, scheme)
    x = np.abs(np.indices(s.shape)[0] + 0.5 - 64)
    s.set_phase(0.5 - 0.5 * np.tanh(2 * (x - 32) / 4.0), pressure=np.full(s.shape, pressure))
    return s, x < 24, x > 40


@both_schemes
@pytest.mark.parametrize("ratio", [10, 1000])
def test_layers_move_together_under_a_force(ratio, scheme):
    # a uniform force across the layers: the light one pushes the heavy one, du/dt = force / mass
    s, *_ = layers(ratio, scheme)
    rho = s.density()
    s.body_force = (1e-7 * rho.mean(), 0)
    s.run(6000)
    assert (rho * s.velocity()[0]).sum() / rho.sum() == pytest.approx(6e-4, rel=1e-3)


@both_schemes
@pytest.mark.parametrize("ratio", [10, 1000])
def test_a_uniform_pressure_is_the_same_in_both_fluids(ratio, scheme):
    s, heavy, light = layers(ratio, scheme, pressure=1e-3)
    s.run(4000)
    p = s.pressure()                 # the interface cells settle slowly: 0.3 and 1.0 % are left
    assert p[heavy].mean() == pytest.approx(p[light].mean(), rel=0.02)


@both_schemes
@pytest.mark.parametrize("device", ["cpu"] + (["gpu"] if lattiflow.gpu_available() else []))
def test_layered_poiseuille(scheme, device):
    # two layers between walls, viscosity ratio 4: analytic two-fluid profile
    h, nuA, nuB = 16, 0.4, 0.1
    s = lattiflow.Solver((4, 2 * h + 2), device=device, precision="double")
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.add_phase_field(1.0, 1.0, nuB, nuA, 1e-4, 4.0, 0.02, scheme)  # heavy (A) below
    y = np.arange(s.shape[1]) - 0.5 - h  # interface at y = 0
    s.set_phase(np.broadcast_to(0.5 - 0.5 * np.tanh(2 * y / 4.0), s.shape).copy())
    muA, muB = nuA, nuB
    G = 1e-6
    s.body_force = (G, 0)
    s.run(30000)
    u = s.velocity()[0][1, 1:-1]
    yy = y[1:-1] / h
    ua = np.where(yy < 0, G * h * h / (2 * muA) * (-yy**2 + yy * (muA - muB) / (muA + muB)
                                                   + 2 * muA / (muA + muB)),
                  G * h * h / (2 * muB) * (-yy**2 + yy * (muA - muB) / (muA + muB)
                                           + 2 * muB / (muA + muB)))
    err = np.linalg.norm(u - ua) / np.linalg.norm(ua)
    assert err < 0.03


@both_schemes
@pytest.mark.parametrize("device", ["cpu"] + (["gpu"] if lattiflow.gpu_available() else []))
@pytest.mark.parametrize("shape, lattice", [((48, 48), "D2Q9"), ((32, 32, 32), "D3Q19"), ((32, 32, 32), "D3Q27")])
def test_a_drop_carried_through_the_box(shape, lattice, scheme, device):
    """Two fluids that differ in name only, moved together once through the periodic box along (1, 1/2[, 1/2])."""
    n, d = shape[0], len(shape)
    s = lattiflow.Solver(shape, lattice=lattice, device=device, precision="double")
    s.add_phase_field(1.0, 1.0, 0.1, 0.1, 0.0, 4.0, 0.05, scheme)
    r = np.sqrt(sum((x + 0.5 - n / 2) ** 2 for x in np.indices(shape)))
    start = 0.5 + 0.5 * np.tanh(2 * (n / 4 - r) / 4.0)
    s.set_phase(start)
    along = np.array([1.0, 0.5, 0.5][:d])
    s.body_force = tuple(1e-3 * along)                  # 100 steps to the speed 0.1, 5 cells on the way
    s.run(100)
    s.body_force = (0.0,) * d
    s.run(round((2 * n - 5) / 0.1))
    u = s.velocity().reshape(d, -1)
    np.testing.assert_allclose(u, np.broadcast_to(0.1 * along[:, None], u.shape), rtol=1e-6)
    phi = s.phase()
    print(scheme, lattice, "shape error", np.abs(phi - start).sum() / start.sum(), "values", phi.min(), 1 - phi.max(),
          "amount", phi.sum() / start.sum() - 1)
    assert np.abs(phi - start).sum() / start.sum() < 0.03
    if scheme == "weno5":
        assert abs(phi.sum() / start.sum() - 1) < 1e-13
        assert phi.min() > -1e-6 and phi.max() < 1 + 1e-6


@pytest.mark.parametrize("lattice, most", [("D2Q9", 0.375), ("D3Q19", 0.375), ("D3Q27", 9 / 26)])
def test_a_drop_at_the_largest_mobility(lattice, most):
    """Just below the limit of finite volumes the phase stays between its bounds; at the limit there is an error."""
    s = lattiflow.Solver((24,) * (2 if lattice == "D2Q9" else 3), lattice=lattice, device="cpu")
    with pytest.raises(ValueError, match="mobility"):
        s.add_phase_field(1.0, 1.0, 0.1, 0.1, 0.0, mobility=most, scheme="weno5")
    s.add_phase_field(1.0, 1.0, 0.1, 0.1, 0.0, mobility=0.98 * most, scheme="weno5")
    r = np.sqrt(sum((x + 0.5 - 12) ** 2 for x in np.indices(s.shape)))
    s.set_phase(0.5 + 0.5 * np.tanh(2 * (7 - r) / 4.0))
    s.run(400)
    assert s.phase().min() > -1e-3 and s.phase().max() < 1.001


def test_schemes_of_the_phase():
    s = lattiflow.Solver((16, 16), device="cpu")
    with pytest.raises(ValueError, match="mobility < 0.375"):
        s.add_phase_field(1.0, 10.0, 0.1, 0.1, 1e-3, mobility=0.375, scheme="weno5")
    with pytest.raises(ValueError, match="lattice or weno5"):
        s.add_phase_field(1.0, 10.0, 0.1, 0.1, 1e-3, scheme="fv")
    s.add_phase_field(1.0, 10.0, 0.1, 0.1, 1e-3, scheme="weno5")
    s.add_phase_field(1.0, 20.0, 0.1, 0.1, 1e-3, scheme="weno5")   # new parameters, same state
    with pytest.raises(RuntimeError, match="cannot change"):
        s.add_phase_field(1.0, 20.0, 0.1, 0.1, 1e-3)


def test_errors():
    s = lattiflow.Solver((16, 16), device="cpu")
    assert not s.has_phase_field
    with pytest.raises(ValueError, match="rho_light must be > 0"):
        s.add_phase_field(-1.0, 1.0, 0.1, 0.1, 1e-3)
    s.add_phase_field(1.0, 10.0, 0.1, 0.1, 1e-3)
    assert s.has_phase_field
    with pytest.raises(ValueError, match="must have shape"):
        s.set_phase(np.zeros((3, 3)))
    with pytest.raises(RuntimeError, match="use set_phase"):
        s.set_uniform(1.0, (0, 0))
    with pytest.raises(RuntimeError, match="scalars cannot be combined"):
        s.add_scalar(0.1)


@both_schemes
def test_hydrostatic_start(scheme):
    # heavy layer under light layer (ratio 1000), gravity, hydrostatic start: stays at rest
    s = lattiflow.Solver((8, 66), device="cpu", precision="double")
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.add_phase_field(1.0, 1000.0, 0.1, 0.1, 1e-3, 4.0, 0.02, scheme)
    y = np.indices(s.shape)[1] - 32.5
    phi = 0.5 - 0.5 * np.tanh(2 * y / 4.0)
    g = 1e-6
    s.gravity = (0, -g)
    p0 = -g * np.cumsum(1.0 + 999.0 * phi, axis=1)
    s.set_phase(phi, pressure=p0)
    np.testing.assert_allclose(s.pressure()[:, 1:-1], p0[:, 1:-1], rtol=1e-12)
    s.run(14000)  # the start-up transient (discrete hydrostatic mismatch) decays
    assert np.abs(s.velocity()).max() < 5e-6  # free fall: g t = 1.4e-2
    with pytest.raises(ValueError):
        s.set_phase(phi, pressure=np.zeros(3))
