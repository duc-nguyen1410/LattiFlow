"""Finite-volume scalar with WENO5-Z (add_scalar(..., scheme="weno5")): the API,
the errors for what it does not support, conduction between walls through
Simulation, and a short salt-finger run (lattice temperature, WENO salt, both
as perturbations of uniform gradients) that runs and conserves the salt.
The accuracy checks are in tests/test_weno.cpp."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow.units import Simulation

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


def test_api_and_values():
    s = lf.Solver((16, 12), device="cpu")
    assert s.add_scalar(0.05) == 0                      # lattice
    assert s.add_scalar(1e-4, scheme="weno5") == 1
    assert s.num_scalars == 2 and s.scalar_diffusivity(1) == pytest.approx(1e-4)
    np.testing.assert_array_equal(s.scalar(1), 0.0)
    s.set_scalar(0.25, 1)
    np.testing.assert_array_equal(s.scalar(1), 0.25)
    field = np.random.default_rng(1).random(s.shape)
    s.set_scalar(field, 1)
    np.testing.assert_allclose(s.scalar(1), field, rtol=1e-12)
    assert s.total_scalar(1) == pytest.approx(field.sum(), rel=1e-12)
    s.set_scalar_diffusivity(1, 2e-4)
    assert s.scalar_diffusivity(1) == pytest.approx(2e-4)


def test_unknown_scheme_and_limits():
    s = lf.Solver((16, 16), device="cpu")
    with pytest.raises(ValueError, match="lattice.*weno5"):
        s.add_scalar(1e-3, scheme="weno")
    with pytest.raises(ValueError, match="1 / \\(4 dim\\)"):
        s.add_scalar(0.2, scheme="weno5")                # > 1/8 in 2D
    with pytest.raises(ValueError):
        s.add_scalar(0.0, scheme="weno5")
    i = s.add_scalar(1e-3, scheme="weno5")
    with pytest.raises(ValueError):
        s.set_scalar_diffusivity(i, 0.2)
    with pytest.raises(ValueError, match="no populations"):
        s.populations(i)


def test_refined_solver_scheme_names():
    r = lf.RefinedSolver((32, 32), device="cpu")
    with pytest.raises(ValueError):
        r.add_scalar(1e-3, scheme="spectral")
    with pytest.raises(ValueError, match="1 / \\(4 dim"):
        r.add_scalar(0.2, scheme="weno5")


def _with_weno(s):
    s.add_scalar(1e-3, scheme="weno5")
    return s


def test_sponge_relaxes_to_target():
    s = _with_weno(lf.Solver((16, 16), device="cpu", precision="double"))
    s.set_scalar(1.0, 0)
    s.set_sponge(np.full((16, 16), 0.1), scalars=[0.25])
    s.run(10)
    z = 0.2                                     # five windows of two steps (at most 0.25 / rate)
    assert np.allclose(s.scalar(0), 0.25 + 0.75 * (1 - z + z**2 / 2 - z**3 / 6)**5, atol=1e-13)


def _channel(value, nx=64, ny=32):
    """Uniform stream with an inlet that brings `value`, an outflow and free-slip sides."""
    s = lf.Solver((nx, ny), tau=0.6, device="cpu", precision="double")
    _with_weno(s)
    ids = np.zeros((nx, ny), dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("free_slip")
    ids[0, :] = s.add_boundary("velocity", velocity=(0.05, 0.0), scalar=value)
    ids[-1, :] = s.add_boundary("outflow")
    s.geometry = ids
    s.set_uniform(1.0, (0.05, 0.0))
    return s


def test_inlet_front_and_outflow():
    s = _channel(1.0)
    s.run(400)                                  # the front has moved 20 cells
    c = s.scalar(0)[1:-1, 1:-1]
    assert np.ptp(c, axis=1).max() < 1e-12      # uniform across the stream
    assert abs(c[:, 0].sum() - 20.0) < 0.1
    assert c.min() > -1e-3 and c.max() < 1 + 1e-3
    s.run(1600)                                 # the front has left
    assert np.abs(s.scalar(0)[1:-1, 1:-1] - 1).max() < 1e-3


def test_constant_stays_constant_past_a_body():
    """The mass flux of the links is the one that moves the density, so a constant
    stays constant to round-off, also beside an interpolated wall."""
    s = _channel(1.0)
    s.add_geometry(lf.circle(centre=(20.0, 16.0), radius=4.0))
    s.set_uniform(1.0, (0.05, 0.0))
    s.set_scalar(1.0, 0)
    s.run(2000)
    fluid = s.geometry == 0
    assert np.abs(s.scalar(0)[fluid] - 1).max() < 1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_constant_stays_constant_beside_a_wind_stress(device):
    # a closed box with the wind along x- and y+: walls below and on the right
    sim = Simulation((1.0, 1.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.02,
                     periodic=(False, False), device=device)
    for face, stress in (("x-", -0.02), ("y+", 0.03)):
        sim.set_boundary(face, "free_slip", stress=stress)
    sim.add_scalar(0.001, scheme="weno5", name="C")
    sim.set_scalar(1.0, "C")
    sim.run(steps=1000)
    assert np.abs(sim.velocity()).max() > 0.05
    assert np.abs(sim.scalar("C") - 1.0).max() < 1e-12


@pytest.mark.parametrize("device", DEVICES)
def test_walls_changed_after_a_run(device):
    """The cells beside walls are found again when the geometry changes: the run after
    the change is the run of a solver that had these walls from the start."""
    rng = np.random.default_rng(1)
    c0 = rng.random((24, 20))

    def walls(s, inner):
        ids = np.zeros(s.shape, np.uint8)
        ids[:, 0] = ids[:, -1] = 1
        if inner:
            ids[8:12, 6:11] = 1
        s.geometry = ids

    def solver():
        s = lf.Solver((24, 20), tau=0.6, device=device)
        s.add_boundary("wall")
        s.add_scalar(1e-3, scheme="weno5")
        return s

    def result(s):
        s.set_uniform(1.0, (0.05, 0.02))
        s.set_scalar(c0, 0)
        s.run(40)
        return s.scalar(0)

    once, twice = solver(), solver()
    walls(once, True)
    walls(twice, False)
    result(twice)
    walls(twice, True)
    assert np.array_equal(result(twice), result(once))


def test_unsupported_combinations_raise_at_run(tmp_path):
    n = 16
    # porous zone
    s = lf.Solver((n, n), device="cpu")
    ids = np.zeros((n, n), dtype=np.uint8)
    ids[4:8, :] = s.add_porous(0.5, 1.0)
    s.geometry = ids
    _with_weno(s)
    with pytest.raises(RuntimeError, match="porous"):
        s.run(1)
    # a Flux scalar boundary
    s = lf.Solver((n, n), device="cpu")
    ids = np.zeros((n, n), dtype=np.uint8)
    ids[:, 0] = s.add_boundary("wall", scalar=1e-4, scalar_bc="flux")
    s.geometry = ids
    _with_weno(s)
    with pytest.raises(RuntimeError, match="Flux"):
        s.run(1)
    # checkpoint
    s = _with_weno(lf.Solver((n, n), device="cpu"))
    with pytest.raises(RuntimeError, match="checkpoint"):
        s.save_checkpoint(str(tmp_path / "c.lfc"))


def test_conduction_between_walls_through_simulation():
    """Walls at 290 and 310 (Simulation, SI units): the steady profile is the
    straight line through the wall values."""
    H = 1.0e-3
    sim = Simulation(x=(0, H / 4), y=(-H / 2, H / 2), cells=16, periodic=(True, False),
                     ref_length=H, ref_velocity=0.01, viscosity=1.0e-6, density=1000.0, device="cpu")
    i = sim.add_scalar(1.0e-6, initial=300.0, scheme="weno5")
    sim.set_boundary("y-", "wall", scalar=290.0)
    sim.set_boundary("y+", "wall", scalar=310.0)
    sim.run(time=4.0)
    _, y = sim.coordinates()
    exact = 290.0 + 20.0 * (y + H / 2) / H
    assert np.abs(sim.scalar(i) - exact).max() < 1e-9


@pytest.mark.parametrize("device", DEVICES)
def test_salt_fingers_lattice_heat_weno_salt(device):
    """Salt fingers in finger units (Pr 7, R_rho 2, tau 0.01), periodic box of
    14 finger widths, temperature and salt as perturbations of uniform
    gradients (source velocities): T on the lattice, S by WENO5. A short run:
    the fingers start to grow, nothing blows up, the salt total changes only by the source."""
    PR, RR, TAU, L, n = 7.0, 2.0, 0.01, 14.0, 64
    dx = L / n
    dt = 0.02 * dx                                       # lattice velocity 0.02 per unit speed
    c = dt / dx
    s = lf.Solver((n, n), tau=0.5 + 3 * PR * dt / dx ** 2, device=device)
    s.gravity = (0.0, -PR * dt * c)
    T = s.add_scalar(dt / dx ** 2, expansion=1.0)
    S = s.add_scalar(TAU * dt / dx ** 2, expansion=-1.0, scheme="weno5")
    s.set_scalar_source(T, velocity=(0.0, -dx))
    s.set_scalar_source(S, velocity=(0.0, -dx / RR))
    x = (np.arange(n) + 0.5) * dx
    X, Z = np.meshgrid(x, x, indexing="ij")
    k = 2 * np.pi / L
    b = np.cos(2 * k * X + 0.4 * np.sin(k * Z)) + 0.3 * np.sin(k * X + k * Z)
    s.set_fields(np.ones((n, n)), np.zeros((2, n, n)))
    s.set_scalar(0.1 * b, T)
    s.set_scalar(-0.1 * b, S)
    assert abs(s.total_scalar(S)) < 1e-12 * np.abs(b).sum()   # both start with zero sum
    momentum = [0.0]                                     # sum of rho u_y
    for _ in range(250):
        s.run(8)
        momentum.append((s.density() * s.velocity()[1]).sum())
    u = s.velocity()
    salt = s.scalar(S)
    assert np.all(np.isfinite(u)) and np.all(np.isfinite(salt))
    assert np.abs(u).max() > 1e-5                        # the flow has started
    # The salt total is the sum of rho S. Only the source of the gradient changes it, by
    # -dx / RR times the sum of rho u_y per step; the finite-volume update adds nothing.
    # (The buoyancy is linear in S, not in rho S, so the sum of rho u_y is not exactly 0.)
    source = -dx / RR * 8 * (sum(momentum) - 0.5 * momentum[-1])
    assert abs(s.total_scalar(S) - source) < 1e-9 * np.abs(salt).sum()


@pytest.mark.parametrize("device", DEVICES)
def test_buoyancy_of_a_weno_scalar_drives_the_exact_shear_flow(device):
    """C = A sin(k y) with gravity along x: the flow u_x(y) never advects C, so
    u_x = g A (exp(-D k^2 t) - exp(-nu k^2 t)) / ((nu - D) k^2) sin(k y)."""
    n, nu, D, ga, steps = 32, 0.1, 0.01, 1e-5, 200
    s = lf.Solver((n, n), tau=0.5 + 3 * nu, device=device)
    s.gravity = (-ga, 0.0)
    i = s.add_scalar(D, expansion=1.0, scheme="weno5")
    s.set_fields(np.ones((n, n)), np.zeros((2, n, n)))
    k = 2 * np.pi / n
    wave = np.sin(k * (np.arange(n) + 0.5))
    s.set_scalar(np.tile(wave, (n, 1)), i)
    s.run(steps)
    amplitude = ga * (np.exp(-D * k**2 * steps) - np.exp(-nu * k**2 * steps)) / ((nu - D) * k**2)
    error = np.abs(s.velocity()[0] - amplitude * wave).max() / amplitude
    print(f"relative error {error:.2e}")
    assert error < 0.01                                  # measured 4.1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_sources_of_a_weno_scalar_in_a_uniform_flow(device):
    """Q = rate + g . (rho u) in a uniform flow: C = (rate + g U) t everywhere."""
    n, U, steps = 16, 0.05, 100
    s = lf.Solver((n, n), tau=0.8, device=device)
    s.set_uniform(1.0, (U, 0.0))
    i = s.add_scalar(1e-3, scheme="weno5")
    s.set_scalar_source(i, rate=2e-3, velocity=(0.01, 0.0))
    s.run(steps)
    exact = (2e-3 + 0.01 * U) * steps
    error = np.abs(s.scalar(i) - exact).max() / exact
    print(f"relative error {error:.2e}")
    assert error < 1e-6


def test_memory_of_a_weno5_scalar():
    """memory_bytes counts its three arrays and, once, the nine shared ones of 2D."""
    s = lf.Solver((16, 12), device="cpu", precision="double")
    m0 = s.memory_bytes
    s.add_scalar(1e-3, scheme="weno5")
    m1 = s.memory_bytes
    s.add_scalar(1e-3, scheme="weno5")
    assert m1 - m0 == 16 * 12 * 8 * (3 + 9) and s.memory_bytes - m1 == 16 * 12 * 8 * 3


@pytest.mark.parametrize("device", DEVICES)
def test_state_and_fixed_window(device):
    """scalar_scheme, fv_state / set_fv_state / fv_last_window and a fixed fv_window:
    the state restores a run bit for bit, and a run of whole windows can be split."""
    n = 24
    s = lf.Solver((n, n), tau=0.8, device=device, precision="double")
    ids = np.zeros((n, n), dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("wall", scalar=0.0)
    s.geometry = ids
    i = s.add_scalar(0.01, expansion=1.0, scheme="weno5")
    s.gravity = (0.0, -1e-3)
    s.set_scalar(np.random.default_rng(2).random((n, n)), i)
    assert s.scalar_scheme(i) == "weno5"
    assert s.fv_window == 0 and s.fv_last_window == 1    # the defaults
    now, before = s.fv_state(i)
    assert np.array_equal(now, s.scalar(i)) and np.array_equal(before, now)   # no window yet
    assert s.fv_adaptive_window() == 12                  # at rest: 1 / (4 dim D) = 12.5
    s.fv_window = 3
    s.run(8)                                             # windows of 3, 3 and 2 steps
    assert s.fv_last_window == 2 and s.fv_window == 3
    f, c = s.populations(), s.fv_state(i)
    assert np.array_equal(c[0], s.scalar(i)) and np.abs(c[0] - c[1]).max() > 1e-6

    def restore():
        s.set_populations(f)
        s.set_fv_state(c, i)
        s.fv_last_window = 2

    s.run(11)
    first = s.populations(), s.fv_state(i)
    s.run(5)                                             # anything in between
    restore()
    s.run(11)
    assert np.array_equal(s.populations(), first[0]) and np.array_equal(s.fv_state(i), first[1])
    restore()
    s.run(6)                                             # whole windows, then the rest
    s.run(5)
    assert np.array_equal(s.populations(), first[0]) and np.array_equal(s.fv_state(i), first[1])
    with pytest.raises(ValueError):
        s.fv_window = -1
    with pytest.raises(ValueError):
        s.fv_last_window = 0
    with pytest.raises(ValueError, match="shape"):
        s.set_fv_state(np.zeros((n, n)), i)
    s.fv_window = 13                                     # above 1 / (4 dim D)
    with pytest.raises(RuntimeError, match="set_fv_window"):
        s.run(1)
    s.fv_window = 0
    s.run(1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [2, 3])
def test_window_follows_the_fastest_cell(dim, device):
    """The mass that crosses a cell in a window is at most half of what it holds. In vortices the largest
    components of rho u lie in different cells: only a window that will be fixed (margin=True) takes
    their sum."""
    shape = (4, 32, 32)[-dim:]
    a, b = 2 * np.pi * (np.indices(shape)[-2:] + 0.5) / 32
    rho, u = 1 + 0.05 * np.cos(a), np.zeros((dim, *shape))
    u[-2], u[-1] = 0.07 * np.sin(a) * np.cos(b), -0.07 * np.cos(a) * np.sin(b)
    j = np.abs(rho * u)
    fastest, apart = j.sum(0).max(), sum(v.max() for v in j)
    assert apart > 1.9 * fastest
    for scheme in ("weno5", "fv"):
        s = lf.Solver(shape, tau=0.8, device=device, precision="double")
        s.set_fields(rho, u)
        i = s.add_scalar(1e-12, scheme=scheme)            # 1 / (4 dim D) is too large for a 32 bit integer
        s.set_scalar(np.random.default_rng(1).random(shape), i)
        assert s.fv_adaptive_window() == int(0.5 / fastest) == 6
        assert s.fv_adaptive_window(margin=True) == int(0.5 / apart) == 3
        s.run(6)
        assert s.fv_last_window == 6                      # one window
        s.fv_window = 20
        s.run(20)
        assert s.fv_last_window == 20


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme", ["weno5", "fv"])
def test_tiny_rates_do_not_shorten_the_window(scheme, device):
    """1 / (4 dim D) and 1 / (4 rate of a sponge layer) can be too large for an integer."""
    s = lf.Solver((16, 16), tau=0.8, device=device, precision="double")
    i = s.add_scalar(1e-12, scheme=scheme)
    s.set_sponge(np.full((16, 16), 1e-12), scalars=[0.0])
    s.set_uniform(1.0, (0.1, 0.02))
    s.set_scalar(0.5, i)
    assert s.fv_adaptive_window() == 4
    s.fv_window = 4
    s.run(4)
    assert s.fv_last_window == 4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme", ["weno5", "fv"])
def test_round_off_does_not_grow(scheme, device):
    """A blob that goes round five times in the longest windows of run(), twice, with starts that differ by
    1e-15: the results stay together. (With "weno5" in windows 1.6 times as long they differ by 1e-3, and
    by 0.1 in windows twice as long, although no single wave grows there.)"""
    x = np.arange(48)[:, None] + 0.5
    blob = np.exp(-(((x - 24) / 5) ** 2)) * np.ones((1, 4))
    noise, runs = np.random.default_rng(1).random(blob.shape), []
    for k in range(2):
        s = lf.Solver(blob.shape, tau=1.0, device=device, precision="double")
        i = s.add_scalar(1e-9, scheme=scheme)
        s.set_uniform(1.0, (0.0624, 0.0))
        s.set_scalar(blob + k * 1e-15 * noise, i)
        assert s.fv_adaptive_window() == 8
        s.run(480 * 8)
        runs.append(s.scalar(i))
    assert np.ptp(runs[0]) > 0.3
    assert np.abs(runs[0] - runs[1]).max() < 1e-12


def test_state_calls_need_a_weno5_scalar():
    s = lf.Solver((16, 12), device="cpu")
    assert s.fv_window == 0
    with pytest.raises(RuntimeError, match="Weno5"):
        s.fv_adaptive_window()
    i = s.add_scalar(0.05)
    assert s.scalar_scheme(i) == "lattice"
    with pytest.raises(ValueError, match="Lattice"):
        s.fv_state(i)
    with pytest.raises(ValueError, match="Lattice"):
        s.set_fv_state(np.zeros((2, 16, 12)), i)
