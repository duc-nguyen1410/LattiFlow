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


def test_refined_solver_refuses_weno5():
    r = lf.RefinedSolver((32, 32), device="cpu")
    with pytest.raises(NotImplementedError, match="RefinedSolver"):
        r.add_scalar(1e-3, scheme="weno5")
    with pytest.raises(ValueError):
        r.add_scalar(1e-3, scheme="spectral")


def _with_weno(s):
    s.add_scalar(1e-3, scheme="weno5")
    return s


def test_unsupported_combinations_raise_at_run(tmp_path):
    n = 16
    # sponge
    s = _with_weno(lf.Solver((n, n), device="cpu"))
    s.set_sponge(np.full((n, n), 0.1))
    with pytest.raises(RuntimeError, match="sponge"):
        s.run(1)
    # inlet and outlet
    s = lf.Solver((n, n), device="cpu")
    ids = np.zeros((n, n), dtype=np.uint8)
    ids[0, :] = s.add_boundary("velocity", velocity=(0.02, 0.0))
    ids[-1, :] = s.add_boundary("pressure")
    s.geometry = ids
    _with_weno(s)
    with pytest.raises(RuntimeError, match="inlets and outlets"):
        s.run(1)
    # a body inside the domain
    s = lf.Solver((n, n), device="cpu")
    ids = np.zeros((n, n), dtype=np.uint8)
    ids[7:9, 7:9] = s.add_boundary("wall")
    s.geometry = ids
    _with_weno(s)
    with pytest.raises(RuntimeError, match="inside the domain"):
        s.run(1)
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
    the fingers start to grow, nothing blows up, the salt total is kept."""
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
    s.run(2000)
    u = s.velocity()
    salt = s.scalar(S)
    assert np.all(np.isfinite(u)) and np.all(np.isfinite(salt))
    assert np.abs(u).max() > 1e-5                        # the flow has started
    # The sums of T, S and rho u_y obey a closed linear system that starts at
    # zero (the sources and the buoyancy are linear), so they stay zero, and
    # the finite-volume update adds nothing: the salt total stays at round-off.
    assert abs(s.total_scalar(S)) < 1e-9 * np.abs(salt).sum()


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
