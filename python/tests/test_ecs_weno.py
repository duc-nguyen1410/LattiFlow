"""lattiflow.ecs with a finite-volume scalar (add_scalar(..., scheme="weno5"), "fv" and the
others): the state and the fixed window, restart, symmetries, then Newton, Arnoldi and
continuation against the same flows with a lattice scalar (test_ecs.py). The
numbers in the comments were measured with these tests (CPU, double precision)."""
import numpy as np
import pytest

import lattiflow
from lattiflow import ecs

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])
ONE = "gpu" if lattiflow.gpu_available() else "cpu"
SCHEMES = ["weno5", "fv", "fv-minmod", "fv-upwind3", "fv-upwind1", "fv-centered2"]
every_scheme = pytest.mark.parametrize("scheme", SCHEMES)
both = pytest.mark.parametrize("scheme", ["weno5", "fv"])


def _plates(device, ra, scheme="weno5", prandtl=1.0, U=0.0, noise=True):
    """2D convection between a hot plate below and a cold one above, periodic in x,
    32 x 16 fluid cells (_box and _moving_box of test_ecs.py), plates moving at U.
    noise: random start as _box, else the roll of _moving_box."""
    nx, ny = 32, 18
    s = lattiflow.Solver((nx, ny), tau=0.8, device=device, precision="double")
    hot = s.add_boundary("wall", velocity=(U, 0.0), scalar=1.0)
    cold = s.add_boundary("wall", velocity=(U, 0.0), scalar=0.0)
    ids = np.zeros((nx, ny), dtype=np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.set_uniform(1.0, (U, 0.0))
    nu, H = s.viscosity, ny - 2
    kappa = nu / prandtl
    s.add_scalar(kappa, expansion=1.0, reference=0.5, scheme=scheme)
    s.gravity = (0.0, -ra * nu * kappa / H**3)
    if noise:
        rng = np.random.default_rng(3)
        s.set_scalar(np.linspace(1, 0, ny)[None, :] + 0.02 * rng.standard_normal((nx, ny)))
    else:
        x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny), indexing="ij")
        s.set_scalar(1 - y / (H + 1) + 0.1 * np.cos(2 * np.pi * x / nx) * np.sin(np.pi * y / (H + 1)))
    return s


def _nusselt(s):
    """1 + <v T> H / kappa over the fluid cells of _plates (temperature difference 1)."""
    v, c = s.velocity()[1][:, 1:-1], s.scalar()[:, 1:-1]
    return 1 + (v * c).mean() * c.shape[1] / s.scalar_diffusivity(0)


def _fingers(device, scheme="weno5", n=32):
    """_gradient_box of test_ecs.py (perturbations of temperature and salt about uniform
    gradients, periodic) with the salt as a finite-volume scalar."""
    s = lattiflow.Solver((n, n), tau=0.8, device=device, precision="double")
    nu = s.viscosity
    kT, kS, g, aT, aS, GT, GS = nu, nu / 8, 1e-3, 1.0, -1.0, 2e-2, 1e-2
    s.add_scalar(kT, expansion=aT)
    s.add_scalar(kS, expansion=aS, scheme=scheme)
    s.gravity = (0.0, -g)
    s.set_scalar_source(0, velocity=(0.0, -GT))
    s.set_scalar_source(1, velocity=(0.0, -GS))
    return s, (nu, kT, kS, g * aT, g * aS, GT, GS)


def _two_scalars(device, scheme="weno5"):
    """A lattice temperature and a finite-volume salt between plates (_double_diffusive_box of
    test_ecs.py), no sources."""
    H = 16
    s = lattiflow.Solver((2 * H, H + 2), tau=0.8, device=device, precision="double")
    hot = s.add_boundary("wall", scalar=[1.0, 1.0])
    cold = s.add_boundary("wall", scalar=[0.0, 0.0])
    ids = np.zeros((2 * H, H + 2), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
    s.add_scalar(0.125 * s.viscosity, expansion=-0.5, reference=0.5, scheme=scheme)
    s.gravity = (0.0, -10500 * s.viscosity ** 2 / H ** 3)
    x, y = np.meshgrid(np.arange(2 * H) + 0.5, np.arange(H + 2), indexing="ij")
    roll = np.cos(np.pi * x / H) * np.sin(np.pi * y / (H + 1))
    s.set_scalar(1 - y / (H + 1) + 0.05 * roll, 0)
    s.set_scalar(1 - y / (H + 1) - 0.05 * roll, 1)
    return s


def _one_scalar(device, scheme="weno5"):
    """One finite-volume scalar of low diffusivity (Pr 5), so that a window has several steps."""
    return _plates(device, 20000.0, scheme, prandtl=5.0, noise=False)


def _sources(device, scheme="weno5"):
    """Sources (background gradients) on a lattice and on a finite-volume scalar, random start."""
    s, _ = _fingers(device, scheme)
    rng = np.random.default_rng(5)
    s.set_scalar(0.1 * rng.standard_normal(s.shape), 0)
    s.set_scalar(0.1 * rng.standard_normal(s.shape), 1)
    return s


def _source_fv(device, scheme="weno5"):
    """One finite-volume scalar with a source (a background gradient) and buoyancy, random start."""
    s = lattiflow.Solver((32, 32), tau=0.8, device=device, precision="double")
    s.add_scalar(s.viscosity / 8, expansion=-1.0, scheme=scheme)
    s.gravity = (0.0, -1e-3)
    s.set_scalar_source(0, velocity=(0.0, -1e-2))
    s.set_scalar(0.1 * np.random.default_rng(5).standard_normal(s.shape), 0)
    return s


# relative distance to the uninterrupted run that each case must keep (measured: see below)
RESTART = [(_one_scalar, 1e-12), (_two_scalars, 1e-12), (_source_fv, 1e-12), (_sources, 1e-9)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("make, tol", RESTART, ids=[m.__name__ for m, _ in RESTART])
@every_scheme
def test_restart_is_the_same_run(scheme, device, make, tol):
    # after set_state(x) the run depends on x and the number of steps only: twice the same
    # arrays, whatever the solver did in between, and the run that was not interrupted.
    # Measured |restart - direct| / |change|: 0 with weno5 scalars only,
    # up to 2.3e-14 beside a lattice scalar, 3.8e-11 beside a lattice scalar with a source (its
    # value per cell is settled from the velocity: test_flow_map_with_background_gradients)
    s = make(device, scheme)
    s.run(40)                              # windows chosen by the solver
    fmap = ecs.FlowMap(s)
    m = fmap.fv_window
    assert m > 1 and s.fv_window == m
    for n in (4 * m, 3 * m + 1):           # whole windows; a shorter last one
        s.run(n)                           # leaves a last window of m, then of 1 step
        x = fmap.state()
        s.run(n + m)
        direct = fmap.state()
        a = fmap(x, n + m)
        s.run(17)
        b = fmap(x, n + m)
        assert np.array_equal(a, b)
        change = np.abs(direct - x).max()
        assert change > 1e-4
        assert np.abs(a - direct).max() < tol * change


@pytest.mark.parametrize("device", DEVICES)
def test_state_holds_two_values_per_cell(device):
    s = _two_scalars(device)
    s.run(30)
    fmap = ecs.FlowMap(s)
    m = fmap.fv_window
    cells = 32 * 16                        # active cells
    # flow D2Q9, lattice scalar D2Q5, weno5 scalar: its value now and one window ago
    assert fmap.size() == cells * (9 + 5 + 2)
    assert fmap._sizes == [cells * 9, cells * 5, cells * 2]
    s.run(2 * m)                           # the last window has m steps
    x = fmap.state()
    assert x.size == fmap.size()
    now, before = s.fv_state(1)
    part = x[cells * 14:].reshape(cells, 2)
    assert np.array_equal(part[:, 0], s.scalar(1)[fmap.active])
    assert np.array_equal(part[:, 0], now[fmap.active])
    assert np.array_equal(part[:, 1], before[fmap.active])
    s.run(m + 1)                           # the last window has 1 step: scaled to m steps
    assert s.fv_last_window == 1
    now, before = s.fv_state(1)
    part = fmap.state()[cells * 14:].reshape(cells, 2)
    assert np.array_equal(part[:, 1], (now - m * (now - before))[fmap.active])
    # a FlowMap keeps its window, and a new one keeps the window that is set
    s.fv_window = 1
    fmap.set_state(x)
    assert s.fv_window == m and s.fv_last_window == m
    s.fv_window = 2
    assert ecs.FlowMap(s).fv_window == 2
    # mass and its projection act on the flow part only
    v = fmap.project(np.ones(fmap.size()))
    assert abs(v[:cells * 9].sum()) < 1e-9 and np.array_equal(v[cells * 9:], np.ones(cells * 7))
    assert fmap.mass(x) == pytest.approx(s.mass(), rel=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_fixed_window_has_a_margin(device):
    """run() takes the window from the fastest cell. A flow map keeps one window for every state, so it adds
    the largest components of rho u, which lie in different cells here, as version 0.3 did."""
    s, _ = _fingers(device)
    a, b = 2 * np.pi * (np.indices(s.shape) + 0.5) / 32
    s.set_fields(1.0, 0.07 * np.stack([np.sin(a) * np.cos(b), -np.cos(a) * np.sin(b)]))
    assert s.fv_adaptive_window() == int(0.5 / 0.07)
    assert ecs.FlowMap(s).fv_window == s.fv_window == int(0.5 / 0.14)


@pytest.mark.parametrize("device", DEVICES)
def test_shift_and_reflection_commute_with_flow_map(device):
    # walls across y, periodic in x: S(a) and R along x map the box onto itself
    shape = (8, 6)
    s = lattiflow.Solver(shape, tau=0.7, device=device, precision="double")
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros(shape, np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(0.05, expansion=1.0, reference=0.5, scheme="weno5")
    s.gravity = (0.0, -1e-3)
    rng = np.random.default_rng(5)
    s.set_fields(1.0 + 0.01 * rng.standard_normal(shape), 0.02 * rng.standard_normal((2,) + shape))
    s.set_scalar(rng.random(shape))
    s.run(3)                               # so that the value one window ago differs
    fmap = ecs.FlowMap(s)
    assert fmap.fv_window == 2             # 7 steps: three windows and a shorter one
    x = fmap.xp.asarray(fmap.state())
    norm = float(fmap.xp.linalg.norm(x))
    # shift by whole cells: the fields rolled along x
    expected = np.concatenate([np.roll(fmap._read(f), -3, axis=0)[fmap.active].ravel()
                               for f in fmap.fields])
    assert np.allclose(ecs._host(fmap.shift(x, 3, 0)), expected, rtol=0, atol=1e-13)
    err = fmap.xp.linalg.norm(fmap.shift(fmap(x, 7), 3, 0) - fmap(fmap.shift(x, 3, 0), 7))
    assert float(err) < 1e-13 * norm
    y = fmap.shift(x, 0.5, 0)              # no Nyquist mode (test_ecs.py)
    back = fmap.shift(fmap.shift(y, 0.37, 0), -0.37, 0)
    assert float(fmap.xp.linalg.norm(back - y)) < 1e-13 * norm
    assert float(fmap.xp.linalg.norm(fmap.shift_derivative(x, 0))) > 1e-3 * norm
    with pytest.raises(ValueError):
        fmap.shift(x, 1.0, 1)              # walls across y
    R = lambda v: fmap.reflect(v, 0)
    assert float(fmap.xp.linalg.norm(R(x) - x)) > 1e-3 * norm      # x itself is not symmetric
    assert bool((R(R(x)) == x).all())
    err = fmap.xp.linalg.norm(R(fmap(x, 7)) - fmap(R(x), 7))
    assert float(err) < 1e-13 * norm
    with pytest.raises(ValueError):
        fmap.reflect(x, 1)                 # hot and cold walls swap


@pytest.mark.parametrize("device", DEVICES)
def test_newton_finds_convection_roll(device):
    # the roll of _box (test_ecs.py) at Ra 3000, temperature as a weno5 and as a lattice scalar
    nusselt = {}
    for scheme in ("weno5", "lattice"):
        s = _plates(device, 3000.0, scheme)
        s.run(5000)
        fmap = ecs.FlowMap(s)
        x0 = fmap.state()
        tol = 1e-10 * np.linalg.norm(x0)
        r = ecs.newton(fmap, x0, 513, tol=tol, max_iter=6, krylov_dim=40)
        assert r.success, r.history                                    # measured: 4 iterations
        nusselt[scheme] = _nusselt(s)
        if scheme == "weno5":
            assert fmap.fv_window == 1                                 # 4 dim kappa = 0.8
            assert np.linalg.norm(fmap(r.x, 513) - r.x) < 10 * tol     # steady over one more map
            assert np.ptp(s.scalar()[:, 9]) > 0.1                      # a roll
        else:
            assert fmap.fv_window is None and s.fv_window == 0         # no window to fix
    # measured 1.651800 (weno5) and 1.666565 (lattice), -0.89 %: two schemes on 16 cells
    assert abs(nusselt["weno5"] / nusselt["lattice"] - 1) < 0.015
    assert abs(nusselt["lattice"] - 1.6666) < 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_newton_with_windows_of_several_steps(device):
    # the roll at Pr 4: a window has several steps and the 513 steps of the flow map end with
    # a shorter one. The mirror symmetry fixes the position of the roll, which the grid pins
    # weakly with a weno5 scalar (a shift by a part of a cell is not an exact symmetry then)
    s = _plates(device, 3000.0, prandtl=4.0, noise=False)
    s.run(5000)
    fmap = ecs.FlowMap(s)
    assert fmap.fv_window > 1 and 513 % fmap.fv_window
    R = lambda v: fmap.reflect(v, 0)
    x0 = fmap.state()
    tol = 1e-10 * np.linalg.norm(x0)
    r = ecs.newton(fmap, x0, 513, tol=tol, max_iter=6, krylov_dim=40, symmetry=R)
    assert r.success, r.history
    assert len(r.history) <= 5                                         # measured: 2 iterations
    assert np.linalg.norm(fmap(r.x, 513) - r.x) < 10 * tol
    assert np.linalg.norm(fmap(r.x, 1) - r.x) < 10 * tol               # steady at every step
    assert abs(_nusselt(s) - 1.6487) < 0.01                            # lattice scalar: 1.6625


def test_stability_of_conduction_gives_the_onset_growth_rate():
    # conduction state at Ra 1900 (test_onset_modes_have_parity): growth rate of the rolls in
    # kappa / H^2. Linear theory at this wavenumber: 1.4353; lattice scalar on this grid: 1.3538
    # (docs/ecs-guide.md, section 4.7)
    H = 16
    s = _plates(ONE, 1900.0)
    s.set_scalar(np.tile(np.linspace(1, 0, H + 2), (2 * H, 1)))
    steps = int(0.2 * H * H / s.viscosity) | 1
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    eq = ecs.newton(fmap, x0, steps, tol=1e-11 * np.linalg.norm(x0), krylov_dim=40)
    assert eq.success, eq.history
    # the mirror symmetry keeps one of the two phases of the rolls: a single, real eigenvalue
    # (both together are a double one, which small errors split into a pair)
    st = ecs.stability(fmap, eq.x, steps, n=40, tol=1e-8, nconv=1, nmodes=1,
                       symmetry=lambda v: fmap.reflect(v, 0))
    growth = st.growth_rate[0].real * H * H / s.viscosity
    assert abs(st.growth_rate[0].imag) < 1e-12
    assert abs(growth / 1.4353 - 1) < 0.03                             # measured 1.4039, -2.2 %
    assert abs(growth / 1.3538 - 1.037) < 0.005                        # 3.7 % above the lattice scalar


def test_stability_of_rest_gives_the_finger_growth_rate():
    # test_ecs.py with the salt as a weno5 scalar (windows of 9 steps at rest): the largest
    # eigenvalue of the continuous equations over the Fourier modes of the box
    n = 32
    s, (nu, kT, kS, bT, bS, GT, GS) = _fingers("cpu", n=n)
    exact = -np.inf
    for i in range(0, 8):
        for j in range(0, 8):
            if i == j == 0:
                continue
            kx, ky = 2 * np.pi * i / n, 2 * np.pi * j / n
            k2 = kx * kx + ky * ky
            A = np.array([[-nu * k2, bT * kx * kx / k2, bS * kx * kx / k2],
                          [-GT, -kT * k2, 0.0], [-GS, 0.0, -kS * k2]])
            exact = max(exact, np.linalg.eigvals(A).real.max())
    assert exact > 1e-4
    fmap = ecs.FlowMap(s)
    assert fmap.fv_window > 1
    stab = ecs.stability(fmap, fmap.state(), 200, n=60, nconv=2)
    assert abs(stab.growth_rate[0].real - exact) < 0.02 * exact


@pytest.mark.parametrize("device", DEVICES)
def test_newton_finds_travelling_wave(device):
    # test_ecs.py with a weno5 temperature: the rolls carried by the moving plates
    U, T = 0.01, 101
    s = _plates(device, 3000.0, U=U, noise=False)
    s.run(5000)
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    r = ecs.newton(fmap, x0, T, tol=1e-10 * np.linalg.norm(x0), max_iter=10, krylov_dim=40,
                   search_shift=0)
    assert r.success, r.history
    assert len(r.history) <= 6
    assert abs(r.shift / (U * T) - 1) < 0.01            # measured +0.54 % (lattice scalar -0.11 %)
    assert np.ptp(s.scalar()[:, 9]) > 0.1               # rolls, not the conduction state
    assert np.linalg.norm(fmap.shift(fmap(r.x, T), r.shift, 0) - r.x) < 1e-9 * np.linalg.norm(r.x)
    # the shift along the wave is neutral, and projecting it out leaves the next multiplier
    st = ecs.stability(fmap, r.x, T, n=40, tol=1e-8, nconv=2, nmodes=1, shift_axis=0, shift=r.shift)
    assert abs(st.multiplier[0] - 1) < 1e-5
    sp = ecs.stability(fmap, r.x, T, n=40, tol=1e-8, nconv=1, nmodes=1, shift_axis=0, shift=r.shift,
                       project_neutral=True)
    assert abs(sp.multiplier[0] - 1) > 1e-4
    assert abs(sp.multiplier[0] / st.multiplier[1] - 1) < 1e-4


def test_continuation_keeps_symmetry():
    # test_ecs.py with a weno5 temperature: mirror-symmetric rolls from Ra 2500 downwards
    H = 16
    s = _plates(ONE, 2500.0, noise=False)
    s.run(3000)
    fmap = ecs.FlowMap(s)
    R = lambda v: fmap.reflect(v, 0)
    x0 = fmap.state()
    set_ra = lambda ra: setattr(s, "gravity", (0.0, -ra * s.viscosity ** 2 / H ** 3))
    branch = ecs.continuation(fmap, set_ra, x0, 2500.0, -100.0, 101, n_points=3, ds_max=0.04,
                              symmetry=R, tol=1e-10 * np.linalg.norm(x0), max_iter=10, krylov_dim=40)
    assert len(branch) == 3 and branch[-1].mu < branch[1].mu < 2500.0
    for p in branch:
        assert p.residual < 1e-10 * np.linalg.norm(x0)
        assert np.linalg.norm(R(p.x) - p.x) < 1e-12 * np.linalg.norm(p.x)


def test_period_search_finds_the_wave_as_an_orbit():
    # seen from the box, the travelling wave is a periodic orbit of period L / c: Newton with
    # the period unknown (FlowMap.fractional, time_derivative)
    U, L = 0.05, 32
    s = _plates(ONE, 3000.0, U=U, noise=False)
    s.run(5000)
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    y, dy = fmap.fractional(x0, 23.0, derivative=True)            # a node of the cubic
    assert np.allclose(y, fmap(x0, 23), rtol=0, atol=1e-13)       # windows of 1 step
    assert np.abs(dy - fmap.time_derivative(y)).max() < 0.01 * np.abs(dy).max()
    r = ecs.newton(fmap, x0, L / U, tol=1e-10 * np.linalg.norm(x0), max_iter=8, krylov_dim=30,
                   search_period=True)
    assert r.success, r.history
    assert abs(r.period * U / L - 1) < 0.01
    assert np.linalg.norm(fmap(r.x, r.period) - r.x) < 1e-9 * np.linalg.norm(r.x)


def test_refined_grid_and_exact_derivatives_refuse_weno5():
    r = lattiflow.Solver((32, 32), tau=0.8, device="cpu", refine=[((8, 8), (24, 24), 1)])
    r.add_scalar(1e-3, scheme="weno5")
    with pytest.raises(NotImplementedError, match="weno5"):
        ecs.FlowMap(r)
    s = lattiflow.Solver((16, 16), tau=0.8, device="cpu", precision="double")
    s.add_scalar(1e-2, scheme="weno5")
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    v = np.ones_like(x)
    with pytest.raises(NotImplementedError, match="weno5"):
        ecs.tangent(fmap, x, v, 3)
    with pytest.raises(NotImplementedError, match="weno5"):
        ecs.vector_jacobian(fmap, x, v, 3)
    with pytest.raises(NotImplementedError, match="weno5"):
        ecs.optimal_perturbation(fmap, x, 3)
