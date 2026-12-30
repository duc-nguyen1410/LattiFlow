"""Tests of lattiflow.ecs: Krylov pieces on small matrices, then the flow map,
Newton and Arnoldi on a small convection box."""
import numpy as np
import pytest

import lattiflow
from lattiflow import ecs

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])


class LinearMap:
    """Stand-in for FlowMap: F^steps(x) = M^steps x."""

    def __init__(self, M):
        self.M = M

    def size(self):
        return self.M.shape[0]

    def __call__(self, x, steps):
        for _ in range(steps):
            x = self.M @ x
        return x

    def project(self, v):
        return np.array(v, dtype=float)

    def set_state(self, x):
        pass


@pytest.mark.parametrize("xp", ["numpy", "cupy"])
def test_gmres_hookstep_solves_linear_system(xp):
    xp = pytest.importorskip(xp)
    if xp is not np and not xp.cuda.is_available():
        pytest.skip("CuPy finds no GPU")
    rng = np.random.default_rng(0)
    A = np.eye(12) + 0.3 * rng.standard_normal((12, 12))
    b = rng.standard_normal(12)
    A_, b_ = xp.asarray(A), xp.asarray(b)
    Q, H, k, beta, w, res_sq = ecs.gmres_hookstep(lambda v: A_ @ v, b_, 12, radius=1e3)
    dx = ecs._host(Q[:k].T @ xp.asarray(w))  # basis vectors are the rows of Q
    assert np.linalg.norm(A @ dx - b) < 1e-6 * np.linalg.norm(b)


def test_hookstep_and_linear_residual_against_a_direct_solve():
    rng = np.random.default_rng(1)
    A, b = np.eye(12) + 0.3 * rng.standard_normal((12, 12)), rng.standard_normal(12)
    Q, H, k, beta, _, _ = ecs.gmres_hookstep(lambda v: A @ v, b, 12, radius=1e3)
    F = A @ Q[:6].T                                    # the first 6 directions
    left = np.linalg.norm(F @ np.linalg.lstsq(F, b, rcond=None)[0] - b) / np.linalg.norm(b)
    assert ecs.linear_residual(H, beta, 6) == pytest.approx(left, rel=1e-9)
    free = np.linalg.lstsq(F, b, rcond=None)[0]
    radius = 0.5 * np.linalg.norm(free)
    w, res_sq = ecs.hookstep(H, beta, 6, radius)
    assert np.linalg.norm(w) == pytest.approx(radius, rel=1e-6)
    assert res_sq == pytest.approx(np.linalg.norm(F @ w - b) ** 2, rel=1e-6)
    pull = F.T @ (b - F @ w)                           # the smallest residual at this length: along w
    assert pull @ w / np.linalg.norm(pull) / np.linalg.norm(w) == pytest.approx(1, abs=1e-6)
    enough = 1.001 * (left * beta) ** 2
    assert [ecs.gmres_hookstep(lambda v: A @ v, b, 12, 1e3, kmin=n, min_error=enough)[2] for n in (1, 8)] == [6, 8]


@pytest.mark.parametrize("xp", ["numpy", "cupy"])
def test_krylov_reuse_needs_fewer_vectors(xp):
    """Flexible GMRES with the directions of the earlier solves: the same answer
    as plain GMRES for a matrix that changes a little, with fewer vectors."""
    xp = pytest.importorskip(xp)
    if xp is not np and not xp.cuda.is_available():
        pytest.skip("CuPy finds no GPU")
    rng = np.random.default_rng(0)
    n = 200
    Qm, _ = np.linalg.qr(rng.standard_normal((n, n)))
    slow = np.concatenate([np.linspace(0.02, 0.9, 40), np.zeros(n - 40)])  # A ~ -I but for 40 directions
    A0 = Qm @ np.diag(slow) @ Qm.T - np.eye(n)
    reuse, counts = ecs.KrylovReuse(60), []
    for it in range(3):
        A = A0 + 0.01 * it * rng.standard_normal((n, n)) / np.sqrt(n)
        b = rng.standard_normal(n)
        A_, b_ = xp.asarray(A), xp.asarray(b)
        k_of = {}
        for name, r in (("plain", None), ("reuse", reuse)):
            Q, H, k, beta, w, res_sq = ecs.gmres_hookstep(lambda v: A_ @ v, b_, 80, radius=1e9,
                                                          rel_tol=1e-8, reuse=r)
            dx = ecs._host(Q[:k].T @ xp.asarray(w))
            assert np.linalg.norm(A @ dx - b) < 1e-6 * np.linalg.norm(b), (it, name)
            assert abs(np.linalg.norm(dx) - np.linalg.norm(w)) < 1e-9 * np.linalg.norm(w)  # basis orthonormal
            k_of[name] = k
        counts.append(k_of)
    assert counts[0]["reuse"] == counts[0]["plain"]       # nothing stored yet
    assert counts[2]["reuse"] <= counts[2]["plain"] // 2, counts
    print(counts)
    reuse.nmax = 20
    reuse.store(reuse.Z[:1], reuse.W[:1])
    assert len(reuse.Z) == 20                             # only the latest pairs are kept


def test_jacobian_step_is_relative_to_the_state():
    """eps None: the perturbation is 1e-7 ||x|| for a large state, 1e-7 for a small one."""
    seen = []

    def f(x, steps):
        seen.append(x.copy())
        return x ** 2

    v = np.array([3.0, 4.0])
    for x, size in ((np.array([3e3, 4e3]), 5e-4), (np.array([0.03, 0.04]), 1e-7)):
        seen.clear()
        jv = ecs.jacobian_vector(f, x, v, 1)
        assert np.linalg.norm(seen[1] - x) == pytest.approx(size, rel=1e-6)
        assert np.allclose(jv, 2 * x * v, rtol=1e-5)
    seen.clear()
    ecs.jacobian_vector(f, np.array([3e3, 4e3]), v, 1, eps=1e-7)   # a number is used as it is
    assert np.linalg.norm(seen[1] - seen[0]) == pytest.approx(1e-7, rel=1e-3)


def test_hookstep_respects_radius():
    rng = np.random.default_rng(1)
    A = np.eye(8) + 0.2 * rng.standard_normal((8, 8))
    b = 10 * rng.standard_normal(8)
    Q, H, k, beta, w, res_sq = ecs.gmres_hookstep(lambda v: A @ v, b, 8, radius=0.5)
    assert np.linalg.norm(w) <= 0.5 * (1 + 1e-6)


class ToyMap(LinearMap):
    """F(x) = x - G(x), so newton() solves G(x) = 0."""

    def __init__(self, G):
        self.G = G

    def __call__(self, x, steps):
        return x - self.G(x)


def test_newton_step_limit_follows_the_size_of_the_state():
    # G = s B arctan(x / s - y): Newton without a step limit diverges from x / s - y = 3,
    # and a smallest step of 1e-4 is no limit for a state of size 1e-6
    rng = np.random.default_rng(5)
    B, y, s = np.eye(4) + 0.1 * rng.standard_normal((4, 4)), rng.standard_normal(4), 1e-6
    fmap = ToyMap(lambda x: s * (B @ np.arctan(x / s - y)))
    r = ecs.newton(fmap, s * (y + 3.0), 1, tol=1e-9 * s, krylov_dim=4, krylov_dim_min=1, eps=1e-6 * s,
                   gmres_min_error=0.0)
    assert r.success, r.history
    assert np.allclose(r.x / s, y, rtol=0, atol=1e-8)


def test_newton_never_raises_the_residual_and_stops():
    # G = x^2 + 1 has no zero, its smallest residual is 1 at x = 0
    r = ecs.newton(ToyMap(lambda x: x ** 2 + 1.0), np.array([0.7]), 1, krylov_dim=1, krylov_dim_min=1,
                   trust_radius_min=1e-3, max_iter=200)
    assert not r.success
    assert all(b < a for a, b in zip(r.history, r.history[1:])), r.history
    assert r.residual == r.history[-1] == abs(r.x[0] ** 2 + 1.0)
    assert r.residual < 1.01 and len(r.history) < 100


def test_arnoldi_finds_leading_eigenvalues():
    # diagonal map in a random orthogonal basis: multipliers known exactly
    rng = np.random.default_rng(2)
    mult = np.concatenate([[1.05, 0.9, 0.8], 0.5 * rng.random(37)])
    V, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    fmap = LinearMap(V @ np.diag(mult) @ V.T)
    st = ecs.stability(fmap, np.zeros(40), steps=1, n=40, tol=1e-10, nconv=3)
    assert np.allclose(st.multiplier[:3].real, [1.05, 0.9, 0.8], atol=1e-6)
    assert abs(st.growth_rate[0].real - np.log(1.05)) < 1e-6


def test_arnoldi_starts_from_a_guess():
    # close to the two leading modes, the Krylov space needs fewer steps for them
    rng = np.random.default_rng(6)
    mult = np.concatenate([[1.05, 1.02], np.linspace(0.1, 1.0, 78)])
    V, _ = np.linalg.qr(rng.standard_normal((80, 80)))
    calls = []

    class Counted(LinearMap):
        def __call__(self, x, steps):
            calls.append(steps)
            return super().__call__(x, steps)

    fmap = Counted(V @ np.diag(mult) @ V.T)
    used = {}
    for name, guess in (("random", None), ("guess", [V[:, 0] + 1j * V[:, 1]])):
        calls.clear()
        st = ecs.stability(fmap, np.zeros(80), steps=1, n=80, tol=1e-6, nconv=2, nmodes=2, guess=guess)
        assert np.allclose(st.multiplier[:2].real, [1.05, 1.02], atol=1e-6)
        used[name] = len(calls)
    assert used["guess"] < 0.7 * used["random"], used


def test_arnoldi_takes_the_size_of_the_perturbation():
    class Square(LinearMap):                      # F(x) = 0.5 x + x^2: the difference at 0 gives 0.5 + eps
        def __call__(self, x, steps):
            return 0.5 * x + x ** 2

    for eps in (1e-2, 1e-3):
        st = ecs.stability(Square(np.eye(1)), np.zeros(1), steps=1, n=1, nconv=1, nmodes=1, eps=eps)
        assert st.multiplier[0].real == pytest.approx(0.5 + eps, abs=1e-12)


def test_gmres_hookstep_keeps_the_basis_in_the_constrained_space():
    # A maps vectors of mean 0 to vectors of mean 0, but for an error that grows in the basis
    rng = np.random.default_rng(7)
    free = lambda v: v - v.mean()
    A = np.eye(12) + 0.3 * np.apply_along_axis(free, 0, rng.standard_normal((12, 12)))
    b = free(rng.standard_normal(12))
    matvec = lambda v: A @ v + 1e-6
    mean = {}
    for name, project in (("free", None), ("kept", free)):
        Q, H, k, beta, w, res_sq = ecs.gmres_hookstep(matvec, b, 11, radius=1e3, project=project)
        mean[name] = np.abs(Q[:k].mean(axis=1)).max()   # Q[k], after the whole space, is round-off
    assert mean["kept"] < 1e-14 < 1e-7 < mean["free"], mean
    assert np.linalg.norm(A @ (Q[:k].T @ w) - b) < 1e-9 * np.linalg.norm(b)


def test_arnoldi_drops_odd_even_modes():
    # LB odd-even modes: negative real multipliers (a neutral -1 pair as in the
    # convection box, and a decaying -0.95). Dropped by default, kept on request.
    rng = np.random.default_rng(4)
    mult = np.concatenate([[-1.0, -1.0, 0.98, -0.95, 0.9], 0.5 * rng.random(35)])
    V, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    fmap = LinearMap(V @ np.diag(mult) @ V.T)
    st = ecs.stability(fmap, np.zeros(40), steps=1, n=40, tol=1e-10, nconv=2, nmodes=2)
    assert np.allclose(st.multiplier[:2].real, [0.98, 0.9], atol=1e-6)
    assert np.all(st.multiplier.real > 0)
    # -0.95 and the -1 pair. A Krylov space from one start vector holds one direction of a
    # repeated eigenvalue; the second copy of -1 appears only through rounding, so the count
    # is 2 or 3, depending on the linear-algebra library and the processor.
    assert st.odd_even in (2, 3)
    assert st.modes.shape == (40, 2)
    v = V[:, 2]  # eigenvector of 0.98
    assert abs(abs(np.vdot(v, st.modes[:, 0])) / np.linalg.norm(st.modes[:, 0]) - 1) < 1e-6
    st = ecs.stability(fmap, np.zeros(40), steps=1, n=40, tol=1e-10, nconv=3,
                       drop_odd_even=False)
    assert abs(st.multiplier[0].real + 1.0) < 1e-6  # growth 0 ranks first
    # the second is the other copy of -1 if rounding brought it in (see above), else 0.98
    assert min(abs(st.multiplier[1].real + 1.0), abs(st.multiplier[1].real - 0.98)) < 1e-6
    assert st.odd_even == 0


def test_arnoldi_drops_split_odd_even_pair():
    # Arnoldi returns a double multiplier -1 as -1 +- i delta with delta ~ 1e-7
    # (a 2 x 2 rotation by pi - delta here); it must be dropped as odd-even too
    rng = np.random.default_rng(5)
    D = np.diag(np.concatenate([[1.0, 1.0, 0.98, 0.9], 0.5 * rng.random(36)]))
    d = 1e-7
    D[:2, :2] = [[np.cos(np.pi - d), -np.sin(np.pi - d)], [np.sin(np.pi - d), np.cos(np.pi - d)]]
    V, _ = np.linalg.qr(rng.standard_normal((40, 40)))
    fmap = LinearMap(V @ D @ V.T)
    st = ecs.stability(fmap, np.zeros(40), steps=1, n=40, tol=1e-10, nconv=2, nmodes=1)
    assert np.allclose(st.multiplier[:2].real, [0.98, 0.9], atol=1e-6)
    assert st.odd_even == 2


def _box(device, ra_factor):
    """2D box, hot bottom wall, cold top wall, periodic in x; gravity scaled
    by ra_factor (1 = Rayleigh number 1000, below onset at 1708)."""
    nx, ny = 32, 18
    s = lattiflow.Solver((nx, ny), tau=0.8, device=device, precision="double")
    hot = s.add_boundary("wall", scalar=1.0)
    cold = s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((nx, ny), dtype=np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    nu = s.viscosity
    kappa = nu  # Prandtl 1
    s.add_scalar(kappa, expansion=1.0, reference=0.5)
    H = ny - 2
    s.gravity = (0.0, -1000.0 * ra_factor * nu * kappa / H**3)
    rng = np.random.default_rng(3)
    s.set_scalar(np.linspace(1, 0, ny)[None, :] + 0.02 * rng.standard_normal((nx, ny)))
    return s


@pytest.mark.parametrize("device", DEVICES)
def test_flow_map_roundtrip_and_determinism(device):
    s = _box(device, 1.0)
    s.run(50)
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    assert x.size == fmap.size() == 32 * 16 * (9 + 5)
    a = fmap(x, 40)
    b = fmap(x, 40)
    assert np.array_equal(a, b)
    assert abs(fmap.mass(a) - fmap.mass(x)) < 1e-10 * fmap.mass(x)


@pytest.mark.parametrize("device", DEVICES)
def test_newton_finds_conduction_state(device):
    s = _box(device, 1.0)
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    # odd step count: with an even one, period-2 (odd-even) orbits also solve x = F^T(x)
    r = ecs.newton(fmap, x0, steps=101, tol=1e-10, max_iter=10, krylov_dim=40)
    assert r.success, r.history
    assert len(r.history) <= 5                            # quadratic convergence
    assert np.linalg.norm(r.x - fmap(r.x, 1)) < 1e-12     # steady at every step
    c = s.scalar()
    assert np.max(np.abs(c - c[:1])) < 1e-12              # no convection: uniform in x
    assert np.max(np.abs(np.diff(c[0, 1:-1], 2))) < 1e-9  # linear temperature profile
    assert abs(fmap.mass(r.x) - fmap.mass(x0)) < 1e-10 * fmap.mass(x0)


@pytest.mark.parametrize("device", DEVICES)
def test_newton_with_krylov_reuse(device):
    """The convection roll of the box: the same state with krylov_reuse and
    gmres_rel_tol, with fewer flow maps."""
    counts, states = {}, {}
    for name, kw in (("plain", {}), ("reuse", dict(krylov_reuse=40, gmres_rel_tol=1e-3))):
        s = _box(device, 2.0)
        s.run(4001)
        fmap = ecs.FlowMap(s)
        calls = [0]
        count = lambda x, T, f=fmap: (calls.__setitem__(0, calls[0] + 1), f(x, T))[1]
        proxy = type("Counted", (), {"__call__": lambda self, x, T: count(x, T),
                                     "__getattr__": lambda self, a: getattr(fmap, a)})()
        r = ecs.newton(proxy, fmap.state(), steps=101, tol=1e-9, max_iter=12, krylov_dim=40,
                       krylov_dim_min=5, **kw)
        assert r.success, (name, r.history)
        counts[name], states[name] = calls[0], r.x
    assert np.linalg.norm(states["reuse"] - states["plain"]) < 1e-6 * np.linalg.norm(states["plain"])
    assert counts["reuse"] < counts["plain"], counts


@pytest.mark.parametrize("device", DEVICES)
def test_newton_open_channel_is_steady(device):
    # inlet and outlet: mass is not conserved, so it must not be projected out;
    # the converged state is then steady including its total mass
    nx, ny = 48, 18
    s = lattiflow.Solver((nx, ny), tau=0.8, device=device, precision="double")
    wall, inlet = s.add_boundary("wall"), s.add_boundary("velocity", velocity=(0.02, 0.0))
    outlet = s.add_boundary("pressure", density=1.0)
    ids = np.zeros((nx, ny), np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0, 1:-1], ids[-1, 1:-1] = inlet, outlet
    s.geometry = ids
    s.run(200)
    fmap = ecs.FlowMap(s)
    assert not fmap.closed
    x0 = fmap.state()
    tol = 1e-10 * np.linalg.norm(x0)
    r = ecs.newton(fmap, x0, steps=101, tol=tol, max_iter=10, krylov_dim=40)
    assert r.success, r.history
    assert np.linalg.norm(fmap(r.x, 101) - r.x) < 10 * tol


def test_closed_box_is_detected():
    assert ecs.FlowMap(_box("cpu", 1.0)).closed


class StuartLandau:
    """Stand-in for a Solver: dz/dt = (mu + i omega) z - |z|^2 z, advanced by its
    exact solution over dt = 1 per time step, state (Re z, Im z) as the
    populations of 2 cells.
    Limit cycle |z| = sqrt(mu), period 2 pi / omega, Floquet multipliers
    1 (shift along the orbit) and exp(-2 mu T)."""
    device, num_scalars, _open_ids = "cpu", 0, set()

    def __init__(self, mu, omega, z0):
        self.mu, self.omega, self.z = mu, omega, complex(z0)
        self.geometry = np.zeros((2, 1), np.uint8)

    def populations(self, field=-1):
        return np.array([[[self.z.real]], [[self.z.imag]]])

    def set_populations(self, f, field=-1):
        self.z = complex(f[0, 0, 0], f[1, 0, 0])

    def run(self, steps):
        r2, theta = abs(self.z) ** 2, np.angle(self.z)
        g = np.exp(-2 * self.mu * steps)  # r^2 = mu / (1 + (mu / r0^2 - 1) e^{-2 mu t})
        r = np.sqrt(self.mu / (1 + (self.mu / r2 - 1) * g))
        self.z = r * np.exp(1j * (theta + self.omega * steps))


def test_fractional_flow_map_interpolates():
    s = StuartLandau(1.0, 2 * np.pi / 200.0, 1.0)  # on the cycle |z| = 1: rotation by omega per step
    fmap = ecs.FlowMap(s, gpu_arrays=False, closed=False)
    x = fmap.state()
    for T in (37.3, 100.0 + 1e-9, 151.75):
        y, dy = fmap.fractional(x, T, derivative=True)
        exact = np.exp(1j * s.omega * T)
        assert abs(complex(*y) - exact) < 1e-6  # O((2 omega)^4): stride-2 cubic
        assert abs(complex(*dy) - 1j * s.omega * exact) < 1e-6


def test_newton_finds_periodic_orbit_and_floquet_multipliers():
    mu, period = 0.01, 201.37
    s = StuartLandau(mu, 2 * np.pi / period, 0.12 + 0.03j)  # off the cycle (radius 0.1)
    fmap = ecs.FlowMap(s, gpu_arrays=False, closed=False)
    r = ecs.newton(fmap, fmap.state(), steps=195.0, tol=1e-12, max_iter=20, krylov_dim=3,
                   krylov_dim_min=1, search_period=True, trust_radius=0.1, trust_radius_max=1.0)
    assert r.success, r.history
    assert abs(r.period / period - 1) < 1e-6
    assert abs(np.linalg.norm(r.x) - np.sqrt(mu)) < 1e-6
    st = ecs.stability(fmap, r.x, r.period, n=2, nconv=2, nmodes=2)
    assert abs(st.multiplier[0] - 1) < 1e-5
    assert abs(st.multiplier[1] / np.exp(-2 * mu * period) - 1) < 1e-3
    # neutral direction d/dt projected out (DECS projectNeutralDrift): only exp(-2 mu T) is left
    st = ecs.stability(fmap, r.x, r.period, n=2, nconv=1, nmodes=1, project_neutral=True)
    assert len(st.multiplier) == 1
    assert abs(st.multiplier[0] / np.exp(-2 * mu * period) - 1) < 1e-3


def test_neutral_basis_in_a_constrained_space():
    s = StuartLandau(0.01, 2 * np.pi / 200.0, 0.1)   # at x = (0.1, 0) of the cycle, dx/dt points along (0, 1)
    fmap = ecs.FlowMap(s, gpu_arrays=False, closed=False)
    x = fmap.state()
    (b,) = ecs.neutral_basis(fmap, x, 200.5)
    assert np.allclose(np.abs(b), [0, 1], atol=1e-3)
    assert ecs.neutral_basis(fmap, x, 200.5, project=lambda v: v - b * (b @ v)) == []
    assert np.array_equal(np.abs(ecs.neutral_basis(fmap, x, 200.5, project=lambda v: v * [0, 1])), [[0, 1]])


@pytest.mark.parametrize("device", DEVICES)
def test_shift_by_fft(device):
    s = _box(device, 1.0)
    s.run(50)
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    expected = np.concatenate([np.roll(s.populations(f), -3, axis=0)[fmap.active].ravel()
                               for f in fmap.fields])
    xd = fmap.xp.asarray(x)
    assert np.allclose(ecs._host(fmap.shift(xd, 3, 0)), expected, rtol=0, atol=1e-13)
    # a and then -a returns the state, except the Nyquist mode (even n), which a
    # real shift scales by cos(pi a): y = S(1/2) x has none
    y = fmap.shift(xd, 0.5, 0)
    back = fmap.shift(fmap.shift(y, 0.37, 0), -0.37, 0)
    assert float(fmap.xp.linalg.norm(back - y)) < 1e-13 * np.linalg.norm(x)
    with pytest.raises(ValueError):
        fmap.shift(xd, 1.0, 1)  # walls across y


def _random_state(s, rng):
    """Random velocity and scalar fields, so that every population differs."""
    s.set_fields(1.0 + 0.01 * rng.standard_normal(s.shape), 0.02 * rng.standard_normal((s.dim,) + s.shape))
    s.set_scalar(rng.random(s.shape))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", ["D2Q9", "D3Q19", "D3Q27"])
def test_reflection_commutes_with_flow_map(device, lattice):
    # box with walls across y (hot below, cold above), periodic in the others; mirroring
    # x or z maps it onto itself, so R F(x) = F(R x) checks the direction mapping
    shape = (8, 6) if lattice == "D2Q9" else (6, 6, 5)
    s = lattiflow.Solver(shape, lattice=lattice, tau=0.7, device=device, precision="double")
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros(shape, np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(0.05, expansion=1.0, reference=0.5)
    s.gravity = (0.0, -1e-3, 0.0)[:len(shape)]
    _random_state(s, np.random.default_rng(5))
    fmap = ecs.FlowMap(s)
    x = fmap.xp.asarray(fmap.state())
    for axis in [0] + ([2] if len(shape) == 3 else []):
        R = lambda v: fmap.reflect(v, axis)
        assert float(fmap.xp.linalg.norm(R(x) - x)) > 1e-3       # x itself is not symmetric
        assert bool((R(R(x)) == x).all())                         # involution
        err = fmap.xp.linalg.norm(R(fmap(x, 7)) - fmap(R(x), 7))
        assert float(err) < 1e-13 * float(fmap.xp.linalg.norm(x))
    with pytest.raises(ValueError):
        fmap.reflect(x, 1)  # hot and cold walls swap


def _moving_box(device, U):
    """2D convection box (Ra 3000, Pr 1) whose plates and fluid move at U along x:
    the steady rolls of the box at rest, carried along, i.e. a travelling wave."""
    H = 16
    s = lattiflow.Solver((2 * H, H + 2), tau=0.8, device=device, precision="double")
    hot = s.add_boundary("wall", velocity=(U, 0.0), scalar=1.0)
    cold = s.add_boundary("wall", velocity=(U, 0.0), scalar=0.0)
    ids = np.zeros((2 * H, H + 2), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.set_uniform(1.0, (U, 0.0))
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
    s.gravity = (0.0, -3000 * s.viscosity ** 2 / H ** 3)
    x, y = np.meshgrid(np.arange(2 * H), np.arange(H + 2), indexing="ij")
    s.set_scalar(1 - y / (H + 1) + 0.1 * np.cos(2 * np.pi * x / (2 * H)) * np.sin(np.pi * y / (H + 1)))
    return s


@pytest.mark.parametrize("device", DEVICES)
def test_newton_finds_travelling_wave(device):
    U, T = 0.01, 101
    s = _moving_box(device, U)
    s.run(5000)
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    r = ecs.newton(fmap, x0, T, tol=1e-10 * np.linalg.norm(x0), max_iter=10, krylov_dim=40,
                   search_shift=0)
    assert r.success, r.history
    assert len(r.history) <= 6
    # rolls carried at U: the moving-wall term uses the local density (0.985 next to
    # the plates); with a fixed density 1 they drifted 1.6 % faster
    # (docs/boundaries/moving_plates_drift.py: -0.11 % now)
    assert abs(r.shift / (U * T) - 1) < 0.005
    assert np.ptp(s.scalar()[:, 9]) > 0.1               # rolls, not the conduction state
    assert np.linalg.norm(fmap.shift(fmap(r.x, T), r.shift, 0) - r.x) < 1e-9 * np.linalg.norm(r.x)
    # the shift along the wave is neutral: Floquet multiplier 1
    st = ecs.stability(fmap, r.x, T, n=40, tol=1e-8, nconv=2, nmodes=1, shift_axis=0, shift=r.shift)
    assert abs(st.multiplier[0] - 1) < 1e-6
    # with the shift direction projected out, the multiplier 1 is gone and the next is unchanged
    sp = ecs.stability(fmap, r.x, T, n=40, tol=1e-8, nconv=1, nmodes=1, shift_axis=0, shift=r.shift,
                       project_neutral=True)
    # (the next multiplier is 0.9991 with the local-density moving wall; the neutral
    # one would be 1 to 1e-6, so 1e-4 still tells them apart)
    assert abs(sp.multiplier[0] - 1) > 1e-4
    assert abs(sp.multiplier[0] / st.multiplier[1] - 1) < 1e-5


def test_newton_keeps_mass_when_flow_map_contracts():
    # convection roll at Ra 2500 (docs/ecs/newton_roll.py): DF^T is strongly
    # contracting, so GMRES divides by small h[k+1, k]; without re-projecting
    # each Krylov vector the mass drifted by +0.21 of 512 with these defaults
    device = "gpu" if lattiflow.gpu_available() else "cpu"
    H = 16
    s = lattiflow.Solver((2 * H, H + 2), tau=0.8, device=device, precision="double")
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((2 * H, H + 2), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
    s.gravity = (0.0, -2500 * s.viscosity ** 2 / H ** 3)
    rng = np.random.default_rng(3)
    s.set_scalar(np.linspace(1, 0, H + 2)[None, :] + 0.02 * rng.standard_normal((2 * H, H + 2)))
    t_diff = H * H / s.viscosity
    s.run(int(t_diff))
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    r = ecs.newton(fmap, x0, int(0.2 * t_diff) | 1, tol=1e-11 * np.linalg.norm(x0),
                   max_iter=12, krylov_dim=40)
    assert r.success, r.history
    assert abs(fmap.mass(r.x) - fmap.mass(x0)) < 1e-10 * fmap.mass(x0)


def test_onset_modes_have_parity():
    # conduction state at Ra 1900 (examples/ecs_onset.py): the unstable rolls are a
    # cos / sin pair, one symmetric and one antisymmetric under x -> -x
    device = "gpu" if lattiflow.gpu_available() else "cpu"
    H = 16
    s = lattiflow.Solver((2 * H, H + 2), tau=0.8, device=device, precision="double")
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((2 * H, H + 2), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
    s.gravity = (0.0, -1900 * s.viscosity ** 2 / H ** 3)
    s.set_scalar(np.tile(np.linspace(1, 0, H + 2), (2 * H, 1)))
    steps = int(0.2 * H * H / s.viscosity) | 1
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    eq = ecs.newton(fmap, x0, steps, tol=1e-11 * np.linalg.norm(x0), krylov_dim=40)
    assert eq.success, eq.history
    R = lambda v: fmap.reflect(v, 0)
    growth = []
    for sign in (1, -1):
        st = ecs.stability(fmap, eq.x, steps, n=40, tol=1e-8, nconv=1, nmodes=1,
                           symmetry=lambda v: sign * R(v))
        assert abs(ecs.parity(R, st.modes)[0] - sign) < 1e-8
        growth.append(st.growth_rate[0])
    assert growth[0].real > 0                                    # unstable rolls
    assert abs(growth[0] - growth[1]) < 1e-6 * abs(growth[0])     # the same pair


class DriftingTorus:
    """Stand-in for a Solver: a field u of n cells (the populations, q = 1) whose
    Fourier modes 1 and 2 are Stuart-Landau oscillators (|z_m| -> sqrt(mu),
    frequencies omega_m), all other modes decaying. With S(a) multiplying mode m by
    exp(2 pi i m a / n), it has the relative periodic orbit
    T = 2 pi / (omega_2 - 2 omega_1), a = -omega_1 T n / (2 pi)."""
    device, num_scalars, _open_ids = "cpu", 0, set()

    def __init__(self, n, mu, omega1, omega2, u0):
        self.mu, self.omega = mu, {1: omega1, 2: omega2}
        self.u = np.array(u0, dtype=float)
        self.geometry = np.zeros((n, 1), np.uint8)

    def populations(self, field=-1):
        return self.u[:, None, None].copy()

    def set_populations(self, f, field=-1):
        self.u = np.array(f[:, 0, 0])

    def run(self, steps):
        a = np.fft.rfft(self.u)
        z = {m: a[m] for m in (1, 2)}
        a *= np.exp(-0.05 * steps)
        g = np.exp(-2 * self.mu * steps)
        for m, zm in z.items():
            r = np.sqrt(self.mu / (1 + (self.mu / abs(zm) ** 2 - 1) * g))
            a[m] = r * np.exp(1j * (np.angle(zm) + self.omega[m] * steps))
        self.u = np.fft.irfft(a, n=self.u.size)


def test_newton_finds_relative_periodic_orbit():
    n, mu = 16, 0.01
    omega1 = 2 * np.pi / 1000
    omega2 = 2 * omega1 + 2 * np.pi / 300
    period, shift = 300.0, -omega1 * 300.0 * n / (2 * np.pi)   # -4.8 cells
    s = np.arange(n)
    # off the torus (|z_m| = sqrt(mu) is an amplitude 2 sqrt(mu) / n = 0.0125)
    u0 = 0.014 * np.cos(2 * np.pi * s / n) + 0.011 * np.sin(4 * np.pi * s / n) + 0.002 * np.sin(6 * np.pi * s / n)
    fmap = ecs.FlowMap(DriftingTorus(n, mu, omega1, omega2, u0), gpu_arrays=False, closed=False)
    r = ecs.newton(fmap, fmap.state(), steps=295.0, tol=1e-10, max_iter=20, krylov_dim=n + 2,
                   krylov_dim_min=1, search_period=True, search_shift=0, shift=-4.6,
                   trust_radius=0.1, trust_radius_max=1.0)
    assert r.success, r.history
    assert len(r.history) <= 6                            # quadratic convergence
    assert abs(r.period / period - 1) < 1e-6
    assert abs(r.shift - shift) < 1e-6


def _gravity(s, H):
    """set_param for a convection box of height H: Rayleigh number -> gravity (Pr 1)."""
    return lambda ra: setattr(s, "gravity", (0.0, -ra * s.viscosity ** 2 / H ** 3))


@pytest.mark.parametrize("device", DEVICES)
def test_continuation_of_travelling_wave(device):
    # rolls carried by the moving plates (_moving_box) followed from Ra 3000 upwards
    # with the shift searched, and stability at each point with the shift mode removed
    U, T, H = 0.01, 101, 16
    s = _moving_box(device, U)
    s.run(5000)
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    branch = ecs.continuation(fmap, _gravity(s, H), x0, 3000.0, 100.0, T, n_points=4,
                              ds_max=0.04, search_shift=0, shift=U * T,
                              compute_stability=True, project_neutral=True,
                              stability_kw=dict(n=30, tol=1e-6, nconv=1, nmodes=1),
                              tol=1e-10 * np.linalg.norm(x0), max_iter=10, krylov_dim=40)
    assert len(branch) == 4
    mus = [p.mu for p in branch]
    assert np.all(np.diff(mus) > 0) and mus[-1] < 3600
    for p in branch:
        assert p.residual < 1e-10 * np.linalg.norm(x0)
        assert abs(p.shift / (U * T) - 1) < 0.05                    # rolls carried at about U
        _gravity(s, H)(p.mu)
        x = fmap.xp.asarray(p.x)
        assert float(fmap.xp.linalg.norm(fmap.shift(fmap(x, T), p.shift, 0) - x)) < 1e-9 * np.linalg.norm(p.x)
        assert abs(p.stability.multiplier[0] - 1) > 1e-4             # shift mode projected out
        assert abs(p.stability.multiplier[0]) < 1                    # stable rolls
    amp = [np.linalg.norm(p.x - branch[0].x) for p in branch[1:]]
    assert np.all(np.diff(amp) > 0)                                  # moves along the branch


@pytest.mark.parametrize("device", DEVICES)
def test_continuation_keeps_symmetry(device):
    # steady rolls in a box at rest, symmetric under x -> -x (R fixes the rolls'
    # position, which is otherwise a neutral direction), from Ra 2500 downwards
    H = 16
    s = _moving_box(device, 0.0)
    nx = 2 * H
    x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(H + 2), indexing="ij")
    s.set_scalar(1 - y / (H + 1) + 0.1 * np.cos(2 * np.pi * x / nx) * np.sin(np.pi * y / (H + 1)))
    _gravity(s, H)(2500.0)
    s.run(3000)
    fmap = ecs.FlowMap(s)
    R = lambda v: fmap.reflect(v, 0)
    x0 = fmap.state()
    branch = ecs.continuation(fmap, _gravity(s, H), x0, 2500.0, -100.0, 101, n_points=3,
                              ds_max=0.04, symmetry=R, tol=1e-10 * np.linalg.norm(x0),
                              max_iter=10, krylov_dim=40)
    assert len(branch) == 3 and branch[-1].mu < branch[1].mu < 2500.0
    for p in branch:
        assert p.residual < 1e-10 * np.linalg.norm(x0)
        assert np.linalg.norm(R(p.x) - p.x) < 1e-12 * np.linalg.norm(p.x)
        assert p.period is None and p.shift is None and p.stability is None


def _double_diffusive_box(device, U, H=16, ra=10500.0, rs=1e4):
    """2D thermosolutal convection (runs/ecs/rpo_dd.py): heat destabilising, salt
    (kappa_S = kappa_T / 4) stabilising, Pr 1, Rs 1e4, L = 2H, plates moving at U.
    The onset is oscillatory; at Ra 10500 the standing wave is a periodic orbit,
    unstable to travelling waves. Initial temperature: a mirror-symmetric roll."""
    s = lattiflow.Solver((2 * H, H + 2), tau=0.8, device=device, precision="double")
    hot = s.add_boundary("wall", velocity=(U, 0.0), scalar=[1.0, 1.0])
    cold = s.add_boundary("wall", velocity=(U, 0.0), scalar=[0.0, 0.0])
    ids = np.zeros((2 * H, H + 2), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.set_uniform(1.0, (U, 0.0))
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
    s.add_scalar(0.25 * s.viscosity, expansion=-rs / ra, reference=0.5)
    s.gravity = (0.0, -ra * s.viscosity ** 2 / H ** 3)
    x, y = np.meshgrid(np.arange(2 * H) + 0.5, np.arange(H + 2), indexing="ij")
    s.set_scalar(1 - y / (H + 1) + 0.05 * np.cos(np.pi * x / H) * np.sin(np.pi * y / (H + 1)), 0)
    s.set_scalar(1 - y / (H + 1), 1)
    return s


def test_newton_finds_relative_periodic_orbit_of_lb_flow():
    # standing wave of double-diffusive convection: a periodic orbit at U = 0 (found
    # in the mirror-symmetric subspace), carried by plates moving at U = 0.01 it is a
    # relative periodic orbit x = S(a) F^T(x) with a ~ U T
    device = "gpu" if lattiflow.gpu_available() else "cpu"
    H, U = 16, 0.01
    s = _double_diffusive_box(device, 0.0, H)
    fmap = ecs.FlowMap(s)
    R = lambda v: fmap.reflect(v, 0)
    for _ in range(100):                        # 20 H^2 / kappa, kept symmetric
        x = fmap.xp.asarray(fmap.state())
        fmap.set_state((x + R(x)) / 2)
        s.run(512)
    a1 = []
    for _ in range(300):
        a1.append(np.fft.rfft(s.scalar(0)[:, H // 2 + 1])[1].real)
        s.run(5)
    a1 = np.array(a1)
    up = np.nonzero((a1[:-1] < 0) & (a1[1:] >= 0))[0]
    period0 = 5 * float(np.mean(np.diff(up + a1[up] / (a1[up] - a1[up + 1]))))
    x0 = fmap.state()
    tol = 1e-10 * np.linalg.norm(x0)
    po = ecs.newton(fmap, x0, period0, tol=tol, max_iter=10, krylov_dim=60, search_period=True,
                    symmetry=R, trust_radius_max=10.0)
    assert po.success, po.history
    assert abs(po.period / period0 - 1) < 1e-3
    # Galilean boost of the orbit (equilibrium populations) as the initial guess
    fmap.set_state(po.x)
    rho, u, c = s.density(), s.velocity(), [s.scalar(0), s.scalar(1)]
    s2 = _double_diffusive_box(device, U, H)
    u[0] += U
    s2.set_fields(rho, u)
    s2.set_scalar(c[0], 0)
    s2.set_scalar(c[1], 1)
    fmap2 = ecs.FlowMap(s2)
    r = ecs.newton(fmap2, fmap2.state(), po.period, tol=tol, max_iter=10, krylov_dim=60,
                   search_period=True, search_shift=0, shift=U * po.period, trust_radius_max=10.0)
    assert r.success, r.history
    assert len(r.history) <= 7
    assert abs(r.period / po.period - 1) < 2e-3          # Galilean invariance, to O(Ma^2)
    assert abs(r.shift / (U * r.period) - 1) < 0.05       # carried at about U (+3 %: see notes)
    y = fmap2.xp.asarray(r.x)
    closure = fmap2.xp.linalg.norm(fmap2.shift(fmap2(y, r.period), r.shift, 0) - y)
    assert float(closure) < 1e-9 * np.linalg.norm(r.x)
    # Floquet multipliers without the two neutral ones: the standing wave is unstable
    st = ecs.stability(fmap2, r.x, r.period, n=30, tol=1e-6, nconv=2, nmodes=1, shift_axis=0,
                       shift=r.shift, project_neutral=True)
    assert st.multiplier[0].real > 1.5 and abs(st.multiplier[0].imag) < 1e-8
    assert np.all(np.abs(st.multiplier[1:3]) < 1)


def test_density_fraction_tells_acoustic_from_vortical():
    # perturbations of a uniform flow by equilibrium populations: a sound wave
    # (drho = du_x / cs) has half its energy in density, a shear wave none
    n = 32
    s = lattiflow.Solver((n, 4), tau=0.8, device="cpu", precision="double")
    U = 0.05
    xs = np.arange(n)[:, None] * np.ones((1, 4))
    wave = 1e-4 * np.sin(2 * np.pi * xs / n)

    def state(rho, ux, uy):
        s.set_fields(rho, np.array([ux, uy]))
        return ecs.FlowMap(s).state()

    base = np.full((n, 4), 1.0)
    x0 = state(base, U + 0 * xs, 0 * xs)
    sound = state(base + wave * np.sqrt(3), U + wave, 0 * xs) - x0
    shear = state(base, U + 0 * xs, wave) - x0
    frac = ecs.density_fraction(ecs.FlowMap(s), x0, np.stack([sound, shear], axis=1))
    assert abs(frac[0] - 0.5) < 1e-3
    assert frac[1] < 1e-6


def _gradient_box(device, n=32):
    """Periodic box with the perturbations of temperature (0) and salt (1) about uniform
    background gradients, warm and salty on top: the fluctuation equations of salt fingers.
    Returns the solver and (nu, kappa_T, kappa_S, g alpha_T, g alpha_S, G_T, G_S)."""
    s = lattiflow.Solver((n, n), tau=0.8, device=device, precision="double")
    nu = s.viscosity
    kT, kS, g, aT, aS, GT, GS = nu, nu / 8, 1e-3, 1.0, -1.0, 2e-2, 1e-2
    s.add_scalar(kT, expansion=aT)
    s.add_scalar(kS, expansion=aS)
    s.gravity = (0.0, -g)
    s.set_scalar_source(0, velocity=(0.0, -GT))
    s.set_scalar_source(1, velocity=(0.0, -GS))
    return s, (nu, kT, kS, g * aT, g * aS, GT, GS)


@pytest.mark.parametrize("device", DEVICES)
def test_flow_map_with_background_gradients(device):
    # the scalar value kept per cell and the buoyancy force depend on each other:
    # the state must come back the same from any earlier state of the solver
    s, _ = _gradient_box(device)
    rng = np.random.default_rng(5)
    s.set_scalar(0.1 * rng.standard_normal(s.shape), 0)
    s.set_scalar(0.1 * rng.standard_normal(s.shape), 1)
    s.run(40)
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    s.run(30)
    direct = fmap.state()
    a = fmap(x, 30)
    s.run(17)
    b = fmap(x, 30)
    assert np.array_equal(a, b)
    change = np.abs(direct - x).max()
    assert change > 1e-3
    assert np.abs(a - direct).max() < 1e-9 * change   # measured 1e-10


def test_stability_of_rest_gives_the_finger_growth_rate():
    # rest is an equilibrium of the fluctuation equations; its leading mode is a salt finger,
    # exact for the continuous equations: the largest eigenvalue over the Fourier modes of the box
    n = 32
    s, (nu, kT, kS, bT, bS, GT, GS) = _gradient_box("cpu", n)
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
    stab = ecs.stability(fmap, fmap.state(), 200, n=60, nconv=2)
    assert abs(stab.growth_rate[0].real - exact) < 0.02 * exact


class FoldMap:
    """Stand-in for FlowMap with a saddle-node at mu = 0: one step is
    x0 += 0.2 (mu - (x0 - 3)^2), x1 += 0.2 (x0 - x1), x2 *= 0.5; equilibria x0 = x1 = 3 +- sqrt(mu)."""
    mu = 1.0

    def size(self):
        return 3

    def __call__(self, x, steps):
        x = np.array(x, dtype=float)
        for _ in range(int(steps)):
            x = np.array([x[0] + 0.2 * (self.mu - (x[0] - 3) ** 2), x[1] + 0.2 * (x[0] - x[1]), 0.5 * x[2]])
        return x

    def project(self, v):
        return np.array(v, dtype=float)

    def set_state(self, x):
        pass


def test_continuation_ends_before_a_fold():
    # the step is enlarged after every guess here; after a failed Newton solve it must stay halved
    fmap = FoldMap()
    branch = ecs.continuation(fmap, lambda mu: setattr(fmap, "mu", mu), np.array([4.0, 4.0, 0.0]), 1.0, -0.1, 5,
                              n_points=80, ds_min=0.01, tol=1e-11, max_iter=8, krylov_dim=4, krylov_dim_min=3)
    assert 0 < branch[-1].mu < 0.05 and branch[-1].x[0] > 3 and len(branch) < 80


def test_continuation_adjusts_its_step_at_most_ndsadjust_times():
    # G(x) = x - mu: every guess is exact, so each adjustment enlarges the step by 15 %
    fmap = ToyMap(lambda x: x - fmap.mu)
    for n in (1, 3):
        branch = ecs.continuation(fmap, lambda mu: setattr(fmap, "mu", mu), np.array([1.0]), 1.0, 0.01, 1, n_points=3,
                                  ds_max=1.0, ndsadjust=n, tol=1e-12, krylov_dim=1, krylov_dim_min=1)
        assert branch[2].mu - branch[1].mu == pytest.approx(0.01 * 1.15 ** (n - 1), rel=1e-9)


def test_arclength_continuation_with_a_krylov_reuse_object():
    # the first two points are solved without the parameter among the unknowns, the others with it
    fmap = FoldMap()
    branch = ecs.continuation(fmap, lambda mu: setattr(fmap, "mu", mu), np.array([4.0, 4.0, 0.0]), 1.0, -0.1, 5,
                              n_points=6, arclength=True, krylov_reuse=ecs.KrylovReuse(10), guess_error_min=0.0,
                              tol=1e-11, max_iter=8, krylov_dim=4, krylov_dim_min=3)
    assert len(branch) == 6


def test_newton_when_the_directions_run_out():
    # x2 stays 0: two directions span all, and round-off decides whether a third one seems to be left
    class Noisy(FoldMap):
        def __call__(self, x, steps):
            return super().__call__(x, steps) * (1 + rng.integers(-1, 2, 3) * 2.2e-16)

    for seed in range(20):
        rng = np.random.default_rng(seed)
        for reuse in (0, 10):
            r = ecs.newton(Noisy(), np.array([4.1, 4.2, 0.0]), 5, tol=1e-11, max_iter=8, krylov_dim=4, krylov_dim_min=3, krylov_reuse=reuse)
            assert r.success and r.x[:2] == pytest.approx([4.0, 4.0], abs=1e-9)


def test_arclength_continuation_along_the_state_0():
    # the base flow, when it is the reference state
    class Decay(FoldMap):
        def __call__(self, x, steps):
            return 0.5 ** steps * np.asarray(x, dtype=float)

    branch = ecs.continuation(Decay(), lambda mu: None, np.zeros(3), 1.0, 0.1, 5, n_points=5, arclength=True,
                              tol=1e-11, max_iter=8, krylov_dim=3)
    assert len(branch) == 5
    assert np.all(np.diff([p.mu for p in branch]) > 0) and not np.any([p.x for p in branch])


def test_arclength_continuation_goes_around_a_fold():
    fmap = FoldMap()
    # guess_error_min 0: the step keeps the size of the first one (the residual of a guess is tiny here)
    kw = dict(n_points=80, guess_error_min=0.0, tol=1e-11, max_iter=8, krylov_dim=4, krylov_dim_min=3)
    start = (lambda mu: setattr(fmap, "mu", mu), np.array([4.0, 4.0, 0.0]), 1.0, -0.1, 5)
    branch = ecs.continuation(fmap, *start, arclength=True, mu_end=1.05, **kw)
    mus, x0 = np.array([p.mu for p in branch]), np.array([p.x[0] for p in branch])
    assert np.all(np.diff(x0) < 0) and x0[-1] < 2             # down the upper branch, on along the lower one
    assert 0 <= mus.min() < 0.01 and mus[-1] >= 1.05          # the fold at mu = 0, then back past mu_end
    assert np.abs((x0 - 3) ** 2 - mus).max() < 1e-9
    assert np.abs([p.x[1] - p.x[0] for p in branch]).max() < 1e-9
