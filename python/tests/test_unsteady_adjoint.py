"""Unsteady discrete adjoint (docs/adjoint-guide.md §13): gradients of
time-averaged objectives against central finite differences, the N-step
tangent / adjoint pair, and the ECS helpers (vector-Jacobian product, optimal
perturbation).

The flow is unsteady (a perturbed start in a channel with an obstacle), the
objective a time average over the last steps of the window. J is evaluated
with gradient=False (one forward run), so the finite differences see exactly
the map the adjoint differentiates.
"""
import numpy as np
import pytest

import lattiflow
from lattiflow import adjoint as adj
from lattiflow import ecs

RTOL = 1e-6
EPS = 1e-4
STEPS, AVG_FROM = 150, 50


class Unsteady:
    """Channel (24 x 12, or 12 x 8 x 6 in 3D) with walls, a velocity inlet, a
    pressure outlet, a wall block and a porous Brinkman block, started from a
    perturbed state."""

    def __init__(self, shape=(24, 12), collision="trt", device="cpu"):
        self.shape, self.collision, self.device = shape, collision, device
        rng = np.random.default_rng(3)
        sh = shape
        self.alpha = np.zeros(sh)
        blk = (slice(sh[0] // 2, sh[0] // 2 + 6),) + tuple(slice(1, n - 1) for n in sh[1:])
        self.alpha[blk] = 0.05 + 0.1 * rng.random(self.alpha[blk].shape)
        self.rho0 = 1.0 + 0.01 * rng.standard_normal(sh)
        self.u0 = 0.02 * rng.standard_normal((len(sh),) + sh)
        self.u_in, self.rho_out = 0.03, 1.0

    def make(self, alpha=None, u_in=None, rho_out=None):
        sh = self.shape
        s = lattiflow.Solver(sh, tau=0.6, collision=self.collision, device=self.device)
        self.wall = s.add_boundary("wall")
        self.body = s.add_boundary("wall")
        self.inlet = s.add_boundary("velocity", velocity=(self.u_in if u_in is None else u_in, 0, 0))
        self.outlet = s.add_boundary("pressure", density=self.rho_out if rho_out is None else rho_out)
        g = np.zeros(sh, np.uint8)
        g[:, 0] = g[:, -1] = self.wall
        if len(sh) == 3:
            g[:, :, 0] = g[:, :, -1] = self.wall
        inner = (slice(1, -1),) * (len(sh) - 1)
        g[(0,) + inner] = self.inlet
        g[(-1,) + inner] = self.outlet
        mid = tuple(slice(n // 2 - 1, n // 2 + 1) for n in sh[1:])
        g[(slice(sh[0] // 4, sh[0] // 4 + 2),) + mid] = self.body
        s.geometry = g
        s.set_fields(self.rho0, self.u0)
        s.set_brinkman(self.alpha if alpha is None else alpha)
        return s

    def objective(self, s):
        """Time-averaged drag + 0.3 lift on the block, plus a dissipation term."""
        return adj.force(self.body, (1.0, 0.3, 0.0)) + adj.dissipation(2.0)

    def J(self, s, **kw):
        return s.unsteady_adjoint(self.objective(s), STEPS, AVG_FROM, gradient=False, **kw)["objective"]


def fd4(J):
    return (J(-2) - 8 * J(-1) + 8 * J(1) - J(2)) / (12 * EPS)


def check(fd, ad, what):
    err = abs(fd - ad) / abs(fd)
    assert err < RTOL, f"{what}: adjoint {ad:.10e}, finite differences {fd:.10e}, rel. error {err:.1e}"
    return err


def run_gradients(case):
    s = case.make()
    r = s.unsteady_adjoint(case.objective(s), STEPS, AVG_FROM, checkpoints=8)
    assert r["checkpoints"] <= 8
    assert r["objective"] == pytest.approx(case.J(case.make()), rel=1e-13)
    errs = []
    # alpha: the two porous cells of largest |dJ/dalpha|, and a random direction
    g = np.where(case.alpha > 10 * EPS, np.abs(r["gradient"]), 0.0).ravel()
    for k in np.argsort(g)[-2:]:
        c = np.unravel_index(k, case.shape)
        e = np.zeros(case.shape)
        e[c] = 1.0
        fd = fd4(lambda h: case.J(case.make(alpha=case.alpha + h * EPS * e)))
        errs.append(check(fd, r["gradient"][c], f"dJ/dalpha{c}"))
    d = np.where(case.alpha > 0, np.random.default_rng(1).random(case.shape), 0.0)
    fd = fd4(lambda h: case.J(case.make(alpha=case.alpha + h * EPS * d)))
    errs.append(check(fd, np.sum(r["gradient"] * d), "dJ/dalpha . d"))
    # inlet velocity, outlet density
    fd = fd4(lambda h: case.J(case.make(u_in=case.u_in + h * EPS)))
    errs.append(check(fd, r["boundary_gradient"][case.inlet, 0], "dJ/du_in"))
    fd = fd4(lambda h: case.J(case.make(rho_out=case.rho_out + h * EPS)))
    errs.append(check(fd, r["boundary_gradient"][case.outlet, 3], "dJ/drho_out"))
    # initial populations, a random direction at the fluid cells
    p0 = s.populations()
    v = np.random.default_rng(2).standard_normal(p0.shape) * (s.geometry == 0)[..., None]

    def J0(h):
        t = case.make()
        t.set_populations(p0 + h * EPS * v)
        return case.J(t)
    errs.append(check(fd4(J0), np.sum(r["initial"] * v), "dJ/df0 . v"))
    return np.max(errs)


@pytest.mark.parametrize("collision", ["bgk", "trt"])
def test_gradients_2d(collision):
    run_gradients(Unsteady((24, 12), collision))


def test_gradients_3d():
    run_gradients(Unsteady((12, 8, 6), "trt"))


def test_checkpoints_and_terms():
    case = Unsteady()
    s = case.make()
    o = case.objective(s)
    fin = adj.flow_rate(s, 0, 12)
    w = np.random.default_rng(4).standard_normal(s.populations().shape)
    full = s.unsteady_adjoint(o, STEPS, AVG_FROM, final=fin, final_adjoint=w, checkpoints=STEPS + 1)
    few = s.unsteady_adjoint(o, STEPS, AVG_FROM, final=fin, final_adjoint=w, checkpoints=4)
    assert full["forward_steps"] == STEPS and few["forward_steps"] > STEPS
    for k in ("gradient", "initial"):
        assert np.array_equal(full[k], few[k]), k
    assert np.allclose(full["boundary_gradient"], few["boundary_gradient"], rtol=1e-13, atol=0)
    # J = average + final terms; the state is not changed
    p = s.populations()
    avg = s.unsteady_adjoint(o, STEPS, AVG_FROM, gradient=False)["objective"]
    s.run(STEPS)
    last = s.objective(fin) + float(np.sum(w * s.populations() * (s.geometry == 0)[..., None]))
    s.set_populations(p)
    assert full["objective"] == pytest.approx(avg + last, rel=1e-12)
    # a sum instead of an average
    tot = s.unsteady_adjoint(o, STEPS, AVG_FROM, average=False, gradient=False)["objective"]
    assert tot == pytest.approx(avg * (STEPS - AVG_FROM + 1), rel=1e-12)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_dot_products(device):
    if device == "gpu" and not lattiflow.gpu_available():
        pytest.skip("no GPU")
    case = Unsteady(device=device)
    s = case.make()
    rng = np.random.default_rng(9)
    n = 25
    w = rng.standard_normal(s.populations().shape)
    lam, ga, gb = s.adjoint_steps(w, n, checkpoints=3)
    v = rng.standard_normal(w.shape)
    da = rng.standard_normal(s.shape)
    db = np.zeros((256, 4))
    db[[case.inlet, case.outlet], :] = rng.standard_normal((2, 4))
    for name, tv, rhs in (("populations", s.tangent_steps(v, n), np.sum(v * lam)),
                          ("alpha", s.tangent_steps(0 * v, n, dalpha=da), np.sum(da * ga)),
                          ("boundary", s.tangent_steps(0 * v, n, dboundary=db), np.sum(db * gb))):
        lhs = np.sum(tv * w)
        assert abs(lhs - rhs) <= 1e-12 * abs(lhs), name


def test_errors():
    s = lattiflow.Solver((8, 8))
    s.add_scalar(0.1)
    with pytest.raises(RuntimeError, match="scalars"):
        s.unsteady_adjoint(adj.dissipation(), 3)
    s = lattiflow.Solver((8, 8))
    with pytest.raises(ValueError):
        s.unsteady_adjoint(adj.dissipation(), 3, average_from=4)
    with pytest.raises(ValueError):
        s.unsteady_adjoint(adj.dissipation(), 3, checkpoints=0)


# ---- ECS: vector-Jacobian product of the flow map ------------------------------
def ecs_case():
    s = lattiflow.Solver((14, 8), tau=0.7, collision="trt", device="cpu")
    wall = s.add_boundary("wall")
    lid = s.add_boundary("wall", velocity=(0.05, 0))
    g = np.zeros(s.shape, np.uint8)
    g[:, 0], g[:, -1] = wall, lid
    g[6:8, 3:5] = wall
    s.geometry = g
    s.set_uniform(1.0, (0, 0))
    s.run(300)
    return s


def test_ecs_vector_jacobian():
    s = ecs_case()
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    rng = np.random.default_rng(6)
    v, w = rng.standard_normal(fmap.size()), rng.standard_normal(fmap.size())
    n = 31
    jv, jtw = ecs.tangent(fmap, x, v, n), ecs.vector_jacobian(fmap, x, w, n, checkpoints=5)
    assert abs(np.dot(jv, w) - np.dot(v, jtw)) <= 1e-12 * abs(np.dot(jv, w))
    # against the finite-difference JVP of the flow map (run() with the ordinary step)
    fd = ecs.jacobian_vector(fmap, x, v, n, eps=1e-6)
    assert np.linalg.norm(fd - jv) <= 1e-5 * np.linalg.norm(jv)


def test_ecs_optimal_perturbation():
    # gain of the 20-step map: Lanczos on J^T J vs the SVD of the full Jacobian
    # (the two largest singular values differ by 0.1 %: slow for power iteration)
    s = ecs_case()
    fmap = ecs.FlowMap(s)
    x, n = fmap.state(), 20
    res = ecs.optimal_perturbation(fmap, x, n, tol=1e-12)
    assert res.converged
    # the Jacobian on zero-mass perturbations (closed cavity: FlowMap.project)
    m = fmap.size()
    P = np.eye(m) - 1.0 / m
    J = np.column_stack([ecs.tangent(fmap, x, np.eye(m)[:, k], n) for k in range(m)])
    sigma = np.linalg.svd(J @ P, compute_uv=False)[0]
    assert res.gain == pytest.approx(sigma, rel=1e-8)
