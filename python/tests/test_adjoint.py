"""Steady discrete adjoint (docs/algorithms/adjoint.md): gradients against
central finite differences of converged steady states.

dJ/dalpha of the Brinkman field, dJ/du of a velocity inlet and dJ/drho of a
pressure outlet, for every objective, in 2D (D2Q9, BGK and TRT) and 3D (D3Q19).
Complex-step derivatives would need a complex build of the solver, so central
differences are used; with steady states converged to round-off they agree with
the adjoint to ~1e-8 here, and the test asks for 1e-6.
"""
import numpy as np
import pytest

import lattiflow
from lattiflow import adjoint as adj

RTOL = 1e-6
EPS = 1e-4


def steady(s, chunk=1000, tol=1e-14, max_steps=400000):
    prev = s.populations()
    for _ in range(max_steps // chunk):
        s.run(chunk)
        cur = s.populations()
        if np.abs(cur - prev).max() <= tol * np.abs(cur).max():
            return s
        prev = cur
    raise RuntimeError("no steady state")


class Channel:
    """Channel along x with walls, a velocity inlet, a pressure outlet, a
    small solid obstacle and a Brinkman field."""

    def __init__(self, shape, collision="bgk", u_in=0.02, rho_out=1.0, alpha=None, periodic=False):
        self.shape, self.collision, self.periodic = shape, collision, periodic
        self.u_in, self.rho_out = u_in, rho_out
        rng = np.random.default_rng(7)
        if alpha is None:
            alpha = np.zeros(shape)
            sl = (slice(shape[0] // 4, 3 * shape[0] // 4),) + tuple(slice(1, n - 1) for n in shape[1:])
            alpha[sl] = 0.2 * rng.random(alpha[sl].shape)
        self.alpha = alpha

    def solve(self, alpha=None, u_in=None, rho_out=None):
        sh = self.shape
        s = lattiflow.Solver(sh, tau=0.8, collision=self.collision)
        self.wall = s.add_boundary("wall")
        self.body = s.add_boundary("wall")
        g = np.zeros(sh, np.uint8)
        g[:, 0] = g[:, -1] = self.wall
        if len(sh) == 3:
            g[:, :, 0] = g[:, :, -1] = self.wall
        mid = tuple(slice(n // 2 - 1, n // 2 + 1) for n in sh[1:])
        g[(slice(sh[0] // 3, sh[0] // 3 + 2),) + mid] = self.body
        u = self.u_in if u_in is None else u_in
        r = self.rho_out if rho_out is None else rho_out
        if self.periodic:
            s.body_force = (1e-5,) + (0.0,) * (len(sh) - 1)
        else:
            self.inlet = s.add_boundary("velocity", velocity=(u, 0, 0))
            self.outlet = s.add_boundary("pressure", density=r)
            inner = (slice(1, -1),) * (len(sh) - 1)
            g[(0,) + inner] = self.inlet
            g[(-1,) + inner] = self.outlet
        s.geometry = g
        s.set_uniform(1.0, (u if not self.periodic else 0.0, 0, 0))
        s.set_brinkman(self.alpha if alpha is None else alpha)
        # closed (periodic) box: round-off moves the mass by ~1e-14 per step, so
        # the state settles only to ~1e-13
        return steady(s, tol=1e-12 if self.periodic else 1e-14)


def objectives(s, ch):
    sh, dim = s.shape, s.dim
    rng = np.random.default_rng(11)
    target = np.zeros((dim,) + sh)
    target[0] = 0.02
    weight = np.zeros(sh)
    weight[-3] = 1.0  # a plane near the outlet
    return {
        "dissipation": adj.dissipation(),
        "pressure_drop": adj.pressure_drop(s, 0, 1, sh[0] - 2),
        "flow_rate": adj.flow_rate(s, 0, sh[0] // 2),
        "drag": adj.force(ch.body, (1.0, 0.0, 0.0)),
        "profile": adj.velocity_target(target, weight),
        "mixed": adj.Objective(a=rng.random(sh), b=rng.random((dim,) + sh)) + adj.dissipation(0.5),
    }


def fd4(solve, objective):
    """Fourth-order central difference d/dp of objective(solve(p0 + h))."""
    v = {k: objective(solve(k * EPS)) for k in (-2, -1, 1, 2)}
    return (v[-2] - 8 * v[-1] + 8 * v[1] - v[2]) / (12 * EPS)


def check(fd, ad, what):
    err = abs(fd - ad) / abs(fd)
    assert err < RTOL, f"{what}: adjoint {ad:.10e}, finite differences {fd:.10e}, rel. error {err:.1e}"
    return err


def run_case(shape, collision, names, periodic=False):
    ch = Channel(shape, collision, periodic=periodic)
    s = ch.solve()
    objs = objectives(s, ch)
    res = {n: s.adjoint(objs[n], tolerance=1e-12) for n in names}
    for n in names:
        assert res[n]["converged"], n
        assert res[n]["mass_mode"] == periodic
        assert res[n]["objective"] == pytest.approx(s.objective(objs[n]), rel=1e-12)
    if "drag" in names:  # the force term is boundary_force()
        assert res["drag"]["objective"] == pytest.approx(s.boundary_force(ch.body)[0][0], rel=1e-9)
    # alpha: the two cells of largest |dJ/dalpha| of the first objective
    g = np.where(ch.alpha > 10 * EPS, np.abs(res[names[0]]["gradient"]), 0.0).ravel()
    cells = [np.unravel_index(k, shape) for k in np.argsort(g)[-2:]]
    for c in cells:
        def solve(h, c=c):
            a = ch.alpha.copy()
            a[c] += h
            return ch.solve(alpha=a)
        sols = {k: solve(k * EPS) for k in (-2, -1, 1, 2)}
        for n in names:
            fd = fd4(lambda h: sols[round(h / EPS)], lambda s_: s_.objective(objectives(s_, ch)[n]))
            check(fd, res[n]["gradient"][c], f"{n} dJ/dalpha{c}")
    if periodic:
        return
    # inlet velocity and outlet density
    for kw, idx in (("u_in", (ch.inlet, 0)), ("rho_out", (ch.outlet, 3))):
        base = getattr(ch, kw)
        sols = {k: ch.solve(**{kw: base + k * EPS}) for k in (-2, -1, 1, 2)}
        for n in names:
            fd = fd4(lambda h: sols[round(h / EPS)], lambda s_: s_.objective(objectives(s_, ch)[n]))
            check(fd, res[n]["boundary_gradient"][idx], f"{n} dJ/d{kw}")


# (the flow rate through a plane is fixed by the inlet here: it is tested in
# the periodic channel, where the Brinkman field changes it)
ALL = ["dissipation", "pressure_drop", "drag", "profile", "mixed"]


@pytest.mark.parametrize("collision", ["bgk", "trt"])
def test_gradients_2d(collision):
    run_case((24, 12), collision, ALL)


def test_gradients_3d():
    run_case((14, 8, 8), "trt", ["dissipation", "pressure_drop", "drag", "profile"])


def test_gradients_mass_mode():
    # periodic channel driven by a body force: no pressure boundary, the mass is
    # fixed, and the adjoint projects out its uniform mode
    run_case((24, 12), "bgk", ["dissipation", "flow_rate", "drag"], periodic=True)


def test_errors():
    s = lattiflow.Solver((8, 8), collision="mrt")
    with pytest.raises(RuntimeError):
        s.set_brinkman(np.zeros((8, 8)))
    s = lattiflow.Solver((8, 8))
    with pytest.raises(ValueError):
        s.set_brinkman(np.zeros((8, 7)))
    with pytest.raises(ValueError):
        s.set_brinkman(-np.ones((8, 8)))
    # HRR (Collision::HRR) and convective outflow (BoundaryType::Outflow) have no adjoint
    s = lattiflow.Solver((8, 8), collision="hrr")
    with pytest.raises(RuntimeError, match="HRR"):
        s.set_brinkman(np.zeros((8, 8)))
    s = lattiflow.Solver((8, 8))
    g = np.zeros((8, 8), np.uint8)
    g[-1] = s.add_boundary("outflow")
    s.geometry = g
    with pytest.raises(RuntimeError, match="Outflow"):
        s.set_brinkman(np.zeros((8, 8)))


def test_gradients_moving_lid():
    # a moving wall uses the local density in its momentum term (boundary.hpp):
    # dJ/dalpha and dJ/du_lid against finite differences, for the dissipation
    # and the force on the moving wall
    sh, rng = (20, 12), np.random.default_rng(5)
    alpha = np.zeros(sh)
    alpha[5:15, 1:-1] = 0.2 * rng.random((10, sh[1] - 2))

    def solve(a=alpha, u_lid=0.02):
        s = lattiflow.Solver(sh, tau=0.8)
        wall = s.add_boundary("wall")
        lid = s.add_boundary("wall", velocity=(u_lid, 0))
        g = np.zeros(sh, np.uint8)
        g[:, 0], g[:, -1] = wall, lid
        s.geometry = g
        s.set_uniform(1.0, (0, 0))
        s.set_brinkman(a)
        return steady(s, tol=1e-12), lid

    s, lid = solve()
    objs = {"dissipation": adj.dissipation(), "lid_force": adj.force(lid, (1.0, 0.0, 0.0))}
    res = {n: s.adjoint(o, tolerance=1e-12) for n, o in objs.items()}
    assert res["lid_force"]["objective"] == pytest.approx(s.boundary_force(lid)[0][0], rel=1e-9)
    c = np.unravel_index(np.argmax(np.where(alpha > 0, np.abs(res["dissipation"]["gradient"]), 0)), sh)
    for name, vary, grad in (
            ("dJ/dalpha", lambda h: solve(a=alpha + h * (np.indices(sh)[0] == c[0]) * (np.indices(sh)[1] == c[1])),
             lambda n: res[n]["gradient"][c]),
            ("dJ/du_lid", lambda h: solve(u_lid=0.02 + h), lambda n: res[n]["boundary_gradient"][lid, 0])):
        sols = {k: vary(k * EPS)[0] for k in (-2, -1, 1, 2)}
        for n, o in objs.items():
            fd = fd4(lambda h: sols[round(h / EPS)], lambda s_: s_.objective(o))
            check(fd, grad(n), f"{n} {name}")
