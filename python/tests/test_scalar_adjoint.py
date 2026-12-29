"""Steady discrete adjoint with scalars and buoyancy (docs/adjoint-guide.md
§14): gradients against fourth-order central differences of converged
steady states.

Derivatives of scalar objectives (Nusselt number of a heated wall, mean
temperature, heat flux through a plane, temperature at points, and one mixed
with a flow term) with respect to the Brinkman field, the per-cell
diffusivity, a wall temperature and the inlet velocity. Cases: forced
convection in a heated channel (D2Q9 + D2Q5, BGK and TRT; D3Q19 + D3Q7) and
natural convection in a differentially heated cavity (buoyancy, closed box).
"""
import numpy as np
import pytest

import lattiflow
from lattiflow import adjoint as adj

RTOL = 1e-6
EPS = 1e-4


def steady(s, chunk=1000, tol=1e-14, max_steps=1000000):
    fields = [-1] + list(range(s.num_scalars))
    prev = [s.populations(k) for k in fields]
    for _ in range(max_steps // chunk):
        s.run(chunk)
        cur = [s.populations(k) for k in fields]
        if all(np.abs(c - p).max() <= tol * np.abs(c).max() for c, p in zip(cur, prev)):
            return s
        prev = cur
    raise RuntimeError("no steady state")


class Case:
    """kind "forced": channel along x, velocity inlet (T = 0), pressure outlet,
    insulated walls but a heater (T = t_hot) on part of the bottom wall.
    kind "natural": closed box, hot left wall, cold right wall, insulated top
    and bottom, gravity -y, Boussinesq buoyancy.
    Both: a block of random Brinkman field and random diffusivity."""

    def __init__(self, kind, shape, collision="bgk"):
        self.kind, self.shape, self.collision = kind, shape, collision
        rng = np.random.default_rng(3)
        self.alpha = np.zeros(shape)
        self.diff = np.full(shape, 0.05)
        sl = (slice(shape[0] // 3, 2 * shape[0] // 3), slice(2, shape[1] // 2)) + (slice(None),) * (len(shape) - 2)
        self.alpha[sl] = 0.3 * rng.random(self.alpha[sl].shape)
        self.diff[sl] = 0.05 + 0.4 * rng.random(self.diff[sl].shape)
        self.block = sl
        self.u_in, self.t_hot = 0.02, 1.0

    def solve(self, alpha=None, diff=None, u_in=None, t_hot=None):
        sh = self.shape
        u = self.u_in if u_in is None else u_in
        th = self.t_hot if t_hot is None else t_hot
        s = lattiflow.Solver(sh, tau=0.8, collision=self.collision)
        s.add_scalar(0.05)
        g = np.zeros(sh, np.uint8)
        if self.kind == "forced":
            self.wall = s.add_boundary("wall")
            self.heater = s.add_boundary("wall", scalar=th)
            self.inlet = s.add_boundary("velocity", velocity=(u, 0, 0), scalar=0.0)
            self.outlet = s.add_boundary("pressure", density=1.0)
            g[:, 0] = g[:, -1] = self.wall
            if len(sh) == 3:
                g[:, :, 0] = g[:, :, -1] = self.wall
            g[sh[0] // 4: 3 * sh[0] // 4, 0] = self.heater
            inner = (slice(1, -1),) * (len(sh) - 1)
            g[(0,) + inner] = self.inlet
            g[(-1,) + inner] = self.outlet
            s.set_uniform(1.0, (u, 0, 0))
        else:
            self.wall = s.add_boundary("wall")
            self.heater = s.add_boundary("wall", scalar=th)
            self.cold = s.add_boundary("wall", scalar=0.0)
            g[:, 0] = g[:, -1] = self.wall
            g[0, :] = self.heater
            g[-1, :] = self.cold
            s.gravity = (0.0, -1e-3)  # Ra = g beta dT L^3 / (nu D) ~ 550, steady
            s.set_buoyancy(0, 1.0, 0.5)
        s.geometry = g
        s.set_scalar(0.5 if self.kind == "natural" else 0.0)
        s.set_brinkman(self.alpha if alpha is None else alpha)
        s.set_diffusivity_field(self.diff if diff is None else diff)
        # closed box: round-off moves the mass by ~1e-14 per step, so the state
        # settles only to ~1e-13 (as in test_adjoint.py)
        return steady(s, tol=1e-12 if self.kind == "natural" else 1e-14)


def objectives(s, case):
    sh = s.shape
    rng = np.random.default_rng(5)
    D = 0.05  # fluid diffusivity
    nu_wall = adj.nusselt(case.heater, length=sh[1] - 2, area=float((s.geometry == case.heater).sum()),
                          diffusivity=D, delta=case.t_hot)
    mask = np.zeros(sh, bool)
    mask[sh[0] // 2:] = True
    extra = (sh[2] // 2,) if len(sh) == 3 else ()
    pts = [(sh[0] // 2, sh[1] // 2) + extra, (sh[0] - 3, 2) + extra]
    out = {
        "nusselt": nu_wall,
        "mean_T": adj.mean_scalar(s, mask),
        "heat_flux_plane": adj.scalar_flux(s, 0, sh[0] - 3),
        "T_points": adj.scalar_at(s, pts),
        "mixed": nu_wall.scaled(0.5) + adj.dissipation(10.0) + adj.Objective(
            scalar=rng.random((1,) + sh), b=rng.random((s.dim,) + sh)),
    }
    return out


def check(fd, ad, what):
    err = abs(fd - ad) / max(abs(fd), 1e-300)
    assert err < RTOL, f"{what}: adjoint {ad:.12e} vs FD {fd:.12e} (rel. {err:.2e})"
    return err


def run_case(kind, shape, collision, names):
    """Adjoint vs fd4 for every objective in ``names`` (None: all); each
    perturbed steady state is solved once and evaluated for all objectives.
    Returns [(rel. error, what)]."""
    case = Case(kind, shape, collision)
    s = case.solve()
    objs = objectives(s, case)
    names = list(objs) if names is None else names
    res = {}
    for name in names:
        r = s.adjoint(objs[name], tolerance=1e-13, check_every=50)
        assert r["converged"], name
        res[name] = r
    cells = [tuple(int(a.start) + 1 for a in case.block[:2]) + (1,) * (len(shape) - 2),
             tuple(int(a.stop) - 2 for a in case.block[:2]) + (0,) * (len(shape) - 2)]

    def fd_all(solve):  # fd4 of every objective for one perturbation
        eps = EPS if kind == "forced" else 1e-3  # closed box: state settles to ~1e-13 only
        Js = {e: case.solve(**solve(e)) for e in (eps, -eps, 2 * eps, -2 * eps)}
        Js = {e: {n: sim.objective(objs[n]) for n in names} for e, sim in Js.items()}
        return {n: (8 * (Js[eps][n] - Js[-eps][n]) - (Js[2 * eps][n] - Js[-2 * eps][n])) / (12 * eps)
                for n in names}

    def bump(field, c):
        def f(e):
            a = getattr(case, field).copy()
            a[c] += e
            return {"alpha" if field == "alpha" else "diff": a}
        return f

    tests = []
    for c in cells:
        tests.append((f"dJ/dalpha{c}", bump("alpha", c), lambda r, c=c: r["gradient"][c]))
        tests.append((f"dJ/dD{c}", bump("diff", c), lambda r, c=c: r["diffusivity_gradient"][(0,) + c]))
    tests.append(("dJ/dT_hot", lambda e: {"t_hot": case.t_hot + e},
                  lambda r: r["scalar_boundary_gradient"][case.heater, 0]))
    if kind == "forced":
        tests.append(("dJ/du_in", lambda e: {"u_in": case.u_in + e},
                      lambda r: r["boundary_gradient"][case.inlet, 0]))
    errs = []
    for what, solve, pick in tests:
        fd = fd_all(solve)
        for n in names:
            errs.append((check(fd[n], pick(res[n]), f"{kind} {collision} {n} {what}"), f"{n} {what}"))
    return errs


@pytest.mark.parametrize("collision", ["bgk", "trt"])
def test_forced_2d(collision):
    run_case("forced", (24, 12), collision, None)


def test_natural_2d():
    run_case("natural", (14, 14), "bgk", ["nusselt", "mean_T", "mixed"])


def test_forced_3d():
    run_case("forced", (12, 8, 6), "trt", ["nusselt", "mean_T"])


@pytest.mark.parametrize("what", ["diffusivity", "wall value"])
def test_tangent_step_by_the_diffusivity_and_the_wall_value(what):
    """The change of one step, against central differences of the step."""
    case = Case("forced", (16, 10))
    s = case.solve()
    flow, scalar = s.populations(), s.populations(0)
    if what == "diffusivity":
        d = np.random.default_rng(2).random(case.shape)
        given, changed = {"ddiffusivity": d[None]}, lambda h: {"diff": case.diff + h * d}
    else:
        d = np.zeros((256, 4))
        d[case.heater, 0] = 1.0
        given, changed = {"dscalar_boundary": d}, lambda h: {"t_hot": case.t_hot + h}

    def step(h):
        t = case.solve(**changed(h))
        t.set_populations(flow)
        t.set_populations(scalar, 0)
        t.run(1)
        return t.populations(), t.populations(0)

    (a, sa), (b, sb) = step(1e-4), step(-1e-4)
    dflow, dscalar = s.tangent_step(np.zeros(flow.shape), **given)
    assert abs(dscalar).max() > 1e-4
    np.testing.assert_allclose(dscalar[0], (sa - sb) / 2e-4, rtol=0, atol=1e-6 * abs(dscalar).max())
    np.testing.assert_allclose(dflow, (a - b) / 2e-4, rtol=0, atol=1e-10)     # no buoyancy: the flow does not feel it


def test_api_shapes():
    case = Case("forced", (16, 10))
    s = case.solve()
    n, q, qs = s.num_cells, 9, 5
    flow, sc = s.tangent_step(np.zeros((16, 10, q)), scalars=np.ones((1, 16, 10, qs)))
    assert flow.shape == (16, 10, q) and sc.shape == (1, 16, 10, qs)
    out = s.adjoint_step(np.zeros((16, 10, q)))
    assert len(out) == 6 and out[3].shape == (1, 16, 10, qs) and out[4].shape == (1, 16, 10)
    assert np.allclose(s.diffusivity_field(), case.diff)
    with pytest.raises(ValueError):
        lattiflow.Solver((8, 8)).objective(adj.Objective(scalar=np.ones((1, 8, 8))))
