"""Shape sensitivities (lattiflow.shape, docs/adjoint-guide.md "Shape
sensitivities"): the Jacobians of FourierShape, the one-step transpose from
Python, and the shape gradient of a small steady IBM and IBB flow against
central finite differences."""
import numpy as np
import pytest

import lattiflow
from lattiflow import adjoint as adj
from lattiflow import shape as sh


def steady(s, chunk=1000, tol=1e-14, max_steps=400000):
    prev = s.populations()
    for _ in range(max_steps // chunk):
        s.run(chunk)
        cur = s.populations()
        if np.abs(cur - prev).max() <= tol * np.abs(cur).max():
            return s
        prev = cur
    raise RuntimeError("no steady state")


def channel(shape=(48, 32), collision="bgk", u=0.03):
    s = lattiflow.Solver(shape, tau=0.8, collision=collision, device="cpu")
    wall = s.add_boundary("wall")
    body = s.add_boundary("wall")
    inlet = s.add_boundary("velocity", velocity=(u, 0, 0))
    outlet = s.add_boundary("pressure", density=1.0)
    g = np.zeros(shape, np.uint8)
    g[:, 0] = g[:, -1] = wall
    g[0, 1:-1] = inlet
    g[-1, 1:-1] = outlet
    s.set_uniform(1.0, (u, 0, 0))
    return s, g, body


P0 = np.array([0.3, -0.2, 0.15, 0.2])
SHAPE = sh.FourierShape(center=(16.3, 15.8), modes=3, area=np.pi * 5.0**2)


def test_fourier_jacobians():
    h = 1e-6
    X, w, dX, dw = SHAPE.markers(P0)
    _, cells, dirs, q, dq = SHAPE.links(P0, 48, 32)
    solid = SHAPE.links(P0, 48, 32)[0]
    assert abs(SHAPE.area_of(P0) - np.pi * 25) < 1e-12
    for i in range(len(P0)):
        e = np.zeros_like(P0)
        e[i] = h
        Xp, wp, _, _ = SHAPE.markers(P0 + e)
        Xm, wm, _, _ = SHAPE.markers(P0 - e)
        assert np.allclose((Xp - Xm) / (2 * h), dX[..., i], atol=1e-8)
        assert np.allclose((wp - wm) / (2 * h), dw[:, i], atol=1e-8)
        qp = SHAPE.links(P0 + e, 48, 32, solid=solid)[3]
        qm = SHAPE.links(P0 - e, 48, 32, solid=solid)[3]
        assert np.allclose((qp - qm) / (2 * h), dq[:, i], atol=1e-7)
    assert np.all((q > 0) & (q <= 1))


@pytest.mark.parametrize("n", [45, 64])
def test_curve_shape_agrees_with_fourier_shape(n):
    fs = sh.FourierShape(center=(16.3, 15.8), modes=3, area=np.pi * 5.0**2, n_markers=n)

    def outline(p, s):  # the same curve, as a function
        r = fs.radius(p, s)[0]
        return 16.3 + r * np.cos(s), 15.8 + r * np.sin(s)

    r = np.random.default_rng(1).standard_normal((n, 4))
    result = {"positions": r[:, :3], "weights": r[:, 3]}
    for turn in (1, -1):  # s against the clock, and with it: the markers in reverse order
        body = sh.CurveShape(lambda p, s: outline(p, turn * s), n_markers=n)
        for a, b in zip(body.markers(P0), fs.markers(P0)):
            assert np.allclose(a[::turn], b, rtol=0, atol=1e-8)
        assert abs(body.area_of(P0) - np.pi * 25) < 1e-3
    body = sh.CurveShape(outline, n_markers=n)
    assert np.allclose(body.gradient(P0, result), fs.gradient(P0, result), rtol=1e-8)


@pytest.mark.parametrize("collision", ["bgk", "trt"])
def test_step_transpose(collision):
    s, g, body = channel(collision=collision)
    solid, cells, dirs, q, _ = SHAPE.links(P0, *s.shape)
    g[solid] = body
    s.geometry = g
    sh.set_links(s, cells, dirs, q)
    X, w, _, _ = sh.FourierShape(center=(32.4, 16.2), modes=3, r0=4.0).markers(np.zeros(4))
    sh.set_markers(s, X, w)
    s.run(20)
    rng = np.random.default_rng(3)
    fluid = (s.geometry == 0)[..., None]
    v = rng.standard_normal(s.populations().shape) * fluid
    wv = rng.standard_normal(v.shape) * fluid
    dx = rng.standard_normal((len(w), 3))
    dx[:, 2] = 0
    dw = rng.standard_normal(len(w))
    dq = rng.standard_normal(len(q))
    pa, xa, wa, qa = sh.adjoint_step(s, wv)
    t = sh.tangent_step(s, v, dx, dw, dq)
    lhs = np.vdot(t, wv)
    rhs = np.vdot(v, pa) + np.vdot(dx, xa) + np.vdot(dw, wa) + np.vdot(dq, qa)
    assert abs(lhs - rhs) <= 1e-11 * abs(lhs)


def test_ibm_gradient_fd():
    s, g, _ = channel()
    s.geometry = g
    fs = sh.FourierShape(center=(16.3, 15.8), modes=3, area=np.pi * 5.0**2)
    obj = adj.pressure_drop(s, 0, 1, s.shape[0] - 2)

    def J(p):
        X, w, _, _ = fs.markers(p)
        sh.set_markers(s, X, w)
        steady(s)
        return sh.objective(s, obj, (1, 0))  # pressure drop + drag

    J(P0)
    r = sh.adjoint(s, obj, (1, 0), tolerance=1e-13)
    grad = fs.gradient(P0, r)
    assert r["converged"] and abs(r["objective"] - sh.objective(s, obj, (1, 0))) < 1e-14
    h = 1e-4
    for i in (0, 3):
        e = np.zeros_like(P0)
        e[i] = h
        fd = (J(P0 + e) - J(P0 - e)) / (2 * h)
        assert abs(grad[i] - fd) <= 1e-6 * abs(fd)


def test_ibb_gradient_fd():
    s, g, body = channel()
    solid, cells, dirs, q, dq = SHAPE.links(P0, *s.shape)
    g[solid] = body
    s.geometry = g
    obj = adj.force(body, (1.0, 0.0))

    def J(p):
        sh.set_links(s, *SHAPE.links(p, *s.shape, solid=solid)[1:4])
        steady(s)
        return sh.objective(s, obj)

    J(P0)
    r = sh.adjoint(s, obj, tolerance=1e-13)
    grad = SHAPE.gradient(P0, r, links=dq)
    h = 1e-5
    for i in (1, 2):
        e = np.zeros_like(P0)
        e[i] = h
        fd = (J(P0 + e) - J(P0 - e)) / (2 * h)
        assert abs(grad[i] - fd) <= 1e-6 * abs(fd)


def test_errors():
    s, g, _ = channel()
    s.geometry = g
    with pytest.raises(ValueError):
        sh.set_links(s, [[5, 5]], [1], [0.5])  # cell 6,5 is not a wall
        sh.objective(s)
    sh.clear(s)
    X, w, _, _ = SHAPE.markers(P0)
    sh.set_markers(s, X, w)
    with pytest.raises(RuntimeError):
        s.adjoint(adj.dissipation())  # the plain adjoint does not know the markers
    slip = s.add_boundary("free_slip")  # boundaries the adjoint does not cover are named
    g[:, -1] = slip
    s.geometry = g
    with pytest.raises(RuntimeError, match="FreeSlip"):
        sh.objective(s, None, (1, 0))
