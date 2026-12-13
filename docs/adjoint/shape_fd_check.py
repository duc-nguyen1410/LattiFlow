"""Shape gradients by the steady adjoint against 4th-order central finite
differences (docs/adjoint-guide.md "Shape sensitivities").

Run from the repository root with the Python module built:
    PYTHONPATH=build/release/python python docs/adjoint/shape_fd_check.py [--cpu]
Writes docs/adjoint/shape_fd_check.txt.

Cases (channel, velocity inlet, pressure outlet, walls; steady states
converged to round-off; FD solves start from the base state):
  ibm2d   D2Q9 BGK and TRT, a cylinder-derived body r(theta) = r0 + Fourier modes
          k = 2..4 at fixed area as IBM markers; objectives: x-force (drag) and
          y-force (lift) on the markers, pressure drop, dissipation; all 6
          shape parameters
  ibb2d   D2Q9 BGK, the same body as interpolated bounce-back links on a fixed
          raster (the cells inside the curve at p0); objectives: drag
          (momentum exchange with the interpolated links), pressure drop,
          dissipation; all 6 parameters
  ibm3d   D3Q19 BGK, an ellipsoid of markers with semi-axes (a, b, c);
          objectives: drag on the markers, dissipation; the 3 semi-axes
dJ/dp FD: (-J(p+2h) + 8 J(p+h) - 8 J(p-h) + J(p-2h)) / (12 h), h = 1e-4 (IBB: smaller
where needed so that no link fraction crosses the kink at q = 1/2).
"""
import sys
import time

import numpy as np

import lattiflow
from lattiflow import adjoint as adj
from lattiflow import shape as sh

DEV = "cpu" if "--cpu" in sys.argv else "auto"
OUT = []
NORM = []  # worst difference relative to the gradient's largest component, per objective


def log(s=""):
    print(s, flush=True)
    OUT.append(s)


def steady(s, chunk=1000, tol=1e-14, max_steps=600000):
    prev = s.populations()
    for k in range(max_steps // chunk):
        s.run(chunk)
        cur = s.populations()
        if np.abs(cur - prev).max() <= tol * np.abs(cur).max():
            return (k + 1) * chunk
        prev = cur
    raise RuntimeError("no steady state")


def channel(shape, collision="bgk", u=0.03, tau=0.8):
    s = lattiflow.Solver(shape, tau=tau, collision=collision, device=DEV)
    wall = s.add_boundary("wall")
    body = s.add_boundary("wall")
    inlet = s.add_boundary("velocity", velocity=(u, 0, 0))
    outlet = s.add_boundary("pressure", density=1.0)
    g = np.zeros(shape, np.uint8)
    g[:, 0] = g[:, -1] = wall
    if len(shape) == 3:
        g[:, :, 0] = g[:, :, -1] = wall
    inner = (slice(1, -1),) * (len(shape) - 1)
    g[(0,) + inner] = inlet
    g[(-1,) + inner] = outlet
    s.set_uniform(1.0, (u, 0, 0))
    return s, g, body


def fd(J, p, i, h):
    def at(t):
        q = p.copy()
        q[i] += t
        return J(q)
    return (-at(2 * h) + 8 * at(h) - 8 * at(-h) + at(-2 * h)) / (12 * h)


def report(name, grad, fdg):
    """Per component: relative difference, and difference relative to the
    largest component of this gradient (norm column)."""
    big = np.abs(fdg).max()
    for i, (a, b) in enumerate(zip(grad, fdg)):
        rel = abs(a - b) / max(abs(b), 1e-300)
        log(f"  {name:14s} p[{i}]  adjoint {a: .12e}  FD {b: .12e}  rel {rel:.2e}  norm {abs(a - b) / big:.2e}")
    NORM.append(max(abs(a - b) for a, b in zip(grad, fdg)) / big)
    return max(abs(a - b) / max(abs(b), 1e-300) for a, b in zip(grad, fdg))


# ---- IBM 2D ---------------------------------------------------------------------------
def ibm2d(collision):
    shape = (96, 56)
    fs = sh.FourierShape(center=(32.3, 28.1), modes=4, area=np.pi * 8.0**2)
    p0 = np.array([0.4, -0.3, 0.2, 0.25, -0.15, 0.1])
    s, g, _ = channel(shape, collision)
    s.geometry = g
    objs = {
        "drag": (None, (1, 0)),
        "lift": (None, (0, 1)),
        "pressure_drop": (adj.pressure_drop(s, 0, 1, shape[0] - 2), None),
        "dissipation": (adj.dissipation(), None),
    }
    X, w, _, _ = fs.markers(p0)
    sh.set_markers(s, X, w)
    t0 = time.time()
    n = steady(s)
    base = s.populations()
    log(f"ibm2d {collision}: {shape}, {fs.n} markers, steady in {n} steps ({time.time() - t0:.0f} s)")
    grads = {}
    for k, (o, e) in objs.items():
        r = sh.adjoint(s, o, e, tolerance=1e-13)
        grads[k] = fs.gradient(p0, r)
        log(f"  {k}: J = {r['objective']:.12e}, adjoint {r['steps']} steps, residual {r['residual']:.1e}")
    cache = {}

    def J_all(p):
        key = tuple(np.round(p, 15))
        if key not in cache:
            X, w, _, _ = fs.markers(p)
            sh.set_markers(s, X, w)
            s.set_populations(base)
            steady(s)
            cache[key] = {k: sh.objective(s, o, e) for k, (o, e) in objs.items()}
        return cache[key]

    worst = 0.0
    # h = 2e-5 gives larger differences (round-off of J, e.g. the pressure
    # drop is a difference of two pressures ~1/3); the kinks of phi'' at
    # |r| = 0, 1 do not dominate at h = 1e-4
    h = 1e-4
    fdg = {k: np.array([fd(lambda q: J_all(q)[k], p0, i, h) for i in range(len(p0))]) for k in objs}
    for k in objs:
        worst = max(worst, report(k, grads[k], fdg[k]))
    log(f"  ibm2d {collision}: worst relative difference {worst:.2e} (h = {h})")
    return worst


# ---- IBB 2D ---------------------------------------------------------------------------
def ibb2d():
    shape = (96, 56)
    fs = sh.FourierShape(center=(32.3, 28.1), modes=4, area=np.pi * 8.0**2)
    p0 = np.array([0.4, -0.3, 0.2, 0.25, -0.15, 0.1])
    s, g, body = channel(shape, "bgk")
    solid, cells, dirs, q, dq = fs.links(p0, *shape)
    g[solid] = body
    s.geometry = g
    sh.set_links(s, cells, dirs, q)
    objs = {
        "drag": adj.force(body, (1.0, 0.0)),
        "pressure_drop": adj.pressure_drop(s, 0, 1, shape[0] - 2),
        "dissipation": adj.dissipation(),
    }
    t0 = time.time()
    n = steady(s)
    base = s.populations()
    log(f"ibb2d bgk: {shape}, {len(q)} links (q in [{q.min():.3f}, {q.max():.3f}]), "
        f"steady in {n} steps ({time.time() - t0:.0f} s)")
    grads = {}
    for k, o in objs.items():
        r = sh.adjoint(s, o, tolerance=1e-13)
        grads[k] = fs.gradient(p0, r, links=dq)
        log(f"  {k}: J = {r['objective']:.12e}, adjoint {r['steps']} steps, residual {r['residual']:.1e}")
    cache = {}

    def J_all(p):
        key = tuple(np.round(p, 15))
        if key not in cache:
            _, c2, d2, q2, _ = fs.links(p, *shape, solid=solid)  # topology fixed
            assert np.array_equal(c2, cells) and np.array_equal(d2, dirs)
            sh.set_links(s, c2, d2, q2)
            s.set_populations(base)
            steady(s)
            cache[key] = {k: sh.objective(s, o) for k, o in objs.items()}
        return cache[key]

    worst = 0.0
    # The Bouzidi rule has a kink at q = 1/2: the FD stencil p +- 2h must not
    # move any link's q across it, so h_i = min(H, 0.4 min_l |q_l - 1/2| / (2 |dq_l/dp_i|)).
    H = 1e-4
    gap = np.abs(q - 0.5)
    hs = [min(H, 0.2 * (gap / np.maximum(np.abs(dq[:, i]), 1e-300)).min()) for i in range(len(p0))]
    log(f"  closest q to 1/2: {gap.min():.2e}; FD steps h_i = " + ", ".join(f"{h:.1e}" for h in hs))
    fdg = {k: np.array([fd(lambda qq: J_all(qq)[k], p0, i, hs[i]) for i in range(len(p0))]) for k in objs}
    for k in objs:
        worst = max(worst, report(k, grads[k], fdg[k]))
    log(f"  ibb2d: worst relative difference {worst:.2e} (kink-safe h_i above)")
    return worst


# ---- IBM 3D ---------------------------------------------------------------------------
def ellipsoid(p, c, n=200, retraction=0.5):
    """Markers on an ellipsoid with semi-axes p (Fibonacci points on the unit
    sphere mapped by diag(p)); inward retraction along the normal; weights the
    area element. Returns X, w and dX/dp, dw/dp by complex step."""
    def f(pp):
        m = np.arange(n)
        z = 1 - 2 * (m + 0.5) / n
        rho = np.sqrt(1 - z * z)
        t = m * np.pi * (3 - np.sqrt(5.0))
        u = np.stack([rho * np.cos(t), rho * np.sin(t), z], 1)
        P = u * pp
        nrm = u / pp
        nn = np.sqrt((nrm * nrm).sum(1))
        nrm = nrm / nn[:, None]
        # area element: |cofactor(diag p) u| * (4 pi / n)
        w = pp[0] * pp[1] * pp[2] * nn * 4 * np.pi / n
        return c + P - retraction * nrm, w
    X, w = f(np.asarray(p, dtype=np.float64))
    dX = np.zeros(X.shape + (3,))
    dw = np.zeros(w.shape + (3,))
    for i in range(3):
        pc = np.asarray(p, dtype=np.complex128)
        pc[i] += 1e-30j
        Xc, wc = f(pc)
        dX[..., i] = Xc.imag / 1e-30
        dw[:, i] = wc.imag / 1e-30
    return X, w, dX, dw


def ibm3d():
    shape = (40, 26, 26)
    c = np.array([14.2, 13.1, 12.9])
    p0 = np.array([4.5, 4.0, 3.6])
    s, g, _ = channel(shape, "bgk", tau=0.9)
    s.geometry = g
    objs = {"drag": (None, (1, 0, 0)), "dissipation": (adj.dissipation(), None)}
    X, w, _, _ = ellipsoid(p0, c)
    sh.set_markers(s, X, w)
    t0 = time.time()
    n = steady(s)
    base = s.populations()
    log(f"ibm3d bgk: {shape}, {len(w)} markers, steady in {n} steps ({time.time() - t0:.0f} s)")
    grads = {}
    for k, (o, e) in objs.items():
        r = sh.adjoint(s, o, e, tolerance=1e-13)
        _, _, dX, dw = ellipsoid(p0, c)
        grads[k] = np.einsum("ma,map->p", r["positions"], dX) + r["weights"] @ dw
        log(f"  {k}: J = {r['objective']:.12e}, adjoint {r['steps']} steps, residual {r['residual']:.1e}")
    cache = {}

    def J_all(p):
        key = tuple(np.round(p, 15))
        if key not in cache:
            X, w, _, _ = ellipsoid(p, c)
            sh.set_markers(s, X, w)
            s.set_populations(base)
            steady(s)
            cache[key] = {k: sh.objective(s, o, e) for k, (o, e) in objs.items()}
        return cache[key]

    worst = 0.0
    h = 1e-4
    fdg = {k: np.array([fd(lambda q: J_all(q)[k], p0, i, h) for i in range(3)]) for k in objs}
    for k in objs:
        worst = max(worst, report(k, grads[k], fdg[k]))
    log(f"  ibm3d: worst relative difference {worst:.2e} (h = {h})")
    return worst


if __name__ == "__main__":
    which = [a for a in sys.argv[1:] if not a.startswith("--")] or ["ibm2d", "ibb2d", "ibm3d"]
    log(f"lattiflow shape gradient vs 4th-order central FD ({'CPU' if DEV == 'cpu' else 'GPU if available'})")
    res = {}
    if "ibm2d" in which:
        res["ibm2d bgk"] = ibm2d("bgk")
        res["ibm2d trt"] = ibm2d("trt")
    if "ibb2d" in which:
        res["ibb2d bgk"] = ibb2d()
    if "ibm3d" in which:
        res["ibm3d bgk"] = ibm3d()
    log("summary (worst relative difference adjoint vs FD, per component):")
    for k, v in res.items():
        log(f"  {k:10s} {v:.2e}")
    log(f"worst difference relative to the largest gradient component, any objective: {max(NORM):.2e}")
    with open("docs/adjoint/shape_fd_check.txt" if len(which) == 3 else f"runs/shape_fd_{'_'.join(which)}.txt",
              "w") as fh:
        fh.write("\n".join(OUT) + "\n")
