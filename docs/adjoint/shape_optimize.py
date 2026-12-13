"""Drag minimization of a 2D body at fixed area with the shape adjoint
(docs/adjoint-guide.md "Shape sensitivities").

The body is a radial Fourier curve r(theta) = r0 + sum_{k=2..K} a_k cos k theta
(symmetric about the flow axis), r0 set by the fixed area pi D^2 / 4, held by
IBM markers (or interpolated bounce-back links). Each evaluation: steady flow
(warm start), steady adjoint of the x-force on the body, dJ/da by the chain
rule (lattiflow.shape); L-BFGS-B (scipy) drives the evaluations. Cases:

  stokes      Re = 0.48 in a large box (velocity U on the inlet, top and bottom,
              pressure outlet), IBM markers: Pironneau (1974) finds that the
              unit-area profile of least drag has a front end shaped like a
              90-degree wedge (in 3D, Pironneau 1973: 120-degree cones)
  stokes_ibb  the same with interpolated bounce-back: the cells inside the curve
              are a wall, re-rastered at every evaluation; the gradient is
              exact for the current raster (dq/dp), a raster change is a jump
  re40        Re = 40, free stream, 400 x 200, D = 20, IBM markers: drag of
              the cylinder-derived body

Run from the repository root:
    PYTHONPATH=build/release/python python docs/adjoint/shape_optimize.py stokes
    PYTHONPATH=build/release/python python docs/adjoint/shape_optimize.py stokes_ibb
    PYTHONPATH=build/release/python python docs/adjoint/shape_optimize.py re40
    PYTHONPATH=build/release/python python docs/adjoint/shape_optimize.py --plot
Writes docs/adjoint/shape_<case>.npz / .log and docs/adjoint/shape_optimization.png.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

CASES = {
    #          grid        D    U      tau    centre x  modes markers iterations
    # a2_bound: |a_2| <= a2_bound D / 2 (elongation); 0.3 stopped the Stokes run on the bound
    "stokes": dict(shape=(256, 192), D=20.0, U=0.004, tau=1.0, cx=128.0, K=10, n=200, iters=40,
                   a2_bound=0.6),
    # raster jumps stall L-BFGS-B here (a 40-iteration run stalled at C_D 35.985 from evaluation 14 on)
    "stokes_ibb": dict(shape=(256, 192), D=20.0, U=0.004, tau=1.0, cx=128.0, K=10, n=200, iters=12,
                       ibb=True),
    "re40": dict(shape=(400, 200), D=20.0, U=0.05, tau=0.575, cx=100.0, K=10, n=200, iters=40),
}


def setup(c):
    import lattiflow
    s = lattiflow.Solver(c["shape"], tau=c["tau"], collision="trt")
    U = c["U"]
    inlet = s.add_boundary("velocity", velocity=(U, 0, 0))
    outlet = s.add_boundary("pressure", density=1.0)
    body = s.add_boundary("wall")
    g = np.zeros(c["shape"], np.uint8)
    g[:, 0] = g[:, -1] = inlet      # far field: free stream on top and bottom
    g[0, :] = inlet
    g[-1, 1:-1] = outlet
    s.geometry = g
    s.set_uniform(1.0, (U, 0, 0))
    return s, g, body


W9 = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)  # D2Q9 weights: rest equilibrium


def steady(s, chunk=2000, tol=1e-10, max_steps=2000000):
    prev = s.velocity()
    for k in range(max_steps // chunk):
        s.run(chunk)
        u = s.velocity()
        if np.abs(u - prev).max() <= tol * np.abs(u).max():
            return (k + 1) * chunk
        prev = u
    raise RuntimeError("no steady state")


def run(case):
    from scipy.optimize import minimize
    from lattiflow import adjoint as adj
    from lattiflow import shape as sh
    c = CASES[case]
    D, U = c["D"], c["U"]
    ny = c["shape"][1]
    fs = sh.FourierShape(center=(c["cx"], ny / 2), modes=c["K"], area=np.pi * D**2 / 4, n_markers=c["n"])
    na = c["K"] - 1               # cos modes a_2..a_K; sin modes b_k = 0 (symmetric body)
    s, g0, body = setup(c)
    ibb = c.get("ibb", False)
    J_obj = adj.force(body, (1.0, 0.0)) if ibb else None
    nu = (c["tau"] - 0.5) / 3
    scale = 0.5 * U**2 * D        # drag coefficient C_D = F / (rho U^2 D / 2)
    hist = []
    log = open(os.path.join(HERE, f"shape_{case}.log"), "w")

    def say(m):
        print(m, flush=True)
        log.write(m + "\n")
        log.flush()

    say(f"{case}: Re = {U * D / nu:.2f}, grid {c['shape']}, D = {D}, "
        f"{'interpolated bounce-back' if ibb else f'{fs.n} IBM markers'}, modes 2..{c['K']}")

    def fun(a):
        p = np.concatenate([a, np.zeros(na)])
        dq = None
        if ibb:
            solid, cells, dirs, q, dq = fs.links(p, *c["shape"])
            g = g0.copy()
            g[solid] = body
            old = s.geometry
            if not np.array_equal(old, g):
                f = s.populations()
                f[(old != 0) & (g == 0)] = W9   # cells that become fluid: fluid at rest
                s.geometry = g
                s.set_populations(f)
            sh.set_links(s, cells, dirs, q)
        else:
            X, w, _, _ = fs.markers(p)
            sh.set_markers(s, X, w)
        t0 = time.time()
        n = steady(s)
        if ibb:
            r = sh.adjoint(s, J_obj, tolerance=1e-8, check_every=500)
        else:
            r = sh.adjoint(s, marker_force=(1, 0), tolerance=1e-8, check_every=500)
        g = fs.gradient(p, r, links=dq)[:na]
        cd = r["objective"] / scale
        hist.append(dict(a=a.copy(), cd=cd, steps=n, adjoint_steps=r["steps"], gnorm=np.linalg.norm(g) / scale))
        say(f"  eval {len(hist):3d}  C_D = {cd:.6f}  |dC_D/da| = {np.linalg.norm(g) / scale:.3e}  "
            f"flow {n} + adjoint {r['steps']} steps  {time.time() - t0:.0f} s")
        save(min(hist, key=lambda h: h["cd"])["a"])   # a run stopped early keeps its best shape
        return cd, g / scale

    def save(a, final=False):
        extra = dict(ux=s.velocity()[0], uy=s.velocity()[1]) if final else {}
        np.savez(os.path.join(HERE, f"shape_{case}.npz"), a=a, a0=np.zeros(na), cd=[h["cd"] for h in hist],
                 steps=[h["steps"] for h in hist], adjoint_steps=[h["adjoint_steps"] for h in hist],
                 D=D, U=U, nu=nu, K=c["K"], center=fs.center, area=fs.area,
                 angles=tip_angles(fs, np.concatenate([a, np.zeros(na)])), **extra)

    a0 = np.zeros(na)
    lim = 0.3 * D / 2             # |a_k| <= 0.3 D / 2 for k > 2
    lim2 = c.get("a2_bound", 0.3) * D / 2
    res = minimize(fun, a0, jac=True, method="L-BFGS-B", bounds=[(-lim2, lim2)] + [(-lim, lim)] * (na - 1),
                   options=dict(maxiter=c["iters"], gtol=1e-6, ftol=1e-7))
    say(f"  {res.message}; C_D {hist[0]['cd']:.6f} -> {res.fun:.6f}")
    angle = tip_angles(fs, np.concatenate([res.x, np.zeros(na)]))
    say(f"  tip angles (front, back): {angle[0]:.1f}, {angle[1]:.1f} degrees")
    save(res.x, final=True)
    log.close()


def tip_angles(fs, p, lo=0.05, hi=0.25):
    """Included angle at the front (theta = pi) and back (theta = 0) tips, from
    straight-line fits of the upper surface between lo and hi body lengths
    from the tip (the curve is smooth; this measures the wedge of the ends)."""
    x, y = fs.curve(p, 4000)
    x, y = x - fs.center[0], y - fs.center[1]
    up = y >= 0
    xu, yu = x[up], y[up]
    L = x.max() - x.min()
    out = []
    for tip, sgn in ((x.min(), 1), (x.max(), -1)):
        d = sgn * (xu - tip)
        m = (d > lo * L) & (d < hi * L)
        slope = np.polyfit(d[m], yu[m], 1)[0]
        out.append(2 * np.degrees(np.arctan(slope)))
    return out


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lattiflow import shape as sh
    cases = [k for k in CASES if os.path.exists(os.path.join(HERE, f"shape_{k}.npz"))]
    fig, ax = plt.subplots(2, len(cases), figsize=(4.2 * len(cases), 5.6), squeeze=False)
    for j, k in enumerate(cases):
        d = np.load(os.path.join(HERE, f"shape_{k}.npz"))
        D = float(d["D"])
        fs = sh.FourierShape(center=(0, 0), modes=int(d["K"]), area=float(d["area"]))
        na = int(d["K"]) - 1
        for a, st, lab in ((d["a0"], "--", "initial (cylinder)"), (d["a"], "-", "optimized")):
            x, y = fs.curve(np.concatenate([a, np.zeros(na)]))
            ax[0, j].plot(x / D, y / D, st, color="k" if st == "-" else "0.5", label=lab)
        ax[0, j].set_aspect("equal")
        ax[0, j].set_xlabel("x / D")
        ax[0, j].set_ylabel("y / D")
        re = float(d["U"]) * D / float(d["nu"])
        ang = d["angles"]
        route = "interpolated bounce-back" if k.endswith("ibb") else "IBM"
        on_bound = abs(d["a"][0]) >= 0.999 * CASES[k].get("a2_bound", 0.3) * D / 2
        ax[0, j].set_title(f"Re = {re:.3g}, {route}\ntips {ang[0]:.0f}°, {ang[1]:.0f}°"
                           + (", $a_2$ on its bound" if on_bound else ""), fontsize=9)
        ax[0, j].legend(frameon=False, fontsize=8)
        cd = d["cd"]
        ax[1, j].plot(np.arange(1, len(cd) + 1), cd, "o-", ms=3, color="k")
        ax[1, j].set_xlabel("flow + adjoint solve")
        ax[1, j].set_ylabel("drag coefficient $C_D$")
    fig.tight_layout()
    out = os.path.join(HERE, "shape_optimization.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--plot" in args:
        plot()
    for k in args:
        if k in CASES:
            run(k)
