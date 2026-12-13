"""Topology optimization of a heat sink cooled by natural convection, after
Alexandersen, Aage, Andreasen & Sigmund (2014), section 6.1, with
lattiflow.heat (docs/adjoint-guide.md §14).

Setup of the paper (figure 3, table I): a closed cavity of height H = 4 and
width W = 7, cold top and side walls (T_w = 0), insulated bottom wall, a
design domain h = 2.5 high and w = 4 wide on the bottom centre, heated
through a base of width B = 0.2 at the bottom centre; Pr = 1, conductivity
ratio C_k = k_f / k_s = 1e-2, inverse permeability alpha_bar = 1e7 (in units
of the diffusion velocity, i.e. Darcy number 1e-7 on H = 1), RAMP
interpolations eqs. (35)-(36) with q_alpha = 1e7 and continuation of q_f,
solid fraction <= 50 %, objective the thermal compliance (fixed heat flux).
Reported: designs for Gr_H = 640, 3200 and 6400 (figure 4), thermal
compliance 8.886e-4, 8.134e-4, 6.987e-4 (table II).

What differs here (so the numbers are not comparable):
  * the base is held at a fixed temperature T = 1 (lattiflow has no flux
    boundary for scalars), so the objective is the heat rate Q out of the
    base, maximized (J = -Q); for pure conduction min T at fixed flux and
    max Q at fixed T are the same problem (the conductance), with convection
    they are not, and Gr is based on the base-to-wall temperature difference
    instead of the paper's flux scale;
  * LBM on a uniform grid of N cells per unit length (paper: 40 Q1 elements
    per unit length), weakly compressible;
  * the conductivity continuation is shortened (see --qk).
Comparable: the geometry, Pr, the conductivity ratio, the Darcy number, the
interpolations and the volume constraint.

Status: the optimization does not converge yet. The heat rate rises within the
q_k steps 1, 10 and 100 but oscillates at q_k = 1e3 and 1e4, also with a 5 %
move limit (docs/adjoint-guide.md §14.5).

    PYTHONPATH=build/release/python python docs/adjoint/heat_sink.py --gr 640
    python docs/adjoint/heat_sink.py --plot      # figure from the saved data
"""

import argparse
import csv
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = {640: 8.886e-4, 3200: 8.134e-4, 6400: 6.987e-4}  # Alexandersen et al. (2014), table II


def tag(gr):
    return f"heat_sink_Gr{gr:g}"


def setup(gr, N, nu):
    import lattiflow as lf
    from lattiflow import adjoint as adj

    H, W, h, w, B = 4 * N, 7 * N, int(round(2.5 * N)), 4 * N, max(2, int(round(0.2 * N)))
    nx, ny = W + 2, H + 2
    sim = lf.Solver((nx, ny), tau=3 * nu + 0.5, collision="trt", device="gpu" if lf.gpu_available() else "cpu")
    sim.add_scalar(nu)                                     # Pr = 1
    cold = sim.add_boundary("wall", scalar=0.0)
    insulated = sim.add_boundary("wall")
    base = sim.add_boundary("wall", scalar=1.0)
    g = np.zeros((nx, ny), np.uint8)
    g[0, :] = g[-1, :] = g[:, -1] = cold
    g[1:-1, 0] = insulated
    x0 = nx // 2 - B // 2
    g[x0:x0 + B, 0] = base
    sim.geometry = g
    # Gr_H = g beta dT H^3 / nu^2 with dT = 1
    sim.gravity = (0.0, -1.0)
    sim.set_buoyancy(0, gr * nu**2 / H**3, 0.0)
    sim.set_uniform(1.0, (0.0, 0.0))
    design = np.zeros((nx, ny), bool)
    design[nx // 2 - w // 2: nx // 2 + w // 2, 1:1 + h] = True
    obj = adj.boundary_flux(base, 0, -1.0)                 # J = -Q
    return sim, design, obj, H


def run(gr, N, nu, iterations, qk_steps):
    from lattiflow import heat

    sim, design, obj, H = setup(gr, N, nu)
    amax = nu / (1e-7 * H**2)                              # Darcy 1e-7 on H
    qk_seq = [1.0, 10.0, 100.0, 1000.0, 1e4]
    qk = lambda it: qk_seq[min(it // qk_steps, len(qk_seq) - 1)]
    print(f"Gr = {gr}: grid {sim.shape}, nu = D_f = {nu}, D_s = {100 * nu}, alpha_max = {amax:.3g}",
          flush=True)
    t0 = time.time()
    res = heat.heat_topology_optimize(sim, obj, design, 0.5, amax, d_fluid=nu, d_solid=100 * nu,
                                      q_alpha=1e-7, q_k=qk, filter_radius=max(1.5, 0.06 * N),  # paper: 0.06
                                      iterations=iterations, move=0.2, tol_change=0.01)
    Q = -res.objective
    print(f"Gr = {gr}: heat rate Q = {Q:.6e}, conductance Q/dT = {Q:.6e}, solid fraction "
          f"{1 - res.x_bar[design].mean():.4f}, {len(res.history)} iterations, {time.time() - t0:.0f} s",
          flush=True)
    t = tag(gr)
    np.savez_compressed(os.path.join(HERE, t + ".npz"), x_bar=res.x_bar, design=design,
                        T=sim.scalar(0), u=sim.velocity(), geometry=sim.geometry)
    with open(os.path.join(HERE, t + "_history.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(res.history[0]))
        wr.writeheader()
        wr.writerows(res.history)
    with open(os.path.join(HERE, t + ".json"), "w") as f:
        json.dump(dict(gr=gr, N=N, nu=nu, alpha_max=amax, Q=Q, iterations=len(res.history),
                       solid_fraction=float(1 - res.x_bar[design].mean()),
                       paper_thermal_compliance=PAPER.get(gr)), f, indent=1)


def plot(grs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grs = [g for g in grs if os.path.exists(os.path.join(HERE, tag(g) + ".npz"))]
    fig, ax = plt.subplots(len(grs), 3, figsize=(12, 2.6 * len(grs)), squeeze=False,
                           gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    for k, gr in enumerate(grs):
        d = np.load(os.path.join(HERE, tag(gr) + ".npz"))
        hist = list(csv.DictReader(open(os.path.join(HERE, tag(gr) + "_history.csv"))))
        xb, T, u = d["x_bar"], d["T"], d["u"]
        solid = d["geometry"] != 0
        ax[k, 0].imshow(np.where(solid, np.nan, 1 - xb).T, origin="lower", cmap="Blues", vmin=0, vmax=1)
        yy, xx = np.mgrid[0:xb.shape[1], 0:xb.shape[0]]
        ax[k, 0].streamplot(xx, yy, u[0].T, u[1].T, color="0.4", density=0.8, linewidth=0.5, arrowsize=0.5)
        ax[k, 0].set_title(f"Gr = {gr:g}: design (dark = solid), streamlines", fontsize=9)
        im = ax[k, 1].imshow(np.where(solid, np.nan, T).T, origin="lower", cmap="inferno", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax[k, 1], fraction=0.03)
        ax[k, 1].set_title("temperature", fontsize=9)
        Q = [-float(h["J"]) for h in hist]
        ax[k, 2].plot(Q, "k-")
        ax[k, 2].set_xlabel("iteration")
        ax[k, 2].set_ylabel("heat rate Q")
        ax2 = ax[k, 2].twinx()
        ax2.plot([float(h["solid"]) for h in hist], "C1--")
        ax2.set_ylabel("solid fraction", color="C1")
        for a in ax[k, :2]:
            a.set_xticks([])
            a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "heat_sink.png"), dpi=130)
    print("wrote", os.path.join(HERE, "heat_sink.png"))


def plot_history(path):
    """J per conductivity-penalty step from a history CSV (iteration, q_k, J, ...)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(path)))
    it = np.array([int(r["iteration"]) for r in rows])
    qk = np.array([float(r["q_k"]) for r in rows])
    Q = -np.array([float(r["J"]) for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for k, q in enumerate(sorted(set(qk))):
        m = qk == q
        ax.plot(it[m], Q[m], "-", color=f"C{k}", label=f"$q_k$ = {q:g}")
    ax.set_xlabel("iteration")
    ax.set_ylabel("heat rate $Q$")
    ax.legend(fontsize=8, ncol=5, loc="lower left")
    fig.tight_layout()
    out = os.path.splitext(path)[0] + ".png"
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gr", type=float, default=640)
    p.add_argument("--n", type=int, default=20, help="cells per unit length")
    p.add_argument("--nu", type=float, default=0.05)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--qk", type=int, default=60, help="iterations per conductivity continuation step")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--plot-history", metavar="CSV", help="plot J per q_k step from a history CSV")
    a = p.parse_args()
    if a.plot_history:
        plot_history(a.plot_history)
    elif a.plot:
        plot([640, 3200, 6400])
    else:
        run(a.gr, a.n, a.nu, a.iterations, a.qk)
