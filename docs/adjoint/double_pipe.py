"""Topology optimization of the Borrvall-Petersson "double pipe" with
lattiflow.optimize (docs/algorithms/adjoint.md, docs/adjoint-guide.md §12).

Setup (Borrvall & Petersson 2003; as restated in Alexandersen 2023, Table 1):
domain Lx x 1, two inlets on the left and two outlets on the right, each of
height 1/6 centred at y = 1/4 and y = 3/4, parabolic profiles of peak 1,
viscosity 1, alpha_max = 2.5 / 0.01^2, alpha_min = 2.5 / 100^2, fluid
fraction 1/3, objective phi = 1/2 int (2 mu S:S + alpha |u|^2) dA.
Reported optima: phi = 25.67 (Lx = 1) and 27.64 (Lx = 1.5) by Borrvall &
Petersson, as cited by Alexandersen (2023), whose own finite-element optima
are 22.0956 and 23.5732.

Lattice units: N cells per unit length, peak velocity U, nu = (tau - 1/2)/3,
alpha_lat = alpha nu / N^2, and phi = D_lat / (2 rho nu U^2) with D_lat the
lattice dissipation (viscous + Brinkman). LBM differences: a weakly
compressible Navier-Stokes solver at Re = U N / nu ~ 1 instead of Stokes flow.

    PYTHONPATH=build/release/python python docs/adjoint/double_pipe.py --lx 1
    PYTHONPATH=build/release/python python docs/adjoint/double_pipe.py --lx 1.5
    python docs/adjoint/double_pipe.py --plot      # figure from the saved data
"""

import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = {1.0: 25.67, 1.5: 27.64}          # Borrvall & Petersson (via Alexandersen 2023)
ALEX = {1.0: 22.0956, 1.5: 23.5732}       # Alexandersen (2023), FEM


def tag(lx):
    return f"L{lx:g}".replace(".", "p")


def setup(lx, N, U, tau):
    import lattiflow as lf
    from lattiflow import adjoint as adj

    nx, ny = int(round(lx * N)), N
    sim = lf.Solver((nx + 2, ny + 2), tau=tau, collision="trt")
    nu = (tau - 0.5) / 3.0
    g = np.zeros((nx + 2, ny + 2), np.uint8)
    wall = sim.add_boundary("wall")
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = wall
    # parabolic inlets and outlets, one boundary id per cell
    for j in range(ny):
        y = (j + 0.5) / ny
        for lo in (1 / 6, 4 / 6):
            s = (y - lo) * 6.0
            if 0 < s < 1:
                u = U * 4 * s * (1 - s)
                g[0, j + 1] = sim.add_boundary("velocity", velocity=(u, 0))
                g[-1, j + 1] = sim.add_boundary("velocity", velocity=(u, 0))
    sim.geometry = g
    sim.set_uniform(1.0, (0.0, 0.0))
    design = g == 0
    obj = adj.dissipation(1.0 / (2.0 * nu * U * U))
    return sim, design, obj, nu


def run(lx, N, U, tau, iterations):
    from lattiflow import optimize as opt

    sim, design, obj, nu = setup(lx, N, U, tau)
    amax = 2.5 / 0.01**2 * nu / N**2
    amin = 2.5 / 100**2 * nu / N**2
    print(f"Lx = {lx}: grid {sim.shape}, Re = U N / nu = {U * N / nu:.2f}, "
          f"alpha_max (lattice) = {amax:.4f}")
    q = lambda it: 0.01 if it < 40 else 0.1   # BP's continuation, final q = 0.1
    res = opt.topology_optimize(sim, obj, design, 1.0 / 3.0, amax, amin, q=q,
                                filter_radius=1.5, iterations=iterations, move=0.2)
    phi = res.objective
    # mass balance and the fluid fraction of the final design
    print(f"Lx = {lx}: phi = {phi:.4f}  (Borrvall-Petersson {PAPER[lx]}, "
          f"rel. diff {(phi - PAPER[lx]) / PAPER[lx]:+.2%}; Alexandersen {ALEX[lx]}, "
          f"{(phi - ALEX[lx]) / ALEX[lx]:+.2%})")
    t = tag(lx)
    np.savez_compressed(os.path.join(HERE, f"double_pipe_{t}.npz"), x_bar=res.x_bar, alpha=res.alpha,
                        design=design, velocity=sim.velocity())
    with open(os.path.join(HERE, f"double_pipe_{t}_history.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["iteration", "phi", "fluid_fraction", "change", "q", "primal_steps", "adjoint_steps"])
        for k, h in enumerate(res.history):
            w.writerow([k, h["J"], h["volume"], h["change"], h["q"], h["steps"], h["adjoint_steps"]])
    with open(os.path.join(HERE, f"double_pipe_{t}.json"), "w") as fh:
        json.dump(dict(lx=lx, N=N, U=U, tau=tau, nu=nu, reynolds=U * N / nu, alpha_max_lattice=amax,
                       phi=phi, fluid_fraction=float(res.x_bar[design].mean()),
                       iterations=len(res.history), paper_bp=PAPER[lx], alexandersen=ALEX[lx]),
                  fh, indent=1)


def plot():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "stix",
                         "xtick.direction": "in", "ytick.direction": "in"})
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("oi", ["#000000", "#FFFFFF"])  # solid black, fluid white
    blue, orange = "#0072B2", "#E69F00"   # Okabe-Ito
    lxs = [lx for lx in (1.0, 1.5) if os.path.exists(os.path.join(HERE, f"double_pipe_{tag(lx)}.npz"))]
    fig, axs = plt.subplots(1, len(lxs) + 1, figsize=(2.6 * (len(lxs) + 1), 2.4),
                            gridspec_kw=dict(width_ratios=[1.0, 1.5][: len(lxs)] + [1.2]))
    for ax, lx, lab in zip(axs, lxs, "ab"):
        d = np.load(os.path.join(HERE, f"double_pipe_{tag(lx)}.npz"))
        meta = json.load(open(os.path.join(HERE, f"double_pipe_{tag(lx)}.json")))
        xb = d["x_bar"][1:-1, 1:-1]
        ax.imshow(xb.T, origin="lower", cmap=cmap, vmin=0, vmax=1, extent=(0, lx, 0, 1))
        u = d["velocity"][:, 1:-1, 1:-1]
        nx, ny = xb.shape
        X, Y = np.meshgrid((np.arange(nx) + 0.5) / ny, (np.arange(ny) + 0.5) / ny, indexing="ij")
        u = np.where(xb[None] > 0.5, u, np.nan)  # streamlines in the fluid only
        ax.streamplot(X.T, Y.T, u[0].T, u[1].T, color=blue, linewidth=0.6, density=0.7, arrowsize=0.5)
        ax.set_title(f"({lab}) $L_x = {lx:g}$:  $\\phi = {meta['phi']:.2f}$", fontsize=9)
        ax.set_xlim(0, lx)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, lx], ["0", f"{lx:g}"])
        ax.set_yticks([0, 1])
    ax = axs[-1]
    for lx, c in zip(lxs, (blue, orange)):
        rows = list(csv.DictReader(open(os.path.join(HERE, f"double_pipe_{tag(lx)}_history.csv"))))
        it = [int(r["iteration"]) for r in rows]
        ax.semilogy(it, [float(r["phi"]) for r in rows], color=c, label=f"$L_x = {lx:g}$")
        ax.axhline(PAPER[lx], color=c, ls="--", lw=0.8)
    ax.set_xlabel("iteration")
    ax.set_ylabel("$\\phi$")
    ax.set_title(f"({'abc'[len(lxs)]}) history (dashed: BP 2003)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "double_pipe.png"), dpi=200)
    print("wrote", os.path.join(HERE, "double_pipe.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lx", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=96, help="cells per unit length")
    ap.add_argument("--u", type=float, default=0.002, help="peak inlet velocity (lattice)")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.plot:
        plot()
    else:
        run(a.lx, a.n, a.u, a.tau, a.iterations)
