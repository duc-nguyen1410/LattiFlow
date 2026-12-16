"""Diffusion of a Gaussian pulse: error against the exact solution, and its order.

    python docs/scalar_porous/diffusion_gaussian.py          # run (about 30 s on the CPU), write CSV + PNG
    python docs/scalar_porous/diffusion_gaussian.py --plot   # plot only, from diffusion_gaussian.csv

Fluid at rest, periodic N x N box (D2Q5) or N^3 box (D3Q7), one scalar with
diffusivity D = cs2 (tau_s - 1/2). Initial pulse C = 1 + A exp(-r^2 / (2 s0^2)),
s0 = N / 16. The exact solution of dC/dt = D lap C is
    C = 1 + A (s0^2 / s^2)^(d/2) exp(-r^2 / (2 s^2)),   s^2 = s0^2 + 2 D t
(periodic images added). Run to t = s0^2 / D (the width grows by sqrt 3).
Diffusive scaling: tau_s is fixed, so D is fixed in lattice units and the
number of steps grows like N^2. Error = ||C - C_exact||_2 / ||C_exact - 1||_2.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "diffusion_gaussian.csv")
PNG = os.path.join(HERE, "diffusion_gaussian.png")
TAUS = [0.55, 0.6, 0.5 + 1 / np.sqrt(12), 1.0, 1.5]
NS_2D = [16, 32, 64, 128]
NS_3D = [16, 32, 64]
TAU_SWEEP = [0.52, 0.55, 0.6, 0.65, 0.7, 0.75, 0.5 + 1 / np.sqrt(12), 0.85, 0.9, 1.0, 1.2, 1.5, 2.0]


def exact(shape, A, s0, D, t):
    d = len(shape)
    s2 = s0**2 + 2 * D * t
    out = np.ones(shape)
    grids = np.indices(shape)
    for img in np.ndindex(*(3,) * d):  # the pulse and its periodic images
        r2 = sum((g - n / 2 + (k - 1) * n) ** 2 for g, n, k in zip(grids, shape, img))
        out += A * (s0**2 / s2) ** (d / 2) * np.exp(-r2 / (2 * s2))
    return out


def run(N, tau_s, dim):
    import lattiflow as lf
    cs2 = 1 / 3 if dim == 2 else 1 / 4
    D = cs2 * (tau_s - 0.5)
    shape = (N,) * dim
    s0, A = N / 16, 1.0
    steps = int(round(s0**2 / D))
    sim = lf.Solver(shape, tau=0.8, device="cpu")          # fluid at rest
    sim.add_scalar(D)
    sim.set_scalar(exact(shape, A, s0, D, 0.0))
    sim.run(steps)
    ce = exact(shape, A, s0, D, steps)
    return np.linalg.norm(sim.scalar() - ce) / np.linalg.norm(ce - 1)


def compute():
    import lattiflow as lf
    lf.initialize(num_threads=8)
    rows = []
    for tau_s in TAUS:
        for N in NS_2D:
            rows.append(("D2Q5", tau_s, N, run(N, tau_s, 2)))
            print(f"D2Q5 tau_s = {tau_s:.4f} N = {N:4d}: error {rows[-1][3]:.3e}")
    for N in NS_3D:
        rows.append(("D3Q7", 1.0, N, run(N, 1.0, 3)))
        print(f"D3Q7 tau_s = 1.0000 N = {N:4d}: error {rows[-1][3]:.3e}")
    for tau_s in TAU_SWEEP:
        rows.append(("D2Q5 sweep", tau_s, 64, run(64, tau_s, 2)))
        print(f"D2Q5 N = 64 tau_s = {tau_s:.4f}: error {rows[-1][3]:.3e}")
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lattice", "tau_s", "N", "error"])
        w.writerows(rows)


def order(Ns, errs):
    return np.polyfit(np.log(Ns), np.log(errs), 1)[0]


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(CSV)))
    colours = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    print("observed order (fit over all N):")
    for k, tau_s in enumerate(TAUS):
        r = [x for x in rows if x["lattice"] == "D2Q5" and abs(float(x["tau_s"]) - tau_s) < 1e-9]
        Ns, e = np.array([int(x["N"]) for x in r]), np.array([float(x["error"]) for x in r])
        p = order(Ns, e)
        print(f"  D2Q5 tau_s = {tau_s:.4f}: {p:.2f}")
        ax[0].loglog(Ns, e, "o-", color=colours[k], mfc="none",
                     label=f"D2Q5, τ_s = {tau_s:.3f} (order {p:.2f})")
    r = [x for x in rows if x["lattice"] == "D3Q7"]
    Ns, e = np.array([int(x["N"]) for x in r]), np.array([float(x["error"]) for x in r])
    p = order(Ns, e)
    print(f"  D3Q7 tau_s = 1.0000: {p:.2f}")
    ax[0].loglog(Ns, e, "s--", color="#000000", mfc="none", label=f"D3Q7, τ_s = 1 (order {p:.2f})")
    ax[0].loglog(NS_2D, 0.5 * np.array(NS_2D, float) ** -2, ":", color="grey", label="slope −2")
    ax[0].set_xlabel("N (cells per side)")
    ax[0].set_ylabel("relative L2 error")
    ax[0].set_title("(a) convergence, diffusive scaling")
    ax[0].legend(fontsize=7.5)
    r = [x for x in rows if x["lattice"] == "D2Q5 sweep"]
    t, e = np.array([float(x["tau_s"]) for x in r]), np.array([float(x["error"]) for x in r])
    ax[1].semilogy(t, e, "o-", color="#0072B2", mfc="none")
    ax[1].axvline(1.0, color="#D55E00", ls="--",
                  label="τ_s = 1: h = h_eq after collision, D Δt/Δx² = 1/6")
    ax[1].set_xlabel("τ_s")
    ax[1].set_ylabel("relative L2 error")
    ax[1].set_title("(b) D2Q5, N = 64: error against τ_s")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PNG, dpi=120)
    print(f"saved {PNG}")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        compute()
    plot()
