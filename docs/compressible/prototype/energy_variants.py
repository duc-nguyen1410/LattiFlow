"""Which energy variable? Entropy against conservative total energy
(docs/compressible/design.md, section 4.5).

    python energy_variants.py          # run (about 1 minute) and plot
    python energy_variants.py --plot   # redraw energy_variants.png from the CSV files

Three versions of the energy equation, with the same LBM part:
  entropy    s = ln T/(gamma-1) - ln rho, non-conservative, MUSCL + upwind, RK2
  total      E = rho (T/(gamma-1) + u^2/2), conservative FV: MUSCL faces,
             Rusanov flux with speed gamma |u|, RK2
  lbm_total  E, conservative, convective flux rho u H carried by the
             post-collision populations (Zhao et al. 2020), centred link value
Tests:
  1. Sod at N = 200, 400, 800 (as sod.py): L1 errors and the temperature error
     on the plateau between the contact and the shock.
  2. Stability of a perturbed uniform flow in 1D (64 x 1) and 2D (32 x 32), at
     Ma = 0 and 0.5, CFL 0.8, sigma = 0.5, tau - 1/2 = 0.005, 1500 steps.
"""
import argparse
import csv

import numpy as np

from common import HERE, FIG, OI, style
from hybrid import Hybrid
from riemann import exact_riemann
from sod import A, G, LEFT, RIGHT, T_END

VARIANTS = ("entropy", "total", "lbm_total")


def sod(N, energy):
    x = (np.arange(2 * N) + 0.5) / N
    inside = (x > 0.5) & (x < 1.5)
    rho = np.where(inside, LEFT[0], RIGHT[0])[:, None]
    p = np.where(inside, LEFT[2], RIGHT[2])[:, None]
    sim = Hybrid(rho, 0 * rho, 0 * rho, A * A * p / rho, gamma=G, mu=2e-3, sigma=0.5, energy=energy)
    n = int(round(T_END * N / A))
    for _ in range(n):
        sim.step()
        if not sim.finite():
            return None
    sel = (x >= 1.0) & (x < 2.0)
    xi = (x[sel] - 1.5) / (n * A / N)
    ex = exact_riemann(LEFT, RIGHT, G, xi)
    num = (sim.rho[sel, 0], sim.ux[sel, 0] / A, sim.p[sel, 0] / A**2)
    L1 = [np.mean(np.abs(a - b)) for a, b in zip(num, ex)]
    plat = (xi > 1.077) & (xi < 1.602)
    Terr = (num[2] / num[0])[plat].mean() / (ex[2] / ex[0])[plat].mean() - 1
    return L1, Terr, x[sel] - 1.0, num[2] / num[0], ex[2] / ex[0]


def noise(Ma, nx, ny, energy, steps=1500):
    c0 = 0.8 / (1 + Ma)
    T0 = c0 * c0 / G
    rng = np.random.default_rng(1)
    nz = lambda: 1e-3 * rng.standard_normal((nx, ny))
    sim = Hybrid(1 + nz(), Ma * c0 + c0 * nz(), c0 * nz(), T0 * (1 + nz()), gamma=G,
                 mu=0.005 * T0, sigma=0.5, energy=energy)
    for k in range(steps):
        sim.step()
        if not sim.finite():
            return k
    return -1  # stable


def run():
    rows, prof = [], {}
    for energy in VARIANTS:
        for N in (200, 400, 800):
            r = sod(N, energy)
            if r is None:
                rows.append(("sod", energy, N, "", "", "", "", "blow-up"))
                continue
            rows.append(("sod", energy, N, *r[0], r[1], "ok"))
            if N == 400:
                prof[energy] = r[2:]
            print(rows[-1], flush=True)
        for nx, ny in ((64, 1), (32, 32)):
            for Ma in (0.0, 0.5):
                k = noise(Ma, nx, ny, energy)
                rows.append(("noise", energy, f"{nx}x{ny}", Ma, "", "", "",
                             "stable" if k < 0 else f"blow-up at step {k}"))
                print(rows[-1], flush=True)
    with open(HERE / "energy_variants.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "energy", "grid", "L1_rho_or_Ma", "L1_u", "L1_p", "plateau_T_rel_err", "result"])
        w.writerows(rows)
    with open(HERE / "energy_variants_T.csv", "w", newline="") as f:
        w = csv.writer(f)
        names = [e for e in VARIANTS if e in prof]
        w.writerow(["x", "T_exact"] + [f"T_{e}" for e in names])
        x, _, Tex = prof[names[0]]
        for k in range(len(x)):
            w.writerow([x[k], Tex[k]] + [prof[e][1][k] for e in names])


def plot():
    plt = style()
    with open(HERE / "energy_variants_T.csv") as f:
        head = f.readline().strip().split(",")
    d = np.loadtxt(HERE / "energy_variants_T.csv", delimiter=",", skiprows=1)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    cols = {"T_entropy": OI["vermillion"], "T_total": OI["blue"], "T_lbm_total": OI["green"]}
    for ax, xlim in zip(axes, ((0, 1), (0.6, 0.9))):
        ax.plot(d[:, 0], d[:, 1], color=OI["black"], lw=0.9, label="exact")
        for k, name in enumerate(head[2:], start=2):
            ax.plot(d[:, 0], d[:, k], "o", ms=1.6, color=cols[name], label=name[2:])
        ax.set_xlim(*xlim)
        ax.set_xlabel("$x$")
    axes[0].set_ylabel("$T = p/\\rho$")
    axes[1].set_ylim(0.9, 1.4)
    axes[1].set_title("contact and shock (zoom)", fontsize=8)
    axes[0].set_title("Sod, N = 400", fontsize=8)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "energy_variants.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="only redraw the figure")
    if not ap.parse_args().plot:
        run()
    plot()
