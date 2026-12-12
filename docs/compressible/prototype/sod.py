"""Sod shock tube against the exact Riemann solution
(docs/compressible/design.md, section 4.2).

    python sod.py          # run (about 20 seconds) and plot
    python sod.py --plot   # redraw sod.png from the CSV files

Sod (1978): (rho, u, p) = (1, 0, 1) left, (0.125, 0, 0.1) right, gamma = 1.4,
compared at t = 0.2. The line is periodic (grid 2N x 1 for a length of 2), so
it holds two mirror-image tubes; the tube with its diaphragm at x = 1.5 is
compared on [1, 2). N cells per unit length, N = 200, 400, 800.

Units: velocity scale a = dt/dx in physical units, a = 0.4, so theta = 0.48 in
the left state and the largest signal speed (|u| + c) is 0.9 cells per step.
Lattice viscosity mu = 2e-3 (tau - 1/2 = 0.004 on the left), Pr = 0.71,
sigma = 0.5, correction term upwind. No shock sensor, no filter.
"""
import argparse
import csv

import numpy as np

from common import HERE, FIG, OI, style
from hybrid import Hybrid
from riemann import exact_riemann

G, A, T_END = 1.4, 0.4, 0.2
LEFT, RIGHT = (1.0, 0.0, 1.0), (0.125, 0.0, 0.1)
NS = (200, 400, 800)


def sod(N, sigma=0.5, mu=2e-3):
    x = (np.arange(2 * N) + 0.5) / N
    inside = (x > 0.5) & (x < 1.5)
    rho = np.where(inside, LEFT[0], RIGHT[0])[:, None]
    p = np.where(inside, LEFT[2], RIGHT[2])[:, None]
    sim = Hybrid(rho, 0 * rho, 0 * rho, A * A * p / rho, gamma=G, mu=mu, sigma=sigma)
    n = int(round(T_END * N / A))
    sim.run(n)
    sel = (x >= 1.0) & (x < 2.0)
    xi = (x[sel] - 1.5) / (n * A / N)
    ex = exact_riemann(LEFT, RIGHT, G, xi)
    num = (sim.rho[sel, 0], sim.ux[sel, 0] / A, sim.p[sel, 0] / A**2)
    return x[sel] - 1.0, num, ex, sim.finite()


def run():
    rows = []
    for N in NS:
        x, num, ex, ok = sod(N)
        L1 = [np.mean(np.abs(a - b)) for a, b in zip(num, ex)]
        # plateau between contact and shock: exact rho = 0.26557, T = p/rho = 1.1378
        xi = (x + 1.0 - 1.5) / T_END
        plat = (xi > 0.927 + 0.15) & (xi < 1.752 - 0.15)
        rho2 = num[0][plat].mean()
        T2 = (num[2][plat] / num[0][plat]).mean()
        Tex = (ex[2][plat] / ex[0][plat]).mean()
        rows.append((N, *L1, rho2 / ex[0][plat].mean() - 1, T2 / Tex - 1, int(ok)))
        print(f"N = {N}: L1 rho {L1[0]:.2e}, u {L1[1]:.2e}, p {L1[2]:.2e}; "
              f"plateau rho error {rows[-1][4]:+.2e}, T error {rows[-1][5]:+.2e}")
        if N == 400:
            with open(HERE / "sod_profiles.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["x", "rho", "u", "p", "rho_exact", "u_exact", "p_exact"])
                for k in range(len(x)):
                    w.writerow([x[k]] + [a[k] for a in num] + [b[k] for b in ex])
    with open(HERE / "sod.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "L1_rho", "L1_u", "L1_p", "plateau_rho_rel_err", "plateau_T_rel_err", "finite"])
        w.writerows(rows)


def plot():
    plt = style()
    d = np.loadtxt(HERE / "sod_profiles.csv", delimiter=",", skiprows=1)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3))
    for k, (ax, name) in enumerate(zip(axes, (r"$\rho$", r"$u$", r"$p$"))):
        ax.plot(d[:, 0], d[:, 4 + k], color=OI["black"], lw=0.9, label="exact")
        ax.plot(d[:, 0], d[:, 1 + k], "o", ms=1.6, color=OI["vermillion"], label="hybrid, N = 400")
        ax.set_xlabel("$x$")
        ax.set_title(name)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "sod.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="only redraw the figure")
    if not ap.parse_args().plot:
        run()
    plot()
