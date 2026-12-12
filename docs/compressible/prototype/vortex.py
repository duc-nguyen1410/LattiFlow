"""Isentropic vortex advected at Ma = 0.5 for one period
(docs/compressible/design.md, section 4.3).

    python vortex.py          # run (about 2 minutes) and plot
    python vortex.py --plot   # redraw vortex.png from the CSV files

Periodic n x n grid, free stream U = Ma c along x, theta = 0.5, gamma = 1.4.
Vortex of radius R = 0.06 n with swirl strength eps = 0.3 c:
    u = U - eps (y/R) exp(-r^2/2R^2),  v = eps (x/R) exp(-r^2/2R^2),
    T = T0 - (gamma-1) eps^2 / (2 gamma) exp(-r^2/R^2),  rho = (T/T0)^(1/(gamma-1)).
It is an exact steady solution of the Euler equations in the moving frame. After
one period (n / U steps) it should be back where it started. Error: rms of the
velocity error divided by the rms of the initial velocity perturbation.
mu = 1e-4, Pr = 0.71, sigma = 0.5, correction term upwind.
Largest signal speed (|u| + c) = 0.72 cells per step.
"""
import argparse
import csv

import numpy as np

from common import HERE, FIG, OI, style
from hybrid import Hybrid, CS2

G, MA, THETA, EPS_C = 1.4, 0.5, 0.5, 0.3
NS = (50, 100, 200)


def initial(n, Ma=MA, theta=THETA):
    T0 = theta * CS2
    c0 = np.sqrt(G * T0)
    U, R, e = Ma * c0, 0.06 * n, EPS_C * c0
    x = np.arange(n)[:, None] + 0.5 - n / 2
    y = np.arange(n)[None, :] + 0.5 - n / 2
    r2 = (x * x + y * y) / R**2
    ux = U - e * (y / R) * np.exp(-r2 / 2)
    uy = e * (x / R) * np.exp(-r2 / 2)
    T = T0 - (G - 1) * e * e / (2 * G) * np.exp(-r2)
    return (T / T0) ** (1 / (G - 1)), ux, uy, T, U


def vortex(n, sigma=0.5, Ma=MA, theta=THETA):
    rho, ux, uy, T, U = initial(n, Ma, theta)
    sim = Hybrid(rho, ux, uy, T, gamma=G, mu=1e-4, sigma=sigma)
    steps = int(round(n / U))
    sim.run(steps)
    # exact solution: the initial field shifted by U * steps (Fourier shift, periodic)
    k = np.fft.fftfreq(n)[:, None]
    ph = np.exp(-2j * np.pi * k * (U * steps - n))
    sh = lambda a: np.real(np.fft.ifft(np.fft.fft(a, axis=0) * ph, axis=0))
    err = np.sqrt(((sim.ux - sh(ux)) ** 2 + (sim.uy - sh(uy)) ** 2).mean())
    ref = np.sqrt(((ux - U) ** 2 + uy ** 2).mean())
    return err / ref, sim, (sh(uy), sh(rho * T)), steps


def run():
    rows = []
    for n in NS:
        e, sim, ex, steps = vortex(n)
        rows.append((n, steps, e, int(sim.finite())))
        print(f"n = {n}: {steps} steps, velocity error {e:.3e}")
        if n == 100:
            j = n // 2
            with open(HERE / "vortex_profiles.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["x", "uy", "uy_exact", "p", "p_exact"])
                for i in range(n):
                    w.writerow([i + 0.5, sim.uy[i, j], ex[0][i, j], sim.p[i, j], ex[1][i, j]])
    with open(HERE / "vortex.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "steps", "velocity_rel_error", "finite"])
        w.writerows(rows)


def plot():
    plt = style()
    d = np.loadtxt(HERE / "vortex_profiles.csv", delimiter=",", skiprows=1)
    c = np.loadtxt(HERE / "vortex.csv", delimiter=",", skiprows=1)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3))
    for ax, k, name in ((axes[0], 1, r"$v$"), (axes[1], 3, r"$p$")):
        ax.plot(d[:, 0], d[:, k + 1], color=OI["black"], lw=0.9, label="exact")
        ax.plot(d[:, 0], d[:, k], "o", ms=1.8, color=OI["blue"], label="hybrid")
        ax.set_xlabel("$x$ (cells), $y$ = centre")
        ax.set_title(name + ", n = 100, after one period", fontsize=8)
    axes[0].legend(fontsize=7)
    ax = axes[2]
    ax.loglog(c[:, 0], c[:, 2], "o-", color=OI["blue"], ms=3, label="hybrid")
    ax.loglog(c[:, 0], c[0, 2] * (c[:, 0] / c[0, 0]) ** -2, "--", color=OI["black"], lw=0.7,
              label="slope $-2$")
    ax.set_xlabel("$n$ (cells across)")
    ax.set_title("velocity error", fontsize=8)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "vortex.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="only redraw the figure")
    if not ap.parse_args().plot:
        run()
    plot()
