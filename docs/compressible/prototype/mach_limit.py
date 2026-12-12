"""Mach limit: the largest Mach number at which a perturbed uniform flow stays
stable (docs/compressible/design.md, section 4.4).

    python mach_limit.py          # run (10-15 minutes) and plot
    python mach_limit.py --plot   # redraw mach_limit.png from mach_limit.csv

Uniform flow at Mach Ma along x (0 deg) or along the lattice diagonal (45 deg),
on a periodic 32 x 32 grid, plus random noise of amplitude 1e-3 in rho, u and
T (the same seed every run). gamma = 1.4, tau - 1/2 = 0.005 (high Reynolds
number). The temperature is set by the acoustic CFL number
CFL = (|u| + c) dt/dx = (1 + Ma) c, the largest signal speed in cells per step.
A run is stable if it is finite after 3000 steps and the noise has not grown
(rms of u - U less than 10 times its initial value).

Scanned: sigma in {0, 0.5, 0.9}, correction term upwind or centred,
CFL in {0.5, 0.8}, Ma from 0.25 to 3.0.
"""
import argparse
import csv

import numpy as np

from common import HERE, FIG, OI, style
from hybrid import Hybrid, CS2

N, STEPS, G = 32, 3000, 1.4
MACHS = np.round(np.arange(0.25, 3.01, 0.25), 2)


def stable(Ma, cfl, sigma, upwind, angle):
    c0 = cfl / (1 + Ma)
    T0 = c0 * c0 / G
    U = Ma * c0
    rng = np.random.default_rng(1)
    noise = lambda: 1e-3 * rng.standard_normal((N, N))
    cx, cy = (1.0, 0.0) if angle == 0 else (np.sqrt(0.5), np.sqrt(0.5))
    rho = 1 + noise()
    ux, uy = U * cx + c0 * noise(), U * cy + c0 * noise()
    T = T0 * (1 + noise())
    sim = Hybrid(rho, ux, uy, T, mu=0.005 * T0, sigma=sigma, upwind_psi=upwind)
    rms0 = np.sqrt(((ux - U * cx) ** 2 + (uy - U * cy) ** 2).mean())
    for k in range(STEPS):
        sim.step()
        if k % 100 == 99:
            if not sim.finite():
                return False
            rms = np.sqrt(((sim.ux - U * cx) ** 2 + (sim.uy - U * cy) ** 2).mean())
            if rms > 10 * rms0:
                return False
    return True


def run():
    rows = []
    for angle in (0, 45):
        for cfl in (0.5, 0.8):
            for sigma in (0.0, 0.5, 0.9):
                for upwind in (True, False):
                    ma_max = 0.0
                    for Ma in MACHS:  # scan up; stop at the first unstable Ma
                        if not stable(Ma, cfl, sigma, upwind, angle):
                            break
                        ma_max = Ma
                    rows.append((angle, cfl, sigma, int(upwind), ma_max))
                    print(rows[-1], flush=True)
    with open(HERE / "mach_limit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["angle_deg", "cfl", "sigma", "upwind_psi", "ma_max_stable"])
        w.writerows(rows)


def plot():
    plt = style()
    rows = list(csv.DictReader(open(HERE / "mach_limit.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    colours = {0.0: OI["blue"], 0.5: OI["orange"], 0.9: OI["vermillion"]}
    for ax, angle in zip(axes, ("0", "45")):
        for k, cfl in enumerate(("0.5", "0.8")):
            for sigma, col in colours.items():
                for up, mk in (("1", "o"), ("0", "s")):
                    r = [x for x in rows if x["angle_deg"] == angle and x["cfl"] == cfl
                         and float(x["sigma"]) == sigma and x["upwind_psi"] == up]
                    if not r:
                        continue
                    xpos = k + (0.25 * (sigma / 0.5 - 0.9)) + (0.06 if up == "0" else -0.06)
                    ax.plot(xpos, float(r[0]["ma_max_stable"]), mk, color=col, mfc="none" if up == "0" else col,
                            label=(f"$\\sigma$ = {sigma}, " + ("upwind" if up == "1" else "centred") + " $\\psi$")
                            if (angle == "0" and cfl == "0.5") else None)
        ax.set_xticks([0, 1], ["CFL 0.5", "CFL 0.8"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(f"flow at {angle}$^\\circ$")
        ax.axhline(1.5, color=OI["black"], lw=0.6, ls="--")
    axes[0].set_ylabel("largest stable Ma")
    axes[0].legend(fontsize=6.5, loc="upper left", ncol=1)
    fig.tight_layout()
    fig.savefig(FIG / "mach_limit.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="only redraw the figure")
    if not ap.parse_args().plot:
        run()
    plot()
