"""Poiseuille flow driven by a body force (Guo forcing), half-way bounce-back walls
(docs/lbm-guide.md §9.2, Figure 2).

    python docs/lbm/poiseuille.py           # run (about 1 min on a GPU or CPU)
    python docs/lbm/poiseuille.py --plot    # redraw poiseuille.png from poiseuille.csv

Channel of H fluid cells between two wall rows (D2Q9, grid 2 x (H + 2),
periodic in x). The walls lie half-way, at y = 0.5 and y = H + 0.5 in cell
coordinates; the exact profile is

    u(y) = G / (2 nu) (y - 1/2) (H + 1/2 - y),     u_max = G H^2 / (8 nu).

For BGK the steady lattice solution is this parabola plus a uniform slip

    u_s / u_max = (16 Lambda - 3) / (3 H^2),       Lambda = (tau - 1/2)^2,

so the error is second order in 1/H for every tau and vanishes to round-off at
tau = 1/2 + sqrt(3)/4 (Lambda = 3/16). The script runs tau = 0.6, 0.8,
1/2 + sqrt(3)/4, 1.0, 1.5 at H = 8, 16, 32, 64 and prints the measured error
max |u - u_exact| / u_max next to the formula. u_max = 0.01 in every run.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
MAGIC = 0.5 + math.sqrt(3) / 4
TAUS = (0.6, 0.8, MAGIC, 1.0, 1.5)


def channel(H, tau, device="auto", umax=0.01):
    import lattiflow
    sim = lattiflow.Solver((2, H + 2), tau=tau, device=device)
    wall = sim.add_boundary("wall")
    ids = sim.geometry
    ids[:, 0] = ids[:, -1] = wall
    sim.geometry = ids
    nu = sim.viscosity
    G = 8 * nu * umax / H ** 2
    y = np.arange(H + 2, dtype=float)
    exact = G / (2 * nu) * (y - 0.5) * (H + 0.5 - y)
    exact[0] = exact[-1] = 0.0
    # Start from the exact profile: only the slip error has to decay.
    sim.set_fields(1.0, np.stack([np.tile(exact, (2, 1)), np.zeros((2, H + 2))]))
    sim.body_force = (G, 0.0)
    steps = int(math.ceil(4 * H * H / nu))
    sim.run(steps)
    u = sim.velocity()[0, 0, 1:-1]
    err = np.abs(u - exact[1:-1]).max() / umax
    # convergence check: the change over the last H^2 / nu steps
    sim.run(int(math.ceil(H * H / nu)))
    change = np.abs(sim.velocity()[0, 0, 1:-1] - u).max() / umax
    return err, change, steps, sim.device


def main(device):
    rows = []
    print(f"{'tau':>7s} {'H':>4s} {'steps':>8s} {'error':>10s} {'formula':>10s} {'last change':>12s}")
    for tau in TAUS:
        lam = (tau - 0.5) ** 2
        for H in (8, 16, 32, 64):
            err, change, steps, dev = channel(H, tau, device)
            formula = abs(16 * lam - 3) / (3 * H * H)
            print(f"{tau:7.4f} {H:4d} {steps:8d} {err:10.3e} {formula:10.3e} {change:12.1e}")
            rows.append([tau, H, steps, err, formula])
    print(f"device: {dev}")
    with open(HERE / "poiseuille.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["tau", "H", "steps", "error", "formula"])
        wr.writerows(rows)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(HERE / "poiseuille.csv")))
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    cols = [OI["blue"], OI["orange"], OI["green"], OI["vermillion"], OI["purple"]]
    marks = ["o", "s", "D", "^", "v"]
    for tau, col, mk in zip(TAUS, cols, marks):
        r = [x for x in rows if abs(float(x["tau"]) - tau) < 1e-9]
        H = np.array([float(x["H"]) for x in r])
        e = np.maximum([float(x["error"]) for x in r], 1e-16)
        lab = r"$\tau = 1/2 + \sqrt{3}/4$" if abs(tau - MAGIC) < 1e-9 else rf"$\tau = {tau:g}$"
        ax.loglog(H, e, mk, mfc="none", color=col, ms=7, mew=1.5, label=lab)
        if abs(tau - MAGIC) > 1e-9:
            ax.loglog(H, [float(x["formula"]) for x in r], color=col, lw=1)
    ax.set_xlabel("H (fluid cells across the channel)")
    ax.set_ylabel(r"max $|u - u_{exact}|\,/\,u_{max}$")
    ax.set_title("Poiseuille, BGK + Guo, half-way bounce-back\nsymbols: Lattiflow; lines: $(16\\Lambda - 3)/(3H^2)$",
                 fontsize=10)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    fig.tight_layout()
    fig.savefig(HERE / "poiseuille.png", dpi=150)
    print(f"wrote {HERE / 'poiseuille.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSV file")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if not args.plot:
        main(args.device)
    plot()
