"""Sound speed c = sqrt(gamma r T) at two temperatures
(docs/compressible/design.md, section 4.1).

    python sound_speed.py          # run (a few seconds) and plot
    python sound_speed.py --plot   # redraw sound_speed.png from the CSV files

A small isentropic Gaussian bump, rho = 1 + 1e-3 exp(-(x - x0)^2 / 32),
T = T0 rho^(gamma - 1), fluid at rest, on a periodic line of 400 cells
(grid 400 x 1). It splits into two pulses. The centroid of rho - 1 right of
x0 is tracked from t = 40 to t = 160 and a line is fitted; its slope is the
measured sound speed. theta = T0 / cs^2 = 0.3 and 0.8, gamma = 1.4,
mu = 1e-3, sigma = 0.5.
"""
import argparse
import csv

import numpy as np

from common import HERE, FIG, OI, style
from hybrid import Hybrid, CS2

NX, X0, G = 400, 200, 1.4
TIMES = list(range(40, 161, 20))
THETAS = (0.3, 0.8)


def run():
    xs = np.arange(NX) + 0.5
    rows, profiles = [], []
    for th in THETAS:
        rho = (1 + 1e-3 * np.exp(-(xs - X0) ** 2 / 32))[:, None]
        T0 = th * CS2
        sim = Hybrid(rho, 0 * rho, 0 * rho, T0 * rho ** (G - 1), gamma=G, mu=1e-3, sigma=0.5)
        pos = []
        for t in TIMES:
            sim.run(t - sim.time)
            d = sim.rho[X0:, 0] - 1
            pos.append((d * xs[X0:]).sum() / d.sum())
        c = np.polyfit(TIMES, pos, 1)[0]
        exact = np.sqrt(G * T0)
        rows.append((th, G, exact, c, c / exact - 1))
        print(f"theta {th}: c = {c:.6f}, sqrt(gamma r T) = {exact:.6f}, error {c / exact - 1:+.2e}")
        profiles.append((th, sim.time, sim.rho[:, 0] - 1))
    with open(HERE / "sound_speed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta", "gamma", "c_exact", "c_measured", "rel_error"])
        w.writerows(rows)
    with open(HERE / "sound_speed_profiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x"] + [f"drho_theta{th}_t{t}" for th, t, _ in profiles])
        for i in range(NX):
            w.writerow([xs[i]] + [p[2][i] for p in profiles])


def plot():
    plt = style()
    rows = list(csv.DictReader(open(HERE / "sound_speed.csv")))
    prof = list(csv.reader(open(HERE / "sound_speed_profiles.csv")))
    head, data = prof[0], np.array(prof[1:], dtype=float)
    t = int(head[1].rsplit("_t", 1)[1])
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for k, (r, col) in enumerate(zip(rows, (OI["blue"], OI["vermillion"]))):
        ax.plot(data[:, 0], 1e3 * data[:, k + 1], color=col, lw=1.0,
                label=f"$\\theta$ = {r['theta']}")
        c = float(r["c_exact"])
        for s in (-1, 1):
            ax.axvline(X0 + s * c * t, color=col, lw=0.6, ls="--")
    ax.set_xlabel("$x$ (cells)")
    ax.set_ylabel(r"$10^3(\rho - 1)$")
    ax.set_title(f"t = {t}: dashed lines at $x_0 \\pm \\sqrt{{\\gamma r T}}\\,t$", fontsize=8)
    ax.legend(loc="center")
    fig.tight_layout()
    fig.savefig(FIG / "sound_speed.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true", help="only redraw the figure")
    if not ap.parse_args().plot:
        run()
    plot()
