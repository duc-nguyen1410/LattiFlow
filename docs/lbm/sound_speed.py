"""Speed of sound: a density pulse splits into two waves moving at cs = 1/sqrt(3)
(docs/lbm-guide.md §9.3, Figure 3).

    python docs/lbm/sound_speed.py           # run (a few seconds)
    python docs/lbm/sound_speed.py --plot    # redraw sound_speed.png from sound_speed.csv

A Gaussian density bump rho = 1 + A exp(-(x - x0)^2 / (2 s^2)), A = 1e-3,
s = 4 cells, fluid at rest, on a periodic line of 600 cells (grid 600 x 1 or
600 x 1 x 1). Linear acoustics says it splits into two pulses of half the
height moving at +-cs. The centroid of (rho - 1) right of x0 is tracked
between t = 60 and t = 240 and a straight line is fitted: its slope is the
measured sound speed. tau = 0.6 (light damping).
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
NX, X0, AMP, SIG, TAU = 600, 300, 1e-3, 4.0, 0.6
TIMES = list(range(60, 241, 20))


def pulse(lattice, device):
    import lattiflow
    shape = (NX, 1) if lattice == "D2Q9" else (NX, 1, 1)
    sim = lattiflow.Solver(shape, lattice=lattice, tau=TAU, device=device)
    x = np.arange(NX, dtype=float)
    rho = 1 + AMP * np.exp(-((x - X0) ** 2) / (2 * SIG ** 2))
    D = len(shape)
    sim.set_fields(rho.reshape(shape), np.zeros((D,) + shape))
    pos, profiles = [], {0: rho - 1}
    for t in TIMES:
        sim.run(t - sim.time_step)
        d = sim.density().reshape(NX) - 1
        right = x > X0
        pos.append((d[right] * x[right]).sum() / d[right].sum())
        if t in (60, 140, 240):
            profiles[t] = d
    c = np.polyfit(TIMES, pos, 1)[0]
    return c, profiles


def main(device):
    cs = 1 / math.sqrt(3)
    rows, prof_rows = [], []
    print(f"exact cs = 1/sqrt(3) = {cs:.6f}")
    for lattice in ("D2Q9", "D3Q19", "D3Q27"):
        c, profiles = pulse(lattice, device)
        print(f"{lattice:6s} measured c = {c:.6f}   c / cs - 1 = {c / cs - 1:+.1e}")
        rows.append([lattice, c, c / cs - 1])
        if lattice == "D2Q9":
            for t, d in profiles.items():
                prof_rows += [[t, i, v] for i, v in enumerate(d)]
    with open(HERE / "sound_speed.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["lattice", "c_measured", "rel_error"])
        wr.writerows(rows)
    with open(HERE / "sound_speed_profiles.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t", "x", "rho_minus_1"])
        wr.writerows(prof_rows)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prof = list(csv.DictReader(open(HERE / "sound_speed_profiles.csv")))
    c_meas = float(next(r for r in csv.DictReader(open(HERE / "sound_speed.csv")))["c_measured"])
    cs = 1 / math.sqrt(3)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cols = {0: OI["black"], 60: OI["blue"], 140: OI["orange"], 240: OI["vermillion"]}
    for t, col in cols.items():
        r = [x for x in prof if int(x["t"]) == t]
        ax.plot([int(x["x"]) for x in r], [float(x["rho_minus_1"]) * 1e3 for x in r], color=col,
                lw=1.4, label=f"t = {t}")
        if t:
            for s in (-1, 1):
                ax.axvline(X0 + s * cs * t, color=col, ls=":", lw=1)
    ax.set_xlim(100, 500)
    ax.set_xlabel("x (cells)")
    ax.set_ylabel(r"$(\rho - 1)\times 10^3$")
    ax.set_title(rf"D2Q9 pulse; dotted: $x_0 \pm c_s t$; measured $c$ = {c_meas:.4f}, $c_s$ = {cs:.4f}",
                 fontsize=10)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(HERE / "sound_speed.png", dpi=150)
    print(f"wrote {HERE / 'sound_speed.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSV files")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if not args.plot:
        main(args.device)
    plot()
