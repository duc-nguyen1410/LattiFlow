"""Poiseuille channel: wall error of BGK, TRT, MRT and HRR against tau.

    python docs/collision/poiseuille.py          # run, write poiseuille.csv and poiseuille.png
    python docs/collision/poiseuille.py --plot   # plot only, from poiseuille.csv

D2Q9 channel of H = 16 fluid cells between half-way bounce-back walls
(wall planes half-way between the wall and the first fluid cell), driven by a
body force G = 1e-6, periodic in x, run on the CPU to steady state
(6 H^2 / nu steps). Error = max |u - u_exact| / u_max with the parabola
u_exact = G / (2 nu) y (H - y), u_max = G H^2 / (8 nu). The dashed lines are the prediction
|16 Lambda - 3| / (3 H^2) (Lambda = (tau - 1/2)^2 for BGK; (tau - 1/2) / 2 for HRR,
whose regularization sets the odd non-equilibrium part to zero, i.e. tau_- = 1).
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "poiseuille.csv")
H, G = 16, 1e-6
TAUS = [0.51, 0.55, 0.6, 0.7, 0.8, 0.9, 0.5 + 3 ** 0.5 / 4, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
MODELS = [("BGK", "bgk", 3 / 16), ("TRT, Λ = 3/16", "trt", 3 / 16),
          ("TRT, Λ = 1/4", "trt", 1 / 4), ("MRT, Λ = 3/16", "mrt", 3 / 16),
          ("HRR, σ = 0.995", "hrr", 3 / 16)]


def error(collision, lam, tau, length=6):
    import lattiflow as lf
    s = lf.Solver((2, H + 2), tau=tau, device="cpu", collision=collision, trt_lambda=lam)
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.body_force = (G, 0.0)
    nu = s.viscosity
    s.run(int(length * H * H / nu))  # length viscous times H^2 / nu
    y = np.arange(1, H + 1) - 0.5
    exact = G / (2 * nu) * y * (H - y)
    umax = G * H * H / (8 * nu)  # centre-line velocity of the exact parabola
    return np.abs(s.velocity()[0][0, 1:H + 1] - exact).max() / umax


def predicted(collision, lam, tau):
    if collision == "hrr":
        lam = (tau - 0.5) / 2
    if collision == "bgk":
        lam = (tau - 0.5) ** 2
    return abs(16 * lam - 3) / (3 * H * H)


def run():
    import lattiflow as lf
    lf.initialize(num_threads=1)         # 36 cells: one CPU thread is fastest
    with open(CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["collision", "lambda", "tau", "error", "predicted"])
        for label, collision, lam in MODELS:
            for tau in TAUS:
                e = error(collision, lam, tau)
                w.writerow([label, lam, f"{tau:.6f}", f"{e:.4e}", f"{predicted(collision, lam, tau):.4e}"])
                print(f"{label:16s} tau = {tau:.3f}  error = {e:.3e}", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style = {"BGK": ("#000000", "o"), "TRT, Λ = 3/16": ("#E69F00", "s"),
             "TRT, Λ = 1/4": ("#0072B2", "^"), "MRT, Λ = 3/16": ("#009E73", "x"),
             "HRR, σ = 0.995": ("#CC79A7", "D")}
    floor = 1e-14  # zero prediction drawn at the bottom of the axes
    for label, _, _ in MODELS:
        r = [x for x in rows if x["collision"] == label]
        tau = np.array([float(x["tau"]) for x in r])
        err = np.maximum([float(x["error"]) for x in r], floor)
        pred = np.array([float(x["predicted"]) for x in r])
        c, m = style[label]
        ax.semilogy(tau, err, m, color=c, mfc="none", label=label)
        if pred.max() > 0:
            t = np.linspace(0.505, 3.0, 400)
            lam = ((t - 0.5) ** 2 if label == "BGK" else (t - 0.5) / 2 if label.startswith("HRR")
                   else np.full_like(t, float(r[0]["lambda"])))
            ax.semilogy(t, np.maximum(abs(16 * lam - 3) / (3 * H * H), floor), "--", color=c, lw=0.8)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"max $|u - u_{exact}|\,/\,u_{max}$")
    ax.set_title(f"Poiseuille channel, D2Q9, H = {H}, half-way bounce-back")
    ax.set_ylim(1e-14, 1)
    ax.legend(loc="center right", frameon=False)
    ax.text(0.02, 0.93, "dashed: |16Λ − 3| / (3H²)", transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "poiseuille.png"), dpi=150)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
