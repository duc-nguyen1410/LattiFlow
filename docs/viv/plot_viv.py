"""Figure of the VIV sweep (docs/viv/viv.png) from viv_sweep.csv and viv_traces.csv.

Run from anywhere:  python docs/viv/plot_viv.py
The data come from examples/viv_cylinder.py (1 DOF, zeta = 0, D = 20, U = 0.08).
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "viv_sweep.csv", encoding="utf-8")))
tr = np.genfromtxt(HERE / "viv_traces.csv", delimiter=",", names=True)

CASES = [("150", r"Re 150, $m^*=8/\pi$", "#0072B2", "o"),
         ("100", r"Re 100, $m^*=10$", "#D55E00", "s")]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
for re_, label, c, m in CASES:
    r = [x for x in rows if x["re"] == re_]
    u = np.array([float(x["ustar"]) for x in r])
    ax[0].plot(u, [float(x["A_over_D"]) for x in r], m + "-", color=c, mfc="none", label="LattiFlow, " + label)
    lit = [(float(x["ustar"]), float(x["lit_A_over_D"])) for x in r if x["lit_A_over_D"]]
    if lit:
        ax[0].plot(*zip(*lit), m, color=c, ms=7, alpha=0.6, label="literature, " + label)
    ax[1].plot(u, [float(x["f_over_fn"]) for x in r], m + "-", color=c, mfc="none")
ax[0].set_ylim(0, 0.8)
ax[0].set(xlabel=r"$U^* = U/(f_n D)$", ylabel=r"$A/D$", title="(a) amplitude")
ax[0].legend(fontsize=7, frameon=False, loc="upper right", ncol=2)
ax[1].axhline(1, color="0.5", lw=0.8, ls="--")
ax[1].set(xlabel=r"$U^*$", ylabel=r"$f/f_n$", title="(b) frequency (lock-in: $f \\approx f_n$)")
for name, lab, c in (("u4", r"$U^*=4$ (locked in)", "#0072B2"),
                     ("u8", r"$U^*=8$ (outside)", "#009E73")):
    ax[2].plot(tr["t_" + name], tr["y_over_D_" + name], color=c, lw=0.8, label=lab)
ax[2].set_ylim(-0.75, 0.9)
ax[2].set(xlabel=r"$tU/D$", ylabel=r"$y/D$", title="(c) Re 150: cross-flow motion")
ax[2].legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
for a in ax:
    a.tick_params(direction="in")
fig.savefig(HERE / "viv.png", dpi=150)
print("wrote", HERE / "viv.png")
