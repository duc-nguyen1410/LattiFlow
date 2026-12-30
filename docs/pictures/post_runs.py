"""Runs the first script printed on docs/user-guide/post-processing.md and draws where each call looks.

    python docs/pictures/post_runs.py      # needs lattiflow and matplotlib; about 20 s on a CPU
"""
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "post-processing.md").read_text(encoding="utf-8")
INK, GREY = "#1f2933", "#5f6b76"
BLUE, AMBER, RED, GREEN = "#3b6ea5", "#b7791f", "#c2410c", "#2f7d32"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 12,
                     "xtick.color": GREY, "ytick.color": GREY})

n = {}
exec(re.search(r"```python\n(.*?)```", PAGE, flags=re.S).group(1), n)
sim, t, v = n["sim"], n["signal"]["time"], n["signal"]["velocity"][:, 1, 0]
up = np.flatnonzero((v[:-1] < 0) & (v[1:] >= 0))
zero = t[up] - v[up] * (t[up + 1] - t[up]) / (v[up + 1] - v[up])            # where the signal crosses zero upwards
print(f"{len(zero) - 1} periods, from {np.diff(zero).min():.4f} to {np.diff(zero).max():.4f} s; {1 / np.diff(zero).mean():.3f} per second")

mm = 1000
fig, ax = plt.subplots(1, 2, figsize=(12, 3.0), layout="constrained", width_ratios=(2.35, 1))
a = ax[0]
x, y = (mm * c for c in sim.coordinates())
a.pcolormesh(x, y, n["vorticity"].T, cmap=LinearSegmentedColormap.from_list("both", [BLUE, "white", RED]), vmin=-60, vmax=60,
             shading="nearest", rasterized=True)
a.add_patch(plt.Circle((8, 6.1), 1, fc="#d8dde3", ec=INK, lw=1.2))
label = dict(family="DejaVu Sans Mono", weight="bold", fontsize=9.5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
px, py = 17, 6
a.plot(px, py, "o", mfc="white", mec=INK, mew=2, ms=8, zorder=5)
a.annotate("P: run_probes", (px, py), (12.8, 1.2), color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=1.2), **label)
(x0, y0), (x1, y1) = (mm * np.array(c) for c in n["box"])
a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=GREEN, lw=2))
a.text(x0, y1 + 0.35, "mean(region=box)", color=GREEN, **label)
a.axvline(20, color=AMBER, lw=2.2)
a.text(20.4, 10.9, "flux_through(0, 0.02)", color=AMBER, **label)
a.plot(mm * n["x"], mm * n["y"], "x", color=INK, ms=9, mew=2.4, zorder=5)
a.annotate("max", (mm * n["x"], mm * n["y"]), (4.0, 2.0), color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=1.2), **label)
a.annotate("", (4.4, 9.6), (1.0, 9.6), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8))
a.text(1.0, 10.3, "5 cm/s", color=INK)
a.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)", title="vorticity, and where each call looks")
b = ax[1]
part = t >= t[-1] - 0.5
b.axhline(0, color=GREY, lw=0.8)
b.plot(t[part], v[part], color=BLUE, lw=2)
first, second = zero[-2:]
top = 1.22 * v.max()
b.annotate("", (first, top), (second, top), arrowprops=dict(arrowstyle="<|-|>", color=RED, lw=1.6, shrinkA=0, shrinkB=0))
b.text((first + second) / 2, 1.06 * top, f"{second - first:.3f} s", ha="center", va="bottom", color=RED)
for c in (first, second):
    b.plot([c, c], [0, top], color=RED, lw=0.9)
b.set(xlabel="time (s)", ylabel="velocity across the flow (m/s)", title="the signal at P", ylim=(-1.25 * v.max(), 1.6 * v.max()), xlim=(t[-1] - 0.5, t[-1]))
b.spines[["top", "right"]].set_visible(False)
fig.savefig(HERE / "post_rod.png", dpi=160, facecolor="white", metadata={"Software": None})
