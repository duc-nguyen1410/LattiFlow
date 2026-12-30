"""Runs the script of the falling leaf printed on docs/user-guide/bodies.md, also with twice the cells, and draws the result.

    python docs/pictures/bodies_runs.py      # needs lattiflow and matplotlib; about three minutes on a GPU
"""
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "bodies.md").read_text(encoding="utf-8")
SCRIPT = re.search(r"```python\n(import lattiflow.*?)```", PAGE[PAGE.index("## Bodies that fall"):], flags=re.S).group(1)
INK, GREY, BLUE, AMBER = "#1f2933", "#5f6b76", "#3b6ea5", "#b7791f"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 12,
                     "xtick.color": GREY, "ytick.color": GREY})

fig, (ax, curve) = plt.subplots(1, 2, figsize=(10, 4.7), width_ratios=(1, 1.7), layout="constrained")
for cells, colour in ((64, GREY), (32, AMBER)):
    names = {}
    exec(SCRIPT.replace("cells=32", f"cells={cells}"), names)
    curve.plot(names["h"]["time"], names["h"]["angle"], color=colour, lw=2.2, ls="-" if cells == 32 else (0, (4, 2)), label=f"{cells} cells per length")
curve.set(xlabel="time", ylabel="angle of the leaf (rad)", xlim=(0, 7))
curve.spines[["top", "right"]].set_visible(False)
curve.legend(frameon=False, loc="lower center")

sim, h, leaf = names["sim"], names["h"], names["leaf"]                   # the run of the page
x, y = sim.coordinates()
u, v = sim.velocity()
spin = np.gradient(v, x, axis=0) - np.gradient(u, y, axis=1)
ax.pcolormesh(x, y, spin.T, cmap="RdBu_r", vmin=-6, vmax=6, alpha=0.75, rasterized=True)
centre = leaf.mean(axis=0)
for k in np.linspace(0, len(h["time"]) - 1, 18).astype(int):
    c, s = np.cos(h["angle"][k]), np.sin(h["angle"][k])
    ax.add_patch(plt.Polygon((leaf - centre) @ [[c, s], [-s, c]] + centre + h["displacement"][k], fc=AMBER if k == len(h["time"]) - 1 else "none", ec=INK, lw=1.1))
ax.set(xlim=(0.2, 3.4), ylim=(1.9, 8.0), aspect="equal", xticks=[], yticks=[])
fig.savefig(HERE / "bodies_leaf.png", dpi=160, facecolor="white", metadata={"Software": None})
