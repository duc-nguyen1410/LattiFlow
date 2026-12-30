"""Runs the script "Small cells where a scalar changes quickly" of docs/user-guide/grid-refinement.md, also on other grids: the
table of the page and its picture.

    python docs/pictures/refinement_runs.py      # needs lattiflow and matplotlib; some minutes, best on a GPU
"""
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "grid-refinement.md").read_text(encoding="utf-8")
SCRIPT = re.findall(r"```python\n(.*?)```", PAGE[PAGE.index("### Small cells where a scalar"):], flags=re.S)[1]
INK, GREY = "#1f2933", "#5f6b76"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 12, "ytick.color": GREY})

RULE, FIXED, SCHEME = 'sim.set_adaptive_refinement(max_level=2, scalars={"S": 0.1})\n', "refine=[])  ", 'scheme="weno5")'
GRIDS = {
    'scalars={"S": 0.1}': {},
    "without scalars=": {RULE: "sim.set_adaptive_refinement(max_level=2)\n"},
    "max_level=1 and finer=2": {RULE: RULE.replace("2, s", "1, s"), SCHEME: 'scheme="weno5", finer=2)'},
    "64 cells everywhere": {RULE: "", FIXED: ")"},
    "256 cells everywhere": {RULE: "", FIXED: ")", "cells=64": "cells=256"},
}
frames = {}
for name, changes in GRIDS.items():
    code = SCRIPT
    for old, new in changes.items():
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    code = code.replace("    sunk =", "    frames.append((time, S, sim.blocks))\n    sunk =")
    print(name, flush=True)
    exec(code, {"frames": frames.setdefault(name, [])})

fig, ax = plt.subplots(1, 4, figsize=(10, 4.55), layout="constrained")
shown = [*frames['scalars={"S": 0.1}'], frames["without scalars="][-1]]
for a, (time, S, blocks) in zip(ax, shown):
    m = a.imshow(S.T, origin="lower", extent=(0, 1, 0, 2), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    for level, corner, size in blocks:
        a.add_patch(Rectangle(corner, size, size, fill=False, lw=0.7, ec="white", alpha=0.75))
    a.set(xlim=(0, 1), ylim=(0, 2), xticks=[], yticks=[], title=f"time {time:g}")
ax[-1].set_title("without scalars=")
fig.colorbar(m, ax=ax, label="salinity", ticks=(0, 0.5, 1), shrink=0.7)
fig.savefig(HERE / "refinement_salt.png", dpi=160, facecolor="white", metadata={"Software": None})
