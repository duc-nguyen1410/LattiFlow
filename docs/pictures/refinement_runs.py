"""Runs the script "Small cells where a scalar changes quickly" of docs/user-guide/grid-refinement.md, also on other grids: the
table of the page and its picture.

    python docs/pictures/refinement_runs.py      # needs lattiflow and matplotlib; 45 s on an NVIDIA RTX 2000 Ada
"""
import pathlib
import re
from time import perf_counter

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
REGULAR = {RULE: "", FIXED: ")"}
GRIDS = {
    "without scalars=": {RULE: "sim.set_adaptive_refinement(max_level=2)\n"},
    "64 everywhere": REGULAR,
    "64 everywhere, finer=4": {**REGULAR, SCHEME: 'scheme="weno5", finer=4)'},
    "128 everywhere, finer=2": {**REGULAR, "cells=64": "cells=128", SCHEME: 'scheme="weno5", finer=2)'},
    "blocks from 64 to 128, finer=2": {RULE: RULE.replace("2, s", "1, s"), SCHEME: 'scheme="weno5", finer=2)'},
    "blocks from 64 to 256": {},
    "256 everywhere": {**REGULAR, "cells=64": "cells=256"},
}
frames, took = {}, {}
for name, changes in GRIDS.items():
    code = SCRIPT
    for old, new in changes.items():
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    code = code.replace("    sunk =", "    frames.append((time, S, sim.blocks))\n    sunk =")
    code = code.replace("for time in", "start = now()\nfor time in") + "took = now() - start\n"
    print(name, flush=True)
    names = {"frames": frames.setdefault(name, []), "now": perf_counter}
    exec(code, names)
    took[name] = names["took"]


def coarse(name):
    """The salinity at the end as means over 64 x 128 cells."""
    S = frames[name][-1][1]
    k = S.shape[0] // 64
    return S.reshape(64, k, 128, k).mean(axis=(1, 3))


print("\ncells per unit length             salt sunk   off by    time")
for name in GRIDS:
    S, off = coarse(name), coarse(name) - coarse("256 everywhere")
    print(f"{name:32s}  {100 * S[:, :64].sum() / S.sum():6.1f} %  {(off**2).mean()**0.5:7.3f}  {took[name]:5.1f} s")

fig, ax = plt.subplots(1, 4, figsize=(10, 4.55), layout="constrained")
shown = [*frames["blocks from 64 to 256"], frames["without scalars="][-1]]
for a, (time, S, blocks) in zip(ax, shown):
    m = a.imshow(S.T, origin="lower", extent=(0, 1, 0, 2), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    for level, corner, size in blocks:
        a.add_patch(Rectangle(corner, size, size, fill=False, lw=0.7, ec="white", alpha=0.75))
    a.set(xlim=(0, 1), ylim=(0, 2), xticks=[], yticks=[], title=f"time {time:g}")
ax[-1].set_title("without scalars=")
fig.colorbar(m, ax=ax, label="salinity", ticks=(0, 0.5, 1), shrink=0.7)
fig.savefig(HERE / "refinement_salt.png", dpi=160, facecolor="white", metadata={"Software": None})
