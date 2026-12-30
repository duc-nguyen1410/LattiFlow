"""Runs the script of the warm rod printed on docs/user-guide/scalars.md and draws its result.

    python docs/pictures/scalars_runs.py      # needs lattiflow and matplotlib; about a minute on a CPU
"""
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "scalars.md").read_text(encoding="utf-8")
SECTION = PAGE[PAGE.index("## A shape that is warm"):]
SCRIPT, GIVEN_FLUX = re.findall(r"```python\n(.*?)```", SECTION, flags=re.S)[:2]
INK, GREY = "#1f2933", "#5f6b76"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "text.color": INK, "axes.titlesize": 12, "ytick.color": GREY})

rod = re.search(r"rod = .*?\n(?=\n)", SCRIPT, flags=re.S).group(0)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained")
for a, code, title in zip(ax, (SCRIPT, SCRIPT.replace(rod, GIVEN_FLUX)), ("given temperature", "given flux")):
    names = {}
    exec(code, names)
    sim = names["sim"]
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    T, r = sim["T"], np.hypot(x, y)
    beside = (r > 0.5) & (r < 0.5 + 1 / 16)
    print(f"{title}: beside the rod {T[beside & (x < -0.45)].mean():.2f} at the front, {T[beside & (x > 0.45)].mean():.2f} at the back")
    m = a.pcolormesh(x, y, np.where(r > 0.5, T, np.nan), cmap="RdYlBu_r", vmin=0, vmax=1.6, rasterized=True)
    a.add_patch(plt.Circle((0, 0), 0.5, fc="white", ec=INK, lw=1.4))
    a.set(xlim=(-1.5, 4.5), ylim=(-1.6, 1.6), aspect="equal", xticks=[], yticks=[], title=title)
fig.colorbar(m, ax=ax, label="temperature", ticks=(0, 0.5, 1, 1.5), shrink=0.85)
fig.savefig(HERE / "scalars_warm.png", dpi=160, facecolor="white", metadata={"Software": None})
