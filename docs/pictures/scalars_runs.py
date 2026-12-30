"""Runs two scripts printed on docs/user-guide/scalars.md and draws their results.

    python docs/pictures/scalars_runs.py          # both; needs lattiflow and matplotlib
    python docs/pictures/scalars_runs.py warm     # the warm rod; about a minute on a CPU
    python docs/pictures/scalars_runs.py finer    # salt on finer cells, and the table of the page; about 20 s on a GPU
"""
import pathlib
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "scalars.md").read_text(encoding="utf-8")
INK, GREY = "#1f2933", "#5f6b76"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "text.color": INK, "axes.titlesize": 12, "ytick.color": GREY})


def scripts(section):
    return re.findall(r"```python\n(.*?)```", PAGE[PAGE.index(section):], flags=re.S)


def save(fig, name):
    fig.savefig(HERE / f"scalars_{name}.png", dpi=160, facecolor="white", metadata={"Software": None})


def warm():
    script, given_flux = scripts("## A shape that is warm")[:2]
    rod = re.search(r"rod = .*?\n(?=\n)", script, flags=re.S).group(0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained")
    for a, code, title in zip(ax, (script, script.replace(rod, given_flux)), ("given temperature", "given flux")):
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
    save(fig, "warm")


def finer():
    script = scripts("## Finer cells for the salt alone")[0]
    drawn = {(64, 1): "64 cells for everything", (64, 4): "64 cells, the salt 4 times finer", (256, 1): "256 cells for everything"}
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for cells, finer in ((64, 1), (64, 2), (64, 4), (128, 1), (256, 1)):
        code = script.replace("cells=64", f"cells={cells}").replace("finer=4", f"finer={finer}")
        if finer == 1:
            code = code.replace("finer=True", "finer=False")
        code = code.replace("sim.run(time=12.0)", "start = time.time(); sim.run(time=12.0); sim['S']; wall = time.time() - start")
        names = {"time": time}
        print(f"{cells} cells, the salt {finer} times finer: ", end="", flush=True)
        exec(code, names)
        print(f"    run time {names['wall']:.1f} s")
        if (cells, finer) in drawn:
            a = ax[list(drawn).index((cells, finer))]
            m = a.pcolormesh(names["x"], names["y"], names["S"].T, cmap="viridis", vmin=0, vmax=1, rasterized=True)
            a.set(aspect="equal", xticks=[], yticks=[], title=drawn[cells, finer])
    fig.colorbar(m, ax=ax, label="salinity", ticks=(0, 0.5, 1), shrink=0.85)
    save(fig, "finer")


for draw in (warm, finer):
    if draw.__name__ in (sys.argv[1:] or ("warm", "finer")):
        draw()
