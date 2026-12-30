"""Runs examples/melting_ice.py in fresh water and with two amounts of salt: temperature and salinity at the end, and the ice that melted.

    python docs/pictures/melting_ice_runs.py      # needs lattiflow and matplotlib; some minutes on a GPU
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
EXAMPLE = (HERE.parents[1] / "examples" / "melting_ice.py").read_text(encoding="utf-8").split("try:\n    import matplotlib")[0]
INK, GREY, BLUE, AMBER, GREEN = "#1f2933", "#5f6b76", "#3b6ea5", "#b7791f", "#2f855a"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 14,
                     "xtick.color": GREY, "ytick.color": GREY})


def run(salinity):
    """The names of the example after a run with this salinity, without its own picture."""
    sys.argv = ["melting_ice.py", "--device", "gpu", "--cells", "96", "--salinity", salinity]
    names = {"__name__": "__main__"}
    exec(EXAMPLE, names)
    return names


runs = {R: run(R) for R in ("0", "0.5", "2")}
fig, axes = plt.subplots(2, 3, figsize=(11, 4.7), layout="constrained")
for column, (R, n) in enumerate(runs.items()):
    sim = n["sim"]
    x, y = sim.coordinates()
    water = sim.liquid_fraction()
    fields = [(axes[0, column], "T", "RdYlBu_r")] + ([(axes[1, column], "S", "viridis")] if R != "0" else [])
    for ax, name, colours in fields:
        image = ax.pcolormesh(x, y, np.where(water > 0.5, sim[name], np.nan).T, cmap=colours, vmin=0, vmax=1, rasterized=True)
        ax.contour(x, y, water.T, [0.5], colors=INK, linewidths=1.6)
        ax.set(aspect="equal", xticks=[], yticks=[])
        if R == "2":
            fig.colorbar(image, ax=axes[int(name == "S")], label="temperature" if name == "T" else "salinity", ticks=(0, 0.5, 1), shrink=0.8)
    axes[0, column].set_title("fresh water, R = 0" if R == "0" else f"salty water, R = {R}")

ax = axes[1, 0]
for (R, n), colour in zip(runs.items(), (BLUE, GREEN, AMBER)):
    share = np.array([s[2].mean() for s in n["snaps"]])
    ax.plot([s[0] for s in n["snaps"]], 100 * (share - share[0]) / (1 - share[0]), color=colour, lw=2.2, label=f"R = {R}")
ax.set(xlabel="time in H / U", ylabel="melted ice in %", xlim=(0, 60), ylim=(0, 20))
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(HERE / "melting_ice_salt.png", dpi=150, facecolor="white", metadata={"Software": None})
