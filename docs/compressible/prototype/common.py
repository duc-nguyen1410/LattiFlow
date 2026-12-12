"""Shared helpers for the prototype scripts: paths, colours, plot style."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
# Okabe-Ito colours
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "xtick.direction": "in",
                         "ytick.direction": "in", "axes.linewidth": 0.7,
                         "legend.frameon": False, "savefig.dpi": 200})
    return plt
