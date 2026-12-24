"""Profiles of langmuir_turbulence.py next to the Oceananigans reference (CSV files in this folder).

    python docs/langmuir/langmuir_compare.py lattiflow_waves.csv lattiflow_nowaves.csv langmuir_turbulence.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here, tau, N2 = Path(__file__).resolve().parent, 3.72e-5, 1.936e-5
read = lambda path: np.genfromtxt(path, delimiter=",", names=True)
fig, axes = plt.subplots(1, 4, figsize=(11, 4), sharey=True, constrained_layout=True)
panels = (("u", tau**0.5, "mean u / u*"), ("v", tau**0.5, "mean v / u*"),
          ("ww", tau, "<w'w'> / u*²"), ("b", N2, "mean b / N² (m)"))
for name, path, color in (("waves", sys.argv[1], "#0072B2"), ("nowaves", sys.argv[2], "#D55E00")):
    ref, lat = read(here / f"langmuir_oceananigans_{name}.csv"), read(path)
    label = "waves" if name == "waves" else "no waves"
    for ax, (key, unit, title) in zip(axes, panels):
        ax.plot(ref[key] / unit, ref["z"], color=color, lw=1.5, label=f"Oceananigans, {label}")
        ax.plot(lat[key] / unit, lat["z"], "o", ms=3, mfc="none", color=color, label=f"Lattiflow, {label}")
        ax.set_xlabel(title)
        on_ref = np.interp(ref["z"], lat["z"], lat[key])
        rms = np.sqrt(np.mean((on_ref - ref[key])**2)) / np.ptp(ref[key])
        print(f"{label:9s} {title:18s} peak {np.abs(lat[key]).max() / unit:8.3f}, Oceananigans "
              f"{np.abs(ref[key]).max() / unit:8.3f}; r.m.s. difference {100 * rms:.1f} % of its range")
axes[0].set_ylabel("z (m)")
axes[0].legend(fontsize=7, loc="lower right")
fig.savefig(sys.argv[3], dpi=150)
