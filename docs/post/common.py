"""Shared helpers of the post-processing checks (docs/post-guide.md).

Okabe-Ito colours, a plain plot style, the device choice and a pass/fail
printer. Every check script in docs/post imports this module.
"""
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "red": "#D55E00", "purple": "#CC79A7"}
FAILED = []


def device():
    """The GPU if this build has one, else the CPU (override: LATTIFLOW_DEVICE)."""
    import lattiflow
    d = os.environ.get("LATTIFLOW_DEVICE")
    if d:
        return d
    return "gpu" if lattiflow.gpu_available() else "cpu"


def check(ok, text):
    """Print one check line; remember failures for the exit code."""
    print(("  PASS  " if ok else "  FAIL  ") + text)
    if not ok:
        FAILED.append(text)


def done():
    """Exit with status 1 if any check failed."""
    if FAILED:
        print(f"{len(FAILED)} check(s) FAILED")
        raise SystemExit(1)
    print("all checks passed")


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def order(h, e):
    """Observed orders log(e_i / e_{i+1}) / log(h_i / h_{i+1})."""
    h, e = np.asarray(h, float), np.asarray(e, float)
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
