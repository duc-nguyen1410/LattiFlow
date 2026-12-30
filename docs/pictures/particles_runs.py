"""Runs the scripts printed on docs/user-guide/particles.md and draws their results.

    python docs/pictures/particles_runs.py      # needs lattiflow and matplotlib; about a minute on a CPU
"""
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "particles.md").read_text(encoding="utf-8")
SCRIPTS = re.findall(r"```python\n(import lattiflow.*?)```", PAGE, flags=re.S)
INK, GREY, BLUE, AMBER, RED = "#1f2933", "#5f6b76", "#3b6ea5", "#b7791f", "#c2410c"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 12,
                     "xtick.color": GREY, "ytick.color": GREY})


def run(k, **changes):
    """Runs script k of the page and returns its variables; changes: text -> other text."""
    code = SCRIPTS[k]
    for old, new in changes.items():
        assert old in code, old
        code = code.replace(old, new)
    names = {}
    exec(code, names)
    return names


def save(fig, name):
    fig.savefig(HERE / f"particles_{name}.png", dpi=160, facecolor="white", metadata={"Software": None})


def dye():
    n = run(0, **{"\nsim.run(time=10.0)\n": "\n"})
    fig, ax = plt.subplots(1, 4, figsize=(10, 2.75), layout="constrained")
    for a, t in zip(ax, (0, 2, 5, 10)):
        if t:
            n["sim"].run(time=20.0 + t - n["sim"].time)
        a.plot(*n["dye"].positions().T, color=RED, lw=1.3)
        a.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[], title="start" if t == 0 else f"after {t}")
    ax[0].annotate("", (0.94, 0.94), (0.56, 0.94), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
    ax[0].text(0.75, 0.86, "the lid moves", ha="center", fontsize=9)
    save(fig, "dye")


def sand():
    def law(d):                                          # drag of Schiller and Naumann, quartz in water
        stokes, w = 1.65 * 9.81 * d**2 / 18e-6, 1e-4
        for _ in range(200):
            w = (w + stokes / (1 + 0.15 * (w * d / 1e-6) ** 0.687)) / 2
        return w

    size = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.25]) * 1e-3
    speed = np.array([run(1, **{"d, rho = 1e-4": f"d, rho = {d}", "time=2.0": "time=1.0"})["speed"] for d in size])
    print("sand: largest difference to the law", f"{100 * np.abs(speed / [law(d) for d in size] - 1).max():.2f} %")
    fine = np.linspace(0, 0.25e-3, 101)
    fig, ax = plt.subplots(figsize=(6.4, 3.3), layout="constrained")
    ax.plot(1e3 * fine, 1e3 * 1.65 * 9.81 * fine**2 / 18e-6, "--", color=GREY, lw=1.5, label="formula of Stokes")
    ax.plot(1e3 * fine, [1e3 * law(d) for d in fine], color=BLUE, lw=2, label="with the corrected drag")
    ax.plot(1e3 * size, 1e3 * speed, "o", color=AMBER, ms=7, label="runs")
    ax.set(xlabel="diameter of the grain (mm)", ylabel="speed (mm/s)", xlim=(0, 0.26), ylim=(0, 58))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "sand")


for draw in (dye, sand):
    draw()
