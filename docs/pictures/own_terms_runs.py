"""Runs the scripts printed on docs/user-guide/own-terms.md and draws their results.

    python docs/pictures/own_terms_runs.py      # needs lattiflow and matplotlib; less than a minute on a CPU
"""
import pathlib
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "own-terms.md").read_text(encoding="utf-8")
SCRIPTS = [textwrap.dedent(s) for s in re.findall(r"```python\n( *import lattiflow.*?)```", PAGE, flags=re.S)]
INK, GREY = "#1f2933", "#5f6b76"
BLUE, AMBER, RED, GREEN = "#3b6ea5", "#b7791f", "#c2410c", "#2f7d32"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 12,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False})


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
    fig.savefig(HERE / f"own_terms_{name}.png", dpi=160, facecolor="white", metadata={"Software": None})


def growth():
    n = run(0)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1), layout="constrained", width_ratios=(1.25, 1, 1.12))
    c = np.linspace(0, 1, 101)
    ax[0].plot(c, n["r"] * c * (1 - c), color=GREEN, lw=2.2)
    ax[0].set(xlabel="$c$", ylabel="growth rate", title="your term $r\\,c\\,(1 - c)$", ylim=(0, 0.6))
    x, y = np.meshgrid(*n["sim"].coordinates(), indexing="ij")
    for a, f, t in ((ax[1], n["spot"](x, y), "start"), (ax[2], n["sim"]["c"], "time 4")):
        m = a.pcolormesh(x, y, f, cmap="Greens", vmin=0, vmax=1, rasterized=True)
        a.set(title=t, aspect="equal", xticks=[], yticks=[])
        a.spines[:].set_visible(True)
    fig.colorbar(m, ax=ax[2], label="$c$", ticks=(0, 0.5, 1))
    save(fig, "growth")
    print("smallest value of c in the run:", n["sim"]["c"].min())


def viscosity():
    n = run(1)
    y, u = n["sim"].coordinates()[1], n["sim"]["u"][0].mean(axis=0)
    g = np.linspace(0, 40, 400001)                       # shear rate; the stress nu(g) g is F |y - 1/2|
    stress = n["nu"](g) * g
    fine = np.linspace(0, 0.5, 5001)                     # distance from the middle
    rate = np.interp(n["F"] * fine, stress, g)
    speed = np.concatenate([[0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(fine))])
    exact = np.interp(np.abs(y - 0.5), fine, speed[-1] - speed)
    print(f"channel: largest difference to the exact profile {100 * np.abs(u - exact).max() / exact.max():.2f} % of the largest speed")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    g = np.linspace(0, 20, 201)
    ax[0].plot(g, n["nu"](g), color=BLUE, lw=2.2)
    ax[0].set(xlabel="shear rate", ylabel="viscosity", title="your term", ylim=(0, 0.11), xlim=(0, 20))
    ax[1].plot(speed[-1] - np.interp(np.abs(fine * 2 - 0.5), fine, speed), fine * 2, color=INK, lw=1.2, label="exact")
    ax[1].plot(u[::3], y[::3], "o", color=BLUE, ms=5, label="run")
    ax[1].plot(n["F"] * y * (1 - y) / (2 * n["nu0"]), y, "--", color=GREY, lw=1.5, label="constant viscosity")
    ax[1].set(xlabel="speed", ylabel="$y$", title="speed across the channel", ylim=(0, 1), xlim=(0, None))
    ax[1].legend(frameon=False, loc="center left", bbox_to_anchor=(0.42, 0.5))
    save(fig, "viscosity")


def force():
    n = run(2)
    sim, A, T = n["sim"], n["A"], n["T"]
    y, fine = sim.coordinates()[1], np.linspace(0, 1, 401)
    w = 2 * np.pi / T
    k = np.sqrt(1j * w / n["nu"])

    def exact(y):
        return (A / (1j * w) * (1 - np.cosh(k * (y - 0.5)) / np.cosh(k / 2)) * np.exp(1j * w * sim.time)).real

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    t = np.linspace(0, 1, 201)
    ax[0].axhline(0, color=GREY, lw=0.8)
    ax[0].plot(t, n["push"](t * T)[0], color=INK, lw=1.5)
    worst = 0
    for m, colour in enumerate((BLUE, GREEN, AMBER, RED)):
        if m:
            sim.run(time=T / 12)
        u, phase = sim["u"][0].mean(axis=0), sim.time / T - 10
        worst = max(worst, np.abs(u - exact(y)).max())
        ax[0].plot(phase, n["push"](sim.time)[0], "o", color=colour, ms=8, zorder=3)
        ax[0].annotate(str(m + 1), (phase, n["push"](sim.time)[0]), (9, 1), textcoords="offset points", weight="bold", color=colour)
        ax[1].plot(exact(fine), fine, color=colour, lw=1.4)
        ax[1].plot(u[1::3], y[1::3], "o", color=colour, ms=4)
        ax[1].annotate(str(m + 1), (exact(0.5), 0.5), (5, 0), textcoords="offset points", weight="bold", color=colour, va="center")
    print(f"swinging flow: largest difference to the exact profile {100 * worst / (A / w):.2f} % of the largest speed")
    ax[0].set(xlabel="time in periods", ylabel="push", title="your term", xlim=(-0.02, 1))
    ax[1].set(xlabel="speed", ylabel="$y$", title="speed across the channel", ylim=(0, 1), xlim=(-0.06, None))
    save(fig, "force")


for draw in (growth, viscosity, force):
    draw()
run(3)
