"""Runs the scripts printed on docs/user-guide/ice.md and draws their results.

    python docs/pictures/ice_runs.py [ball | blocks | lake | heaviest | sea]      # needs lattiflow and matplotlib; a minute or two each on a GPU
"""
import math
import pathlib
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "ice.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"```python\n(.*?)```", PAGE, flags=re.S)
BALL, LAKE, COLD, SALT, SALTY_ICE, ADAPTIVE, SEA = BLOCKS
INK, GREY, BLUE, AMBER, RED = "#1f2933", "#5f6b76", "#3b6ea5", "#b7791f", "#c2410c"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 12,
                     "xtick.color": GREY, "ytick.color": GREY})


def run(code, **changes):
    """Runs a script and returns its variables; changes: text -> other text."""
    for old, new in changes.items():
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    names = {}
    exec(code, names)
    return names


def save(fig, name):
    fig.savefig(HERE / f"ice_{name}.png", dpi=160, facecolor="white", metadata={"Software": None})


def salty(code):
    """The script of the ball with the lines for salt water."""
    fresh = re.search(r"sim\.add_ice\(.*\n", code).group(0)
    after = re.search(r"sim\.set_scalar\(.*\n", code).group(0)
    return code.replace(fresh, SALTY_ICE).replace(after, after + SALT)


def ball():
    fig, ax = plt.subplots(2, 3, figsize=(9.2, 5.9), layout="constrained")
    for row, code, field, cmap, label in (("fresh water", BALL, "T", "RdYlBu_r", "temperature"), ("salt water", salty(BALL), "S", "viridis", "salinity")):
        axes = ax[int(field == "S")]
        n = run(code, **{"for _ in range(4)": "for _ in range(0)"})
        sim = n["sim"]
        for a, t in zip(axes, (5, 10, 15)):
            sim.run(time=t - sim.time)
            water = sim.liquid_fraction()
            print(f"{field}: at time {t} {100 * (1 - water).sum() / n['start']:.1f} % of the ice is left")
            m = a.pcolormesh(*sim.coordinates(), np.where(water > 0.5, sim[field], np.nan).T, cmap=cmap, vmin=0, vmax=1, rasterized=True)
            a.contour(*sim.coordinates(), water.T, [0.5], colors=INK, linewidths=1.2)
            a.set(aspect="equal", xticks=[], yticks=[], title=f"time {t}" if field == "T" else "")
        axes[0].set_ylabel(row)
        fig.colorbar(m, ax=axes, label=label, ticks=(0, 0.5, 1))
    save(fig, "ball")


def blocks():
    grid = re.search(r"sim = lf\.Simulation\(.*?\)\n(?=sim\.set)", BALL, flags=re.S).group(0)
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 3.2), layout="constrained")
    n = run(salty(BALL).replace(grid, ADAPTIVE), **{"for _ in range(4)": "for _ in range(0)"})
    sim = n["sim"]
    for a, t in zip(ax, (0.1, 5, 10)):
        sim.run(time=t - sim.time)
        water = sim.liquid_fraction()
        print(f"adaptive, salt water: at time {t} {100 * (1 - water).sum() / n['start']:.1f} % of the ice is left, {sim.num_cells} cells")
        m = a.pcolormesh(*sim.coordinates(), np.where(water > 0.5, sim["S"], np.nan).T, cmap="viridis", vmin=0, vmax=1, rasterized=True)
        a.contour(*sim.coordinates(), water.T, [0.5], colors=INK, linewidths=1.2)
        for level, corner, size in sim.blocks:
            a.add_patch(Rectangle(corner, size, size, fill=False, lw=0.8, ec="0.65"))
        a.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], title=f"time {t:g}")
    fig.colorbar(m, ax=ax, label="salinity", ticks=(0, 0.5, 1))
    save(fig, "blocks")


def lake():
    k, c, latent, kappa = 4.0, 0.45, 80.0, 1.32e-7

    def exact(cold, seconds):                            # Neumann's solution, water at the melting point
        lo, hi = 1e-6, 2.0
        for _ in range(60):
            x = (lo + hi) / 2
            lo, hi = (x, hi) if math.sqrt(math.pi) * x * math.exp(x * x) * math.erf(x) < c * cold / latent else (lo, x)
        return 2 * x * np.sqrt(k / c * kappa * seconds)

    fig, ax = plt.subplots(figsize=(6.4, 3.3), layout="constrained")
    fine, worst = np.linspace(0, 24, 200), 0
    for cold, colour in ((20, BLUE), (10, AMBER), (5, RED)):
        sim = run(LAKE, **{"hours, air = 12, -10.0": f"hours, air = 2, -{cold}.0", "0.15), ref_length=0.15, cells=60": "0.20), ref_length=0.20, cells=80",
                           "0.15 *": "0.20 *"})["sim"]
        hours, ice = [2], [0.2 * (1 - sim.liquid_fraction()).mean()]
        while hours[-1] < 24:
            sim.run(time=7200.0)
            hours.append(hours[-1] + 2)
            ice.append(0.2 * (1 - sim.liquid_fraction()).mean())
        off = np.array(ice) - exact(cold, 3600.0 * np.array(hours))
        worst = max(worst, np.abs(off).max())
        print(f"-{cold} deg C: ice minus exact solution {1e3 * off.min():.2f} to {1e3 * off.max():.2f} mm, after 12 hours {100 * ice[5]:.2f} cm, exact {100 * exact(cold, 43200.0):.2f}")
        ax.plot(fine, 100 * exact(cold, 3600 * fine), color=colour, lw=2)
        ax.plot(hours, 100 * np.array(ice), "o", color=colour, ms=5, clip_on=False, zorder=5)
        ax.text(24.6, 100 * exact(cold, 86400.0), f"−{cold} °C", color=colour, va="center", weight="bold")
    print(f"largest difference {1e3 * worst:.2f} mm, cells of {200 / 80} mm")
    ax.set(xlabel="hours", ylabel="thickness of the ice (cm)", xlim=(0, 24), ylim=(0, 16), xticks=range(0, 25, 4))
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "lake")


def heaviest():
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 3.5), layout="constrained")
    for a, water, what in zip(ax, (4, 6, 10), ("cold water rises", "it rises and sinks", "it sinks")):
        n = run(COLD, **{"water = 0.08, 10.0": f"water = 0.08, {water}.0"})
        sim = n["sim"]
        x, y = (100 * c for c in sim.coordinates())
        u, wet = sim.velocity(), sim.liquid_fraction()
        print(f"water of {water} deg C: {100 * n['left']:.1f} % of the ice is left, fastest {1e3 * np.hypot(*u).max():.2f} mm/s")
        m = a.pcolormesh(x, y, np.where(wet > 0.5, sim["T"], np.nan).T, cmap="RdYlBu_r", vmin=0, vmax=10, rasterized=True)
        a.contour(x, y, wet.T, [0.5], colors=GREY, linewidths=1.0)
        if water > 4:
            a.contour(x, y, np.where(wet > 0.5, sim["T"], 0).T, [4], colors=INK, linewidths=1.4)
        some = slice(3, None, 7)
        u = 1e3 * u[:, some, some]                       # mm/s; no arrows where the water is nearly at rest
        a.quiver(x[some], y[some], *np.where(np.hypot(*u) > 0.08, u, np.nan).transpose(0, 2, 1), color=INK, scale=11, width=0.0075, alpha=0.8)
        a.set(aspect="equal", xticks=[], yticks=[])
        a.set_title(f"water of {water} °C: {what}", fontsize=11.5)
    fig.colorbar(m, ax=ax, label="temperature (°C)", ticks=(0, 2, 4, 6, 8, 10), shrink=0.86)
    save(fig, "heaviest")


def sea():
    fig, ax = plt.subplots(2, 3, figsize=(9.2, 4.5), layout="constrained", sharex=True, sharey="row", height_ratios=(1, 2.7))
    sim = run(SEA, **{"for _ in range(4)": "for _ in range(0)"})["sim"]
    for (above, a), minutes in zip(ax.T, (2, 5, 20)):
        sim.run(time=60 * minutes - sim.time)
        x, y = (100 * c for c in sim.coordinates())
        rate = 86.4e6 * sim.melting_rate("y+")
        print(f"flat ice: at {minutes} min {rate.mean():.2f} mm per day, along the ice {rate.min():.1f} to {rate.max():.1f}, water {sim['T'].min():.2f} to {sim['T'].max():.2f} deg C")
        above.plot(x, rate, color=RED, lw=2.2)
        above.axhline(rate.mean(), color=GREY, lw=1, ls=(0, (4, 3)))
        above.set(title=f"after {minutes} minutes", ylim=(0, 24), yticks=(0, 10, 20))
        above.spines[["top", "right"]].set_visible(False)
        m = a.pcolormesh(x, y, sim["T"].T, cmap="RdYlBu_r", vmin=-1.7, vmax=-0.98, rasterized=True)
        a.plot(x, 0 * x + 10, color=INK, lw=3, clip_on=False)
        a.set(xlim=(0, 10), ylim=(0, 10), xticks=(0, 5, 10), yticks=(0, 5, 10), xlabel="cm")
    ax[0, 0].set_ylabel("melting\n(mm per day)")
    ax[1, 0].set_ylabel("cm")
    fig.colorbar(m, ax=ax[1], label="temperature (°C)", ticks=(-1.6, -1.3, -1.0))
    save(fig, "sea")


for draw in (ball, blocks, lake, heaviest, sea):
    if draw.__name__ in (sys.argv[1:] or ("ball", "blocks", "lake", "heaviest", "sea")):
        draw()
