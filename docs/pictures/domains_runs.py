"""Runs the scripts printed on docs/user-guide/domains.md, compares three flows with exact solutions and draws the picture.

    python docs/pictures/domains_runs.py      # needs lattiflow and matplotlib; about a minute on a CPU
"""
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

import lattiflow as lf

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "user-guide" / "domains.md").read_text(encoding="utf-8")
BEND, SLANTED = re.findall(r"```python\n(.*?)```", PAGE, flags=re.S)
INK, GREY, SOLID, RED = "#1f2933", "#5f6b76", "#d8dde3", "#c2410c"
BLUES = ListedColormap(plt.cm.Blues(np.linspace(0.02, 0.72, 256)))


def ring(cells):
    """Between two cylinders with the radii 0.5 and 1; the surface of the inner one moves with the speed 0.5. Re 100."""
    t = np.linspace(0, 2 * np.pi, 401)[::-1]
    square = 1.4 * np.array([(1, 0), (1, 1), (-1, 1), (-1, -1), (1, -1), (1, 0)])
    sim = lf.Simulation(x=(-1.25, 1.25), y=(-1.25, 1.25), ref_length=1.0, cells=cells, ref_velocity=0.5, viscosity=0.0025,
                        density=1.0, periodic=(True, True), collision="trt")
    sim.add_geometry(np.r_[square, np.c_[np.cos(t), np.sin(t)]])         # a square with a round hole, one closed line
    sim.add_geometry(lf.circle((0, 0), 0.5), angular_velocity=1.0)
    sim.run(time=80)
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    u, v = sim.velocity()
    r = np.hypot(x, y)
    fluid = (r > 0.5 + 2 / cells) & (r < 1)
    error = np.abs((x * v - y * u) / np.maximum(r, 1e-9) - (1 / r - r) / 3)[fluid].max() / 0.5
    print(f"ring, {cells // 2} cells across the gap: largest error {100 * error:.2f} % of the speed of the wall", flush=True)
    return x, y, u, v, (r < 0.5) | (r > 1)


def pipe(cells):
    """A round pipe of the diameter 1 along z, driven by a force; the largest speed is 1. Re 100."""
    n, L = 400, 16 / cells                              # 16 layers of cells along z
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circle = np.c_[np.cos(t), np.sin(t)] / 2
    i, j = np.arange(n), (np.arange(n) + 1) % n
    v = np.r_[np.c_[circle, 0 * t - L], np.c_[circle, 0 * t + 2 * L], [(0, 0, -L), (0, 0, 2 * L)]]
    inside = lf.Mesh(v, np.r_[np.c_[i, j, j + n], np.c_[i, j + n, i + n], np.c_[j, i, 0 * i + 2 * n], np.c_[i + n, j + n, 0 * i + 2 * n + 1]])
    sim = lf.Simulation(x=(-0.625, 0.625), y=(-0.625, 0.625), z=(0, L), ref_length=1.0, cells=cells, ref_velocity=1.0, viscosity=0.01,
                        density=1.0, periodic=(True, True, True), collision="trt")
    sim.add_geometry(inside, fluid="inside")
    sim.set_body_force((0, 0, 0.16))
    sim.run(time=50)
    x, y = np.meshgrid(*sim.coordinates()[:2], indexing="ij")
    w, r = sim.velocity()[2], np.hypot(x, y)
    error = 100 * np.abs(w - (1 - 4 * r**2)[..., None])[r < 0.5].max(axis=0)        # per layer
    print(f"pipe, {cells} cells across: largest error {error[8]:.2f} % of the largest speed in the middle, "
          f"{error[0]:.2f} % at the periodic side", flush=True)
    return x, y, w[..., 8], r > 0.5


def slanted(cells):
    """The script of the page with this number of cells across the channel."""
    assert "cells=32" in SLANTED
    names = {}
    exec(SLANTED.replace("cells=32", f"cells={cells}"), names)
    x, y = np.meshgrid(*names["sim"].coordinates(), indexing="ij")
    (a, b), (u, v) = names["along"], names["sim"].velocity()
    s, w = a * x + b * y, a * y - b * x                 # along and across the channel
    exact, inside = 1.5 * (1 - 4 * w**2), (np.abs(w) < 0.5) & (np.abs(s) < 1)
    error = np.hypot(u - a * exact, v - b * exact)[inside].max() / 1.5
    print(f"slanted channel, {cells} cells across: largest error {100 * error:.2f} % of the largest speed", flush=True)
    return x, y, u, v, (np.abs(w) > 0.5) | (np.abs(s) > 1.5)


def bend():
    names = {}
    exec(BEND, names)
    x, y = np.meshgrid(*names["sim"].coordinates(), indexing="ij")
    r = np.hypot(x, y)
    return x, y, names["u"], names["v"], (r < 1) | (r > 2)


def draw(ring, bend, slanted, pipe):
    fig, ax = plt.subplots(1, 4, figsize=(13, 4.0), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.1)
    for a, (x, y, *velocity, solid), title in zip(ax, (ring, bend, slanted, pipe), ("between two cylinders", "a channel that bends", "a channel in any direction", "a round pipe, cross section")):
        speed = np.where(solid, np.nan, np.hypot(*velocity) if len(velocity) == 2 else velocity[0])
        a.pcolormesh(x, y, speed, cmap=BLUES, vmin=0, shading="nearest", rasterized=True)
        a.set(title=title, aspect="equal", xticks=[], yticks=[], facecolor=SOLID)
        a.spines[:].set_color(GREY)
        if a is not ax[2]:
            a.contour(x, y, np.hypot(x, y), [0.5, 1.0] if a is ax[0] else [1.0, 2.0] if a is ax[1] else [0.5], colors=INK, linewidths=1.4)
        if len(velocity) == 2:
            k = len(x) // 22
            s = (slice(k // 2, None, k),) * 2
            keep = ~solid[s] & ((a is not ax[2]) | (np.abs(3**0.5 * x[s] + y[s]) < 2.6))      # no arrow across a cut
            a.quiver(x[s][keep], y[s][keep], velocity[0][s][keep], velocity[1][s][keep], color=INK, width=0.005)
    arrow = dict(arrowstyle="-|>", color=INK, lw=1.6)
    ax[0].annotate("", (-0.2, 0.05), (0.2, 0.05), arrowprops=dict(arrow, connectionstyle="arc3,rad=0.9"))
    ax[0].text(0, -0.17, "turns", ha="center", color=INK, fontsize=11)
    ax[1].annotate("in", (1.5, 0.0), (1.5, -0.36), ha="center", color=INK, fontsize=11, arrowprops=arrow, annotation_clip=False)
    ax[1].annotate("", (-0.3, 1.5), (0.0, 1.5), arrowprops=arrow, annotation_clip=False)
    ax[1].text(-0.33, 1.5, "out", va="center", ha="right", color=INK, fontsize=11)
    ax[1].text(0.42, 0.4, "solid", ha="center", color=GREY, fontsize=11)
    e, n = np.array([3**0.5, 1]) / 2, np.array([-1, 3**0.5]) / 2                      # along and across the slanted channel
    for side in (-0.5, 0.5):
        ax[2].plot(*np.c_[side * n - 1.5 * e, side * n + 1.5 * e], color=INK, lw=1.4)
    for end, text in ((-1.5, "in"), (1.5, "out")):
        ax[2].plot(*np.c_[end * e - 0.62 * n, end * e + 0.62 * n], color=RED, lw=2.4)
        ax[2].text(*(1.25 * end * e), text, ha="center", va="center", color=INK, fontsize=11)
    fig.savefig(HERE / "domains_curved.png", dpi=160, facecolor="white", metadata={"Software": None})


ring(32)
slanted(16)
pipe(16)
draw(ring(64), bend(), slanted(32), pipe(32))
