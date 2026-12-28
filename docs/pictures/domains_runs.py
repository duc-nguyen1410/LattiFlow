"""Runs the scripts printed on docs/user-guide/domains.md, compares two flows with exact solutions and draws the picture.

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
BEND, WALL = re.findall(r"```python\n(.*?)```", PAGE, flags=re.S)
INK, GREY, SOLID = "#1f2933", "#5f6b76", "#d8dde3"
BLUES = ListedColormap(plt.cm.Blues(np.linspace(0.02, 0.72, 256)))
names = {}
exec(WALL, names)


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
    sim.add_geometry(names["wall_around"](inside, 1.0))
    sim.set_body_force((0, 0, 0.16))
    sim.run(time=50)
    x, y = np.meshgrid(*sim.coordinates()[:2], indexing="ij")
    w, r = sim.velocity()[2], np.hypot(x, y)
    error = 100 * np.abs(w - (1 - 4 * r**2)[..., None])[r < 0.5].max(axis=0)        # per layer
    print(f"pipe, {cells} cells across: largest error {error[8]:.2f} % of the largest speed in the middle, "
          f"{error[0]:.2f} % at the periodic side", flush=True)
    return x, y, w[..., 8], r > 0.5


def bend():
    exec(BEND, names)
    x, y = np.meshgrid(*names["sim"].coordinates(), indexing="ij")
    r = np.hypot(x, y)
    return x, y, names["u"], names["v"], (r < 1) | (r > 2)


def draw(ring, bend, pipe):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.1)
    for a, (x, y, *velocity, solid), title in zip(ax, (ring, bend, pipe), ("between two cylinders", "a channel that bends", "a round pipe, cross section")):
        speed = np.where(solid, np.nan, np.hypot(*velocity) if len(velocity) == 2 else velocity[0])
        a.pcolormesh(x, y, speed, cmap=BLUES, vmin=0, shading="nearest", rasterized=True)
        a.set(title=title, aspect="equal", xticks=[], yticks=[], facecolor=SOLID)
        a.spines[:].set_color(GREY)
        a.contour(x, y, np.hypot(x, y), [0.5, 1.0] if a is ax[0] else [1.0, 2.0] if a is ax[1] else [0.5], colors=INK, linewidths=1.4)
        if len(velocity) == 2:
            k = len(x) // 22
            s = (slice(k // 2, None, k),) * 2
            keep = ~solid[s]
            a.quiver(x[s][keep], y[s][keep], velocity[0][s][keep], velocity[1][s][keep], color=INK, width=0.005)
    arrow = dict(arrowstyle="-|>", color=INK, lw=1.6)
    ax[0].annotate("", (-0.2, 0.05), (0.2, 0.05), arrowprops=dict(arrow, connectionstyle="arc3,rad=0.9"))
    ax[0].text(0, -0.17, "turns", ha="center", color=INK, fontsize=11)
    ax[1].annotate("in", (1.5, 0.0), (1.5, -0.36), ha="center", color=INK, fontsize=11, arrowprops=arrow, annotation_clip=False)
    ax[1].annotate("", (-0.3, 1.5), (0.0, 1.5), arrowprops=arrow, annotation_clip=False)
    ax[1].text(-0.33, 1.5, "out", va="center", ha="right", color=INK, fontsize=11)
    ax[1].text(0.42, 0.4, "solid", ha="center", color=GREY, fontsize=11)
    fig.savefig(HERE / "domains_curved.png", dpi=160, facecolor="white", metadata={"Software": None})


ring(32)
pipe(16)
draw(ring(64), bend(), pipe(32))
