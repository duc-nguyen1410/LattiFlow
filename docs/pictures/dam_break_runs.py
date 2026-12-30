"""Runs examples/dam_break.py in 2D and, with --width 1, in 3D: the water in the channel and the front of both runs.

    python docs/pictures/dam_break_runs.py      # needs lattiflow and matplotlib; some minutes on a GPU
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
EXAMPLE = (HERE.parents[1] / "examples" / "dam_break.py").read_text(encoding="utf-8")
INK, GREY, PANEL, BLUE = "#1f2933", "#5f6b76", "#eef1f4", "#3b6ea5"
plt.rcParams.update({"font.size": 13, "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK, "axes.titlesize": 14,
                     "xtick.color": GREY, "ytick.color": GREY})


def run(*options):
    """The names of the example after a run with these options; `volumes` holds the phase in all cells every 0.1 T."""
    line = "    shapes.append((sim.time"
    assert EXAMPLE.count(line) == 1
    sys.argv = ["dam_break.py", *options]
    names = {"__name__": "__main__", "volumes": []}
    exec(EXAMPLE.replace(line, "    volumes.append(f)\n" + line), names)
    return names


turn, down = np.radians(24), np.radians(24)                     # the viewer stands in front, to the right and above
SIGHT = np.array([-np.sin(turn) * np.cos(down), -np.sin(down), -np.cos(turn) * np.cos(down)])
RIGHT = np.array([np.cos(turn), 0, -np.sin(turn)])
UP = np.cross(RIGHT, SIGHT)
LIGHT = np.array([0.35, 0.85, 0.40]) / np.linalg.norm([0.35, 0.85, 0.40])


def flat(*points):
    """Points (x, y, z) in units of a as positions in the picture."""
    return np.array(points) @ np.array([RIGHT, UP]).T


def at(f, p):
    """The field f at the positions p, counted in cells; linear between the centres of the cells."""
    low = np.clip(np.floor(p - 0.5).astype(int), 0, np.array(f.shape) - 2)
    w = np.clip(p - 0.5 - low, 0, 1)
    total = 0
    for corner in np.ndindex(2, 2, 2):
        total = total + f[tuple((low + corner).T)] * np.prod(np.where(corner, w, 1 - w), axis=1)
    return total


def water(f, cells, box, pixel=0.008):
    """The surface f = 1/2 as a picture: along each line of sight the first point inside the water."""
    x = np.arange(box[0], box[1], pixel)
    y = np.arange(box[2], box[3], pixel)
    start = (x[:, None, None] * RIGHT + y[None, :, None] * UP).reshape(-1, 3) * cells
    faces = np.sort([-start / SIGHT, (np.array(f.shape) - start) / SIGHT], axis=0)
    enter, leave = faces[0].max(axis=1), faces[1].min(axis=1)
    colour = np.zeros((len(start), 4))
    seen, t = np.flatnonzero(enter < leave), 0.0
    before = np.zeros(len(start))
    slope = np.gradient(f)
    while len(seen):
        now = at(f, start[seen] + (enter[seen] + t)[:, None] * SIGHT)
        hit = now > 0.5
        i = seen[hit]
        if t == 0:                                              # water at the glass
            colour[i] = [0.30, 0.52, 0.74, 1]
        elif len(i):
            back = 0.5 * (now[hit] - 0.5) / (now[hit] - before[i])
            p = start[i] + (enter[i] + t - back)[:, None] * SIGHT
            n = -np.stack([at(s, p) for s in slope], axis=1)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            bright = np.clip(n @ LIGHT, 0, 1)
            shine = np.clip(n @ (LIGHT - SIGHT) / np.linalg.norm(LIGHT - SIGHT), 0, 1) ** 50
            colour[i, :3] = np.clip(np.array([0.27, 0.52, 0.80]) * (0.45 + 0.75 * bright)[:, None] + 0.45 * shine[:, None], 0, 1)
            colour[i, 3] = 1
        before[seen] = now
        t += 0.5
        seen = seen[~hit & (enter[seen] + t < leave[seen])]
    return colour.reshape(len(x), len(y), 4).transpose(1, 0, 2)


plane, channel = run("--device", "gpu"), run("--device", "gpu", "--width", "1")
fig, axes = plt.subplots(2, 2, figsize=(11, 5.3), width_ratios=(1.25, 1), layout="constrained")
corners = flat((0, 0, 0), (8, 0, 0), (8, 0, 1), (0, 0, 1), (0, 2.3, 0), (8, 2.3, 0), (8, 2.3, 1), (0, 2.3, 1))
box = (corners[:, 0].min(), corners[:, 0].max(), corners[:, 1].min(), corners[:, 1].max())
every = len(channel["volumes"]) // 3
for ax, k in zip((axes[0, 0], axes[0, 1], axes[1, 0]), (every - 1, 2 * every - 1, len(channel["volumes"]) - 1)):
    for face, shade in (((0, 1, 2, 3), "#dfe4e9"), ((0, 1, 5, 4), PANEL), ((0, 3, 7, 4), "#e6eaee")):
        ax.add_patch(plt.Polygon(corners[list(face)], fc=shade, ec=GREY, lw=0.7))
    ax.imshow(water(channel["volumes"][k], channel["args"].cells, box), extent=box, origin="lower", zorder=2)
    for i, j in ((3, 2), (2, 1), (3, 7), (2, 6), (7, 6), (6, 5)):   # the glass in front
        ax.plot(*corners[[i, j]].T, color=GREY, lw=0.7, zorder=3)
    ax.set(xlim=(box[0] - 0.05, box[1] + 0.05), ylim=(box[2] - 0.05, box[3] + 0.05), aspect="equal")
    ax.set_title(f"T = {channel['rows'][k][0]:.1f}", loc="left", y=0.9, x=0.30)
    ax.axis("off")

ax = axes[1, 1]
ax.plot(plane["T_shift"], plane["Z"], color=GREY, lw=2, ls=(0, (4, 2)), label="in 2D")
ax.plot(channel["T_shift"], channel["Z"], color=BLUE, lw=2.2, label="in 3D, middle of the channel")
ax.plot(*channel["measured"].T, "o", mfc="white", mec=INK, label="Martin & Moyce (1952)")
ax.set(xlabel="T", ylabel="front Z = z / a", xlim=(0.5, 4.6), ylim=(1, 6.2))
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.savefig(HERE / "dam_break_3d.png", dpi=160, facecolor="white", metadata={"Software": None})
