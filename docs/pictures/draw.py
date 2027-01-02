"""Pictures that explain a page of the user guide or of the methods at a glance.

    python docs/pictures/draw.py                  # writes all pictures, next to this file
    python docs/pictures/draw.py refined_blocks   # only this one

The look is that of docs/user-guide/equations_map.py. refined_blocks.txt holds the blocks of
the example of the grid refinement guide, as sim.blocks() returns them. gpu_transfers reads the
measured times of docs/gpu/results/transfers_gpu.csv, first_channel the velocities that
first_channel_run.py writes into first_channel.csv, outlet_pulse the pressures that
outlet_pulse_run.py writes into outlet_pulse.csv.
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "DejaVu Sans"})
HERE = Path(__file__).parent
W = 12.0                                             # width in inches; data units are inches
INK, GREY, PANEL = "#1f2933", "#5f6b76", "#f6f8fa"
BLUE, AMBER, RED, GREEN, SLATE, PINK = "#3b6ea5", "#b7791f", "#c2410c", "#2f7d32", "#475569", "#be185d"
MONO = dict(family="DejaVu Sans Mono", weight="bold")
PICTURES = {}


def picture(height):
    """The function below draws one picture of this height in inches."""
    def register(draw):
        PICTURES[draw.__name__] = (height, draw)
        return draw
    return register


def tint(colour, a=0.13):
    c = np.array(matplotlib.colors.to_rgb(colour))
    return tuple(1 - a * (1 - c))


def size(t):
    b = t.get_window_extent(fig.canvas.get_renderer())
    return b.width / fig.dpi, b.height / fig.dpi


def band(y0, y1, title):
    ax.add_patch(FancyBboxPatch((0.15, y0), W - 0.30, y1 - y0, zorder=0, fc=PANEL, ec="none",
                                boxstyle="round,pad=0,rounding_size=0.15"))
    ax.text(0.35, y1 - 0.25, title, fontsize=14, color=INK, weight="bold", va="center")


def arrow(start, end, colour, lw=1.4, style="-|>", **more):
    ax.annotate("", end, start, zorder=7, arrowprops=dict(arrowstyle=style, color=colour, lw=lw,
                                                          shrinkA=0, shrinkB=0, **more))


def say(x, y, text, colour=INK, fs=11.5, **more):
    """Plain text, centred on y."""
    return ax.text(x, y, text, fontsize=fs, color=colour, va="center", **more)


def code_after(x, y, text, code, colour, **more):
    """Text in bold with a piece of code after it; x is the left end."""
    t = ax.text(x, y, text, fontsize=12, color=INK, weight="bold", va="center", **more)
    ax.text(x + size(t)[0] + 0.12, y, code, fontsize=11, color=colour, va="center", **MONO, **more)


def box(x, y, colour, title, *calls, to=None):
    """A box centred at (x, y): a title (lines of it after a line break) and lines of code;
    `to` = the point its line ends at."""
    t = [ax.text(x, 0, s, fontsize=12, color=GREY, ha="center", va="center", zorder=9)
         for s in title.split("\n")]
    c = [ax.text(x, 0, s, fontsize=12, color=colour, ha="center", va="center", zorder=9, **MONO)
         for s in calls]
    w = max(size(s)[0] for s in [*t, *c]) + 0.24
    h = 0.25 * len([*t, *c]) + 0.14
    for k, s in enumerate([*t, *c]):
        s.set_y(y + h / 2 - 0.20 - 0.25 * k)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=8, fc="white", ec=colour, lw=1.5,
                                boxstyle="round,pad=0,rounding_size=0.08"))
    if to is not None:
        tx, ty = to
        sx = np.clip(tx, x - w / 2 + 0.15, x + w / 2 - 0.15)
        sy = np.clip(ty, y - h / 2, y + h / 2)
        if y - h / 2 < ty < y + h / 2:
            sx = x + np.sign(tx - x) * w / 2
        ax.plot([sx, tx], [sy, ty], color=colour, lw=1.5, zorder=6, solid_capstyle="round")
        ax.plot(tx, ty, "o", color=colour, ms=5, zorder=9)


def step(x, y, w, colour, title, formula, value, *inputs):
    """One step of a chain: a box of width w with a title, a formula, its value, and the
    inputs as pairs (symbol, argument)."""
    h = 1.92
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=5, fc=tint(colour, 0.08), ec=colour,
                                lw=1.8, boxstyle="round,pad=0,rounding_size=0.10"))
    ax.text(x, y + h / 2 - 0.24, title, fontsize=12.5, color=INK, weight="bold", ha="center", va="center", zorder=6)
    ax.text(x, y + h / 2 - 0.66, formula, fontsize=19, color=INK, ha="center", va="center", zorder=6,
            family="STIXGeneral")
    ax.text(x, y + h / 2 - 1.08, value, fontsize=11, color=INK, ha="center", va="center", zorder=6)
    for k, (symbol, argument) in enumerate(inputs):
        yk = y - h / 2 + 0.345 + 0.125 * (len(inputs) - 1) - 0.25 * k
        a = ax.text(0, yk, symbol, fontsize=15 if symbol.startswith("$") else 12, color=GREY, va="center", zorder=6)
        b = ax.text(0, yk, argument, fontsize=12, color=colour, va="center", zorder=6, **MONO)
        x0 = x - (size(a)[0] + 0.10 + size(b)[0]) / 2
        a.set_x(x0)
        b.set_x(x0 + size(a)[0] + 0.10)


def length(x0, x1, y, text, colour=INK):
    """A length from x0 to x1 with its name above."""
    arrow((x0, y), (x1, y), colour, lw=1.1, style="<|-|>")
    say((x0 + x1) / 2, y + 0.18, text, colour, ha="center")


@picture(5.20)
def units_steps():
    """What Simulation computes from ref_length, cells, ref_velocity and viscosity (units guide, section 2)."""
    band(0.15, 5.05, "What Simulation chooses from your inputs, with the numbers of this example")
    x = 0.50                                                       # 1: the reference length in cells
    for k in range(32):
        ax.add_patch(Rectangle((x + 0.1 * k, 3.38), 0.1, 0.24, fc=BLUE if k == 12 else "white", ec=BLUE, lw=0.8))
    length(x, x + 3.2, 3.86, "the reference length L = 1 mm")
    say(x + 1.25, 3.18, "Δx", BLUE, ha="center")
    say(x + 1.6, 2.90, "N = 32 cells across it", ha="center")

    x = 4.60                                                       # 2: how far the fluid gets in a time step
    ax.add_patch(Rectangle((x, 3.28), 2.8, 0.44, fc=tint(BLUE, 0.12), ec=BLUE, lw=1.2))
    for k in range(1, 20):
        ax.plot([x + 0.14 * k] * 2, [3.28, 3.37], color=BLUE, lw=0.7)
    length(x, x + 2.8, 3.96, "one cell, Δx")
    ax.plot(x + 0.10, 3.55, "o", color=RED, ms=5, zorder=8)
    arrow((x + 0.10, 3.55), (x + 2.72, 3.55), RED, lw=1.6)
    say(x + 1.4, 3.04, "the fastest fluid, of speed U, crosses a cell in", ha="center")
    say(x + 1.4, 2.80, "20 time steps: the lattice velocity is 0.05", ha="center")

    x, per = 8.45, 1.475                                           # 3: the scale of tau, from 1/2 to 2.5

    def at(tau):
        return x + (tau - 0.5) * per

    ax.plot([at(0.51), at(2.0)], [3.50, 3.50], color=GREEN, lw=5, solid_capstyle="butt", zorder=4)
    ax.plot([at(2.0), at(2.5)], [3.50, 3.50], color=AMBER, lw=5, solid_capstyle="butt", zorder=4)
    ax.plot([at(0.5)] * 2, [3.36, 3.64], color=RED, lw=3, zorder=5)
    for tau, name in ((0.5, "½"), (1.0, "1"), (1.5, "1.5"), (2.0, "2")):
        say(at(tau), 3.24, name, GREY, 11, ha="center")
    ax.plot(at(0.98), 3.50, "o", color=INK, ms=8, zorder=6)
    say(at(0.98), 4.06, "this example: τ = 0.98", ha="center")
    arrow((at(0.98), 3.94), (at(0.98), 3.61), INK, lw=1.0)
    for y, colour, text in ((2.96, RED, "below 0.51: the run can become unstable"),
                            (2.72, AMBER, "above 2: the result loses accuracy")):
        ax.add_patch(Rectangle((x - 0.06, y - 0.06), 0.12, 0.12, fc=colour, ec="none"))
        say(x + 0.14, y, text, fs=11)

    y, w = 1.25, 3.55
    step(2.10, y, w, BLUE, "1. Cell size", r"$\Delta x = L\,/\,N$", "= 1 mm / 32 = 31.25 µm",
         ("L:", "ref_length=1e-3"), ("N:", "cells=32"))
    step(6.00, y, w, RED, "2. Time step", r"$\Delta t = u_{lat}\,\Delta x\,/\,U$",
         "= 0.05 × 31.25 µm / (0.01 m/s) = 156.25 µs",
         ("U:", "ref_velocity=0.01"), (r"$u_{lat}$:", "lattice_velocity=0.05"))
    step(9.90, y, w, GREEN, "3. Relaxation time", r"$\tau = \frac{1}{2} + 3\,\nu\,\Delta t\,/\,\Delta x^2$",
         "= ½ + 3 × 0.16 = 0.98", ("ν:", "viscosity=1e-6"))
    arrow((3.90, y), (4.20, y), INK)
    arrow((7.80, y), (8.10, y), INK)


@picture(5.00)
def run_schedule():
    """When each thing attached to the Runner is due, for the example of running.md."""
    band(0.15, 4.85, "What is due at which time step, in the run of this example")
    xa, per = 4.45, 1.45e-3                                        # step 0, inches per step
    rows = (("a callback: the probe", "runner.EverySteps(10)", AMBER, range(10, 4001, 10), "400 samples"),
            ("a callback: watch, which may stop the run", "runner.EverySteps(1000)", AMBER,
             range(1000, 4001, 1000), "4 calls"),
            ("output: files for ParaView", "runner.EverySteps(1000)", BLUE, range(1000, 4001, 1000), "4 files"),
            ("output: the velocity on a line", "runner.EveryTime(500)", BLUE, range(500, 4001, 500), "8 files"),
            ("checkpoints", "runner.EverySteps(2000)", PINK, range(2000, 4001, 2000), "2 files"))
    for k, (name, code, colour, steps, count) in enumerate(rows):
        y = 3.80 - 0.60 * k
        say(0.40, y + 0.13, name)
        say(0.40, y - 0.13, code, colour, 11, **MONO)
        ax.plot([xa, xa + 4000 * per], [y, y], color=tint(SLATE, 0.35), lw=1.0, zorder=2)
        if len(steps) > 50:
            ax.vlines([xa + n * per for n in steps], y - 0.11, y + 0.11, color=colour, lw=0.5, zorder=3)
        else:
            ax.plot([xa + n * per for n in steps], [y] * len(steps), "o", color=colour, ms=9, zorder=3)
        say(xa + 4000 * per + 0.20, y, count, GREY)
    y = 0.96
    ax.plot([xa, xa + 4000 * per], [y, y], color=INK, lw=1.2)
    for n in range(0, 4001, 1000):
        ax.plot([xa + n * per] * 2, [y - 0.07, y + 0.07], color=INK, lw=1.2)
        say(xa + n * per, y - 0.26, f"{n}", ha="center")
    say(xa - 0.35, y - 0.26, "time step", GREY, ha="right")
    for n, text, ha in ((0, "the start: nothing is due here", "left"), (4000, "the end: stop_step=4000", "right")):
        ax.plot([xa + n * per] * 2, [y, 4.10], color=GREY, lw=1.0, ls=(0, (3, 3)), zorder=1)
        say(xa + n * per, 4.24, text, GREY, 11, ha=ha)
    say(0.40, 0.40, "After run(pickup=True) a later job continues from the newest checkpoint, and everything is due "
        "at the same steps.")


@picture(5.60)
def time_step():
    """What happens at one cell in one time step (methods, section 4)."""
    band(0.15, 5.45, "One time step at one cell: read from one buffer, write to the other")
    c, y0 = 0.60, 2.56                                             # a cell of the two sketches; their lower edge
    xa, xb = 0.75, 9.45                                            # their left edges

    def cells(x, title, note, boundary=False):
        for i in range(3):
            for j in range(3):
                wall = boundary and j == 0
                ax.add_patch(Rectangle((x + c * i, y0 + c * j), c, c, zorder=2, lw=0.9, ec=tint(SLATE, 0.6),
                                       fc=tint(SLATE, 0.16) if wall else "white", hatch="////" if wall else None))
        say(x + 1.5 * c, y0 + 3 * c + 0.44, title, fs=12.5, weight="bold", ha="center")
        say(x + 1.5 * c, y0 + 3 * c + 0.19, note, GREY, ha="center")

    cells(xa, "read", "the populations of time t", boundary=True)
    cells(xb, "write", "those of time t + Δt")
    xc, yc = xa + 1.5 * c, y0 + 1.5 * c
    for i in (-1, 0, 1):                                           # what the cell in the middle gathers
        for j in (-1, 0, 1):
            if i or j:
                arrow((xc + c * i, yc + c * j), (xc + 0.24 * c * i, yc + 0.24 * c * j), AMBER if j < 0 else BLUE,
                      lw=1.7, ls=(0, (2, 1.5)) if j < 0 else "-", mutation_scale=11)
    ax.plot(xc, yc, "o", color=INK, ms=5, zorder=8)
    ax.add_patch(Rectangle((xb + c, y0 + c), c, c, zorder=3, lw=1.5, ec=BLUE, fc=tint(BLUE, 0.30)))
    say(xb + 1.5 * c, yc, r"$f_i^{*}$", fs=15, ha="center", zorder=4, family="STIXGeneral")

    y = y0 - 0.32                                                  # steps 1 and 2, below the left sketch
    code_after(0.40, y, "1  Stream", "stream()", BLUE)
    say(0.40, y - 0.26, "each population comes from the")
    say(0.40, y - 0.50, r"neighbour it left, $\mathbf{x} - \mathbf{c}_i$")
    code_after(0.40, y - 0.90, "2  Boundaries", "apply_boundaries()", AMBER)
    say(0.40, y - 1.16, "a boundary cell (hatched) gives")
    say(0.40, y - 1.40, "its rule instead of a population")

    x0, x1, yt, yb = 3.65, 8.45, 4.98, 0.50                        # steps 3 to 5, in the cell
    ax.add_patch(FancyBboxPatch((x0, yb), x1 - x0, yt - yb, zorder=2, fc="white", ec=SLATE, lw=1.5,
                                boxstyle="round,pad=0,rounding_size=0.10"))
    xm = (x0 + x1) / 2
    code_after(x0 + 0.25, yt - 0.34, "3  Moments", "density_momentum(), velocity()", GREEN, zorder=4)
    say(xm, yt - 0.86, r"$\rho = \sum_i f_i \qquad \rho\,\mathbf{u} = \sum_i \mathbf{c}_i f_i + \mathbf{F}/2$", fs=17,
        ha="center", zorder=4, family="STIXGeneral")
    say(x0 + 0.25, yt - 1.30, "density and velocity of the cell; F is the force", GREY, zorder=4)
    code_after(x0 + 0.25, yt - 1.86, "4  Collide", "collide()", GREEN, zorder=4)
    say(xm, yt - 2.38, r"$f_i^{*} = f_i - \omega\,(f_i - f_i^{eq}) + (1 - \omega/2)\,F_i$", fs=17, ha="center", zorder=4,
        family="STIXGeneral")
    say(x0 + 0.25, yt - 2.82, "relaxation towards the equilibrium, with ω = 1/τ", GREY, zorder=4)
    code_after(x0 + 0.25, yt - 3.38, "5  Scalars", "ScalarSet::update()", GREEN, zorder=4)
    say(x0 + 0.25, yt - 3.70, "each scalar (temperature, salt) streams and relaxes", GREY, zorder=4)
    say(x0 + 0.25, yt - 3.94, "its own populations at the same cell", GREY, zorder=4)

    arrow((xa + 3 * c + 0.15, yc), (x0 - 0.12, yc), INK)
    arrow((x1 + 0.12, yc), (xb - 0.15, yc), INK)
    say(xb + 1.5 * c, y0 - 0.32, "the result goes to the", ha="center")
    say(xb + 1.5 * c, y0 - 0.56, "second buffer; after all", ha="center")
    say(xb + 1.5 * c, y0 - 0.80, "cells the two buffers", ha="center")
    say(xb + 1.5 * c, y0 - 1.04, "are swapped", ha="center")


@picture(4.75)
def level_steps():
    """The order in which three levels advance during one step of level 0 (methods, section 14.4)."""
    band(0.15, 4.60, "One time step of level 0 on a grid with three levels: the order of the work")
    say(0.35, 3.98, "1 to 7: the order of the steps. A coarser level goes first; the next finer level then makes "
        "two steps of half the length.", GREY)
    say(0.35, 3.74, "Arrows: before each of its steps a finer level fills its halo from the coarser one, at the "
        "fraction w of the coarser step.", GREY)
    xa, xb, h = 2.70, 11.40, 0.50
    colour = (SLATE, BLUE, RED)
    order = ((1,), (2, 5), (3, 4, 6, 7))
    for level in range(3):
        y, n = 3.05 - 0.86 * level, 2 ** level
        say(0.40, y + 0.12, f"level {level}", fs=12.5, weight="bold")
        say(0.40, y - 0.14, ("time step Δt", "time step Δt / 2", "time step Δt / 4")[level], GREY)
        for k in range(n):
            x0, x1 = xa + (xb - xa) * k / n + 0.03, xa + (xb - xa) * (k + 1) / n - 0.03
            ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, zorder=3, lw=1.5, ec=colour[level],
                                        fc=tint(colour[level], 0.22), boxstyle="round,pad=0,rounding_size=0.07"))
            say((x0 + x1) / 2, y, f"{order[level][k]}", fs=14, weight="bold", ha="center", zorder=4)
            if level:
                arrow((x0 + 0.30, y + 0.86 - h / 2), (x0 + 0.30, y + h / 2), colour[level], lw=1.3)
                say(x0 + 0.40, y + 0.43, "w = ½" if k % 2 else "w = 0", colour[level], 10.5, zorder=4)
    y = 0.82
    ax.plot([xa, xb], [y, y], color=INK, lw=1.2)
    for k, name in enumerate(("t", "", "t + Δt / 2", "", "t + Δt")):
        x = xa + (xb - xa) * k / 4
        ax.plot([x, x], [y - 0.07, y + 0.07], color=INK, lw=1.2)
        say(x, y - 0.27, name, ha="center")
    say(xa - 0.35, y - 0.27, "time", GREY, ha="right")


@picture(5.25)
def velocity_sets():
    """The five velocity sets with the weights of methods.md, section 2."""
    band(0.15, 5.10, "The velocity sets: where the populations of a cell go in one time step")
    sets = (("D2Q9", "2D flow", 2, 2, ("rest 4/9, axis 1/9,", "diagonal 1/36")),
            ("D3Q19", "3D flow (default)", 3, 2, ("rest 1/3, faces 1/18,", "edges 1/36")),
            ("D3Q27", "3D flow, better isotropy", 3, 3, ("rest 8/27, faces 2/27,", "edges 1/54, corners 1/216")),
            ("D2Q5", "2D scalars", 2, 1, ("rest 1/3, axis 1/6",)),
            ("D3Q7", "3D scalars", 3, 1, ("rest 1/4, faces 1/8",)))
    colour = {1: BLUE, 2: RED, 3: GREEN}                           # by the number of axes a velocity moves along
    r = 0.66                                                       # one cell, in inches
    for k, (name, use, dim, most, weights) in enumerate(sets):
        xc, yc = 1.35 + 2.33 * k, 2.95

        def at(c):                                                 # z points into the page
            return xc + r * (c[0] + 0.50 * c[2]), yc + r * (c[1] + 0.32 * c[2])

        say(xc, 4.48, name, fs=13, weight="bold", ha="center")
        say(xc, 4.23, use, GREY, 11, ha="center")
        for a in (-1, 1):                                          # the square of the neighbours, or their cube
            for z in ((-1, 1) if dim == 3 else (0,)):
                ax.plot(*zip(at((-1, a, z)), at((1, a, z))), color=tint(SLATE, 0.35), lw=0.8, zorder=1)
                ax.plot(*zip(at((a, -1, z)), at((a, 1, z))), color=tint(SLATE, 0.35), lw=0.8, zorder=1)
            for b in ((-1, 1) if dim == 3 else ()):
                ax.plot(*zip(at((a, b, -1)), at((a, b, 1))), color=tint(SLATE, 0.35), lw=0.8, zorder=1)
        cs = [(i, j, l) for i in (-1, 0, 1) for j in (-1, 0, 1) for l in ((-1, 0, 1) if dim == 3 else (0,))
              if 0 < abs(i) + abs(j) + abs(l) <= most]
        for c in sorted(cs, key=lambda c: -c[2]):                  # those at the back first, and paler
            n = abs(c[0]) + abs(c[1]) + abs(c[2])
            ax.annotate("", at(c), at((0, 0, 0)), zorder=3 - c[2], arrowprops=dict(
                arrowstyle="-|>", color=tint(colour[n], 0.5) if c[2] > 0 else colour[n], lw=1.4, shrinkA=0,
                shrinkB=0, mutation_scale=9))
        ax.plot(*at((0, 0, 0)), "o", color=INK, ms=6, zorder=8)
        for j, line in enumerate(weights):
            say(xc, 1.40 - 0.24 * j, line, fs=11, ha="center")
    items = ((0, "rest"), (1, "along one axis (axis, faces)"), (2, "along two axes (diagonal, edges)"),
             (3, "along three axes (corners)"))
    texts = [say(0, 0.55, text) for _, text in items]
    x = (W - sum(size(t)[0] for t in texts) - 0.54 * len(items) - 0.40 * (len(items) - 1)) / 2
    for (n, _), t in zip(items, texts):
        if n:
            arrow((x, 0.55), (x + 0.42, 0.55), colour[n], lw=1.5)
        else:
            ax.plot(x + 0.30, 0.55, "o", color=INK, ms=6)
        t.set_x(x + 0.54)
        x += 0.54 + size(t)[0] + 0.40


@picture(6.05)
def refined_blocks():
    """The blocks of the refined cylinder of the grid refinement guide, to scale."""
    band(0.15, 5.90, "The blocks of this example: 172 blocks of 16 × 16 cells on three levels")
    blocks = np.loadtxt(HERE / "refined_blocks.txt")              # level, x, y, edge
    s, x0, y0 = 0.5, 0.80, 1.55                                    # inches per unit of length, lower left

    def at(x, y):
        return x0 + s * (x + 5.4), y0 + s * (y + 3.2)

    fill = [tint(SLATE, 0.10), tint(BLUE, 0.28), tint(RED, 0.38)]
    edge = [tint(SLATE, 0.55), BLUE, RED]
    for level, x, y, e in blocks:
        k = int(level)
        ax.add_patch(Rectangle(at(x, y), s * e, s * e, fc=fill[k], ec=edge[k], lw=0.7, zorder=1 + k))
    for (xa, ya), w, h in (((-5.4, -3.2), 0.4, 6.4), ((15.0, -3.2), 0.4, 6.4),    # outside the domain
                           ((-5.0, -3.2), 20.0, 0.7), ((-5.0, 2.5), 20.0, 0.7)):
        ax.add_patch(Rectangle(at(xa, ya), s * w, s * h, fc="white", ec=tint(SLATE, 0.6), lw=0, alpha=0.72,
                               hatch="////", zorder=4))
    ax.add_patch(Rectangle(at(-5, -2.5), s * 20, s * 5, fc="none", ec=INK, lw=2.2, zorder=5))
    ax.add_patch(Rectangle(at(-1.5, -1.5), s * 13.5, s * 3, fc="none", ec=BLUE, lw=1.8, ls=(0, (5, 3)), zorder=6))
    ax.add_patch(Rectangle(at(-1, -1), s * 2.5, s * 2, fc="none", ec=RED, lw=1.8, ls=(0, (5, 3)), zorder=6))
    ax.add_patch(Circle(at(0, 0), s * 0.5, fc=SLATE, ec=INK, lw=1.0, zorder=7))

    box(2.90, 5.20, RED, "box of level 2", "((-1.0, -1.0), (1.5, 1.0), 2)", to=at(0.9, 1.0))
    box(6.70, 5.20, BLUE, "box of level 1", "((-1.5, -1.5), (12.0, 1.5), 1)", to=at(6.2, 1.5))
    box(10.30, 5.20, BLUE, "whole blocks: the box,\nrounded outwards", to=at(12.1, 0.6))
    box(2.05, 0.72, BLUE, "added by the program: neighbours\ndiffer by one level at most", to=at(-1.8, -2.0))

    x = 4.35                                                       # the three levels
    for k, text in enumerate(("level 0: cell size 0.1, 28 blocks", "level 1: cell size 0.05, 80 blocks",
                              "level 2: cell size 0.025, 64 blocks")):
        y = 0.98 - 0.26 * k
        ax.add_patch(Rectangle((x, y - 0.08), 0.26, 0.16, fc=fill[k], ec=edge[k], lw=1.0, zorder=3))
        say(x + 0.38, y, text, fs=12)
    x = 7.75                                                       # the domain and one block
    ax.add_patch(Rectangle((x, 0.90), 0.26, 0.16, fc="white", ec=INK, lw=2.0, zorder=3))
    say(x + 0.38, 0.98, "the domain", fs=12)
    ax.add_patch(Rectangle((x, 0.64), 0.26, 0.16, fc="white", ec=tint(SLATE, 0.6), lw=0, hatch="////", zorder=3))
    say(x + 0.38, 0.72, "outside it: no fluid", fs=12)
    say(x + 0.38, 0.46, "one block: 16 × 16 cells", fs=12)
    x, y, e = 10.80, 0.34, 0.76
    arrow((x - 0.40, 0.46), (x - 0.06, 0.46), INK, lw=1.0)
    ax.add_patch(Rectangle((x, y), e, e, fc="white", ec=INK, lw=1.2, zorder=3))
    for k in range(1, 16):
        ax.plot([x + e * k / 16] * 2, [y, y + e], color=tint(SLATE, 0.5), lw=0.5, zorder=3)
        ax.plot([x, x + e], [y + e * k / 16] * 2, color=tint(SLATE, 0.5), lw=0.5, zorder=3)


@picture(5.95)
def body_methods():
    """The three ways add_geometry() puts a body on the grid (bodies page; methods, sections 10 to 13)."""
    band(0.15, 5.80, "Three ways to put a body on the grid, shown for one circle")
    c, n, R = 0.33, 9, 3.3                                          # a cell in inches, cells per side, radius in cells
    o = np.array((n / 2, n / 2))                                    # the centre of the circle, in cells
    inside = np.array([[np.hypot(i + 0.5 - o[0], j + 0.5 - o[1]) <= R for j in range(n)] for i in range(n)])
    y0 = 1.72
    panels = (("staircase", "plain bounce-back", 'add_geometry(shape, method="staircase")',
               ("cells with their centre inside are solid;", "the wall lies half-way between cells")),
              ("interpolated", "the default for a body at rest", "add_geometry(shape)",
               ("each link into the body (blue) knows where it", "crosses the surface: the wall is at its true place")),
              ("immersed boundary", "for a body that moves", "add_geometry(shape, velocity=(u, v))",
               ("markers on the surface (blue) push the fluid", "to the velocity of the body; no cell is solid")))
    for k, (title, use, code, lines) in enumerate(panels):
        x0 = 0.75 + 3.85 * k

        def at(p):
            return x0 + c * p[0], y0 + c * p[1]

        xm = x0 + c * n / 2
        say(xm, y0 + c * n + 0.44, title, fs=12.5, weight="bold", ha="center")
        say(xm, y0 + c * n + 0.19, use, GREY, ha="center")
        say(xm, y0 - 0.26, code, (SLATE, RED, BLUE)[k], 10.5, ha="center", **MONO)
        say(xm, y0 - 0.54, lines[0], ha="center")
        say(xm, y0 - 0.78, lines[1], ha="center")
        frame = Rectangle(at((0, 0)), c * n, c * n, fc="white", ec="none", zorder=1)
        ax.add_patch(frame)
        if k == 2:                                                 # where the force of the markers acts
            for radius, colour in ((R + 1.5, tint(AMBER, 0.22)), (R - 2.5, "white")):
                ax.add_patch(Circle(at(o), c * radius, fc=colour, ec="none", zorder=2)).set_clip_path(frame)
        for i in range(n):
            for j in range(n):
                solid = k < 2 and inside[i, j]
                ax.add_patch(Rectangle(at((i, j)), c, c, zorder=3, lw=0.6, ec=tint(SLATE, 0.45),
                                       fc=tint(SLATE, (0.34, 0.14)[k]) if solid else "none"))
                if k == 0 and solid:                               # the faces between solid and fluid
                    for (di, dj), (a, b) in (((1, 0), ((i + 1, j), (i + 1, j + 1))), ((-1, 0), ((i, j), (i, j + 1))),
                                             ((0, 1), ((i, j + 1), (i + 1, j + 1))), ((0, -1), ((i, j), (i + 1, j)))):
                        if not inside[i + di, j + dj]:
                            ax.plot(*zip(at(a), at(b)), color=RED, lw=2.4, zorder=6, solid_capstyle="round")
                if k == 1 and not inside[i, j]:                    # the links from a fluid cell into the body
                    p = np.array((i + 0.5, j + 0.5))
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            if (di or dj) and 0 <= i + di < n and 0 <= j + dj < n and inside[i + di, j + dj]:
                                d, f = np.array((di, dj)), p - o
                                t = (-d @ f - np.sqrt((d @ f) ** 2 - (d @ d) * (f @ f - R * R))) / (d @ d)
                                ax.plot(*zip(at(p), at(p + t * d)), color=BLUE, lw=0.9, zorder=5)
                                ax.plot(*at(p + t * d), "o", color=BLUE, ms=3.2, zorder=7)
        ax.add_patch(Circle(at(o), c * R, fc="none", zorder=6, ec=RED if k == 1 else INK, lw=2.4 if k == 1 else 1.1,
                            ls="-" if k == 1 else (0, (4, 3))))
        if k == 2:                                                 # markers, half a cell inside the surface
            a = np.linspace(0, 2 * np.pi, round(2 * np.pi * (R - 0.5) / 0.7), endpoint=False)
            ax.plot(*at((o[0] + (R - 0.5) * np.cos(a), o[1] + (R - 0.5) * np.sin(a))), "o", color=BLUE, ms=4, zorder=7)
            arrow(at(o), at(o + (1.7, 0)), INK, lw=1.5)
            say(at(o)[0] + 0.05, at(o)[1] + 0.17, "(u, v)", fs=10.5)
    x = 1.55                                                       # what the lines and colours mean
    for kind, text in (("solid", "a solid cell"), ("wall", "where the wall acts"), ("shape", "the surface of the shape"),
                       ("force", "where the force of the markers acts")):
        if kind == "solid":
            ax.add_patch(Rectangle((x, 0.34), 0.26, 0.16, fc=tint(SLATE, 0.34), ec=tint(SLATE, 0.45), lw=0.6))
        elif kind == "force":
            ax.add_patch(Rectangle((x, 0.34), 0.26, 0.16, fc=tint(AMBER, 0.22), ec="none"))
        else:
            ax.plot([x, x + 0.30], [0.42, 0.42], color=RED if kind == "wall" else INK, lw=2.4 if kind == "wall" else 1.1,
                    ls="-" if kind == "wall" else (0, (4, 3)))
        t = say(x + 0.40, 0.42, text, fs=11)
        x += 0.40 + size(t)[0] + 0.42


@picture(4.95)
def check_ranges():
    """The limits of lattiflow.check() for the three numbers that decide most runs (pre-flight page)."""
    band(0.15, 4.80, "The limits of lf.check(sim): three numbers, in lattice units (the bars are not to scale)")
    kinds = {"warning": tint(RED, 0.34), "note": tint(AMBER, 0.34), "fine": tint(GREEN, 0.28)}
    x0 = 4.35
    rows = (("relaxation time τ", "of the flow, with plain BGK",
             (("warning", 0.9), ("note", 1.1), ("fine", 2.6), ("note", 1.4), ("warning", 1.0)),
             ("0.5", "0.51", "0.55", "1", "2", "")),
            ("Mach number", "largest speed × √3",
             (("fine", 3.6), ("note", 2.0), ("warning", 1.4)),
             ("0", "0.1 (speed 0.058)", "0.3 (speed 0.173)", "")),
            ("relaxation time of a scalar", "τₛ = ½ + D / cₛ², for each scalar",
             (("warning", 0.9), ("note", 1.1), ("fine", 2.6), ("note", 1.4), ("warning", 1.0)),
             ("0.5", "0.51", "0.55", "1.2", "1.75", "")))
    for k, (name, what, zones, marks) in enumerate(rows):
        y, x = 3.78 - 1.03 * k, x0
        say(0.40, y + 0.12, name, fs=12.5, weight="bold")
        say(0.40, y - 0.14, what, GREY)
        for (kind, w), mark in zip(zones, marks):
            ax.add_patch(Rectangle((x, y - 0.17), w, 0.34, fc=kinds[kind], ec="white", lw=1.5, zorder=3))
            say(x + w / 2, y, kind, fs=11, ha="center", zorder=4)
            ax.plot([x, x], [y - 0.17, y - 0.27], color=INK, lw=1.0, zorder=4)
            say(x, y - 0.42, mark, fs=11, ha="center")
            x += w
        arrow((x, y), (x + 0.30, y), GREY, lw=1.0)
    say(0.40, 0.90, "warning: the run is likely to fail or to be wrong.   note: worth knowing.   fine: no message.", fs=11)
    say(0.40, 0.64, "With another collision model or the Smagorinsky model, a relaxation time of the flow below 0.51 is "
        "a note.", GREY, 11)
    say(0.40, 0.40, 'With a "pressure" outlet, a relaxation time of the flow below 0.53 is a warning.', GREY, 11)


@picture(5.48)
def wall_rules():
    """What a wall sends back into the fluid: bounce-back, specular reflection and their mix (boundary catalogue)."""
    band(0.15, 5.33, "Three walls: which population comes back from the wall, and the flow that this gives")
    c, yw = 0.90, 3.05                                             # a fluid cell; the height of the wall
    e = np.array((0.07, 0.0))                                      # the arrows of one link lie side by side
    panels = (("no slip", "bounce-back", '"wall"', r"$\mathbf{u} = \mathbf{u}_w$ at the wall",
               ("the population that left towards", "the wall comes back reversed")),
              ("free slip", "specular reflection", '"free_slip"', r"$u_n = 0,\quad \partial u_t/\partial n = 0$",
               ("it comes back as from a mirror, from", "the neighbour one cell along the wall")),
              ("partial slip", "a mix of the two", '"partial_slip", slip_length=', r"$u_t = l_s\,\partial u_t/\partial n$",
               ("the part r comes back reversed,", "the rest as from a mirror")))
    for k, (title, how, code, law, lines) in enumerate(panels):
        x0 = 0.60 + 3.80 * k
        xm = x0 + 1.65
        say(xm, 4.68, title, fs=12.5, weight="bold", ha="center")
        say(xm, 4.43, how, GREY, ha="center")
        for i in range(2):                                         # two fluid cells and the boundary cells below
            ax.add_patch(Rectangle((x0 + c * i, yw - 0.40), c, 0.40, fc=tint(SLATE, 0.16), ec=tint(SLATE, 0.6), lw=0.9,
                                   hatch="////", zorder=2))
            ax.add_patch(Rectangle((x0 + c * i, yw), c, c, fc="white", ec=tint(SLATE, 0.6), lw=0.9, zorder=2))
        ax.plot([x0, x0 + 2 * c], [yw, yw], color=INK, lw=2.4, zorder=5)
        here, left, wall = np.array((x0 + 1.5 * c, yw + 0.5 * c)), np.array((x0 + 0.5 * c, yw + 0.5 * c)), np.array(
            (x0 + c, yw))
        ax.plot(*here, "o", color=INK, ms=5, zorder=8)
        if k:
            ax.plot(*left, "o", color=GREY, ms=4, zorder=8)
        if k == 0:                                                 # reversed: out along the link, and back
            arrow(here + e, wall + e, GREY, lw=1.4, mutation_scale=10)
            arrow(wall - e, here - e, RED, lw=1.8, mutation_scale=11)
        elif k == 1:                                               # as from a mirror
            arrow(left, wall, GREY, lw=1.4, mutation_scale=10)
            arrow(wall, here, BLUE, lw=1.8, mutation_scale=11)
        else:                                                      # the part r reversed, the rest as from a mirror
            arrow(here + 3 * e, wall + 3 * e, GREY, lw=1.4, mutation_scale=10)
            arrow(wall + e, here + e, RED, lw=1.8, mutation_scale=11)
            arrow(left - e, wall - e, GREY, lw=1.4, mutation_scale=10)
            arrow(wall - e, here - e, BLUE, lw=1.8, mutation_scale=11)
            say(here[0] + 0.15, here[1] + 0.22, "r", RED, 10.5, zorder=8)
            say(here[0] - 0.05, here[1] + 0.22, "1 − r", BLUE, 10.5, ha="right", zorder=8)

        xp, h = x0 + 2 * c + 0.50, 1.00                            # the velocity along the wall, above it
        us = (0.0, 0.74, 0.30)[k]                                  # its value at the wall
        ax.add_patch(Rectangle((xp - 0.06, yw - 0.40), 1.12, 0.40, fc=tint(SLATE, 0.16), ec="none", zorder=2))
        ax.plot([xp - 0.06, xp + 1.06], [yw, yw], color=INK, lw=2.4, zorder=5)

        def u(y):
            return us + 0.20 * (y / h) ** 2 if k == 1 else us + (0.96 - us) * (1.0 - (1.0 - y / h) ** 2)

        ys = np.linspace(0.0, h, 60)
        ax.plot(xp + u(ys), yw + ys, color=INK, lw=1.4, zorder=6)
        ls = us * h / (2.0 * (0.96 - us)) if k == 2 else 0.0       # the slip length: u = ls du/dy at the wall
        ax.plot([xp, xp], [yw - ls, yw + h], color=GREY, lw=0.9, zorder=4)
        if k == 2:                                                 # the tangent at the wall reaches zero at the depth ls
            ax.plot([xp + us, xp], [yw, yw - ls], color=INK, lw=1.2, ls=(0, (3, 2)), zorder=6)
            arrow((xp - 0.16, yw - ls), (xp - 0.16, yw), INK, lw=0.9, style="<|-|>", mutation_scale=6)
            say(xp - 0.24, yw - ls / 2, r"$l_s$", fs=14, ha="right")
        for y in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            if u(y) > 0.08:
                arrow((xp, yw + y), (xp + u(y), yw + y), GREEN, lw=1.2, mutation_scale=8)
        say(xm, 2.30, code, (SLATE, BLUE, RED)[k], 11, ha="center", **MONO)
        say(xm, 1.98, law, fs=15, ha="center", family="STIXGeneral")
        say(xm, 1.64, lines[0], ha="center")
        say(xm, 1.40, lines[1], ha="center")
    x = 1.05                                                       # what the lines and colours mean
    for colour, text in ((GREY, "leaves the fluid"), (RED, "comes back reversed"), (BLUE, "comes back as from a mirror"),
                         (GREEN, "the velocity along the wall")):
        arrow((x, 0.66), (x + 0.40, 0.66), colour, lw=1.6, mutation_scale=10)
        t = say(x + 0.52, 0.66, text, fs=11)
        x += 0.52 + size(t)[0] + 0.45
    say(0.40, 0.38, "The wall lies half-way between a fluid cell and a boundary cell (hatched).", GREY, 11)


@picture(5.70)
def fv_scalar():
    """A finite-volume scalar: the flux through a face, the cells that give the value at the face, the window in time."""
    band(0.15, 5.55, "A finite-volume scalar: one value per cell, moved by the fluxes through the faces")
    say(0.60, 4.86, "In space: the value at a face comes from the upwind side", fs=12.5, weight="bold")
    say(7.15, 4.86, "In time: one update per window of flow steps", fs=12.5, weight="bold")
    cw, x0, y0, hh = 0.85, 0.60, 2.62, 1.40
    C = np.array((0.97, 0.95, 0.90, 0.72, 0.30, 0.10, 0.04))       # a front that the flow carries to the right

    def level(v):
        return y0 + 0.12 + 1.15 * v

    for i, (v, name) in enumerate(zip(C, ("", "", "b", "c", "d", "", ""))):
        x = x0 + cw * i
        ax.add_patch(Rectangle((x, y0), cw, level(v) - y0, fc=tint(BLUE, 0.16), ec="none", zorder=2))
        ax.add_patch(Rectangle((x, y0), cw, hh, fc="none", ec=tint(SLATE, 0.6), lw=0.9, zorder=3))
        ax.plot([x, x + cw], [level(v)] * 2, color=BLUE, lw=2.0, zorder=4)
        say(x + cw / 2, y0 - 0.19, f"${name}$" if name else "", fs=15, ha="center", family="STIXGeneral")
    xf = x0 + 4 * cw                                               # the face between the cells c and d
    b, c, d = C[2:5]
    p, q = c - b, d - c
    s = 2 * p * q / (p * p + q * q)
    cf = c + s / 4 * ((1 - s / 3) * p + (1 + s / 3) * q)           # the value of scheme="fv" at the face
    ax.plot([xf, xf], [y0, y0 + hh], color=INK, lw=2.4, zorder=5)
    ax.plot([xf - cw / 2, xf], [level(c), level(cf)], color=RED, lw=1.3, ls=(0, (3, 2)), zorder=6)
    ax.plot(xf, level(cf), "o", color=RED, ms=6, zorder=8)
    say(xf + 0.13, level(cf) + 0.04, "$C_f$", RED, 15, family="STIXGeneral")
    arrow((x0 + 0.15, 4.34), (x0 + 1.35, 4.34), GREY, lw=1.6, mutation_scale=11)
    say(x0 + 1.47, 4.34, "the flow", GREY, 11)
    arrow((xf - 0.45, 4.34), (xf + 0.45, 4.34), RED, lw=2.2, mutation_scale=13)
    say(xf + 0.60, 4.34, r"$F = J\,C_f - D\,(d - c)$", fs=15, family="STIXGeneral")
    for y, i0, i1, colour, code, text in ((2.04, 2, 4, AMBER, 'scheme="fv"', "3 cells, second order: keeps the bounds, blurs more"),
                                          (1.46, 1, 5, GREEN, 'scheme="weno5"',
                                           "5 cells, fifth order: keeps fronts best, small overshoots")):
        xa, xb = x0 + cw * i0 + 0.05, x0 + cw * (i1 + 1) - 0.05
        ax.plot([xa, xa, xb, xb], [y + 0.10, y, y, y + 0.10], color=colour, lw=1.8, zorder=4)
        t = say(x0 + 0.05, y - 0.20, code, colour, 11, **MONO)
        say(x0 + 0.05 + size(t)[0] + 0.12, y - 0.20, text, fs=11)
    for y, symbol, text in ((0.80, "$J$", "the mass that the flow carries through the face, from the populations"),
                            (0.52, "$C_f$", "the value at the face (the dot), from the cells of the scheme")):
        say(0.60, y, symbol, fs=15, family="STIXGeneral")
        say(1.05, y, text, fs=11)

    w, yt = 0.50, 3.62                                             # a window: flow steps, then one scalar step
    for i in range(4):
        ax.add_patch(FancyBboxPatch((7.15 + (w + 0.06) * i, yt - 0.25), w, 0.50, fc=tint(SLATE, 0.16), ec=SLATE, lw=1.3,
                                    boxstyle="round,pad=0,rounding_size=0.05", zorder=3))
    xe = 7.15 + (w + 0.06) * 3 + w
    length(7.15, xe, yt + 0.42, "m flow steps")
    arrow((xe + 0.05, yt), (xe + 0.37, yt), INK, lw=1.3)
    ax.add_patch(FancyBboxPatch((xe + 0.42, yt - 0.25), 1.55, 0.50, fc=tint(BLUE, 0.16), ec=BLUE, lw=1.5,
                                boxstyle="round,pad=0,rounding_size=0.05", zorder=3))
    say(xe + 0.42 + 0.775, yt, "1 scalar step", fs=11, ha="center", zorder=4)
    say((7.15 + xe) / 2, yt - 0.50, "each adds the mass through", GREY, 11, ha="center")
    say((7.15 + xe) / 2, yt - 0.74, "every face to J", GREY, 11, ha="center")
    say(xe + 0.42 + 0.775, yt - 0.50, "Runge-Kutta, 2 stages", GREY, 11, ha="center")
    say(xe + 0.42 + 0.775, yt - 0.74, '("weno5": 3 stages)', GREY, 11, ha="center")
    for y, text in ((2.14, "The solver chooses m: at most 16, and so small"), (1.90, "that at most half of the mass of a cell is"),
                    (1.66, "exchanged in a window."), (1.22, "The flow feels the buoyancy of the scalar"),
                    (0.98, "at the middle of the window.")):
        say(7.15, y, text, fs=11)


@picture(6.00)
def level_edge():
    """What crosses the edge between two levels, in both directions (algorithms/level_coupling.md; methods 14.5)."""
    band(0.15, 5.85, "At the edge between two levels: the moments go across, the populations are built again")
    say(0.55, 5.14, "Populations cannot be copied across the edge: their non-equilibrium part is proportional to τ Δx, "
        "which differs")
    say(0.55, 4.90, "between the two levels. So the moments of the cells go across, and the populations are built from them "
        "on the other side.")
    a, xs, w, h = 0.90, 0.55, 2.80, 1.30                           # a coarse cell; the sketches; a card

    def sketch(yb, fine_halo):
        for j in range(2):
            ax.add_patch(Rectangle((xs, yb + a * j), a, a, fc="white", ec=SLATE, lw=1.2, zorder=2))
            ax.plot(xs + a / 2, yb + a * (j + 0.5), "o", color=SLATE, ms=5, zorder=8)
        for i in range(2):
            for j in range(4):
                ax.add_patch(Rectangle((xs + a + a / 2 * i, yb + a / 2 * j), a / 2, a / 2, fc=tint(BLUE, 0.14),
                                       ec=tint(BLUE, 0.75), lw=0.9, zorder=2))
                ax.plot(xs + a + a / 2 * (i + 0.5), yb + a / 2 * (j + 0.5), "o", color=BLUE, ms=3, zorder=8)
        ax.plot([xs + a] * 2, [yb, yb + 2 * a], color=INK, lw=2.4, zorder=6)
        for j in range(4 if fine_halo else 2):                     # the halo cells, and where their values come from
            if fine_halo:
                x, y, e, colour = xs + a / 2, yb + a / 2 * j, a / 2, AMBER
                arrow((xs + a / 2, yb + a * (j // 2 + 0.5)), (x + e / 2, y + e / 2), colour, lw=1.1, mutation_scale=7)
            else:
                x, y, e, colour = xs + a, yb + a * j, a, GREEN
                for i in range(4):
                    arrow((x + e / 4 * (1 + 2 * (i % 2)), y + e / 4 * (1 + 2 * (i // 2))), (x + e / 2, y + e / 2), colour,
                          lw=1.1, mutation_scale=7)
            ax.add_patch(Rectangle((x + 0.03, y + 0.03), e - 0.06, e - 0.06, fc=tint(colour, 0.22) if fine_halo else "none",
                                   ec=colour, lw=1.5, ls=(0, (3, 2)), zorder=5))
            ax.plot(x + e / 2, y + e / 2, "o", color=colour, ms=4.5, zorder=9)

    def card(x, y, colour, title, *lines):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=5, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)
        for k, line in enumerate(lines):
            more = dict(fs=15, family="STIXGeneral") if line.startswith("$") else {}
            say(x, y - 0.14 + 0.125 * (len(lines) - 1) - 0.25 * k, line, ha="center", zorder=6, **more)

    rows = ((2.65, True, "coarse → fine", "the halo cells of a fine block (dashed) lie in coarse cells",
             ((SLATE, "1  Moments", "density, momentum, stress, …", "of the coarse cells, kept at", "the last two time steps"),
              (AMBER, "2  Interpolate", "in time to the fine step,", "in space to the centre", "of each halo cell"),
              (BLUE, "3  Build populations", "the equilibrium, and the", "non-equilibrium part times",
               r"$\sigma = \tau_f\,/\,2\tau_c$"))),
            (0.55, False, "fine → coarse", "a halo cell of a coarse block (dashed) covers 2 × 2 fine cells",
             ((BLUE, "1  Moments", "of the fine cells that", "the halo cell covers"),
              (GREEN, "2  Average", "the mean of the 2 × 2 records", "(2 × 2 × 2 in 3D)"),
              (SLATE, "3  Build populations", "in the same way, with", r"$\sigma = 2\tau_c\,/\,\tau_f$"))))
    for yb, fine_halo, name, what, cards in rows:
        sketch(yb, fine_halo)
        t = say(2.72, yb + 1.74, name, fs=12.5, weight="bold")
        say(2.72 + size(t)[0] + 0.15, yb + 1.74, what, GREY, 11)
        for k, (colour, title, *lines) in enumerate(cards):
            card(4.12 + 3.05 * k, yb + 0.82, colour, title, *lines)
            if k:
                arrow((4.12 + 3.05 * k - w / 2 - 0.22, yb + 0.82), (4.12 + 3.05 * k - w / 2 - 0.03, yb + 0.82), INK)


@picture(6.30)
def collision_models():
    """Which collision model for which flow, and what each relaxes at which rate (collision guide, section 1)."""
    band(0.15, 6.15, "Which collision model? They differ in how fast each part of the populations relaxes")
    xs = (0.55, 4.45, 8.05)
    for x, text in zip(xs, ("your flow", "use", "what relaxes, and at which rate")):
        say(x, 5.52, text, GREY, 11.5, weight="bold")
    rows = (
        (SLATE, ("a smooth flow, periodic or with few walls;", "speed matters most"),
         "BGK, the default", 'collision="bgk"', "the fastest", ("everything: 1/τ",)),
        (BLUE, ("walls by bounce-back, a large τ, or a sweep", "of the viscosity on one grid"),
         "TRT", 'collision="trt"', "the wall stays half-way between cells", ("even part: 1/τ", "odd part: from Λ")),
        (AMBER, ("τ close to ½ (a high Reynolds number on a", "coarse grid), turbulence"),
         "a subgrid model (Smagorinsky)", "smagorinsky=0.17", "with BGK, TRT or MRT", ("τ rises where the strain is large",)),
        (RED, ("τ close to ½ without a subgrid model,", "periodic or with few walls"),
         "HRR", 'collision="hrr", hrr_sigma=0.995', "3 to 5 times slower than BGK in double",
         ("a rebuilt non-equilibrium part: 1/τ",)),
        (GREEN, ("you must reproduce published MRT results",),
         "MRT", 'collision="mrt"', "D2Q9 and D3Q19 only", ("shear: 1/τ", "odd: from Λ", "others: fixed")))
    for k, (colour, flow, name, code, why, chips) in enumerate(rows):
        y = 4.86 - 0.93 * k
        ax.plot([0.45, W - 0.45], [y + 0.465] * 2, color=tint(SLATE, 0.30), lw=0.9, zorder=2)
        for i, line in enumerate(flow):
            say(xs[0], y + 0.13 * (len(flow) - 1) - 0.26 * i, line, fs=11)
        say(xs[1], y + 0.27, name, fs=12.5, weight="bold")
        say(xs[1], y, code, colour, 11, **MONO)
        say(xs[1], y - 0.26, why, GREY, 11)
        x = xs[2]
        for chip in chips:
            t = say(x + 0.12, y, chip, fs=11, zorder=6)
            w = size(t)[0] + 0.24
            ax.add_patch(FancyBboxPatch((x, y - 0.19), w, 0.38, fc=tint(colour, 0.14), ec=colour, lw=1.3, zorder=5,
                                        boxstyle="round,pad=0,rounding_size=0.08"))
            x += w + 0.10
    say(0.55, 0.42, "In all of them the relaxation time τ sets the viscosity, ν = (τ − ½) / 3. Scalars keep their own collision.",
        GREY, 11)


@picture(5.60)
def sponge_layers():
    """Where a sponge layer acts and how its rate rises towards the face (source and sponge guide, section 2)."""
    band(0.15, 5.45, "A sponge layer pulls the flow towards a target, so that waves fade instead of coming back")
    # left: the domain of the lee-wave example, 24 by 12 diameters, to scale
    x0, y0, s = 0.60, 1.50, 0.255                    # lower left corner, inches per diameter
    wd, ht = 24 * s, 12 * s
    X, Y = np.meshgrid((np.arange(480) + 0.5) / 20, (np.arange(240) + 0.5) / 20)   # in diameters from the corner
    rate = np.maximum.reduce([np.clip(1 - (24 - X) / 4, 0, 1), np.clip(1 - Y / 2, 0, 1),
                              np.clip(1 - (12 - Y) / 2, 0, 1)]) ** 2             # the larger value where layers overlap
    shade = np.empty(rate.shape + (4,))
    shade[..., :3] = matplotlib.colors.to_rgb(AMBER)
    shade[..., 3] = 0.62 * rate
    ax.imshow(shade, extent=(x0, x0 + wd, y0, y0 + ht), origin="lower", aspect="auto", zorder=2)
    ax.add_patch(Rectangle((x0, y0), wd, ht, fc="none", ec=INK, lw=1.4, zorder=6))
    for y in (y0 + ht - 2 * s, y0 + 2 * s):                                      # the inner edges
        ax.plot([x0, x0 + wd - 4 * s], [y, y], color=AMBER, lw=1.1, ls=(0, (4, 3)), zorder=5)
    ax.plot([x0 + wd - 4 * s] * 2, [y0 + 2 * s, y0 + ht - 2 * s], color=AMBER, lw=1.1, ls=(0, (4, 3)), zorder=5)
    cx, cy = x0 + 6 * s, y0 + 6 * s
    ax.add_patch(Circle((cx, cy), 0.5 * s, fc=SLATE, ec=INK, lw=1.0, zorder=7))
    for dy in (-0.55, 0.0, 0.55):                    # the stream that comes in
        arrow((x0 - 0.42, cy + dy), (x0 - 0.04, cy + dy), BLUE, lw=1.3)
    t = np.linspace(0.0, 1.0, 241)                   # waves behind the body that fade inside the layers
    for k, slope in enumerate((0.34, 0.20, -0.20, -0.34)):
        xw = cx + 0.25 + t * (wd - 6 * s - 0.27)
        yw = cy + slope * (xw - cx)
        left = np.minimum.reduce([np.clip((y0 + ht - yw) / (2 * s), 0, 1), np.clip((yw - y0) / (2 * s), 0, 1),
                                  np.clip((x0 + wd - xw) / (4 * s), 0, 1)])      # 1 outside the layers, 0 at a face
        yy = yw + 0.10 * left ** 1.5 * np.sin(2 * np.pi * (xw - cx) / 0.62 + k)
        for j in range(0, 240, 4):
            ax.plot(xw[j:j + 5], yy[j:j + 5], color=BLUE, lw=1.3, alpha=float(left[j + 2]) ** 1.5, zorder=4,
                    solid_capstyle="round")
    say(x0 + 0.10, y0 + ht - 1.3 * s, '"y+": 2.0', AMBER, 10.5, **MONO)
    say(x0 + 0.10, y0 + 1.3 * s, '"y-": 2.0', AMBER, 10.5, **MONO)
    say(x0 + wd - 4 * s + 0.20, cy, '"x+": 4.0', AMBER, 10.5, ha="center", rotation=90, **MONO)
    say(x0 + 0.10, cy + 0.74, "outside the layers", GREY, 10.5)
    say(x0 + 0.10, cy + 0.50, "nothing changes", GREY, 10.5)
    say(x0, 1.14, 'rate = sim.sponge_ramp({"x+": 4.0, "y-": 2.0, "y+": 2.0}, rate=6.4)', AMBER, 10.5, **MONO)
    say(x0, 0.88, 'sim.set_sponge(rate, velocity=(1.0, 0.0), scalars={"T": 0.0})', AMBER, 10.5, **MONO)
    say(x0, 0.62, "In a layer: du/dt = … − rate (u − target), and the same for each scalar named.", fs=10.5)
    say(x0, 0.36, "To scale: the lee-wave example, 24 by 12 cylinder diameters.", GREY, 10.5)
    # right: the rate across one layer
    px, py, pw, ph = 7.45, 2.42, 3.30, 1.90
    say(px - 0.35, 4.86, "the rate across one layer", fs=12.5, weight="bold")
    d = np.linspace(0.0, 1.0, 120)
    ax.fill_between(px + pw * d, py, py + ph * d ** 2, color=tint(AMBER, 0.30), zorder=3, lw=0)
    ax.plot(px + pw * d, py + ph * d ** 2, color=AMBER, lw=2.2, zorder=5)
    ax.plot([px - 0.35, px + pw], [py, py], color=INK, lw=1.2, zorder=6)
    ax.plot([px + pw] * 2, [py, py + ph + 0.20], color=INK, lw=2.4, zorder=6)
    ax.plot([px, px], [py - 0.07, py + 0.07], color=INK, lw=1.2, zorder=6)
    ax.plot(px + pw, py + ph, "o", color=AMBER, ms=6, zorder=8)
    say(px + pw + 0.10, py + ph + 0.02, "rate", AMBER, 10.5, **MONO)
    say(px + pw + 0.10, py + 0.62, "the face", fs=10.5)
    say(px + pw + 0.10, py + 0.38, "of the", fs=10.5)
    say(px + pw + 0.10, py + 0.14, "domain", fs=10.5)
    say(px, py - 0.26, "inner edge", fs=10.5, ha="center")
    say(px + 0.18, py + 1.40, r"$\sigma = \sigma_{max}\,(1 - d/w)^2$", fs=15)
    say(px + 0.18, py + 1.02, "d: distance from the face", GREY, 10.5)
    length(px, px + pw, py - 0.62, "thickness w")
    say(px - 0.35, 1.14, "Zero at the inner edge: a wave enters without a jump.", fs=10.5)
    say(px - 0.35, 0.88, r"A wave that crosses at speed c is damped by", fs=10.5)
    t = say(px - 0.35, 0.61, r"$\exp(-\sigma_{max}\,w\,/\,(3c))$", fs=13)
    say(px - 0.35 + size(t)[0], 0.61, ": the exponent should be 3 or more,", fs=10.5)
    say(px - 0.35, 0.36, "and the layer at least one wavelength thick.", fs=10.5)


@picture(5.75)
def open_outlets():
    """The four kinds of open outlet: what each holds at the edge and what it suits (boundary catalogue, outflow guide)."""
    band(0.15, 5.60, "Four open outlets: what each holds at the edge of the domain, and what it suits")
    xs, xk, xw, xu = 0.60, 2.30, 5.10, 8.15
    say(xs + 0.30, 5.00, "fluid", GREY, 10, ha="center")
    say(xs + 0.90, 5.00, "outlet", GREY, 10, ha="center")
    for x, text in ((xk, "kind"), (xw, "what it holds at the edge"), (xu, "use it for")):
        say(x, 5.00, text, GREY, 11.5, weight="bold")
    rows = (
        (SLATE, "pressure outlet", '"pressure"',
         ("the density, at the face between", "the two cells; the velocity adjusts"),
         ("channels, pipes and ducts with walls;", "a given pressure drop"),
         "sends back 62 % of a sound pulse"),
        (BLUE, "pressure by extrapolation", '"pressure_extrapolated"',
         ("the density, at the centre of the", "outlet cell; the velocity adjusts"),
         ("the usual choice: as above, also for", "τ close to ½, where \"pressure\" oscillates"),
         "not with the adjoint or set_brinkman()"),
        (RED, "convective outflow", '"outflow"',
         ("what arrives is carried out with", "the flow; a weak pull holds the", "mean density"),
         ("unsteady wakes; sound and", "start-up waves"),
         "sends back 18 % of a sound pulse"),
        (GREEN, "zero-gradient outlet", '"zero_gradient"',
         ("nothing: the outlet cell copies", "its fluid neighbour"),
         ("no pressure gradient along the flow:", "free-slip channels, far-field faces"),
         "not between no-slip walls: mass piles up"))
    for k, (colour, name, code, holds, use, note) in enumerate(rows):
        y = 4.30 - 1.02 * k
        ax.plot([0.45, W - 0.45], [y + 0.51] * 2, color=tint(SLATE, 0.30), lw=0.9, zorder=2)
        ax.add_patch(Rectangle((xs, y - 0.30), 0.60, 0.60, fc="white", ec=INK, lw=1.1, zorder=4))
        ax.add_patch(Rectangle((xs + 0.60, y - 0.30), 0.60, 0.60, fc=tint(colour, 0.22), ec=colour, lw=1.4, zorder=5))
        if k == 0:                                   # the density holds at the face
            ax.plot(xs + 0.60, y, "o", color=colour, ms=8, zorder=8)
            say(xs + 0.76, y, r"$\rho$", fs=15, zorder=8)
        elif k == 1:                                 # ... at the centre of the outlet cell
            ax.plot(xs + 0.84, y, "o", color=colour, ms=8, zorder=8)
            say(xs + 0.95, y + 0.01, r"$\rho$", fs=15, zorder=8)
        elif k == 2:                                 # carried out with the flow
            arrow((xs + 0.22, y), (xs + 1.52, y), colour, lw=2.0)
        else:                                        # a copy of the fluid neighbour
            say(xs + 0.30, y, r"$f$", fs=15, ha="center", zorder=8)
            say(xs + 0.90, y, r"$f$", fs=15, ha="center", zorder=8)
            arrow((xs + 0.42, y), (xs + 0.78, y), colour, lw=1.6)
        say(xk, y + 0.14, name, fs=12.5, weight="bold")
        say(xk, y - 0.14, code, colour, 11, **MONO)
        for i, line in enumerate(holds):
            say(xw, y + 0.13 * (len(holds) - 1) - 0.26 * i, line, fs=11)
        for i, line in enumerate(use):
            say(xu, y + 0.26 - 0.26 * i, line, fs=11)
        say(xu, y - 0.26, note, GREY, 11)
    t = say(xs, 0.44, 'sim.set_boundary("x+", "outflow")', RED, 11, **MONO)
    say(xs + size(t)[0] + 0.15, 0.44, "puts the chosen kind on a face of the domain, here on the face x+.", GREY, 11)


@picture(6.00)
def output_files():
    """The files a run can write and what opens each (running a simulation, ParaView output, checkpoints)."""
    band(0.15, 5.85, "Four kinds of file a run can write, and what opens each")
    xc, xf, xr = 0.50, 5.10, 7.30
    for x, text in ((xc, "in the script"), (xf, "on disk"), (xr, "open it with")):
        say(x, 5.16, text, GREY, 11.5, weight="bold")
    t = say(xc, 4.76, "a writer for", fs=11)
    say(xc + size(t)[0] + 0.10, 4.76, "run.add_output(writer, schedule)", SLATE, 10.5, **MONO)
    say(xc, 1.92, "checkpoints", fs=11)
    rows = (
        (4.25, BLUE, 'sim.vtk_series("out/run")', ("run.pvd", "run_<step>.vti"),
         (("ParaView: open run.pvd", INK, None),), "the whole grid, in m, s and SI units"),
        (3.36, GREEN, 'runner.H5Series("out/flow", fields)', ("flow.h5", "flow.xdmf"),
         (("ParaView: open flow.xdmf", INK, None), ('runner.load_h5("out/flow")', GREEN, MONO)),
         "in the units of the simulation; needs h5py"),
        (2.47, AMBER, 'runner.NpzSeries("out/line", fields, index=…)', ("line_<step>.npz",),
         (('runner.load_npz("out/line")', AMBER, MONO),), "whole fields, a plane, a line, one cell, or numbers"),
        (1.44, RED, 'run.add_checkpointer("state", schedule)', ("state_<step>.chk",),
         (("run.run(pickup=True)", RED, MONO), ("the script goes on from the newest file", INK, None)),
         "the newest two files are kept"))
    for y, colour, code, files, readers, note in rows:
        ax.add_patch(FancyBboxPatch((xc, y - 0.24), 4.15, 0.48, fc="white", ec=colour, lw=1.5, zorder=5,
                                    boxstyle="round,pad=0,rounding_size=0.08"))
        say(xc + 0.14, y, code, colour, 10.5, zorder=6, **MONO)
        arrow((xc + 4.23, y), (xf - 0.08, y), colour, lw=1.6)
        h = 0.26 * len(files) + 0.18
        ax.add_patch(FancyBboxPatch((xf, y - h / 2), 1.75, h, fc=tint(colour, 0.12), ec=colour, lw=1.2, zorder=5,
                                    boxstyle="round,pad=0,rounding_size=0.08"))
        for i, name in enumerate(files):
            say(xf + 0.14, y + 0.13 * (len(files) - 1) - 0.26 * i, name, fs=10.5, zorder=6, **MONO)
        arrow((xf + 1.83, y), (xr - 0.08, y), colour, lw=1.6)
        lines = [*readers, (note, GREY, None)]
        for i, (text, ink, font) in enumerate(lines):
            say(xr, y + 0.13 * (len(lines) - 1) - 0.26 * i, text, ink, 10.5 if font else 11, **(font or {}))
    t = say(xc, 0.66, "schedule", SLATE, 10.5, **MONO)
    t2 = say(xc + size(t)[0] + 0.10, 0.66, "says when it is due, for example", GREY, 11)
    x = xc + size(t)[0] + 0.10 + size(t2)[0] + 0.10
    t3 = say(x, 0.66, "runner.EverySteps(500)", SLATE, 10.5, **MONO)
    t4 = say(x + size(t3)[0] + 0.10, 0.66, "or", GREY, 11)
    say(x + size(t3)[0] + 0.10 + size(t4)[0] + 0.10, 0.66, "runner.EveryTime(0.1)", SLATE, 10.5, **MONO)
    say(xc, 0.40, "A single file without a runner: sim.write_vtk(\"state\"), sim.save_checkpoint(\"state.chk\").",
        GREY, 11)


@picture(5.90)
def shape_masks():
    """How a shape becomes a mask of cells, and how masks combine (shapes on the grid, sections 1 and 2)."""
    band(0.15, 5.75, "Shapes on the grid: a cell belongs to a shape if its centre is inside")
    # left: one small disc, cell by cell
    x0, y0, c, n = 0.75, 1.36, 0.36, 9
    say(x0, 5.06, "geometry.circle(shape, (4.5, 4.5), 3.3)", SLATE, 10.5, **MONO)
    I, J = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    inside = (I - 4.5) ** 2 + (J - 4.5) ** 2 < 3.3 ** 2
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x0 + c * i, y0 + c * j), c, c, fc=tint(SLATE, 0.32) if inside[i, j] else "white",
                                   ec=tint(SLATE, 0.45), lw=0.8, zorder=3))
            ax.plot(x0 + c * (i + 0.5), y0 + c * (j + 0.5), "o", color=INK if inside[i, j] else GREY, ms=2.6, zorder=5)
    ax.add_patch(Circle((x0 + 4.5 * c, y0 + 4.5 * c), 3.3 * c, fc="none", ec=RED, lw=1.8, zorder=6))
    for (i, j), dy, lines in (((7, 5), 0.62, ("centre inside:", "in the mask")),
                              ((7, 6), 1.72, ("centre outside:", "not in the mask"))):
        xt, yt = x0 + n * c + 0.22, y0 + c * 4.5 + dy
        ax.plot([x0 + c * (i + 0.5), xt - 0.06], [y0 + c * (j + 0.5), yt - 0.13], color=INK, lw=0.9, zorder=7)
        say(xt, yt, lines[0], fs=10.5)
        say(xt, yt - 0.25, lines[1], fs=10.5)
    say(x0, 0.84, "The dots are the cell centres, the red line is the shape.", GREY, 10.5)
    say(x0, 0.58, "The mask is True in the filled cells.", GREY, 10.5)
    # right: the example of section 2, 120 by 80 cells
    X, Y = np.meshgrid(np.arange(120) + 0.5, np.arange(80) + 0.5, indexing="ij")
    disc = (X - 40) ** 2 + (Y - 40) ** 2 < 15 ** 2
    slot = (X >= 25) & (X < 55) & (Y >= 37) & (Y < 43)
    a = np.radians(-10)
    u, v = np.cos(a) * (X - 90) + np.sin(a) * (Y - 40), -np.sin(a) * (X - 90) + np.cos(a) * (Y - 40)
    wing = (u / 20) ** 2 + (v / 5) ** 2 < 1
    wedge = (X > 60) & (Y > 10) & ((X - 60) / 20 + (Y - 10) / 15 < 1)
    assert disc.sum() == 716                          # the number printed on the page
    solid = (disc & ~slot) | wing | wedge
    px, py, d = 6.05, 1.30, 0.044
    shade = np.ones(solid.T.shape + (3,))
    shade[solid.T] = matplotlib.colors.to_rgb(SLATE)
    ax.imshow(shade, extent=(px, px + 120 * d, py, py + 80 * d), origin="lower", aspect="auto", zorder=3,
              interpolation="nearest")
    ax.add_patch(Rectangle((px, py), 120 * d, 80 * d, fc="none", ec=INK, lw=1.2, zorder=6))
    say(px + 120 * d - 0.08, py + 0.15, "120 by 80 cells", GREY, 9.5, ha="right", zorder=8)
    say(px, 5.06, "solid = (disc & ~slot) | wing | wedge", SLATE, 10.5, **MONO)
    for (xc, yc), (xl, yl), text in (((40, 52), (40, 66), "disc"), ((27, 40), (11, 40), "~slot"),
                                     ((90, 44), (90, 58), "wing"), ((70, 14), (88, 14), "wedge")):
        say(px + xl * d, py + yl * d, text, fs=10.5, ha="center", zorder=8, **MONO)
        ex, ey = px + xl * d + (0.26 if xl < xc else -0.30 if xl > xc else 0), py + yl * d - (0.12 if yl > yc else 0)
        ax.plot([ex, px + xc * d], [ey, py + yc * d], color=INK, lw=0.9, zorder=7)
    t = say(px, 0.84, "ids[solid] = wall", SLATE, 10.5, **MONO)
    say(px + size(t)[0] + 0.12, 0.84, "paints the mask into the array for sim.geometry.", GREY, 10.5)
    say(px, 0.58, "Masks combine with | (union), & (intersection) and ~ (complement).", GREY, 10.5)


@picture(6.30)
def gpu_transfers():
    """What each way of getting data out of a GPU run costs, in time steps (GPU guide, sections 5 and 7.3)."""
    with open(HERE.parent / "gpu" / "results" / "transfers_gpu.csv", newline="") as f:
        ms = {row["op"]: float(row["ms"]) for row in csv.DictReader(f) if row["shape"] == "2048x2048"}
    one = ms["one step (from run(n))"]
    band(0.15, 6.15, "What it costs to get data out of a GPU run, in time steps")
    say(0.35, 5.52, f"D2Q9, 2048 by 2048 cells, single precision, on an RTX 2000 Ada: one step takes {one:.2f} ms. "
        "Measured by docs/gpu/transfers.py.", GREY, 10.5)
    groups = (
        ("a view: the data stays on the GPU, for CuPy or PyTorch",
         (("device_array('populations')", 'device_array("populations")'),
          ("device_array('velocity')", 'device_array("velocity")'))),
        ("a copy to the host, as a NumPy array",
         (("probe(1 cell)", "probe(cells), one cell"),
          ("device_array('velocity') + .get()", 'device_array("velocity") + .get()'),
          ("density()", "density()"), ("velocity()", "velocity()"), ("populations()", "populations()"))),
        ("a file",
         (("write_vtk(density, velocity)", "write_vtk(), density and velocity"),)))
    xl, xb, scale = 0.55, 4.05, 5.20 / 150.0          # labels, the zero line, inches per step
    y = 5.08
    top = y - 0.20
    for title, rows in groups:
        say(xl, y, title, GREY, 11, weight="bold")
        y -= 0.37
        for op, label in rows:
            steps = ms[op] / one
            say(xl, y, label, fs=10.5, **MONO)
            ax.add_patch(Rectangle((xb, y - 0.10), steps * scale, 0.20, fc=BLUE, ec="none", zorder=4))
            number = f"{steps:.3f}" if steps < 0.01 else f"{steps:.2f}" if steps < 1 else f"{steps:.1f}" if steps < 10 \
                else f"{steps:.0f}"
            time = f"{ms[op]:.3f}" if ms[op] < 0.01 else f"{ms[op]:.2f}" if ms[op] < 1 else f"{ms[op]:.1f}" if ms[op] < 10 \
                else f"{ms[op]:.0f}"
            t = say(xb + steps * scale + 0.10, y, f"{number} steps", fs=11, weight="bold")
            say(xb + steps * scale + 0.10 + size(t)[0] + 0.08, y, f"{time} ms", GREY, 10.5)
            y -= 0.37
        y -= 0.04
    ax.plot([xb, xb], [y + 0.26, top], color=INK, lw=1.0, zorder=5)
    say(xl, 0.72, "For a signal in time use probes; for your own GPU code take the views.", fs=11)
    say(xl, 0.46, "Write a file every few hundred or thousand steps, not every step.", fs=11)


@picture(5.70)
def derivative_stencils():
    """Which cells a derivative uses in the fluid and next to a wall (derivatives, post-processing in brief)."""
    band(0.15, 5.55, "Derivatives on the grid: the cells that a derivative uses, in the fluid and next to a wall")
    x0, c, xa, xb, xo = 0.60, 0.50, 4.65, 8.05, 11.05
    for x, text in ((xa, "first derivative"), (xb, "second derivative")):
        say(x, 4.98, text, GREY, 11.5, weight="bold")
    say(xo, 4.98, "order", GREY, 11.5, weight="bold", ha="center")
    rows = (
        ("fluid on both sides", (), 3, (-1, 0, 1),
         r"$\partial f = (f_{1} - f_{-1})\,/\,2$", r"$\partial^2 f = f_{1} - 2 f_{0} + f_{-1}$", "2"),
        ("a wall on one side", (0, 1), 2, (0, 1, 2, 3),
         r"$\partial f = (-3 f_{0} + 4 f_{1} - f_{2})\,/\,2$", r"$\partial^2 f = 2 f_{0} - 5 f_{1} + 4 f_{2} - f_{3}$", "2"),
        ("one fluid neighbour only", (0, 1, 2, 5, 6), 3, (0, 1),
         r"$\partial f = f_{1} - f_{0}$", r"$\partial^2 f = 0$", "1"))
    for k, (title, walls, zero, used, first, second, order) in enumerate(rows):
        y = 4.02 - 1.22 * k
        say(x0, y + 0.50, title, fs=11.5, weight="bold")
        for i in range(7):
            wall, hit = i in walls, i - zero in used
            ax.add_patch(Rectangle((x0 + c * i, y - c / 2), c, c, zorder=3, lw=1.0, ec=INK if not wall else SLATE,
                                   fc=SLATE if wall else tint(BLUE, 0.28) if hit else "white"))
            if hit:
                say(x0 + c * (i + 0.5), y - 0.41, str(i - zero).replace("-", "−"), BLUE, 10.5, ha="center")
        ax.plot(x0 + c * (zero + 0.5), y, "o", color=RED, ms=7, zorder=6)
        say(xa, y, first, fs=14)
        say(xb, y, second, fs=14)
        say(xo, y, order, fs=13, ha="center", weight="bold")
    ax.add_patch(Rectangle((x0, 0.73), 0.22, 0.22, fc=SLATE, ec=SLATE, zorder=3))
    say(x0 + 0.32, 0.84, "wall or body", GREY, 10.5)
    ax.plot(x0 + 1.75, 0.84, "o", color=RED, ms=7, zorder=6)
    say(x0 + 1.92, 0.84, "the cell of the derivative", GREY, 10.5)
    ax.add_patch(Rectangle((x0 + 4.05, 0.73), 0.22, 0.22, fc=tint(BLUE, 0.28), ec=INK, lw=1.0, zorder=3))
    say(x0 + 4.37, 0.84, "the cells the two formulas read, numbered from that cell", GREY, 10.5)
    say(x0, 0.45, "Divide by dx (the second derivative by dx²). Where the domain is periodic the neighbours wrap around. "
        "Cells that are not fluid get 0.", GREY, 10.5)


@picture(7.45)
def user_guide_map():
    """A script from top to bottom, and the page of the user guide for each part of it (user guide)."""
    band(0.15, 7.30, "A script from top to bottom, and the page of the user guide for each part")
    xc, wc, xp = 0.45, 5.55, 6.45
    say(xc, 6.65, "in your script", GREY, 11.5, weight="bold")
    say(xp, 6.65, "the page for it", GREY, 11.5, weight="bold")
    parts = (
        (BLUE, ("sim = lf.Simulation(x=(-5, 15), y=(-2.5, 2.5), ref_length=1.0,",
                "                    cells=20, ref_velocity=1.0, viscosity=0.01,"),
         "Physical units", "your units, the grid and the time step", ""),
        (PINK, ("                    refine=[((-1.5, -1.5), (12.0, 1.5), 1)])",),
         "Grid refinement", "finer cells where they are needed", ""),
        (GREEN, ('sim.add_scalar(kappa, buoyancy=(0, 1), name="T")', "sim.set_body_force((ax, ay))"),
         "Equations and their terms", "one call for each term",
         "Heat, salt and other scalars · Ice · Porous media · Two-phase flow"),
        (AMBER, ('sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))',
                 'sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)'),
         "Walls, inlets and outlets", "profiles, pressure, fluxes of a scalar", "Open outlets and moving walls"),
        (RED, ("sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5))",),
         "Bodies", "shapes, STL files, on springs, in free fall", "Dye and grains · Shapes on the grid"),
        (SLATE, ("print(lf.check(sim))",),
         "Checks before a run", "is the setup inside the limits of the method?", ""),
        (SLATE, ("run = runner.Runner(sim, stop_time=100.0)",
                 'run.add_output(runner.H5Series("out/flow", ["velocity"]),',
                 "               runner.EveryTime(1.0))", "run.run()"),
         "Running a simulation", "schedules, output files, checkpoints", "ParaView output · Checkpoint and restart"),
        (SLATE, ("u = sim.velocity()",),
         "Post-processing", "derivatives, vortex criteria, statistics", "Plotting"))
    y = 6.40
    for colour, code, page, what, more in parts:
        h = max(0.235 * len(code) + 0.17, 0.50 if more else 0.0)
        ax.add_patch(FancyBboxPatch((xc, y - h), wc, h, fc="white", ec=colour, lw=1.5, zorder=5,
                                    boxstyle="round,pad=0,rounding_size=0.07"))
        ym = y - h / 2
        for k, line in enumerate(code):
            say(xc + 0.14, ym + 0.235 * ((len(code) - 1) / 2 - k), line, colour, 10, zorder=6, **MONO)
        arrow((xc + wc + 0.08, ym), (xp - 0.10, ym), colour, lw=1.6)
        y1 = ym + (0.13 if more else 0.0)
        t = say(xp, y1, page, fs=11.5, weight="bold")
        say(xp + size(t)[0] + 0.12, y1, what, GREY, 10.5)
        if more:
            t = say(xp, ym - 0.13, "also:", GREY, 10.5)
            say(xp + size(t)[0] + 0.08, ym - 0.13, more, fs=10.5)
        y -= h + 0.12
    say(xc, 0.44, "The longer tutorials, which derive the methods step by step, fold out below their topic in the menu.", GREY, 10.5)


@picture(3.85)
def contact_angle():
    """A drop on three walls, each with its contact angle (two-phase guide)."""
    band(0.15, 3.70, "The contact angle: how the heavy fluid meets a wall, measured in the heavy fluid")
    wide, high, R, y0 = 3.55, 1.62, 0.92, 1.42          # size of a panel, radius of the half disc, the wall
    for k, (angle, what) in enumerate(((60, "the heavy fluid spreads"), (90, "the default"),
                                       (120, "it draws together"))):
        x0 = 0.42 + 3.80 * k
        xm, t = x0 + wide / 2, np.radians(angle)
        r = R * np.sqrt(np.pi / 2 / (t - np.sin(t) * np.cos(t)))     # the part of a circle with the area of the half disc
        ax.add_patch(Rectangle((x0, y0), wide, high, fc=tint(BLUE, 0.10), ec="none", zorder=1))
        a = np.linspace(-t, t, 181)
        ax.fill(xm + r * np.sin(a), y0 + r * (np.cos(a) - np.cos(t)), color=BLUE, zorder=3, lw=0)
        ax.plot([x0, x0 + wide], [y0, y0], color=INK, lw=5, zorder=4, solid_capstyle="butt")
        xc = xm + r * np.sin(t)                          # where the interface meets the wall
        ax.plot([xc, xc - 1.02 * np.cos(t)], [y0, y0 + 1.02 * np.sin(t)], color=RED, lw=2.0, zorder=6)
        b = np.pi - np.linspace(0, t, 61)
        ax.plot(xc + 0.40 * np.cos(b), y0 + 0.40 * np.sin(b), color="white", lw=2.0, zorder=6)
        say(xc + 0.62 * np.cos(np.pi - t / 2), y0 + 0.62 * np.sin(np.pi - t / 2), f"{angle}°", "white", 13,
            ha="center", weight="bold", zorder=7)
        say(xm, y0 - 0.33, f"{angle}°: {what}", fs=12.5, ha="center", weight="bold")
        say(xm, y0 - 0.63, f"contact_angle={angle}", SLATE, 12, ha="center", **MONO)
    say(0.54, y0 + high - 0.20, "light fluid", fs=11.5, zorder=6)
    say(0.42 + wide / 2, y0 + 0.17, "heavy fluid", "white", 11.5, ha="center", zorder=6)
    code_after(2.75, 0.42, "In the call of the wall:", 'sim.set_boundary("y-", "wall", contact_angle=60)', SLATE)


@picture(5.80)
def phase_interface():
    """The interface between two fluids as the phase field holds it: a layer W cells wide (two-phase guide)."""
    band(0.15, 5.65, "Two fluids on the grid: the interface is a layer a few cells wide, and φ says where you are in it")
    n, d, R, Wd = 30, 0.132, 8.0, 4.0                  # cells, inches per cell, drop radius and width W in cells
    x0, y0 = 0.50, 0.92
    i, j = np.indices((n, n)) + 0.5
    r = np.hypot(i - n / 2, j - n / 2)
    phi = 0.5 - 0.5 * np.tanh(2 * (r - R) / Wd)
    shade = matplotlib.colors.LinearSegmentedColormap.from_list("phase", [tint(BLUE, 0.07), BLUE])
    ax.imshow(phi.T, extent=(x0, x0 + n * d, y0, y0 + n * d), origin="lower", aspect="auto", cmap=shade,
              vmin=0, vmax=1, zorder=3)
    for k in range(n + 1):
        ax.plot([x0 + k * d, x0 + k * d], [y0, y0 + n * d], color="white", lw=0.5, zorder=4)
        ax.plot([x0, x0 + n * d], [y0 + k * d, y0 + k * d], color="white", lw=0.5, zorder=4)
    xm, ym = x0 + n * d / 2, y0 + n * d / 2
    say(xm, ym + 0.60, "heavy fluid", "white", 11.5, ha="center", weight="bold", zorder=6)
    say(xm, ym + 0.34, r"$\phi = 1$", "white", 14, ha="center", zorder=6)
    say(x0 + 0.12, y0 + n * d - 0.20, "light fluid", fs=11.5, weight="bold", zorder=6)
    say(x0 + 0.12, y0 + n * d - 0.46, r"$\phi = 0$", fs=14, zorder=6)
    xa, xb = xm - (R + 6) * d, xm - (R - 6) * d        # the cut: 6 cells on each side of the interface
    yc = ym - 0.5 * d
    ax.plot([xa, xb], [yc, yc], color=RED, lw=2.0, zorder=6, solid_capstyle="butt")
    for x in (xa, xb):
        ax.plot([x, x], [yc - 0.08, yc + 0.08], color=RED, lw=2.0, zorder=6)
    say(xa, yc + 0.22, "cut", RED, 10.5, zorder=6)
    say(x0, 0.62, "a heavy drop, 16 cells across, with W = 4", GREY, 10.5)

    px, py, pw, ph = 5.75, 2.55, 5.45, 2.30             # the profile along the cut
    X = lambda x: px + (x + 6) / 12 * pw
    Y = lambda f: py + f * ph
    ax.plot([px, px + pw], [py, py], color=INK, lw=1.0, zorder=4)
    ax.plot([px, px], [py, py + ph], color=INK, lw=1.0, zorder=4)
    for x in range(-6, 7, 2):
        ax.plot([X(x), X(x)], [py - 0.06, py], color=INK, lw=1.0)
        say(X(x), py - 0.21, str(x).replace("-", "−"), GREY, 10, ha="center")
    say(px + pw / 2, py - 0.47, "distance along the cut from the middle of the interface, in cells", GREY, 10.5,
        ha="center")
    for f in (0, 0.5, 1):
        ax.plot([px - 0.06, px], [Y(f), Y(f)], color=INK, lw=1.0)
        say(px - 0.14, Y(f), f"{f:g}", GREY, 10, ha="right")
    say(px - 0.14, Y(1) + 0.30, r"$\phi$", fs=15, ha="right")
    for f in (0.12, 0.88):
        ax.plot([px, px + pw], [Y(f), Y(f)], color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=3)
    say(px + pw - 0.05, Y(0.12) + 0.14, "0.12", GREY, 10, ha="right")
    say(px + 0.08, Y(0.88) + 0.14, "0.88", GREY, 10)
    for x in (-Wd / 2, Wd / 2):
        ax.plot([X(x), X(x)], [py, py + ph], color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=3)
    x = np.linspace(-6, 6, 241)
    ax.plot(X(x), Y(0.5 + 0.5 * np.tanh(2 * x / Wd)), color=BLUE, lw=2.4, zorder=5)
    xk = np.arange(-5.5, 6.0, 1.0)
    ax.plot(X(xk), Y(0.5 + 0.5 * np.tanh(2 * xk / Wd)), "o", color=BLUE, mec="white", mew=1.0, ms=7, zorder=6)
    length(X(-Wd / 2), X(Wd / 2), py + ph + 0.16, "W = 4 cells", INK)
    say(X(-5.8), Y(0.30), "light fluid", GREY, 10.5)
    say(X(5.8), Y(0.70), "heavy fluid", GREY, 10.5, ha="right")
    say(X(5.95), Y(0.36), r"$\phi = \frac{1}{2} + \frac{1}{2}\,\tanh\,(2x\,/\,W)$", fs=12.5, ha="right")
    xt = px - 0.35
    t = say(xt, 1.55, "Density and dynamic viscosity follow φ:", fs=11)
    say(xt + size(t)[0] + 0.14, 1.55,
        r"$\rho = \rho_L + \phi\,(\rho_H - \rho_L)$,   $\mu = \mu_L + \phi\,(\mu_H - \mu_L)$", fs=13)
    t = say(xt, 1.19, "Surface tension acts only inside the layer, where φ changes:", fs=11)
    say(xt + size(t)[0] + 0.14, 1.19, r"$\mathbf{F}_s = \mu_\phi \nabla\phi$", fs=13)
    t = say(xt, 0.62, "width, mobility", SLATE, 10.5, **MONO)
    say(xt + size(t)[0] + 0.12, 0.62, "are numerical choices; the other inputs are physics.", GREY, 10.5)


@picture(6.30)
def gpu_buffers():
    """One time step in memory: read one buffer, write the other, swap; the order of the bytes (GPU guide)."""
    band(0.15, 6.15, "One time step in memory: read one buffer, write the other, swap")
    d, y0, xl, xr = 0.50, 2.80, 0.60, 8.90              # one cell; lower edge and left edges of the two patches
    near = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    yc = y0 + 2.5 * d
    for x0, colour, name, when in ((xl, BLUE, "f_", "the populations at time t"),
                                   (xr, AMBER, "f_next_", "at time t + 1")):
        xc = x0 + 2.5 * d
        ax.add_patch(Rectangle((x0, y0), 5 * d, 5 * d, fc="white", ec="none", zorder=2))
        for a, b in (near if colour == BLUE else [(0, 0)]):
            ax.add_patch(Rectangle((xc + (a - 0.5) * d, yc + (b - 0.5) * d), d, d, fc=tint(colour, 0.22), ec="none",
                                   zorder=2.5))
        for k in range(6):
            ax.plot([x0 + k * d] * 2, [y0, y0 + 5 * d], color=tint(GREY, 0.5), lw=0.7, zorder=3)
            ax.plot([x0, x0 + 5 * d], [y0 + k * d] * 2, color=tint(GREY, 0.5), lw=0.7, zorder=3)
        ax.add_patch(Rectangle((xc - d / 2, yc - d / 2), d, d, fc="none", ec=INK, lw=1.8, zorder=6))
        for a, b in near:
            if colour == BLUE:                           # pull: what moves towards the cell
                arrow((xc + a * d, yc + b * d), (xc + 0.40 * a * d, yc + 0.40 * b * d), colour, lw=1.6)
            else:                                        # the cell's own populations after the collision
                arrow((xc, yc), (xc + 0.42 * a * d, yc + 0.42 * b * d), colour, lw=1.4, mutation_scale=7)
        ax.plot(xc, yc, "o", color=colour, ms=5, zorder=8)
        t = say(x0, y0 + 5 * d + 0.26, name, colour, 12, **MONO)
        say(x0 + size(t)[0] + 0.12, y0 + 5 * d + 0.26, when, GREY, 10.5)
    say(xl + 2.5 * d, y0 - 0.26, "read: one population from each neighbour", fs=10.5, ha="center")
    say(xr + 2.5 * d, y0 - 0.26, "write: the 9 populations of the cell", fs=10.5, ha="center")

    bx, bw = 3.85, 4.30                                  # the kernel
    ax.add_patch(FancyBboxPatch((bx, y0), bw, 5 * d, fc="white", ec=SLATE, lw=1.5, zorder=5,
                                boxstyle="round,pad=0,rounding_size=0.08"))
    t = say(bx + 0.22, y0 + 2.22, "stream_collide", SLATE, 12, zorder=6, **MONO)
    say(bx + 0.22 + size(t)[0] + 0.12, y0 + 2.22, "one kernel for the whole step", GREY, 10.5, zorder=6)
    for k, text in enumerate(("streaming: pull from the neighbours", "boundary links: walls, open boundaries",
                              "moments: density and velocity", "collision, with the force",
                              "the scalars of the cell")):
        say(bx + 0.30, y0 + 1.84 - 0.32 * k, str(k + 1), SLATE, 11, weight="bold", zorder=6)
        say(bx + 0.56, y0 + 1.84 - 0.32 * k, text, fs=11, zorder=6)
    say(bx + 0.22, y0 + 0.24, "each population is read once and written once", GREY, 10, zorder=6)
    arrow((xl + 5 * d + 0.07, yc), (bx - 0.05, yc), BLUE, lw=2.0)
    arrow((bx + bw + 0.05, yc), (xr - 0.07, yc), AMBER, lw=2.0)

    ys = 2.04                                            # the swap
    arrow((xl + 2.5 * d, ys), (xr + 2.5 * d, ys), GREY, lw=1.2, style="<|-|>")
    a = say(0, ys, "swap_buffers()", SLATE, 10.5, zorder=9, **MONO)
    b = say(0, ys, "the buffer just written is read in the next step; no data moves", fs=10.5, zorder=9)
    wa, wb = size(a)[0], size(b)[0]
    x = W / 2 - (wa + 0.12 + wb) / 2
    a.set_x(x)
    b.set_x(x + wa + 0.12)
    ax.add_patch(Rectangle((x - 0.12, ys - 0.14), wa + wb + 0.36, 0.28, fc=PANEL, ec="none", zorder=8))

    say(xl, 1.60, "The order of the bytes in a buffer", fs=11.5, weight="bold")
    say(W - xl, 1.60, "memory: 2 buffers × Q populations × 8 or 4 bytes for each cell", GREY, 10.5, ha="right")
    e, shade = 0.19, lambda i: tint(BLUE, 0.30 + 0.70 * i / 8)       # one square; light f_0 to dark f_8
    rows = ((1.14, "GPU", "LayoutLeft", [([shade(i)] * 7, f"$f_{i}$ of every cell") for i in (0, 1, 8)],
             "one array per population, the cells in a row"),
            (0.58, "CPU", "LayoutRight", [([shade(i) for i in range(9)], text)
                                          for text in ("cell 0: $f_0$ to $f_8$", "cell 1", "last cell")],
             "the populations of a cell side by side"))
    for y, name, layout, groups, note in rows:
        say(xl, y + 0.03, name, fs=11, weight="bold")
        say(xl, y - 0.20, layout, GREY, 9)
        x = xl + 0.95
        for k, (colours, label) in enumerate(groups):
            if k == 2:
                say(x, y, "…", GREY, 12)
                x += 0.38
            for i, c in enumerate(colours):
                ax.add_patch(Rectangle((x + i * e, y - 0.085), e - 0.02, 0.17, fc=c, ec="none", zorder=4))
            say(x + len(colours) * e / 2, y - 0.22, label, GREY, 9.5, ha="center")
            x += len(colours) * e + 0.20
        say(7.75, y, note, fs=10.5)


@picture(6.50)
def force_path():
    """The force on a cell: what adds up, and where it enters the time step (algorithms/forcing.md, LBM guide)."""
    band(0.15, 6.35, "The force on a cell: what adds up, and where it enters the time step")

    def card(x0, x1, y0, y1, colour, title, code=""):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, fc="white", ec=colour, lw=1.5, zorder=5,
                                    boxstyle="round,pad=0,rounding_size=0.08"))
        say(x0 + 0.14, y1 - 0.22, title, fs=10.5, weight="bold", zorder=6)
        say(x1 - 0.14, y1 - 0.22, code, colour, 9.5, ha="right", zorder=6, **MONO)

    card(0.45, 11.53, 3.92, 4.67, INK, "")                # the sum
    say(0.60, 4.42, r"$\mathbf{F}_b(\mathbf{x})\ =$", fs=14, zorder=6)
    t = say(0.60, 4.12, "Forcing::at()", SLATE, 9.5, zorder=6, **MONO)
    say(0.60 + size(t)[0] + 0.10, 4.12, "adds them up for one cell", GREY, 9.5, zorder=6)
    parts = ((SLATE, "a uniform body force", "set_body_force", r"$\mathbf{f}$"),
             (GREEN, "buoyancy of each scalar", "add_scalar(…, buoyancy=)", r"$+\ \sum_s \mathbf{b}_s\,C_s(\mathbf{x})$"),
             (BLUE, "a force for each cell", "set_body_force_field", r"$+\ \mathbf{f}_{\mathrm{field}}(\mathbf{x})$"),
             (RED, "immersed bodies", 'add_geometry(…, method="ibm")', r"$+\ \mathbf{f}_{\mathrm{IBM}}(\mathbf{x})$"))
    for k, (colour, title, code, term) in enumerate(parts):
        x0 = 0.45 + 2.82 * k
        card(x0, x0 + 2.62, 4.99, 5.74, colour, title)
        say(x0 + 0.14, 5.17, code, colour, 9.5, zorder=6, **MONO)
        arrow((x0 + 1.31, 4.99), (x0 + 1.31, 4.67), colour, lw=1.6)
        say(x0 + 1.31, 4.42, term, fs=14, ha="center", zorder=6)

    kinds = ((0.45, 2.95, SLATE, "a plain fluid cell", "", r"$\mathbf{F} = \mathbf{F}_b$", ""),
             (3.15, 6.95, AMBER, "in a sponge layer", "sponge_force",
              r"$\mathbf{F} = \mathbf{F}_b - \sigma\rho\,(\mathbf{u} - \mathbf{u}_t)$",
              "F depends on u, and u on half of F: solved together"),
             (7.15, 11.53, PINK, "in a porous zone", "porous_flow",
              r"$\mathbf{F} = \varepsilon\,\mathbf{F}_b - \rho\,\varepsilon\,(\nu/K + F_\varepsilon\,|\mathbf{u}|/\sqrt{K}\,)\,\mathbf{u}$",
              "the velocity is the root of a quadratic"))
    for x0, x1, colour, title, code, formula, note in kinds:
        xm = (x0 + x1) / 2
        card(x0, x1, 2.50, 3.60, colour, title, code)
        say(xm, 3.02 if note else 2.95, formula, fs=13, ha="center", zorder=6)
        say(xm, 2.68, note, GREY, 9.5, ha="center", zorder=6)
        arrow((xm, 3.92), (xm, 3.60), colour, lw=1.6)
        ax.plot([xm, xm], [2.50, 2.20], color=colour, lw=1.6, zorder=4)
    ax.plot([1.70, 9.34], [2.20, 2.20], color=INK, lw=1.6, zorder=4, solid_capstyle="round")
    say(7.00, 2.20, r"the force $\mathbf{F}$ of the cell", fs=10.5, ha="center", zorder=6,
        bbox=dict(fc=PANEL, ec="none", pad=3))

    steps = ((0.45, 5.85, "step 3 of the time step: moments", "velocity()",
              r"$\mathbf{j} = \sum_i \mathbf{c}_i f_i$,      $\mathbf{u} = (\,\mathbf{j} + \mathbf{F}/2\,)\,/\,\rho$",
              "half of the force is in the velocity"),
             (6.13, 11.53, "step 4: collision", "guo_force()",
              r"$f_i^{*} = f_i - \omega\,(f_i - f_i^{\mathrm{eq}}) + (1 - \omega/2)\,F_i$",
              r"$F_i = w_i\,[\,3\,\mathbf{c}_i\!\cdot\!\mathbf{F} + 9\,(\mathbf{c}_i\!\cdot\!\mathbf{u})"
              r"(\mathbf{c}_i\!\cdot\!\mathbf{F}) - 3\,\mathbf{u}\!\cdot\!\mathbf{F}\,]$"))
    for x0, x1, title, code, formula, more in steps:
        xm = (x0 + x1) / 2
        card(x0, x1, 0.85, 1.95, BLUE, title, code)
        say(xm, 1.40, formula, fs=13, ha="center", zorder=6)
        if more.startswith("$"):
            say(xm, 1.05, more, fs=11.5, ha="center", zorder=6)
        else:
            say(xm, 1.05, more, GREY, 9.5, ha="center", zorder=6)
        arrow((xm, 2.20), (xm, 1.95), INK, lw=1.6)
    say(0.45, 0.50, "Half of the force is in the velocity, the rest enters with the collision: each step adds exactly "
        "F to the momentum of the cell.", GREY, 10.5)


@picture(5.70)
def scalar_coupling():
    """A scalar has its own small set of populations, carried by the flow and pushing back through buoyancy
    (algorithms/scalar.md, scalar guide, user guide)."""
    band(0.15, 5.55, "A scalar on the grid: its own small set of populations, carried by the flow")
    e, yc = 1.60, 3.42                                   # edge of the two cells, the height of their centres
    sets = ((2.20, BLUE, "the flow", r"9 populations $f_i$  (D2Q9)",
             [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]),
            (9.80, GREEN, "a scalar", r"5 populations $h_i$  (D2Q5)", [(1, 0), (-1, 0), (0, 1), (0, -1)]))
    for xc, colour, name, what, links in sets:
        ax.add_patch(Rectangle((xc - e / 2, yc - e / 2), e, e, fc=tint(colour, 0.10), ec=colour, lw=1.5, zorder=3))
        for a, b in links:
            arrow((xc, yc), (xc + 0.60 * a, yc + 0.60 * b), colour, lw=1.8)
        ax.plot(xc, yc, "o", color=colour, ms=6, zorder=8)
        say(xc, yc + e / 2 + 0.52, name, fs=12, ha="center", weight="bold")
        say(xc, yc + e / 2 + 0.24, what, GREY, 10.5, ha="center")
    say(2.20, yc - e / 2 - 0.30, r"$\rho = \sum_i f_i$,    $\rho\mathbf{u} = \sum_i \mathbf{c}_i f_i + \mathbf{F}/2$",
        fs=12.5, ha="center")
    say(9.80, yc - e / 2 - 0.30, r"$C = \sum_i h_i$", fs=12.5, ha="center")

    arrow((3.30, yc + 0.45), (8.70, yc + 0.45), BLUE, lw=2.0)        # the flow carries the scalar
    say(6.0, yc + 0.98, "the mass flux of the flow carries the scalar", fs=11, ha="center")
    say(6.0, yc + 0.68, r"$h_i^{\mathrm{eq}} = w_i\,C\,(1 + \mathbf{c}_i\!\cdot\!\rho\mathbf{u}\,/\,c_s^2)$", fs=13,
        ha="center")
    arrow((8.70, yc - 0.45), (3.30, yc - 0.45), GREEN, lw=2.0)       # the scalar pushes the flow
    say(6.0, yc - 0.70, r"$\mathbf{F} = -\,\mathbf{g}\,\beta\,(C - C_0)$", fs=13, ha="center")
    say(6.0, yc - 1.00, "buoyancy pushes the flow, with C of the step before", fs=11, ha="center")

    ax.plot([0.45, W - 0.45], [1.86, 1.86], color=tint(GREY, 0.4), lw=0.8, zorder=3)
    facts = ((0.45, "diffusion", r"$D = c_s^2\,(\tau_s - \frac{1}{2})$", "one relaxation time for each scalar"),
             (4.45, "in 3D", "7 populations (D3Q7)", r"$c_s^2$ = 1/4 there, 1/3 in 2D"),
             (8.05, "several scalars", "up to four, each with its own set", "temperature, salinity, dye"))
    for x, name, fact, more in facts:
        say(x, 1.56, name, fs=11, weight="bold")
        say(x, 1.24, fact, fs=12.5 if fact.startswith("$") else 11)
        say(x, 0.94, more, GREY, 10)
    t = say(0.45, 0.48, 'sim.add_scalar(kappa, buoyancy=(0, 1), name="T")', GREEN, 10.5, **MONO)
    say(0.45 + size(t)[0] + 0.14, 0.48, "adds one scalar with its buoyancy term", GREY, 10.5)


@picture(8.19)
def code_layers():
    """The layers of the code from a script down to Kokkos, with the main files of each (code guide)."""
    band(0.15, 8.04, "The layers of the code, from your script down to the GPU or the CPU")
    x0, x1, xc = 0.45, W - 0.45, 3.05                    # the layers; the left end of the cards

    def layer(y, h, colour, name, path, cards=(), note="", more=""):
        """One layer with its lower edge at y: name and path at the left, a card for each file, a note after
        them and a line below them."""
        ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, h, fc=tint(colour, 0.10), ec="none", zorder=2,
                                    boxstyle="round,pad=0,rounding_size=0.08"))
        ym = y + h / 2
        say(x0 + 0.15, ym + (0.13 if path else 0), name, fs=11.5, weight="bold", zorder=6)
        say(x0 + 0.15, ym - 0.14, path, colour, 9, zorder=6, **MONO)
        x, yk = xc, y + h - 0.335 if more else ym
        for file, what in cards:
            a = say(x + 0.10, yk + 0.13, file, colour, 9.5, zorder=6, **MONO)
            b = say(x + 0.10, yk - 0.13, what, GREY, 9.5, zorder=6)
            w = max(size(a)[0], size(b)[0]) + 0.20
            ax.add_patch(FancyBboxPatch((x, yk - 0.27), w, 0.54, fc="white", ec=colour, lw=1.2, zorder=5,
                                        boxstyle="round,pad=0,rounding_size=0.06"))
            x += w + 0.14
        say(x + (0.06 if cards else 0), yk, note, fs=10, zorder=6)
        say(xc, y + 0.17 + 0.10 * more.count("\n"), more, GREY, 9.5, zorder=6)
        if y > 1.0:                                      # it calls the layer below
            arrow((x0 + 0.55, y), (x0 + 0.55, y - 0.22), INK, lw=1.5, mutation_scale=9)

    layer(6.89, 0.50, GREY, "your script", "")
    say(xc, 7.14, "import lattiflow as lf      sim = lf.Simulation(...)      sim.run(time=...)", SLATE, 10,
        zorder=6, **MONO)
    layer(5.45, 1.22, BLUE, "Python package", "python/lattiflow/",
          (("units.py", "Simulation: your units"), ("solver.py", "Solver: a regular grid"),
           ("refined.py", "RefinedSolver: a refined grid"), ("runner.py", "Runner: schedules, output")),
          more="your own terms: reactions.py and twelve files of ready formulas (bio.py, ocean.py, ...); checks: preflight.py,\n"
               "combinations.py; results: post.py, viz.py; also geometry.py, schemes.py, ecs.py, adjoint.py, optimize.py, shape.py, heat.py")
    layer(4.71, 0.52, SLATE, "bindings", "python/src/bindings.cpp",
          note="nanobind: a thin layer without logic; it makes the compiled module lattiflow._core")
    layer(3.79, 0.70, GREEN, "public C++ API", "include/lattiflow/",
          (("lattiflow.hpp", "Solver, Config, Boundary"), ("refined.hpp", "RefinedSolver"),
           ("geometry.hpp", "Mesh, Polygon, STL"), ("vtk.hpp", "VTK output")), note="no Kokkos here")
    layer(2.87, 0.70, AMBER, "library, compiled once", "src/",
          (("lattiflow.cpp", "make_solver()"), ("*_instance.cpp.in", "one unit per lattice and precision"),
           ("*_advance.cpp.in", "kernels of the time step"), ("geometry.cpp, vtk.cpp", "STL, file writers")))
    layer(1.70, 0.95, RED, "kernels", "include/lattiflow/detail/",
          (("cell/", "the physics of one cell, a file per step"), ("formula/", "your functions in a cell"),
           ("uniform/", "the regular solver"), ("refined/", "the refined solver")),
          more="cell/ and formula/ serve both solvers; also bodies/ (moving shapes), adjoint/ (gradients), "
               "output/ (fields, checkpoints)")
    layer(0.78, 0.70, INK, "Kokkos", "", (("Kokkos::Cuda", "a GPU"), ("Kokkos::OpenMP", "the cores of a CPU")),
          note="the same kernel source runs on both")
    say(x0, 0.46, "Only src/ and include/lattiflow/detail/ see Kokkos: a C++ program includes lattiflow.hpp, links the "
        "library and needs no CUDA compiler.", GREY, 10.5)


@picture(5.95)
def ibm_on_level():
    """An immersed body on a refined grid: one level, its markers and the margin it needs (refined IBM guide)."""
    band(0.15, 5.80, "An immersed body on a refined grid lives on one level")
    gx, gy, dc = 0.50, 0.78, 0.36                        # corner of the drawing, a cell of level 0
    df, fx, fy = dc / 2, gx + dc, gy + dc                # a cell of level 1, corner of the fine region
    for k in range(14):
        ax.plot([gx + k * dc] * 2, [gy, gy + 12 * dc], color=tint(GREY, 0.5), lw=0.7, zorder=2)
    for k in range(13):
        ax.plot([gx, gx + 13 * dc], [gy + k * dc] * 2, color=tint(GREY, 0.5), lw=0.7, zorder=2)
    ax.add_patch(Rectangle((fx, fy), 22 * df, 20 * df, fc="white", ec="none", zorder=2.2))
    for k in range(23):
        ax.plot([fx + k * df] * 2, [fy, fy + 20 * df], color=tint(BLUE, 0.35), lw=0.45, zorder=2.4)
    for k in range(21):
        ax.plot([fx, fx + 22 * df], [fy + k * df] * 2, color=tint(BLUE, 0.35), lw=0.45, zorder=2.4)
    ax.add_patch(Rectangle((fx, fy), 22 * df, 20 * df, fc="none", ec=BLUE, lw=1.8, zorder=4))
    say(gx + 0.05, gy + 0.18, "level 0", GREY, 9.5, zorder=5)
    say(fx + 0.07, fy + 0.18, "level 1", BLUE, 9.5, zorder=5)

    c, R = np.array([11.0, 10.0]), 4.7                   # the body, in cells of level 1
    at = lambda q: (fx + q[0] * df, fy + q[1] * df)
    ax.add_patch(Circle(at(c), R * df, fc=tint(SLATE, 0.22), ec=SLATE, lw=1.5, zorder=3))
    lo, hi = np.floor(c - R) - 3, np.ceil(c + R) + 3     # the cells that must be on the body's level
    ax.add_patch(Rectangle(at(lo), (hi[0] + 1 - lo[0]) * df, (hi[1] + 1 - lo[1]) * df, fc="none", ec=PINK, lw=1.6,
                           ls=(0, (5, 3)), zorder=5))
    angles = 2 * np.pi * np.arange(38) / 38              # markers 0.7 cells apart, 0.5 cells inside
    marks = c + (R - 0.5) * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    one = marks[4]                                       # the marker whose cells are shown
    i0 = np.ceil(one - 2.5)
    ax.add_patch(Rectangle(at(i0), 4 * df, 4 * df, fc=tint(AMBER, 0.35), ec=AMBER, lw=1.4, zorder=3.5))
    ax.plot(*zip(*[at(q) for q in marks]), "o", color=RED, ms=3.2, zorder=6)
    ax.plot(*at(one), "o", color=RED, mec=INK, mew=0.9, ms=5, zorder=7)

    def note(y, colour, head, lines, to):
        """A white box at height y with a bold head and lines of text, and a line to a point of the drawing."""
        h = 0.44 + 0.24 * len(lines)
        ax.add_patch(FancyBboxPatch((5.75, y - h / 2), 5.80, h, fc="white", ec=colour, lw=1.5, zorder=8,
                                    boxstyle="round,pad=0,rounding_size=0.08"))
        say(5.90, y + h / 2 - 0.22, head, fs=10.5, weight="bold", zorder=9)
        for k, line in enumerate(lines):
            say(5.90, y + h / 2 - 0.47 - 0.24 * k, line, GREY, 10, zorder=9)
        ax.plot([5.75, to[0]], [y, to[1]], color=colour, lw=1.4, zorder=7, solid_capstyle="round")
        ax.plot(*to, "o", color=colour, ms=5, zorder=9)

    note(4.80, BLUE, "one body, one level",
         ("the level of the block that holds its centre; on level L the body is",
          r"forced and moved $2^L$ times in one step of level 0"), (fx + 22 * df, fy + 17.5 * df))
    note(3.70, AMBER, "one marker reaches 4 × 4 cells",
         ("it reads the velocity there and spreads its force there",), at(i0 + np.array([4, 2.6])))
    note(2.74, RED, "markers on the surface",
         ("0.7 cells apart and 0.5 cells inside, in cells of the body's level",), at(marks[36]))
    note(1.64, PINK, "the body plus 3 cells must be on that level",
         ("checked at placement and before every step: fixed boxes must cover",
          "its whole path; with adaptive refinement the blocks go with the body"), (fx + (hi[0] + 1) * df, fy + 4.5 * df))
    t = say(5.75, 0.80, "refine_near={body: 1}", SLATE, 10.5, **MONO)
    say(5.75 + size(t)[0] + 0.12, 0.80, "refines the grid around a body.", GREY, 10.5)
    say(5.75, 0.50, "Positions, forces and torques are in the units of level 0.", GREY, 10.5)


@picture(6.20)
def wall_force():
    """The force on a wall by momentum exchange: the links of a body and what one link carries (momentum exchange)."""
    band(0.15, 6.05, "The force on a wall is the momentum that crosses its links")
    gx, gy, e, nx, ny = 0.55, 1.80, 0.36, 12, 10         # the grid at the left
    c, R = np.array([5.85, 5.0]), 3.3                    # the body, in cells
    at = lambda q: (gx + q[0] * e, gy + q[1] * e)
    solid = lambda i, j: (i + 0.5 - c[0]) ** 2 + (j + 0.5 - c[1]) ** 2 < R * R
    for i in range(nx):
        for j in range(ny):
            if solid(i, j):
                ax.add_patch(Rectangle(at((i, j)), e, e, fc=tint(SLATE, 0.30), ec="none", zorder=2))
    for k in range(nx + 1):
        ax.plot([gx + k * e] * 2, [gy, gy + ny * e], color=tint(GREY, 0.5), lw=0.6, zorder=2.5)
    for k in range(ny + 1):
        ax.plot([gx, gx + nx * e], [gy + k * e] * 2, color=tint(GREY, 0.5), lw=0.6, zorder=2.5)
    ax.add_patch(Circle(at(c), R * e, fc="none", ec=SLATE, lw=1.6, zorder=4))
    for i in range(nx):                                  # every link from a fluid cell into the body
        for j in range(ny):
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                if solid(i, j) or not (0 <= i + d[0] < nx and 0 <= j + d[1] < ny and solid(i + d[0], j + d[1])):
                    continue
                x0, d = np.array([i + 0.5, j + 0.5]), np.array(d, float)
                b, cc = d @ (x0 - c), (x0 - c) @ (x0 - c) - R * R
                q = (-b - np.sqrt(b * b - d @ d * cc)) / (d @ d)      # where the link meets the wall
                ax.plot(*zip(at(x0), at(x0 + q * d)), color=RED, lw=1.0, zorder=5, solid_capstyle="round")
                ax.plot(*at(x0 + q * d), "o", color=RED, ms=2.6, zorder=6)
                ax.plot(*at(x0), "o", color=GREY, ms=2.2, zorder=5.5)
    t = say(gx, gy - 0.24, "a link: from a fluid cell into the body;", GREY, 9.5)
    say(gx + size(t)[0] + 0.07, gy - 0.24, "the dot is where it meets the wall", RED, 9.5)

    s, zx, zy = 1.55, 5.85, 3.72                         # the link of cells (9, 5) and (8, 5), enlarged
    ym, xw = zy + s / 2, zx + 1.5 * s - 0.388 * s        # its height; its wall point
    ax.add_patch(Rectangle(at((8, 5)), 2 * e, e, fc="none", ec=INK, lw=1.3, zorder=7))
    for y0, y1 in ((gy + 6 * e, zy + s), (gy + 5 * e, zy)):
        ax.plot([gx + 10 * e, zx], [y0, y1], color=GREY, lw=0.8, zorder=3)
    y = np.linspace(zy, zy + s, 40)
    arc = xw - np.sqrt((R * s) ** 2 - (0.5 * s) ** 2) + np.sqrt((R * s) ** 2 - (y - ym + 0.5 * s) ** 2)
    ax.fill(np.r_[zx, arc, zx], np.r_[zy, y, zy + s], fc=tint(SLATE, 0.30), ec="none", zorder=2)
    ax.plot(arc, y, color=SLATE, lw=1.6, zorder=4)
    ax.plot([zx + s] * 2, [zy, zy + s], color=tint(GREY, 0.5), lw=0.8, zorder=3)
    ax.add_patch(Rectangle((zx, zy), 2 * s, s, fc="none", ec=INK, lw=1.3, zorder=7))
    xf, xb = zx + 1.5 * s, zx + 0.5 * s                  # the centres of the fluid cell and of the wall cell
    ax.plot([xb, xw], [ym, ym], color=GREY, lw=1.0, ls=(0, (2, 2)), zorder=5)
    ax.plot([xw, xf], [ym, ym], color=RED, lw=1.6, zorder=5)
    ax.plot([xb, xf], [ym, ym], "o", color=INK, ms=4.5, zorder=8)
    ax.plot(xw, ym, "o", color=RED, ms=6, zorder=8)
    say(xb, zy + 0.18, "wall cell", SLATE, 9.5, ha="center", zorder=8)
    say(xf, zy + 0.18, r"fluid cell $\mathbf{x}$", GREY, 9.5, ha="center", zorder=8)
    say(xw - 0.20, ym + 0.16, r"$\mathbf{x}_w$", RED, 11, ha="center", zorder=8)
    arrow((zx + 2 * s + 0.22, ym + 0.32), (xw + 0.06, ym + 0.32), BLUE, lw=2.0, mutation_scale=13)
    arrow((xw + 0.06, ym - 0.32), (zx + 2 * s + 0.22, ym - 0.32), AMBER, lw=2.0, mutation_scale=13)
    say(zx + 2 * s + 0.32, ym + 0.32, r"$f_k^*$ goes into the wall", BLUE, 11)
    say(zx + 2 * s + 0.32, ym - 0.32, r"$f_{\bar{k}}$ comes back", AMBER, 11)
    length(xw, xf, zy - 0.42, "q", RED)

    t = say(zx, 2.86, "one link gives the wall, in one time step,", GREY, 10.5)
    say(zx + size(t)[0] + 0.15, 2.86, r"$\Delta\mathbf{P} = \mathbf{c}_k\,(f_k^* + f_{\bar{k}})$", fs=14)
    t = say(zx, 2.38, "all links of the wall together:", GREY, 10.5)
    say(zx + size(t)[0] + 0.15, 2.38, r"$\mathbf{F} = \sum \Delta\mathbf{P}$,     "
        r"$\mathbf{T} = \sum\, (\mathbf{x}_w - \mathbf{x}_c) \times \Delta\mathbf{P}$", fs=14)
    say(zx, 1.96, r"$\mathbf{c}_k$: the direction of the link;  $\mathbf{x}_c$: the centre that you choose for the torque",
        GREY, 10.5)

    say(gx, 1.12, "What comes back is computed by the same wall rule as in the time step, so the force fits the wall that "
        "the fluid feels.", GREY, 10.5)
    say(gx, 0.82, "For walls and bodies with bounce-back; a body of markers (IBM) answers the same call from the forces of "
        "its markers.", GREY, 10.5)
    t = say(gx, 0.50, "sim.force(body)", SLATE, 10.5, **MONO)
    say(gx + size(t)[0] + 0.12, 0.50, "gives it in newtons (2D: per metre of depth), at one instant: average it over a period "
        "of an unsteady flow.", GREY, 10.5)


@picture(6.60)
def ibm_step():
    """The immersed boundary method around one marker: read, compare, push (algorithms/ibm.md; methods, section 13)."""
    band(0.15, 6.45, "An immersed body: its markers read the velocity and push the fluid")

    def phi(r):                                          # Peskin's 4-point function: the weight along one axis
        r = abs(r)
        return ((3 - 2 * r + np.sqrt(1 + 4 * r - 4 * r * r)) / 8 if r < 1 else
                (5 - 2 * r - np.sqrt(-7 + 12 * r - 4 * r * r)) / 8 if r < 2 else 0.0)

    e, nx, ny = 0.36, 8, 6                               # cells of each drawing
    X, c = np.array([4.1, 2.9]), np.array([1.2, -2.6])   # the marker that is followed, the centre of the body (cells)
    r = np.hypot(*(X - c))
    angle = np.arctan2(X[1] - c[1], X[0] - c[0]) + 0.7 / r * np.arange(-9, 10)     # markers 0.7 cells apart
    marks = c + r * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    u, U = np.array([2.1, 0.3]), np.array([0.8, 1.9])    # the velocity of the fluid and of the body there (arrows)
    weight = np.array([[phi(i + 0.5 - X[0]) * phi(j + 0.5 - X[1]) for j in range(ny)] for i in range(nx)])
    weight /= weight.max()
    y, w, h = 3.98, 3.50, 3.70
    for k, (x, colour, title, lines, formula) in enumerate((
            (2.10, BLUE, "1  Read the velocity", ("a weighted mean of the 4 × 4 cells", "around the marker; near cells count more"),
             r"$\mathbf{u}_m=\sum\,(\mathbf{u}_0+\mathbf{f}/2\rho)\;\delta$"),
            (6.00, SLATE, "2  Compare with the body", ("the difference of the two velocities", "at the marker gives the force"),
             r"$\Delta\mathbf{F}_m=2\rho_m\,(\mathbf{U}_m-\mathbf{u}_m)$"),
            (9.90, RED, "3  Push the fluid", ("the force goes to the same cells", "with the same weights"),
             r"$\mathbf{f}\;\leftarrow\;\mathbf{f}+\Delta\mathbf{F}_m\,w_m\,\delta$"))):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=5, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)
        x0, y0 = x - nx * e / 2, 3.20
        at = lambda q: (x0 + q[0] * e, y0 + q[1] * e)
        frame = Rectangle((x0, y0), nx * e, ny * e, fc="white", ec=tint(GREY, 0.5), lw=0.8, zorder=5.1)
        body = Circle(at(c), (r + 0.5) * e, fc=tint(SLATE, 0.22), ec=SLATE, lw=1.5, zorder=5.2)      # markers: 0.5 cells inside
        ax.add_patch(frame)
        ax.add_patch(body)
        body.set_clip_path(frame)
        for i in range(1, nx):
            ax.plot([x0 + i * e] * 2, [y0, y0 + ny * e], color=tint(GREY, 0.35), lw=0.6, zorder=5.4)
        for j in range(1, ny):
            ax.plot([x0, x0 + nx * e], [y0 + j * e] * 2, color=tint(GREY, 0.35), lw=0.6, zorder=5.4)
        for q in marks:
            if 0.1 < q[0] < nx - 0.1 and 0.1 < q[1] < ny - 0.1:
                ax.plot(*at(q), "o", color=RED, ms=3.6, zorder=6)
        if k != 1:
            for i in range(nx):
                for j in range(ny):
                    if weight[i, j] > 0:
                        ax.add_patch(Rectangle(at((i, j)), e, e, fc=colour, ec="none", alpha=0.06 + 0.38 * weight[i, j], zorder=5.3))
                        d = 0.74 * u / np.hypot(*u) if k == 0 else 0.95 * weight[i, j] * (U - u) / np.hypot(*(U - u))
                        if np.hypot(*d) > 0.3:           # shorter arrows would be heads only
                            q = np.array([i + 0.5, j + 0.5])
                            arrow(at(q - d / 2), at(q + d / 2), colour, lw=1.2, mutation_scale=8)
            ax.add_patch(Rectangle(at((2, 1)), 4 * e, 4 * e, fc="none", ec=colour, lw=1.4, zorder=5.6))
        else:
            arrow(at(X), at(X + u), BLUE, lw=2.0)
            arrow(at(X), at(X + U), INK, lw=2.0)
            arrow(at(X + u), at(X + U), RED, lw=2.0)
            say(*at(X + u + (0.15, -0.45)), r"fluid $\mathbf{u}_m$", BLUE, 11, ha="center", zorder=8)
            say(*at(X + U + (-0.25, 0.25)), r"body $\mathbf{U}_m$", INK, 11, ha="right", zorder=8)
            say(*at(X + (u + U) / 2 + (0.25, 0.30)), r"$\mathbf{U}_m-\mathbf{u}_m$", RED, 11, ha="left", zorder=8)
        ax.plot(*at(X), "o", color=RED, mec=INK, mew=1.0, ms=6.5, zorder=8)
        say(x, 2.96, lines[0], fs=10.8, ha="center", zorder=6)
        say(x, 2.73, lines[1], fs=10.8, ha="center", zorder=6)
        say(x, 2.37, formula, fs=14, ha="center", zorder=6)
    arrow((3.88, y), (4.22, y), INK)
    arrow((7.78, y), (8.12, y), INK)
    ax.plot([9.90, 9.90, 2.10, 2.10], [y - h / 2, 1.82, 1.82, y - h / 2 - 0.06], color=INK, lw=1.4, zorder=4)
    arrow((2.10, 1.84), (2.10, y - h / 2 - 0.03), INK)
    say(6.00, 1.62, "4 times in every time step: neighbouring markers share cells, so one pass leaves a slip at the surface",
        GREY, 11, ha="center")
    say(0.40, 1.18, "Then the normal time step runs with the force f in the cells, and the markers move with the body.")
    say(0.40, 0.91, "No cell becomes solid, so the body can move freely over the grid.")
    say(0.40, 0.50, r"δ is the weight of a cell, the depth of the colour; $w_m$ is the marker's piece of the surface. In 3D it is 4 × 4 × 4 cells.",
        GREY, 10.5)


@picture(7.00)
def post_map():
    """What can be computed from a run, and when to ask for it (post-processing in brief; reductions; statistics)."""
    band(0.15, 6.85, "What do you want to know? The call for each, and when to ask")
    rng = np.random.default_rng(5)
    nx, ny = 240, 120                                    # a made-up flow between two walls, with eddies
    X, Y = np.meshgrid((np.arange(nx) + 0.5) / ny, (np.arange(ny) + 0.5) / ny, indexing="ij")
    psi = np.zeros((nx, ny))
    for k in range(1, 15):
        for j in (1, 2, 3):
            a, b = rng.uniform(0, 2 * np.pi, 2)
            psi += 0.05 * k ** -1.9 * np.cos(np.pi * k * X + a) * np.cos(np.pi * j * Y + b) * np.sin(np.pi * Y) ** 2
    u, v = 4 * Y * (1 - Y) + np.gradient(psi, 1 / ny, axis=1), -np.gradient(psi, 1 / ny, axis=0)
    vorticity = np.gradient(v, 1 / ny, axis=0) - np.gradient(u, 1 / ny, axis=1)
    colours = matplotlib.colors.LinearSegmentedColormap.from_list

    def card(x, y, w, h, colour, title):
        ax.add_patch(FancyBboxPatch((x, y), w, h, zorder=5, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x + w / 2, y + h - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)

    def plot(x, y, w, h, values=None, **more):
        """A white frame, or one filled with a field; returns the map from (0 to 1, 0 to 1) to the picture."""
        if values is not None:
            ax.imshow(values.T, extent=(x, x + w, y, y + h), origin="lower", aspect="auto", zorder=5.5, **more)
        ax.add_patch(Rectangle((x, y), w, h, fc="white" if values is None else "none", ec=tint(GREY, 0.6), lw=0.8, zorder=5.6))
        return lambda q, r: (x + w * np.asarray(q), y + h * np.asarray(r))

    say(0.40, 6.22, "After a run: from the fields as they are now", BLUE, 12.5, weight="bold")
    for k, (title, lines, call) in enumerate((
            ("A new field", ("the vorticity or a gradient,", "one value in every cell"), "vorticity()  grad()"),
            ("A number", ("mean, sum or largest value", "of all cells or of a box"), "mean() integrate() max()"),
            ("A profile", ("the mean of every layer", "from wall to wall"), "plane_average()"),
            ("A spectrum", ("the energy of the large and", "of the small eddies"), "energy_spectrum()"))):
        x = 0.40 + 2.85 * k
        card(x, 3.50, 2.65, 2.52, BLUE, title)
        say(x + 1.325, 4.13, lines[0], fs=10.8, ha="center", zorder=6)
        say(x + 1.325, 3.91, lines[1], fs=10.8, ha="center", zorder=6)
        say(x + 1.325, 3.67, call, BLUE, 10.5, ha="center", zorder=6, **MONO)
        where = (x + 0.20, 4.34, 2.25, 1.20)
        if k == 0:
            top = np.percentile(np.abs(vorticity), 99)
            plot(*where, vorticity, cmap=colours("both", [BLUE, "white", RED]), vmin=-top, vmax=top)
        elif k == 1:
            speed = np.hypot(u, v)
            at = plot(*where, speed, cmap=colours("one", ["white", BLUE]), vmin=0, vmax=1.15 * speed.max())
            i, j = np.unravel_index(speed.argmax(), speed.shape)
            ax.plot(*at((i + 0.5) / nx, (j + 0.5) / ny), "o", mfc="none", mec=RED, mew=2.0, ms=10, zorder=7)
            (bx, by), (cx, cy) = at(0.08, 0.14), at(0.42, 0.86)
            ax.add_patch(Rectangle((bx, by), cx - bx, cy - by, fc="none", ec=INK, lw=1.5, ls=(0, (4, 2)), zorder=7))
            say(*at(0.25, 0.76), "a box", fs=9.5, ha="center", zorder=8)
            say(*at((i + 0.5) / nx + 0.05, (j + 0.5) / ny), "largest", fs=9.5, zorder=8)
        elif k == 2:
            at = plot(*where)
            for t in (0.0, 0.93):                        # the two walls
                ax.add_patch(Rectangle(at(0, t), 2.25, 0.07 * 1.20, fc=tint(SLATE, 0.5), ec="none", zorder=5.7))
            mean = u.mean(axis=0)
            for j in range(9, ny, 17):
                arrow(at(0.12, 0.07 + 0.86 * Y[0, j]), at(0.12 + 0.72 * mean[j], 0.07 + 0.86 * Y[0, j]), GREY, lw=0.9, mutation_scale=7)
            ax.plot(*at(0.12 + 0.72 * np.r_[0, mean, 0], 0.07 + 0.86 * np.r_[0, Y[0], 1]), color=BLUE, lw=2.2, zorder=7)
            ax.plot(*at([0.12, 0.12], [0.07, 0.93]), color=GREY, lw=0.9, zorder=6)
        else:
            at = plot(*where)
            hat = np.abs(np.fft.rfft(u, axis=0)) ** 2 + np.abs(np.fft.rfft(v, axis=0)) ** 2
            waves = np.arange(1, 15)
            energy = np.log(hat.mean(axis=1)[waves])
            ax.plot(*at(0.12 + 0.76 * np.log(waves) / np.log(waves[-1]),
                        0.26 + 0.58 * (energy - energy.min()) / np.ptp(energy)), "-o", color=BLUE, lw=2.0, ms=3.6, zorder=7)
            say(*at(0.05, 0.10), "large", GREY, 9.5, zorder=7)
            say(*at(0.95, 0.10), "small", GREY, 9.5, ha="right", zorder=7)
            say(*at(0.95, 0.88), "energy", GREY, 9.5, ha="right", zorder=7)

    say(0.40, 3.17, "During a run: ask before it starts", RED, 12.5, weight="bold")
    t = np.linspace(0, 1, 400)
    for x, title, lines, calls, code in (
            (0.40, "A mean over time", ("the mean in every cell, the", "fluctuations, the stresses"),
             ("time_average()", "time_rms()", "reynolds_stress()"), 'start_averaging("velocity", every=0.1); run(time=10)'),
            (6.10, "A signal in time", ("the flow at one point, many", "times; its main frequency"),
             ("post.dominant_frequency()", "post.time_spectrum()"), "run_probes(10, [(0.2, 0.1)], every=0.01)")):
        card(x, 1.02, 5.50, 1.95, RED, title)
        at = plot(x + 0.20, 1.45, 2.55, 1.06)
        if x < 1:                                        # the velocity in one cell, its samples, their mean and rms
            f = lambda q: 0.5 + 0.17 * np.sin(17 * q + 0.4) + 0.12 * np.sin(41 * q + 2.0) + 0.06 * np.sin(83 * q)
            q = np.linspace(0.04, 0.96, 24)
            m, r = f(q).mean(), f(q).std()
            ax.add_patch(Rectangle(at(0, m - r), 2.55, 2 * r * 1.06, fc=tint(RED, 0.16), ec="none", zorder=5.7))
            ax.plot(*at(t, f(t)), color=tint(BLUE, 0.6), lw=1.2, zorder=6)
            ax.plot(*at(q, f(q)), "o", color=BLUE, ms=3.6, zorder=7)
            ax.plot(*at([0, 1], [m, m]), color=RED, lw=2.0, zorder=6.5)
        else:                                            # an oscillation that grows and settles
            f = lambda q: 0.44 + 0.30 * np.tanh(3.5 * q) ** 2 * np.sin(2 * np.pi * 6 * q)
            ax.plot(*at(t, f(t)), color=BLUE, lw=1.8, zorder=6)
            p, q = (3 + 0.25) / 6, (4 + 0.25) / 6
            arrow(at(p, 0.86), at(q, 0.86), RED, lw=1.3, style="<|-|>", mutation_scale=8)
            for e in (p, q):
                ax.plot(*at([e, e], [f(e), 0.94]), color=RED, lw=0.8, zorder=6)
            say(*at(p - 0.03, 0.86), "one period", RED, 9.5, ha="right", zorder=7)
        say(x + 2.95, 2.38, lines[0], fs=10.8, zorder=6)
        say(x + 2.95, 2.16, lines[1], fs=10.8, zorder=6)
        for k, call in enumerate(calls):
            say(x + 2.95, 1.90 - 0.20 * k, call, RED, 10.5, zorder=6, **MONO)
        say(x + 0.20, 1.22, code, INK, 10, zorder=6, **MONO)
    say(0.40, 0.72, 'A field is a name ("velocity", "vorticity", the name of a scalar) or an array of your own. Wall and obstacle cells are left out.',
        fs=10.8)
    say(0.40, 0.44, "With lf.Simulation: positions in m, times in s, results in SI units. An lf.Solver has the same names, in lattice units.", GREY, 10.8)


def nine_numbers():
    """The cell of two pictures: directions and weights of D2Q9, its populations, and their equilibrium."""
    c = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)])
    rest = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
    cu = c @ (0.1, 0.0)                                  # density 1, velocity (0.1, 0): the example of equilibrium.md
    feq = rest * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * 0.1 ** 2)
    return c, rest, feq + 0.22 * rest * (c[:, 0] ** 2 - c[:, 1] ** 2 + c[:, 0] * c[:, 1]), feq      # changes neither sum


@picture(7.15)
def cell_moments():
    """The populations of a cell, their sums, the equilibrium and the collision (equilibrium; moments; LBM guide)."""
    band(0.15, 7.00, "One cell: nine numbers, their two sums, and the equilibrium")
    c, rest, f, feq = nine_numbers()
    rho, (jx, jy) = f.sum(), f @ c

    def rose(x, y, f, colour):
        """The populations as discs that leave the cell, with their direction; the area of a disc is its number."""
        for k in range(4):                               # the cell and its neighbours
            ax.plot([x - 0.66 + 0.44 * k] * 2, [y - 0.66, y + 0.66], color=tint(GREY, 0.35), lw=0.8, zorder=5.2)
            ax.plot([x - 0.66, x + 0.66], [y - 0.66 + 0.44 * k] * 2, color=tint(GREY, 0.35), lw=0.8, zorder=5.2)
        for i in range(9):
            q, r = np.array([x, y]) + 0.36 * c[i], 0.27 * np.sqrt(f[i])
            ax.add_patch(Circle(q, r, fc=tint(colour, 0.45), ec=colour, lw=1.2, zorder=6))
            if i:
                along = c[i] / np.hypot(*c[i])
                arrow(q + r * along, np.array([x, y]) + 0.70 * c[i], colour, lw=1.3, mutation_scale=9)
                say(*(np.array([x, y]) + 0.80 * c[i]), str(i), GREY, 9.5, ha="center", zorder=6)
            else:
                say(x, y, "0", GREY, 9.5, ha="center", zorder=7)

    y0, y1, w = 3.38, 6.45, 3.50
    for x, colour, title in ((2.10, BLUE, "1  Nine numbers"), (6.00, SLATE, "2  Two sums"), (9.90, RED, "3  The equilibrium")):
        ax.add_patch(FancyBboxPatch((x - w / 2, y0), w, y1 - y0, zorder=5, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y1 - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)
    rose(2.10, 5.20, f, BLUE)
    say(2.10, 4.15, "how much fluid goes in each direction", fs=10.8, ha="center", zorder=6)
    say(2.10, 3.93, "in one time step; number 0 stays", fs=10.8, ha="center", zorder=6)
    say(2.10, 3.62, r"$f_0,\;f_1,\;\ldots,\;f_8$", fs=15, ha="center", zorder=6)
    say(6.00, 5.86, "density: add all nine", fs=10.8, ha="center", zorder=6)
    say(6.00, 5.45, rf"$\rho=\sum_i\,f_i={rho:.3f}$", fs=16, ha="center", zorder=6)
    say(6.00, 4.96, "velocity: add them again, each", fs=10.8, ha="center", zorder=6)
    say(6.00, 4.74, "with its direction", fs=10.8, ha="center", zorder=6)
    say(6.00, 4.33, rf"$\rho\mathbf{{u}}=\sum_i\,\mathbf{{c}}_i\,f_i=({jx:.3f},\;{abs(jy):.3f})$", fs=16, ha="center", zorder=6)
    say(6.00, 3.87, "density_momentum()", SLATE, 10.5, ha="center", zorder=6, **MONO)
    say(6.00, 3.64, "velocity()", SLATE, 10.5, ha="center", zorder=6, **MONO)
    rose(9.90, 5.20, feq, RED)
    say(9.90, 4.15, "where many collisions would lead, at", fs=10.8, ha="center", zorder=6)
    say(9.90, 3.93, "this density and this velocity", fs=10.8, ha="center", zorder=6)
    t = say(9.10, 3.62, r"$f_i^{\,eq}(\rho,\mathbf{u})$", fs=15, zorder=6)
    say(9.10 + size(t)[0] + 0.18, 3.62, "feq()", RED, 10.5, zorder=6, **MONO)
    arrow((3.88, 4.90), (4.22, 4.90), INK)
    arrow((7.78, 4.90), (8.12, 4.90), INK)
    arrow((9.90, y0), (9.90, 2.98), INK)

    say(0.40, 3.03, "4  The collision: every number moves towards its equilibrium", fs=12.5, weight="bold")
    base, high = 0.92, 1.05                              # the chart: each number divided by its value at rest
    new = f - (f - feq) / 1.6
    ax.plot([0.55, 6.15], [base, base], color=INK, lw=1.0, zorder=6)
    ax.plot([0.55, 6.15], [base + high] * 2, color=GREY, lw=1.2, ls=(0, (1, 2)), zorder=6.5)
    for i in range(9):
        x = 0.90 + 0.61 * i
        top, goal, after = (base + high * v[i] / rest[i] for v in (f, feq, new))
        ax.add_patch(Rectangle((x - 0.19, base), 0.38, top - base, fc=tint(BLUE, 0.32), ec=BLUE, lw=1.2, zorder=5))
        ax.plot([x - 0.25, x + 0.25], [goal, goal], color=RED, lw=2.4, zorder=7)
        if abs(top - after) > 0.02:
            arrow((x, top), (x, after), INK, lw=1.5, mutation_scale=9)
        say(x - 0.03, 0.70, str(i), GREY, 10.5, ha="right")
        if i:
            d = 0.085 * c[i] / np.hypot(*c[i])
            arrow((x + 0.13 - d[0], 0.70 - d[1]), (x + 0.13 + d[0], 0.70 + d[1]), GREY, lw=1.1, mutation_scale=7)
        else:
            ax.plot(x + 0.11, 0.70, "o", color=GREY, ms=4)
    say(0.55, 0.42, "each bar: the number divided by its value in a fluid at rest", GREY, 10)
    x = 6.75                                             # what the marks mean
    ax.add_patch(Rectangle((x, 2.49), 0.34, 0.17, fc=tint(BLUE, 0.32), ec=BLUE, lw=1.2, zorder=5))
    ax.plot([x, x + 0.34], [2.31, 2.31], color=RED, lw=2.4)
    arrow((x + 0.17, 2.14), (x + 0.17, 1.94), INK, lw=1.5, mutation_scale=9)
    ax.plot([x, x + 0.34], [1.77, 1.77], color=GREY, lw=1.2, ls=(0, (1, 2)))
    for y, text in ((2.575, "the nine numbers of step 1"), (2.31, "their equilibrium, step 3"),
                    (2.04, "the change in one collision"), (1.77, "a fluid at rest")):
        say(x + 0.50, y, text, fs=10.8)
    say(9.70, 2.31, r"$f_i\;\leftarrow\;f_i-\dfrac{f_i-f_i^{\,eq}}{\tau}$", fs=16)
    say(x, 1.36, "The two sums stay as they are: mass and momentum are kept.", fs=10.8)
    say(x, 0.98, r"$\tau$ comes from the viscosity, $\nu=(\tau-1/2)/3$ in lattice units.", GREY, 10.8)
    say(x, 0.74, r"Drawn for $\tau=1.6$; below $\tau=1$ a collision goes past the equilibrium.", GREY, 10.8)


@picture(5.35)
def stream_collide():
    """One time step for a newcomer: the populations move to the next cell, then they relax (the method in 30 minutes)."""
    band(0.15, 5.20, "One time step: every number moves to the next cell, then each cell mixes its own")
    c, rest, f, feq = nine_numbers()                     # what arrives in the middle cell
    leave = rest * (1 + 3 * c @ (0.06, 0.05))            # what the middle cell holds before
    mixed = f - (f - feq) / 1.6
    e, y = 0.92, 3.00

    def number(cell, i, value, colour, lw=1.7, head=True):
        """Population i of a cell: an arrow as long as the number, compared with its value at rest."""
        tip = np.array(cell) + 0.26 * c[i] * value[i] / rest[i]
        if head:
            arrow(cell, tip, colour, lw=lw, mutation_scale=10)
        else:
            ax.plot(*zip(cell, tip), color=colour, lw=lw, solid_capstyle="butt", zorder=6)

    for k, (x, title, lines) in enumerate((
            (2.10, "now", ("blue: the numbers of the middle cell", "amber: numbers on their way to it")),
            (6.00, "1  stream", ("every number moves one cell in its", "direction; number 0, the dot, stays")),
            (9.90, "2  collide", ("in every cell the numbers move towards", "the equilibrium; their sums stay")))):
        middle = np.array([x, y])
        ax.add_patch(Rectangle(middle - 1.5 * e, 3 * e, 3 * e, fc="white", ec="none", zorder=2))
        for j in range(4):
            ax.plot([x + (j - 1.5) * e] * 2, [y - 1.5 * e, y + 1.5 * e], color=tint(GREY, 0.5), lw=0.9, zorder=3)
            ax.plot([x - 1.5 * e, x + 1.5 * e], [y + (j - 1.5) * e] * 2, color=tint(GREY, 0.5), lw=0.9, zorder=3)
        ax.add_patch(Rectangle(middle - e / 2, e, e, fc=tint(GREEN if k == 2 else SLATE, 0.10), ec=INK, lw=1.6, zorder=4))
        for i in range(1, 9):
            if k == 0:
                number(middle, i, leave, BLUE)
                number(middle - e * c[i], i, f, AMBER)
            elif k == 1:
                number(middle, i, f, AMBER)
                number(middle + e * c[i], i, leave, BLUE)
            else:
                number(middle, i, f, tint(AMBER, 0.40), lw=5, head=False)
                number(middle, i, mixed, GREEN)
                number(middle + e * c[i], i, leave, tint(BLUE, 0.35))
        ax.plot(*middle, "o", color=GREEN if k == 2 else BLUE, ms=8, zorder=8)
        say(x, y + 1.5 * e + 0.25, title, fs=12.5, weight="bold", ha="center")
        say(x, 1.36, lines[0], fs=10.8, ha="center")
        say(x, 1.13, lines[1], fs=10.8, ha="center")
    arrow((3.62, y), (4.48, y), INK)
    arrow((7.52, y), (8.38, y), INK)
    ax.plot([9.90, 9.90, 2.10], [0.93, 0.72, 0.72], color=INK, lw=1.4, zorder=4)
    arrow((2.10, 0.72), (2.10, 0.95), INK)
    say(6.00, 0.52, "the next time step begins", GREY, 11, ha="center")


@picture(5.05)
def first_vortex():
    """The first simulation of the method in 30 minutes: its start, and the speeds that it prints (first_vortex.txt)."""
    band(0.15, 4.90, "The first simulation: vortices that viscosity slows down")
    k, nu = 2 * np.pi, 0.01                              # as in first_vortex.py
    start = lambda X, Y: np.stack([-np.cos(k * X) * np.sin(k * Y), np.sin(k * X) * np.cos(k * Y)])
    x0, y0, e = 0.60, 0.92, 3.10                         # left: the box at the start
    X, Y = np.meshgrid(*[(np.arange(64) + 0.5) / 64] * 2, indexing="ij")
    ax.imshow(-(np.cos(2 * k * X) + np.cos(2 * k * Y)).T, extent=(x0, x0 + e, y0, y0 + e), origin="lower", aspect="auto",
              zorder=3, interpolation="bicubic",
              cmap=matplotlib.colors.LinearSegmentedColormap.from_list("pressure", [tint(BLUE, 0.80), "white"]))
    ax.add_patch(Rectangle((x0, y0), e, e, fc="none", ec=SLATE, lw=1.2, zorder=5))
    for q in (np.arange(14) + 0.5) / 14:
        for r in (np.arange(14) + 0.5) / 14:
            u = 0.20 * start(q, r)
            if np.hypot(*u) > 0.05:
                at = np.array([x0 + q * e, y0 + r * e])
                arrow(at - u / 2, at + u / 2, INK, lw=1.0, mutation_scale=7)
    say(x0 + e / 2, y0 + e + 0.20, "the start: arrows for the velocity", fs=11, ha="center")
    say(x0 + e / 2, y0 - 0.21, "blue: low pressure, in the middle of every vortex", fs=11, ha="center")

    px, py, w, h = 5.55, 1.05, 5.75, 2.85                # right: the largest speed in time
    at = lambda t, v: (px + w * np.asarray(t) / 1.3, py + h * np.asarray(v) / 1.05)
    ax.add_patch(Rectangle((px, py), w, h, fc="white", ec=tint(GREY, 0.6), lw=0.9, zorder=2))
    for v in (0, 0.5, 1):
        ax.plot(*at([0, 1.3], [v, v]), color=tint(GREY, 0.3), lw=0.8, zorder=3)
        say(px - 0.10, at(0, v)[1], f"{v:g}", GREY, 10.5, ha="right")
    for t in (0, 0.25, 0.5, 0.75, 1, 1.25):
        say(at(t, 0)[0], py - 0.17, f"{t:g}", GREY, 10.5, ha="center")
    t = np.linspace(0, 1.3, 100)
    ax.plot(*at(t, np.abs(start(X, Y)).max() * np.exp(-2 * nu * k ** 2 * t)), color=BLUE, lw=2.2, zorder=5)
    printed = re.findall(r"t = ([\d.]+): largest speed ([\d.]+)", (HERE.parent / "students" / "first_vortex.txt").read_text())
    ax.plot(*at(*np.array(printed, dtype=float).T), "o", color=RED, mec="white", mew=1.0, ms=9, zorder=6)
    say(px + w / 2, py + h + 0.20, "the largest speed, in units of U", fs=11, ha="center")
    say(px + w / 2, py - 0.43, "time, in units of L / U", fs=11, ha="center")
    say(*at(0.40, 0.93), r"the exact solution, $e^{-2\nu k^2 t}$", BLUE, 12, zorder=6)
    say(*at(0.10, 0.45), "the five speeds that the run prints", RED, 12, zorder=6)


@picture(5.80)
def install_ways():
    """Three ways to install: for whom, what each needs and its commands (index.md, getting-started/installation.md)."""
    band(0.15, 5.65, "Which way to install fits your computer?")

    def chip(x, y, colour):
        """A processor with four cores."""
        for q in (-0.15, -0.05, 0.05, 0.15):
            ax.plot([x + q] * 2, [y - 0.34, y + 0.34], color=colour, lw=1.6, zorder=6)
            ax.plot([x - 0.34, x + 0.34], [y + q] * 2, color=colour, lw=1.6, zorder=6)
        ax.add_patch(Rectangle((x - 0.25, y - 0.25), 0.50, 0.50, fc="white", ec=colour, lw=1.8, zorder=7))
        for i in (-0.17, 0.03):
            for j in (-0.17, 0.03):
                ax.add_patch(Rectangle((x + i, y + j), 0.14, 0.14, fc=tint(colour, 0.55), ec="none", zorder=8))

    def graphics_card(x, y, colour):
        ax.plot([x - 0.78, x - 0.70, x - 0.70], [y + 0.30, y + 0.30, y - 0.34], color=colour, lw=2.2, zorder=6)
        ax.add_patch(Rectangle((x - 0.40, y - 0.33), 0.62, 0.12, fc=tint(colour, 0.55), ec="none", zorder=6))
        ax.add_patch(FancyBboxPatch((x - 0.70, y - 0.22), 1.46, 0.48, zorder=7, fc="white", ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.06"))
        for q in (-0.34, 0.40):
            ax.add_patch(plt.Circle((x + q, y + 0.02), 0.18, fc=tint(colour, 0.20), ec=colour, lw=1.3, zorder=8))
            for a in np.arange(5) * 2 * np.pi / 5:
                ax.plot([x + q, x + q + 0.15 * np.cos(a)], [y + 0.02, y + 0.02 + 0.15 * np.sin(a)], color=colour, lw=1.2, zorder=9)

    for x, colour, title, icon, lines, code, time in (
            (2.10, GREEN, "pip: nothing to build", chip,
             ("runs on the processor", "Python 3.10 or newer on Linux or WSL2;", "3.12 or newer on Windows itself, where", "it is several times slower"),
             ("pip install lattiflow",), "ready to run on x86-64 (Intel, AMD)"),
            (6.00, BLUE, "Build for the GPU", graphics_card,
             ("runs on the GPU", "Linux or WSL2, git, Miniforge;", "an NVIDIA card, GTX 10xx to RTX 50xx"),
             ("bash scripts/setup_wsl_env.sh", "bash scripts/build.sh release --no-test", "bash scripts/install_python.sh"),
             "13 minutes to compile on 32 cores"),
            (9.90, AMBER, "Build for the processor", chip,
             ("runs on the processor, tuned for it", "Linux or WSL2, git, Miniforge"),
             ("bash scripts/setup_wsl_env.sh --cpu", "bash scripts/build.sh cpu", "PYTHONPATH=build/cpu/python python ..."),
             "17 minutes to compile on 4 cores")):
        ax.add_patch(FancyBboxPatch((x - 1.75, 0.80), 3.50, 3.28, zorder=3, fc=tint(colour, 0.07), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, 3.85, title, fs=12.5, weight="bold", ha="center", zorder=6)
        icon(x, 3.36, colour)
        for k, line in enumerate(lines):
            say(x, 2.84 - 0.22 * k - 0.05 * (k > 0), line, INK if k == 0 else GREY, 10.8, ha="center", zorder=6)
        for k, line in enumerate(code):
            say(x, 1.52 + 0.115 * (len(code) - 1) - 0.23 * k, line, colour, 12.5 if len(code) == 1 else 9.8, ha="center", zorder=6, **MONO)
        say(x, 1.00, time, fs=10.8, ha="center", zorder=6)

    for x, w, colour, text in ((2.10, 3.50, GREEN, "You are new, or your cases are small"),
                               (7.95, 3.70, SLATE, "Is there an NVIDIA GPU in the computer?")):
        ax.add_patch(FancyBboxPatch((x - w / 2, 4.70), w, 0.42, zorder=5, fc="white", ec=colour, lw=1.5,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, 4.91, text, fs=11.5, ha="center", zorder=6)
    arrow((2.10, 4.70), (2.10, 4.12), GREEN)
    arrow((3.85, 4.91), (6.06, 4.91), SLATE)
    say(4.95, 5.07, "too slow for your cases", fs=10.8, ha="center")
    for x0, x1, word, side in ((6.90, 6.30, "yes", "right"), (9.00, 9.60, "no", "left")):
        arrow((x0, 4.70), (x1, 4.12), SLATE)
        say((x0 + x1) / 2 + (-0.12 if side == "right" else 0.12), 4.44, word, fs=11.5, weight="bold", ha=side)
    say(6.00, 0.54, 'Your scripts stay the same: device="auto", the default, takes the GPU when the build is for one.', fs=11, ha="center")
    say(6.00, 0.31, "pip has double and single precision. A build has double precision; single is an option of the build.", GREY, 10.5, ha="center")


@picture(6.50)
def pitfall_signs():
    """What common mistakes look like, with the numbers in the tables of students/pitfalls.md; the chessboard is a sketch."""
    band(0.15, 6.35, "What do you see? Six signs of trouble, and what to do")
    w, h = 3.72, 2.66

    def panel(column, row, title, sections, remedy, measure=""):
        """A frame with its title, the sections of the page and the remedy; its left and lower edge."""
        x, y = 0.30 + 3.84 * column, 3.16 - 2.82 * row
        ax.add_patch(FancyBboxPatch((x, y), w, h, zorder=2, fc="white", ec=tint(GREY, 0.5), lw=1.0,
                                    boxstyle="round,pad=0,rounding_size=0.08"))
        say(x + 0.14, y + h - 0.23, title, fs=11.5, weight="bold", zorder=6)
        for k, n in enumerate(reversed(sections)):
            at = (x + w - 0.22 - 0.26 * k, y + h - 0.23)
            ax.add_patch(Circle(at, 0.115, fc=SLATE, ec="none", zorder=6))
            say(*at, str(n), "white", 9.5, weight="bold", ha="center", zorder=7)
        say(x + 0.14, y + h - 0.52, measure, GREY, 10, zorder=6)
        say(x + w / 2, y + 0.19, "→ " + remedy, INK, 10.8, ha="center", zorder=6)
        return x, y

    def bar(x0, y0, x1, y1, colour):
        ax.add_patch(Rectangle((min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0), fc=colour, ec="none", zorder=5))

    def key(x, y, colour, text):
        bar(x, y - 0.06, x + 0.12, y + 0.06, colour)
        say(x + 0.19, y, text, fs=10, zorder=6)

    def line(x, y, colour=tint(GREY, 0.6), lw=0.9, **more):
        ax.plot(x, y, color=colour, lw=lw, zorder=3, **more)

    x, y = panel(0, 0, "A chessboard, then nan", (1, 2, 5, 8), "more cells, lower speed, right units",
                 "a sketch: one square is one cell")
    board = np.indices((8, 8)).sum(0) % 2 * 2 - 1
    q = (np.arange(8) - 3.5) / 3.5
    hump = np.exp(-1.5 * (q[:, None] ** 2 + q[None, :] ** 2))
    colours = matplotlib.colors.LinearSegmentedColormap.from_list("signs", [BLUE, "white", RED])
    for k, (field, text) in enumerate(((0.35 * hump * board, "weak"), (0.75 * hump ** 0.5 * board, "it grows"), (board, "the run fails"))):
        a, b = x + 0.17 + 1.20 * k, y + 0.82
        ax.imshow(field, extent=(a, a + 0.98, b, b + 0.98), cmap=colours, vmin=-1, vmax=1, aspect="auto", zorder=4)
        ax.add_patch(Rectangle((a, b), 0.98, 0.98, fc="none", ec=SLATE, lw=1.0, zorder=5))
        say(a + 0.49, b - 0.17, text, GREY, 10, ha="center", zorder=6)
        if k == 2:
            say(a + 0.49, b + 0.49, "nan", fs=15, weight="bold", ha="center", zorder=7,
                bbox=dict(fc="white", ec="none", pad=2.5))

    x, y = panel(1, 0, "The force swings at the start", (3,), "average later, or start slowly", "smallest to largest drag coefficient")
    px, py, high = x + 0.42, y + 0.80, lambda v: y + 0.80 + 1.08 * (v + 3) / 11
    for v in (0, 4, 8):
        line([px, x + w - 0.15], [high(v)] * 2)
        say(px - 0.08, high(v), f"{v}", GREY, 9.5, ha="right")
    for k, (window, at_once, slowly) in enumerate((("0 to 5", (-2.9, 28.1), (0.0, 1.4)), ("5 to 10", (-1.1, 4.5), (1.4, 2.2)),
                                                   ("20 to 25", (1.4, 2.7), (2.0, 2.1)), ("40 to 45", (2.0, 2.2), (2.0, 2.0)))):
        c = px + 0.40 + 0.78 * k
        bar(c - 0.20, high(at_once[0]), c - 0.02, max(high(min(at_once[1], 8.6)), high(at_once[0]) + 0.02), RED)
        bar(c + 0.02, high(slowly[0]), c + 0.20, max(high(slowly[1]), high(slowly[0]) + 0.02), GREEN)
        say(c, py - 0.12, window, GREY, 9.5, ha="center")
    say(px + 0.44, high(6.8), "to 28", RED, 10, zorder=6)
    key(px + 1.42, high(6.8), RED, "start at once")
    key(px + 1.42, high(5.1), GREEN, "start slowly")
    say(x + w / 2, py - 0.33, "time, in units of D / U", GREY, 9.5, ha="center")

    x, y = panel(2, 0, "The mean pressure drifts", (4, 10), "subtract the mean, or a staircase wall",
                 "a closed box after 40 L / U, in units of ρU²")
    zero = x + 2.74
    line([zero] * 2, [y + 0.42, y + 1.98])
    for k, (text, mass) in enumerate((("double, staircase", -3e-12), ("double, interpolated", -1e-3),
                                      ("single, staircase", 3e-4), ("single, interpolated", -6e-4))):
        change = mass / 3 / 0.05 ** 2                    # p = rho / 3 at a lattice velocity of 0.05
        c, colour = y + 1.80 - 0.36 * k, RED if abs(change) > 1e-3 else GREEN
        say(x + 0.14, c, text, fs=10)
        bar(zero, c - 0.10, zero + 6.6 * change if abs(change) > 1e-3 else zero + 0.02, c + 0.10, colour)
        say(zero + max(6.6 * change, 0) + 0.09, c, f"{change:+.2f}".replace("-", "−") if abs(change) > 1e-3 else "0.00", colour, 10, weight="bold")

    x, y = panel(0, 1, "Always half a step too slow", (6,), "set the force first, then the velocity", "a steady force on a fluid at rest")
    px, py, u = x + 0.42, y + 0.80, 0.242
    line([px, px, x + w - 0.15], [py + 1.26, py, py])
    ax.plot([px, px + 0.58 * 5.2], [py, py + u * 5.2], color=GREEN, lw=2.0, zorder=5)
    ax.plot([px + 0.29, px + 0.58 * 5.2], [py, py + u * 4.7], color=RED, lw=1.2, ls=(0, (4, 3)), zorder=5)
    for n in range(1, 6):
        ax.plot(px + 0.58 * n, py + u * n, "o", color=GREEN, ms=7, zorder=6)
        ax.plot(px + 0.58 * n, py + u * (n - 0.5), "o", color=RED, ms=7, zorder=6)
        say(px + 0.58 * n, py - 0.13, f"{n}", GREY, 9.5, ha="center")
    say(px + 0.12, py + 1.02, "force first", GREEN, 10.5, weight="bold")
    say(px + 1.98, py + 0.32, "velocity first", RED, 10.5, weight="bold")
    say(px - 0.10, py + 0.63, "velocity", GREY, 9.5, rotation=90, ha="right")
    say(x + w / 2, py - 0.33, "time steps", GREY, 9.5, ha="center")

    x, y = panel(1, 1, "The outlet changes the result", (7,), "at least 10 D behind the body", "change of the shedding frequency, in %")
    px, py = x + 0.42, y + 0.80
    across, high = lambda d: px + 2.95 * (d - 2.4) / 8.2, lambda v: py + 1.18 * (v + 2.4) / 3.0
    for v in (0, -1, -2):
        line([px, x + w - 0.15], [high(v)] * 2)
        say(px - 0.08, high(v), f"{v}".replace("-", "−"), GREY, 9.5, ha="right")
    paper = dict(fc="white", ec="none", pad=1.0)
    d, change = np.array([(4, -1.94), (6, -0.65), (10, 0.13)]).T
    ax.plot(across(d), high(change), color=tint(SLATE, 0.6), lw=1.4, zorder=4)
    for a, b, dx, dy, side in zip(d, change, (0.12, -0.10, 0), (-0.03, 0.10, -0.20), ("left", "right", "center")):
        colour = GREEN if a == 10 else RED
        ax.plot(across(a), high(b), "o", color=colour, ms=9, zorder=6)
        say(across(a) + dx, high(b) + dy, f"{b:+.2f}".replace("-", "−"), colour, 10, weight="bold", ha=side, zorder=6, bbox=paper)
        say(across(a), py - 0.12, f"{a:g} D", GREY, 9.5, ha="center")
    say(across(3), high(-1.05), "no vortices", RED, 10, weight="bold", rotation=90, ha="center", zorder=6, bbox=paper)
    say(across(3), py - 0.12, "3 D", GREY, 9.5, ha="center")
    say(x + w / 2, py - 0.33, "distance from the body to the outlet", GREY, 9.5, ha="center")

    x, y = panel(2, 1, "Every refinement changes it", (9,), "repeat the run with twice the cells", "error of the drag coefficient, in %")
    base, high = y + 0.66, 0.235
    line([x + 0.20, x + w - 0.15], [base, base])
    for k, (cells, errors) in enumerate(((10, (4.6, 1.5)), (20, (1.8, 0.1)))):
        c = x + 0.72 + 1.02 * k
        for j, (error, colour) in enumerate(zip(errors, (RED, GREEN))):
            left = c - 0.38 + 0.40 * j
            bar(left, base, left + 0.36, base + high * error, colour)
            say(left + 0.18, base + high * error + 0.12, f"{error:g}", colour, 10, weight="bold", ha="center")
        say(c, base - 0.14, f"{cells} cells", GREY, 9.5, ha="center")
    key(x + 2.30, base + 1.02, RED, "staircase wall")
    key(x + 2.30, base + 0.78, GREEN, "true position")
    say(x + 2.49, base + 0.58, "of the wall", fs=10, zorder=6)
    say(x + 2.30, base + 0.24, "cells across", GREY, 9.5)
    say(x + 2.30, base + 0.07, "the diameter", GREY, 9.5)


@picture(5.90)
def cell_ids():
    """The id in each cell of a small channel and the table that it points to (algorithms/boundary_table.md)."""
    band(0.15, 5.75, "One number in each cell, one table for all cells")
    kinds = {0: ("fluid", GREY, "", "updated in every step"), 1: ("wall", SLATE, "kBcBounceBack", "velocity 0"),
             2: ("inlet", BLUE, "kBcBounceBack", "velocity (U, 0)"), 3: ("outlet", GREEN, "kBcPressure", "density 1"),
             4: ("body", RED, "kBcBounceBack", "velocity 0"),
             128: ("porous zone", AMBER, "kBcPorous", r"$\varepsilon,\ \ 1/K,\ \ F_\varepsilon/\sqrt{K}$")}
    i, j = np.indices((16, 8))                                     # what Simulation gives for this channel
    ids = np.where(np.hypot(i - 4.5, j - 3.5) < 1.65, 4, 0)
    ids[9:12, 2:6] = 128
    ids[:, [0, -1]], ids[0, 1:-1], ids[-1, 1:-1] = 1, 2, 3

    def cell(x, y, w, h, id, fs):
        colour, solid = kinds[id][1], 0 < id < 128
        ax.add_patch(Rectangle((x, y), w, h, zorder=3, lw=0.7, ec=tint(SLATE, 0.45),
                               fc=colour if solid else tint(AMBER, 0.28) if id else "white"))
        say(x + w / 2, y + h / 2, str(id), "white" if solid else colour, fs, ha="center", zorder=5, weight="bold" if id else "normal")

    e, x0, y0 = 0.365, 0.40, 2.02
    say(x0, 5.12, "a small channel as the solver stores it: one byte per cell", GREY, 11)
    for (a, b), id in np.ndenumerate(ids):
        cell(x0 + e * a, y0 + e * b, e, e, int(id), 10 if id < 128 else 8.5)
    arrow((6.31, 3.48), (6.74, 3.48), INK, lw=1.8)
    say(6.52, 3.66, "id", ha="center")
    for x, text in ((6.82, "id"), (7.36, "the cell"), (8.66, "what the table says")):
        say(x, 5.12, text, GREY, 11)
    for k, (id, (name, colour, kind, values)) in enumerate(kinds.items()):
        y = 4.74 - 0.385 * k
        ax.plot([6.82, 11.62], [y + 0.19] * 2, color=tint(GREY, 0.35), lw=0.8, zorder=2)
        cell(6.82, y - 0.14, 0.38, 0.28, id, 10 if id < 128 else 9)
        say(7.36, y, name)
        say(8.66, y, kind, colour, 9.8, **MONO)
        say(9.98 if kind else 8.66, y, values, fs=11)
    t = say(6.82, 2.38, "update_boundary(2, ...)", BLUE, 10, **MONO)
    say(6.90 + size(t)[0], 2.38, "changes one row of the table:", fs=11)
    say(6.82, 2.13, "a new inlet speed, and no cell is touched", fs=11)

    say(x0, 1.68, "What the number says", fs=12.5, weight="bold")
    for a, b, colour, fc, text, lines, calls in (
            (0.40, 1.42, GREY, "white", "0", ("fluid",), ""),
            (1.50, 6.50, SLATE, tint(SLATE, 0.25), "1 to 127", ("walls, inlets, outlets and bodies: not updated,",
             "they tell the fluid next to them what comes back"), "add_boundary()   add_geometry()"),
            (6.58, 11.62, AMBER, tint(AMBER, 0.28), "128 to 255", ("porous zones: updated like fluid,",
             "with a drag force on top"), "add_porous()")):
        ax.add_patch(Rectangle((a, 1.12), b - a, 0.34, fc=fc, ec=colour, lw=1.2, zorder=3))
        say((a + b) / 2, 1.29, text, colour, 11.5, weight="bold", ha="center", zorder=5)
        for k, line in enumerate(lines):
            say((a + b) / 2, 0.93 - 0.22 * k, line, fs=11, ha="center")
        say((a + b) / 2, 0.42, calls, colour, 10, ha="center", **MONO)


@picture(5.95)
def shape_links():
    """How a closed surface becomes solid cells and cut links (algorithms/geometry.md; methods, section 10)."""
    band(0.15, 5.80, "From a shape to solid cells and cut links")
    nx, ny, row, near = 13, 7, 4, (11, 1)                             # cells, the row of the ray, the cell in the middle of the frame
    t = np.linspace(-1, 1, 121) * (np.pi - np.arcsin(0.75 / 2.1))
    half = np.stack((2.6 + 2.1 * np.cos(t), 2.1 * np.sin(t)), 1)
    shape = np.vstack((half, -half, half[:1])) + (6.90, 3.05)      # two discs joined by a bar
    inside = matplotlib.path.Path(shape).contains_points(np.indices((nx, ny)).reshape(2, -1).T + 0.5).reshape(nx, ny)
    ways = {(1, 0): "→", (0, 1): "↑", (-1, 0): "←", (0, -1): "↓", (1, 1): "↗", (-1, 1): "↖", (-1, -1): "↙", (1, -1): "↘"}

    def crossings(a, c):
        """Where the line a + s c meets the surface: the values of s, in order."""
        p, edge = shape[:-1] - a, np.diff(shape, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            det = c[0] * edge[:, 1] - c[1] * edge[:, 0]
            s, u = (p[:, 0] * edge[:, 1] - p[:, 1] * edge[:, 0]) / det, (p[:, 0] * c[1] - p[:, 1] * c[0]) / det
        return np.sort(s[(s >= 0) & (u >= 0) & (u < 1)])

    def grid(at, e, columns, rows):
        frame = ax.add_patch(Rectangle(at((columns[0], rows[0])), e * len(columns), e * len(rows), fc="white", ec=SLATE, lw=1.0, zorder=1))
        for i in columns:
            for j in rows:
                fc = "none" if not inside[i, j] else tint(BLUE, 0.35) if j == row else tint(SLATE, 0.25)
                ax.add_patch(Rectangle(at((i, j)), e, e, fc=fc, ec=tint(SLATE, 0.45), lw=0.6, zorder=2))
        ax.plot(*np.transpose([at(p) for p in shape]), color=RED, lw=2.2, zorder=5)[0].set_clip_path(frame)

    e1, e2 = 0.415, 0.96
    one = lambda p: (0.45 + e1 * p[0], 1.62 + e1 * p[1])
    two = lambda p: (6.55 + e2 * (p[0] - near[0] + 1), 1.62 + e2 * (p[1] - near[1] + 1))
    say(0.45, 4.99, "1  Which cells are inside?", fs=12.5, weight="bold")
    say(0.45, 4.73, "a ray along each row counts its crossings with the surface", GREY, 11)
    grid(one, e1, range(nx), range(ny))
    arrow(one((-0.2, row + 0.5)), one((nx + 0.05, row + 0.5)), BLUE, lw=1.6)
    for i in range(nx):
        ax.plot(*one((i + 0.5, row + 0.5)), "o", color=BLUE if inside[i, row] else "white", mec=BLUE, mew=1.1, ms=4.5, zorder=8)
    for k, s in enumerate(crossings((0, row + 0.5), (1, 0))):
        x, y = one((s, row + 0.5))
        ax.plot(x, y, "o", color=RED, mec="white", ms=7.5, zorder=9)
        x, y = x + (0.13 if k % 2 else -0.13), y + 0.17
        ax.add_patch(Circle((x, y), 0.105, fc=RED, ec="white", lw=0.8, zorder=9))
        say(x, y, str(k + 1), "white", 9.5, weight="bold", ha="center", zorder=10)
    say(0.45, 1.36, "inside: the cells whose centre lies between crossings 1 and 2, or 3 and 4", fs=11)
    ax.add_patch(Rectangle(one((near[0] - 1, near[1] - 1)), 3 * e1, 3 * e1, fc="none", ec=INK, lw=1.6, zorder=8))

    say(6.55, 4.99, "2  Where does the surface cut the links?", fs=12.5, weight="bold")
    say(6.55, 4.73, "a link joins the centres of two neighbour cells", GREY, 11)
    grid(two, e2, range(near[0] - 1, near[0] + 2), range(near[1] - 1, near[1] + 2))
    for a, b in (((near[0] + 2, near[1] + 2), (near[0] - 1, near[1] + 2)), ((near[0] + 2, near[1] - 1), (near[0] - 1, near[1] - 1))):
        ax.plot(*np.transpose((one(a), two(b))), color=INK, lw=0.8, ls=(0, (4, 3)), zorder=6)
    centre, y = np.array(near) + 0.5, 3.92
    say(9.72, 4.40, "kept for each cut link:", fs=11, weight="bold")
    for x, text in ((9.72, "cell"), (10.52, "to"), (10.98, "q")):
        say(x, 4.16, text, GREY, 10.5)
    for c, way in ways.items():
        if inside[near[0] + c[0], near[1] + c[1]]:
            q = crossings(centre, c)[0]
            ax.plot(*np.transpose((two(centre), two(centre + c))), color=GREY, lw=1.2, ls=(0, (3, 3)), zorder=6)
            ax.plot(*np.transpose((two(centre), two(centre + q * np.array(c)))), color=BLUE, lw=2.6, zorder=7)
            ax.plot(*two(centre + q * np.array(c)), "o", color=RED, mec="white", ms=9, zorder=8)
            for x, text in ((9.72, f"({near[0]}, {near[1]})"), (10.52, way), (10.98, f"{q:.2f}")):
                say(x, y, text, BLUE, 11, weight="bold")
            y -= 0.25
    ax.plot(*two(centre), "o", color=BLUE, ms=9, zorder=8)
    links = sum(inside[i, j] and not inside[i - a, j - b] for i in range(1, nx - 1) for j in range(1, ny - 1) for a, b in ways)
    say(9.72, y - 0.12, "q: the part of the link", fs=11)
    say(9.72, y - 0.34, "that lies in the fluid (blue)", fs=11)
    say(9.72, 1.98, f"this shape: {inside.sum()} cells", GREY, 11)
    say(9.72, 1.76, f"inside and {links} cut links", GREY, 11)

    for y, head, text in ((0.84, "A body at rest:", "the cells inside become solid, and each cut link bounces back at q, the true place of the wall"),
                          (0.50, "A body that moves:", "no cell becomes solid; markers on the surface push the fluid (immersed boundary method)")):
        t = say(0.45, y, head, fs=11, weight="bold")
        say(0.55 + size(t)[0], y, text, fs=11)


@picture(7.35)
def own_terms():
    """Where a function of the user can go, and what the solver does with it."""
    def equation(y, *parts):
        """Parts (text, colour or None) in a row; returns the middle of each coloured part."""
        t = [ax.text(0, y, s, fontsize=20, color=c or INK, va="center", zorder=5) for s, c in parts]
        x = (W - sum(size(p)[0] + 0.14 for p in t)) / 2
        middle = []
        for p, (_, c) in zip(t, parts):
            w = size(p)[0]
            p.set_x(x)
            if c:
                ax.add_patch(FancyBboxPatch((x - 0.07, y - 0.25), w + 0.14, 0.5, zorder=4, fc=tint(c), ec=c,
                                            lw=1.2, boxstyle="round,pad=0,rounding_size=0.08"))
                middle.append(x + w / 2)
            x += w + 0.14
        return middle

    band(2.50, 7.2, "Your terms in the equations")
    x = equation(6.42, (r"$\partial_t \mathbf{u} + \mathbf{u}\cdot\nabla\mathbf{u} = -\nabla p/\rho + \nabla\cdot($", None),
                 (r"$\nu$", BLUE), (r"$(\nabla\mathbf{u} + \nabla\mathbf{u}^T)) +$", None), (r"$\mathbf{a}$", RED), (r"$+$", None),
                 (r"$\mathbf{b}$", AMBER), (r"$(C - C_0)$", None))
    box(2.05, 5.28, BLUE, "viscosity: reads the shear rate,\nthe scalars, the position", "sim.set_viscosity(f)", to=(x[0], 6.17))
    box(5.75, 5.20, RED, "force: reads the velocity, the\nscalars, position and time", "sim.set_body_force_field(",
        "acceleration=lf.formula(f))", to=(x[1], 6.17))
    box(9.72, 5.28, AMBER, "buoyancy of a scalar:\nreads the position", "sim.add_scalar(kappa, buoyancy=f)", to=(x[2], 6.17))
    x = equation(4.22, (r"$\partial_t C + \mathbf{u}\cdot\nabla C = \kappa\nabla^2 C +$", None), (r"$R$", GREEN), (r"$+$", None),
                 (r"$q$", PINK))
    box(4.10, 3.22, GREEN, "reaction: reads the\nscalars, the position", 'sim.set_reaction("c", f)', to=(x[0], 3.97))
    box(8.20, 3.22, PINK, "source: reads\nposition and time", 'sim.set_scalar_source("c",', "field=lf.formula(f))", to=(x[1], 3.97))

    band(0.12, 2.35, "What happens with your function")
    say(0.45, 1.72, "1. You write it.", weight="bold")
    ax.text(0.45, 1.12, "def f(c):\n    return 2 * c * (1 - c)", fontsize=11.5, color=GREEN, va="center", linespacing=1.5, **MONO)
    say(4.05, 1.72, "2. LattiFlow calls it once and", weight="bold")
    say(4.05, 1.47, "writes down the operations.", weight="bold")
    for k, s in enumerate(("2", "c", "\u00d7", "1", "c", "\u2212", "\u00d7")):
        ax.add_patch(FancyBboxPatch((4.05 + 0.44 * k, 0.83), 0.36, 0.36, zorder=5, fc="white", ec=GREEN, lw=1.2,
                                    boxstyle="round,pad=0,rounding_size=0.06"))
        ax.text(4.23 + 0.44 * k, 1.01, s, fontsize=12, color=INK, ha="center", va="center", zorder=6)
    say(4.05, 0.50, "7 operations; at most 64", GREY, 11)
    say(8.05, 1.72, "3. Every cell does them with its own", weight="bold")
    say(8.05, 1.47, "values, in every step, on the GPU too.", weight="bold")
    for i in range(12):
        for j in range(3):
            c = np.exp(-((i - 5.5) ** 2 + 6 * (j - 1) ** 2) / 14)
            ax.add_patch(Rectangle((8.05 + 0.28 * i, 0.38 + 0.28 * j), 0.28, 0.28, zorder=5, fc=tint(GREEN, 0.06 + 0.7 * c), ec="white", lw=1.2))
    arrow((3.35, 1.05), (3.92, 1.05), INK, lw=1.8)
    arrow((7.30, 1.05), (7.87, 1.05), INK, lw=1.8)


@picture(6.76)
def ready_formulas():
    """The twelve modules of ready formulas: a sketch each, the name and the terms that they give."""
    t = np.linspace(0, 1, 200)
    X = Y = 0.0                                            # lower left corner of the sketch, 2.45 x 0.92 in

    def line(x, y, colour, lw=1.9, ls="-"):
        ax.plot(X + 2.45 * (0 * t + x), Y + 0.92 * (0 * t + y), color=colour, lw=lw, ls=ls, zorder=6)

    def dot(x, y, r, colour, a=0.5, ec=None):
        ax.add_patch(Circle((X + 2.45 * x, Y + 0.92 * y), r, fc=tint(colour, a), ec=ec or colour, lw=1.1, zorder=6))

    def go(x0, y0, x1, y1, colour):
        arrow((X + 2.45 * x0, Y + 0.92 * y0), (X + 2.45 * x1, Y + 0.92 * y1), colour)

    def word(x, y, text, fs=10, colour=INK):
        ax.text(X + 2.45 * x, Y + 0.92 * y, text, fontsize=fs, color=colour, ha="center", va="center", zorder=8)

    def blood():
        narrow = 0.27 * np.exp(-((t - 0.5) / 0.13) ** 2)
        line(t, 0.95 - narrow, RED, 2.4)
        line(t, 0.05 + narrow, RED, 2.4)
        for x, y in ((0.07, 0.68), (0.10, 0.30), (0.24, 0.52), (0.37, 0.45), (0.50, 0.52), (0.63, 0.48), (0.77, 0.66), (0.80, 0.30), (0.93, 0.52)):
            dot(x, y, 0.075, RED)

    def mud():
        line(0.05 + 0.92 * t, 0.04, GREY, 1.2)
        line(0.05, 0.04 + 0.93 * t, GREY, 1.2)
        line(0.08 + 0.88 * t, 0.17 + 0.78 * np.exp(-6 * t), BLUE)
        line(0.08 + 0.88 * t, 0.43, GREY, 1.6, "--")
        line(0.08 + 0.88 * t, 0.12 + 0.72 * t ** 0.8, AMBER)
        word(0.60, 0.97, "viscosity over shear rate", 9, GREY)

    def fluids():
        for k, (name, colour) in enumerate((("water", BLUE), ("air", SLATE), ("glycerine", AMBER), ("oil", GREEN))):
            dot(0.12 + 0.255 * k, 0.62, 0.22, colour, 0.35)
            word(0.12 + 0.255 * k, 0.10, name)

    def chemicals():
        for x, name, colour in ((0.12, "a", BLUE), (0.42, "b", AMBER), (0.88, "p", GREEN)):
            dot(x, 0.5, 0.25, colour, 0.35)
            word(x, 0.5, name, 14)
        word(0.27, 0.5, "+", 16)
        go(0.57, 0.5, 0.74, 0.5, INK)

    def populations():
        line(t, 0.50 + 0.38 * np.sin(4 * np.pi * t), GREEN)
        line(t, 0.42 + 0.28 * np.sin(4 * np.pi * t - 1.3), RED)
        word(0.20, 0.99, "prey", 10, GREEN)
        word(0.89, 0.80, "predators", 10, RED)

    def spots():
        for i in range(8):
            for j in range(3):
                dot(0.07 + 0.118 * i + 0.055 * (j % 2), 0.16 + 0.34 * j, 0.075 + 0.04 * ((3 * i + 5 * j) % 4) / 3, PINK, 0.55)

    def sea():
        line(t, 0.76 + 0.07 * np.sin(10 * np.pi * t), BLUE, 2.4)
        go(0.10, 0.99, 0.42, 0.99, SLATE)
        word(0.56, 0.99, "wind", 10, SLATE)
        for k in range(5):
            go(0.18, 0.57 - 0.125 * k, 0.24 + 0.62 * np.exp(-0.55 * k), 0.57 - 0.125 * k, BLUE)

    def mantle():
        a = np.pi * (0.08 + 0.84 * t)
        for r, colour in ((0.34, RED), (0.95, BLUE)):
            ax.plot(X + 1.22 + r * np.cos(a), Y + 0.02 + r * np.sin(a), color=colour, lw=2.4, zorder=6)
        for b in np.pi * np.array((0.18, 0.39, 0.61, 0.82)):
            arrow((X + 1.22 + 0.84 * np.cos(b), Y + 0.02 + 0.84 * np.sin(b)), (X + 1.22 + 0.46 * np.cos(b), Y + 0.02 + 0.46 * np.sin(b)), AMBER)

    def smoke():
        line(t, 0.02, GREY, 1.6)
        for y in (0.13, 0.33, 0.53, 0.73, 0.93):
            go(0.03, y, 0.03 + 0.27 * np.log(1 + 20 * y) / np.log(21), y, SLATE)
        ax.add_patch(Rectangle((X + 0.95, Y + 0.02), 0.26, 0.46, fc=tint(AMBER, 0.5), ec=AMBER, lw=1.2, zorder=7))
        for k in range(7):
            dot(0.45 + 0.078 * k, 0.60 + 0.06 * np.sin(1.4 * k), 0.05 + 0.028 * k, GREY, 0.28, "none")

    def heat():
        line(t, 0.03, RED, 4)
        line(t, 0.97, RED, 4)
        for x in (0.2, 0.4, 0.6, 0.8):
            go(x, 0.10, x, 0.38, RED)
            go(x, 0.90, x, 0.62, RED)
        go(0.03, 0.5, 0.97, 0.5, BLUE)

    def grains():
        for i in range(8):
            for j in range(6):
                dot(0.25 + 0.0645 * i + 0.032 * (j % 2), 0.10 + 0.155 * j, 0.074, AMBER, 0.45)
        go(0.01, 0.5, 0.20, 0.5, BLUE)
        go(0.81, 0.5, 1.0, 0.5, BLUE)

    def mixer():
        for i in range(24):
            for j in range(10):
                c = 0.5 * (1 + np.tanh((j - 4.5) / (0.3 + 0.28 * i)))
                rgb = [c * int(BLUE[k:k + 2], 16) / 255 + (1 - c) * int(AMBER[k:k + 2], 16) / 255 for k in (1, 3, 5)]
                ax.add_patch(Rectangle((X + 2.45 * i / 24, Y + 0.12 + 0.068 * j), 2.45 / 24 + 0.01, 0.075, fc=rgb, ec="none", zorder=6))

    terms = {"viscosity": BLUE, "buoyancy": AMBER, "reaction": GREEN, "source": PINK, "boundary": SLATE, "properties": GREY, "resistance": RED,
             "drift": RED}
    tiles = ((blood, "Blood", "bio", "viscosity boundary"), (mud, "Paint, mud, polymers", "rheology", "viscosity"),
             (fluids, "Water, air, oil", "materials", "properties"), (chemicals, "Chemistry", "chemistry", "reaction"),
             (populations, "Populations, plankton", "ecology", "reaction"), (spots, "Patterns and fronts", "patterns", "reaction"),
             (sea, "The sea surface", "ocean", "boundary drift buoyancy"), (mantle, "The Earth's mantle", "geo", "viscosity buoyancy"),
             (smoke, "Wind and smoke", "atmosphere", "boundary source"), (heat, "Heating and cooling", "energy", "boundary source"),
             (grains, "Filters, packed beds", "porous", "resistance reaction"), (mixer, "Small channels", "microfluidics", "boundary"))
    for k, (sketch, title, module, gives) in enumerate(tiles):
        x0, y0 = 0.17 + 2.955 * (k % 4), 4.58 - 2.225 * (k // 4)
        ax.add_patch(FancyBboxPatch((x0, y0), 2.79, 2.08, zorder=0, fc=PANEL, ec="none", boxstyle="round,pad=0,rounding_size=0.12"))
        ax.text(x0 + 0.17, y0 + 1.85, title, fontsize=12.5, color=INK, weight="bold", va="center")
        ax.text(x0 + 2.62, y0 + 0.24, module, fontsize=10.5, color=INK, ha="right", va="center", **MONO)
        X, Y = x0 + 0.17, y0 + 0.60
        sketch()
        x = x0 + 0.17
        for g in gives.split():
            x += size(ax.text(x, y0 + 0.24, g, fontsize=9.4, color=terms[g], va="center", weight="bold"))[0] + 0.08


@picture(7.3)
def formula_steps():
    """A function of the user: the list of operations, the stack of one cell, its place in a time step (algorithms/formula)."""
    def chip(x, y, text, colour=GREEN, w=0.52):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.17), w, 0.34, zorder=5, fc="white", ec=colour, lw=1.2,
                                    boxstyle="round,pad=0,rounding_size=0.06"))
        ax.text(x, y, text, fontsize=11.5, color=INK, ha="center", va="center", zorder=6)

    band(2.95, 7.15, "One cell with c = 0.5 works through the list")
    ax.text(0.45, 6.33, "0.2 * c * (1 - c)", fontsize=13, color=GREEN, va="center", **MONO)
    say(3.25, 6.33, "the function, called once with stand-ins, leaves this list:", GREY)
    at = [2.45 + 1.33 * k for k in range(7)]
    say(0.45, 5.70, "operation")
    say(0.45, 4.95, "waiting values")
    say(0.45, 4.70, "after it", )
    stacks = (("0.2",), ("0.5", "0.2"), ("0.1",), ("1", "0.1"), ("0.5", "1", "0.1"), ("0.5", "0.1"), ("0.05",))
    for k, (o, stack) in enumerate(zip(("0.2", "c", "\u00d7", "1", "c", "\u2212", "\u00d7"), stacks)):
        chip(at[k], 5.70, o)
        if k:
            arrow((at[k - 1] + 0.36, 5.70), (at[k] - 0.36, 5.70), GREY, lw=1.2)
        for i, v in enumerate(reversed(stack)):
            last = k == 6
            ax.add_patch(Rectangle((at[k] - 0.40, 3.62 + 0.42 * i), 0.80, 0.42, zorder=5, fc=tint(GREEN if last else BLUE, 0.2 if last or i == len(stack) - 1 else 0.07),
                                   ec=GREEN if last else BLUE, lw=1.2))
            ax.text(at[k], 3.83 + 0.42 * i, v, fontsize=11.5, color=INK, ha="center", va="center", zorder=6)
    ax.plot([at[0] - 0.62, at[-1] + 0.62], [3.62, 3.62], color=INK, lw=1.2, zorder=6)
    say(0.45, 3.25, "A number or a value of the cell goes on top. An operation takes two values from the top and puts its result there.", GREY, 11)

    band(0.12, 2.80, "Where each term is evaluated in a time step")
    parts = (("before the step", "arrays per cell", PINK, "source\nforce", "position and time of the\nnew level; velocity and\nscalars: G\u2099 + G\u2099\u208b\u2081 \u2212 G\u2099\u208b\u2082"),
             ("before the step", "relaxation rate per cell", BLUE, "viscosity", "scalars, position, shear\nrate of the step before"),
             ("flow", "streaming, walls, collision", GREY, "", "writes the shear rate\nfor the next step"),
             ("scalars", "streaming, walls, collision", GREEN, "reaction", "value of this step,\nsolved in the cell with\ntwo evaluations"))
    for k, (title, what, colour, term, reads) in enumerate(parts):
        x = 0.42 + 2.86 * k
        ax.add_patch(FancyBboxPatch((x, 0.36), 2.52, 1.92, zorder=4, fc="white", ec=colour, lw=1.4, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x + 0.14, 2.05, title, weight="bold", zorder=6)
        say(x + 0.14, 1.79, what, GREY, 10.5, zorder=6)
        if term:
            say(x + 0.14, 1.40, term.replace("\n", ", "), colour, 12, weight="bold", zorder=6)
        ax.text(x + 0.14, 0.84, reads, fontsize=10.5, color=INK, va="center", linespacing=1.35, zorder=6)
        if k:
            arrow((x - 0.31, 1.32), (x - 0.03, 1.32), INK, lw=1.8)


def swirl(x, y, r, colour=RED):
    """A vortex."""
    t = np.linspace(1.2, 3.3 * np.pi, 90)
    xs, ys = x + r * t / t[-1] * np.cos(t), y + r * t / t[-1] * np.sin(t)
    ax.plot(xs, ys, color=colour, lw=1.5, zorder=6)
    arrow((xs[-3], ys[-3]), (xs[-1], ys[-1]), colour, lw=1.5, mutation_scale=9)


def cells(x, y, e, n, colour, fc="white"):
    """A block of n x n cells, of edge e, with its lower left corner at (x, y)."""
    ax.add_patch(Rectangle((x, y), e, e, fc=fc, ec=colour, lw=1.3, zorder=3))
    for k in range(1, n):
        ax.plot([x + e * k / n] * 2, [y, y + e], color=tint(colour, 0.45), lw=0.5, zorder=3)
        ax.plot([x, x + e], [y + e * k / n] * 2, color=tint(colour, 0.45), lw=0.5, zorder=3)


@picture(5.55)
def adaptive_refinement():
    """What set_adaptive_refinement() does during a run (grid refinement guide; algorithms/refined_follow.md)."""
    band(0.15, 5.40, "Adaptive refinement: the solver looks at the flow and moves the fine blocks")
    y, w, h = 4.15, 3.50, 1.30                                     # the three steps of the loop
    for x, colour, title, lines, code in (
            (2.10, SLATE, "1  Run", ("the flow advances; the blocks stay", "as they are for the time"), "every"),
            (6.00, BLUE, "2  Look at the flow", ("a finer level is wanted where", "vorticity × cell size is above"),
             "vorticity * ref_velocity"),
            (9.90, RED, "3  Change the blocks", ("finer where that is so, coarser where", "it is not; the finest level is"),
             "max_level")):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=5, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + 0.42, title, fs=12.5, weight="bold", ha="center", zorder=6)
        say(x, y + 0.14, lines[0], ha="center", zorder=6)
        say(x, y - 0.10, lines[1], ha="center", zorder=6)
        say(x, y - 0.38, code, colour, 12, ha="center", zorder=6, **MONO)
    arrow((3.88, y), (4.22, y), INK)
    arrow((7.78, y), (8.12, y), INK)
    ax.plot([9.90, 9.90, 2.10, 2.10], [y - h / 2, 3.22, 3.22, y - h / 2 - 0.06], color=INK, lw=1.4, zorder=4)
    arrow((2.10, 3.24), (2.10, y - h / 2 - 0.03), INK)
    say(6.00, 3.04, "again and again during the run", GREY, 11, ha="center")

    e, yb = 1.04, 1.42                                             # a block becomes four, and four become one
    cells(0.70, yb, e, 4, SLATE, tint(SLATE, 0.10))
    swirl(0.70 + e / 2, yb + e / 2, 0.36)
    arrow((0.70 + e + 0.12, yb + 0.66), (0.70 + e + 0.60, yb + 0.66), INK, lw=1.2)
    arrow((0.70 + e + 0.60, yb + 0.38), (0.70 + e + 0.12, yb + 0.38), INK, lw=1.2)
    for i in (0, 1):
        for j in (0, 1):
            cells(0.70 + e + 0.72 + i * e / 2, yb + j * e / 2, e / 2, 4, BLUE, tint(BLUE, 0.22))
    swirl(0.70 + e + 0.72 + e / 2, yb + e / 2, 0.36)
    say(0.40, 1.08, "a block with a vortex becomes four blocks")
    say(0.40, 0.84, "with cells half as large; without the vortex,")
    say(0.40, 0.60, "the four become one again")

    x = 4.55                                                       # the fine region reaches downstream
    ax.add_patch(Rectangle((x, yb - 0.04), 2.75, e + 0.08, fc=tint(BLUE, 0.22), ec=BLUE, lw=1.3, zorder=3))
    ax.plot([x + 1.25] * 2, [yb - 0.04, yb + e + 0.04], color=BLUE, lw=1.0, ls=(0, (4, 3)), zorder=4)
    swirl(x + 0.62, yb + e / 2, 0.36)
    arrow((x + 1.10, yb + e / 2), (x + 2.55, yb + e / 2), INK, lw=1.2)
    say(x + 1.95, yb + e / 2 + 0.17, "the flow", GREY, 10.5, ha="center", zorder=6)
    say(x - 0.10, 1.08, "the fine blocks reach further where the")
    say(x - 0.10, 0.84, "flow goes, so that a vortex does not")
    say(x - 0.10, 0.60, "leave them before the next look")

    x = 8.35                                                       # what does not change
    say(x, yb + e - 0.06, "What stays", fs=12, weight="bold")
    for k, text in enumerate(("the boxes of refine= stay refined", "the blocks at a shape keep its level",
                              "the blocks at an open outlet keep", "the level that they have at the start")):
        if k < 3:
            ax.plot(x + 0.08, yb + e - 0.40 - 0.27 * k, "s", color=SLATE, ms=5)
        say(x + 0.26, yb + e - 0.40 - 0.27 * k, text)
    say(x, 0.60, "Density and momentum are the same")
    say(x, 0.36, "before and after a change")


@picture(5.30)
def vessel_steps():
    """The set-up of examples/branching_vessel.py: surface, openings, blocks (vessel_blocks.txt; the one solid block
    that is stored for all blocks without fluid is left out)."""
    band(0.15, 5.15, "A vessel in three steps: its surface, its ends, its grid")
    rows = np.loadtxt(HERE / "vessel_blocks.txt")
    blocks, line, cuts = (rows[rows[:, 0] == k, 1:] for k in range(3))
    blocks = blocks[1:]
    s, y0, solid = 0.0735, 1.12, tint(SLATE, 0.30)                 # inches per mm; lower edge; colour of the solid

    def vessel(k, colour, **more):
        x0 = 0.42 + 3.84 * k + s * 3.75
        ax.fill(x0 + s * line[:, 0], y0 + s * (line[:, 1] + 20.05), fc=colour, ec=INK, lw=1.2, **more)
        return lambda x, y: (x0 + s * x, y0 + s * (y + 20.05))

    for k, title, code, below in (
            (0, "1  The surface", 'add_geometry(vessel, fluid="inside")', ("a closed surface of triangles, for", "example an STL file from a scan")),
            (1, "2  The ends", "add_opening(centre, normal, radius, ...)", ("a flat cut in any direction; the normal", "points into the vessel")),
            (2, "3  The grid", "lf.Simulation(..., refine=[])", ("only the blocks at the vessel are stored:", "112 of 624, each with 16 × 16 × 16 cells"))):
        x = 0.42 + 3.84 * k
        say(x, 4.52, title, fs=13, weight="bold")
        say(x, 4.22, code, BLUE, 10.5, **MONO)
        ax.add_patch(Rectangle((x, y0), 48 * s, 39 * s, fc="white" if k == 2 else solid, ec=tint(SLATE, 0.6), lw=0.8, zorder=1))
        say(x, 0.80, below[0])
        say(x, 0.54, below[1])

    at = vessel(0, tint(BLUE, 0.30), zorder=3)
    say(*at(1.0, 0), "fluid", fs=11, zorder=5)
    say(*at(1.0, 12.5), "solid", fs=11, zorder=5)

    at = vessel(1, tint(BLUE, 0.30), zorder=3)
    for x, y, r, p, q in cuts:
        behind = np.array([(0, 1.5 * r), (0, -1.5 * r), (-3.5, -1.5 * r), (-3.5, 1.5 * r)]) @ np.array([(p, q), (-q, p)])
        ax.fill(*at(x + behind[:, 0], y + behind[:, 1]), fc=solid, ec="none", zorder=4)
        ax.plot(*at(x + np.array([-1.5, 1.5]) * r * -q, y + np.array([-1.5, 1.5]) * r * p), color=RED, lw=2.4, zorder=6)
        arrow(at(x, y), at(x + 5 * p, y + 5 * q), RED, lw=1.6)
    say(*at(-2.6, -4.4), "velocity=", BLUE, 10.5, zorder=8, **MONO)
    say(*at(43.6, -1.3), "pressure=", BLUE, 10.5, ha="right", zorder=8, **MONO)
    say(*at(1.0, 3.6), "normal", RED, 11, zorder=8)

    at = vessel(2, tint(BLUE, 0.45), zorder=4)
    for i in range(16):
        for j in range(13):
            ax.add_patch(Rectangle(at(3 * i - 3.75, 3 * j - 20.05), 3 * s, 3 * s, fc="none", ec=tint(SLATE, 0.28), lw=0.6, zorder=2))
    for x, y, e, *_ in blocks:
        ax.add_patch(Rectangle(at(x, y), e * s, e * s, fc=tint(GREEN, 0.20), ec=GREEN, lw=1.0, zorder=3))
    say(*at(-2.6, 12.5), "not stored", GREY, 11, zorder=5)


@picture(5.60)
def particles():
    """How dye and grains move, and what happens to them at the edges (user guide, particles)."""
    band(0.15, 5.45, "Dye goes with the flow, a grain also has a weight")
    y, w, h = 2.62, 3.62, 4.55
    x1, x2, x3 = 2.12, 6.00, 9.88
    for x, colour, title in ((x1, BLUE, "1  Dye"), (x2, AMBER, "2  A grain"), (x3, SLATE, "3  At the edges")):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)

    e, x0, y0 = 1.02, x1 - 1.53, 1.42                    # 1: a point between four cell centres
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((x0 + i * e, y0 + j * e), e, e, fc="white", ec=tint(GREY, 0.5), lw=0.9, zorder=2))
    p, u = np.array([x0 + 1.18 * e, y0 + 1.22 * e]), {(0, 0): (0.62, 0.10), (1, 0): (0.66, 0.24), (0, 1): (0.52, 0.22), (1, 1): (0.56, 0.36)}
    for (i, j), v in u.items():
        c = np.array([x0 + (i + 0.5) * e, y0 + (j + 0.5) * e])
        ax.plot(*zip(c, p), color=tint(BLUE, 0.6), lw=1.1, ls=(0, (3, 2)), zorder=3)
        ax.plot(*c, "o", color=BLUE, ms=5, zorder=5)
        arrow(c, c + v, BLUE, lw=1.6)
    ax.plot(*p, "o", color=RED, ms=9, zorder=8)
    s = np.linspace(-1.15, 1.75, 60)[:, None]             # its path, with the arrow as the tangent
    path = p + s * (0.86, 0.38) + s**2 * (-0.10, 0.12)
    ax.plot(*path.T, color=tint(RED, 0.55), lw=1.6, zorder=4)
    arrow(p, p + (0.86, 0.38), RED, lw=2.4)
    say(x1, 1.10, "takes the velocity of the cells around it,", ha="center", fs=11)
    say(x1, 0.86, "near cells count more,", ha="center", fs=11)
    say(x1, 0.62, "and goes with it", ha="center", fs=11)

    g = np.array([x2 - 0.15, 3.05])                      # 2: the forces on a grain
    ax.add_patch(Circle(g, 0.30, fc=tint(AMBER, 0.55), ec=AMBER, lw=1.6, zorder=6))
    for start, d, colour in ((g + (0, -0.30), (0, -0.92), INK), (g + (0.21, 0.21), (0.62, 0.62), BLUE), (g + (-0.30, 0), (-0.62, 0), GREEN)):
        arrow(start, start + np.array(d), colour, lw=2.4)
    say(g[0] + 0.90, g[1] + 0.98, "drag", BLUE, weight="bold", ha="center")
    for k, line in enumerate(("weight, less that", "of the water", "in its place")):
        say(g[0] + 0.14, g[1] - 0.66 - 0.22 * k, line, weight="bold", fs=10.5)
    say(g[0] - 1.42, g[1] + 0.50, "push of water", GREEN, weight="bold", fs=10.5)
    say(g[0] - 1.42, g[1] + 0.28, "that speeds up", GREEN, weight="bold", fs=10.5)
    say(x2, 1.10, "The flow carries it along, and it sinks", ha="center", fs=11)
    say(x2, 0.86, "through the flow. A light one rises.", ha="center", fs=11)

    x0, dy = x3 - 1.58, 1.22                             # 3: three edges
    for k, (name, lines) in enumerate((("periodic side", ("both go on,", "the way is counted")), ("wall", ("dye slides along,", "a grain stays")),
                                       ("outlet", ("both have left,", "and stay outside")))):
        yk = 3.72 - k * dy
        ax.add_patch(Rectangle((x0, yk - 0.42), 1.30, 0.84, fc="white", ec="none", zorder=2))
        if k == 1:
            ax.add_patch(Rectangle((x0, yk - 0.42), 1.30, 0.17, fc=tint(SLATE, 0.75), ec="none", zorder=3))
            ax.plot([x0 + 0.10, x0 + 0.38, x0 + 0.62], [yk + 0.28, yk - 0.06, yk - 0.17], color=RED, lw=1.8, zorder=5)
            arrow((x0 + 0.60, yk - 0.17), (x0 + 0.98, yk - 0.17), RED, lw=1.8)
            ax.plot([x0 + 0.86, x0 + 1.14], [yk + 0.34, yk - 0.14], color=AMBER, lw=1.8, zorder=5)
            ax.plot(x0 + 1.16, yk - 0.18, "o", color=AMBER, ms=7, zorder=8)
        else:
            colour = GREEN if k == 0 else GREY
            ax.plot([x0 + 0.86] * 2, [yk - 0.42, yk + 0.42], color=colour, lw=2, ls=(0, (4, 3)), zorder=4)
            for z, c in ((0.16, RED), (-0.16, AMBER)):
                end = x0 + (1.24 if k == 0 else 1.00)
                arrow((x0 + 0.12, yk + z), (end, yk + z), c, lw=1.8) if k == 0 else ax.plot([x0 + 0.12, end], [yk + z] * 2, color=c, lw=1.8, zorder=5)
                ax.plot(x0 + (0.12 if k == 0 else 1.02), yk + z, "o", color=c, ms=7, zorder=8)
        say(x0 + 1.42, yk + 0.26, name, weight="bold", fs=11)
        for m, line in enumerate(lines):
            say(x0 + 1.42, yk + 0.02 - 0.22 * m, line, GREY, fs=10.5)
    ax.plot(x3 - 1.05, 0.56, "o", color=RED, ms=7, zorder=8)
    say(x3 - 0.92, 0.56, "dye", GREY, 10.5)
    ax.plot(x3 + 0.10, 0.56, "o", color=AMBER, ms=7, zorder=8)
    say(x3 + 0.23, 0.56, "grain", GREY, 10.5)


@picture(5.60)
def ice():
    """How ice melts and freezes in the cells (user guide, ice)."""
    band(0.15, 5.45, "Heat melts the ice, and the flow goes around what is left")
    y, w, h = 2.62, 3.62, 4.55
    x1, x2, x3 = 2.12, 6.00, 9.88
    for x, colour, title in ((x1, RED, "1  Heat of a cell"), (x2, BLUE, "2  What the flow sees"), (x3, AMBER, "3  With salt")):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)

    x0, y0 = x1 - 1.22, 1.62                             # 1: temperature against heat
    ax.add_patch(Rectangle((x0, y0), 2.72, 2.62, fc="white", ec="none", zorder=2))
    arrow((x0, y0), (x0, y0 + 2.70), GREY, lw=1.4)
    arrow((x0, y0), (x0 + 2.80, y0), GREY, lw=1.4)
    a, b = x0 + 0.72, x0 + 1.92
    ax.add_patch(Rectangle((a, y0), b - a, 2.55, fc=tint(BLUE, 0.13), ec="none", zorder=3))
    ax.plot([x0, a], [y0 + 1.20] * 2, color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=4)
    ax.plot([x0 + 0.12, a, b, x0 + 2.55], [y0 + 0.18, y0 + 1.20, y0 + 1.20, y0 + 2.32], color=RED, lw=2.8, zorder=6, solid_joinstyle="round")
    say(x0 + 0.30, y0 + 0.88, "ice", weight="bold", ha="center", fs=11, zorder=7)
    say((a + b) / 2, y0 + 1.42, "melts", weight="bold", ha="center", fs=11, zorder=7)
    say(b + 0.50, y0 + 0.88, "water", weight="bold", ha="center", fs=11, zorder=7)
    say(x0 + 0.08, y0 + 1.56, "melting", GREY, 9.5, zorder=7)
    say(x0 + 0.08, y0 + 1.36, "point", GREY, 9.5, zorder=7)
    say(a + 0.06, y0 + 0.20, "share of water", BLUE, 9.5, zorder=7)
    say(a + 0.04, y0 + 0.46, "0", BLUE, 10.5, zorder=7, weight="bold")
    say(b - 0.04, y0 + 0.46, "1", BLUE, 10.5, ha="right", zorder=7, weight="bold")
    arrow((a + 0.22, y0 + 0.46), (b - 0.22, y0 + 0.46), BLUE, lw=1.4)
    say(x0 - 0.17, y0 + 1.35, "temperature", GREY, 10.5, ha="center", rotation=90)
    say(x0 + 1.36, y0 - 0.19, "heat in the cell", GREY, 10.5, ha="center")
    say(x1, 0.98, "A cell stays at the melting point", ha="center", fs=11)
    say(x1, 0.74, "until all of its ice has melted", ha="center", fs=11)

    e, x0, y0 = 0.52, x2 - 3 * 0.52, 1.52                # 2: cells with their share of water
    share = ((0, 0, 0, 0.3, 0.9, 1), (0, 0, 0.2, 0.8, 1, 1), (0, 0, 0.3, 0.9, 1, 1), (0, 0, 0.4, 1, 1, 1), (0, 0, 0, 0.3, 0.9, 1))
    for j, row in enumerate(reversed(share)):
        for i, s in enumerate(row):
            ax.add_patch(Rectangle((x0 + i * e, y0 + j * e), e, e, fc=tint(BLUE, 0.42 * s), ec=tint(GREY, 0.45), lw=0.8, zorder=2))
            if s < 1:
                say(x0 + (i + 0.5) * e, y0 + (j + 0.5) * e, f"{s:g}", SLATE, 10, ha="center", zorder=5)
        k = next(i for i, s in enumerate(row) if s > 0.5)
        ax.plot([x0 + k * e] * 2, [y0 + j * e, y0 + (j + 1) * e], color=INK, lw=3, zorder=6, solid_capstyle="projecting")
        if j and k != last:
            ax.plot([x0 + k * e, x0 + last * e], [y0 + j * e] * 2, color=INK, lw=3, zorder=6, solid_capstyle="projecting")
        last = k
    s = np.linspace(0, 1, 60)
    for start, bulge in ((5.12, 0.80), (5.68, 0.55)):
        line = x0 + e * (start - bulge * np.sin(np.pi * s)), y0 + e * (4.80 - 4.55 * s)
        ax.plot(line[0][:-4], line[1][:-4], color=BLUE, lw=2.0, zorder=7)
        arrow((line[0][-9], line[1][-9]), (line[0][-1], line[1][-1]), BLUE, lw=2.0)
    say(x0 + e, y0 + 5 * e + 0.17, "ice", weight="bold", ha="center", fs=11)
    say(x0 + 5 * e, y0 + 5 * e + 0.17, "water", weight="bold", ha="center", fs=11)
    say(x2, 1.10, "Below a share of one half", ha="center", fs=11)
    say(x2, 0.86, "a cell is a wall at rest,", ha="center", fs=11)
    say(x2, 0.62, "above it the cell is water", ha="center", fs=11)

    x0, dy = x3 - 1.62, 1.22                             # 3: salt
    rng = np.random.default_rng(3)
    for k, (name, lines) in enumerate((("melting point", ("falls when the", "water gets saltier")), ("freezing", ("the salt stays", "in the water")),
                                       ("melting", ("fresh water runs", "off the ice")))):
        yk = 3.80 - k * dy
        ax.add_patch(Rectangle((x0, yk - 0.45), 1.36, 0.90, fc="white" if k == 0 else tint(BLUE, 0.42), ec="none", zorder=2))
        if k == 0:
            arrow((x0 + 0.14, yk - 0.33), (x0 + 0.14, yk + 0.40), GREY, lw=1.2)
            arrow((x0 + 0.14, yk - 0.33), (x0 + 1.28, yk - 0.33), GREY, lw=1.2)
            ax.plot([x0 + 0.14, x0 + 1.16], [yk + 0.24, yk - 0.16], color=RED, lw=2.4, zorder=5)
            say(x0 + 1.24, yk - 0.24, "salt", GREY, 9, ha="right", zorder=6)
        else:
            ax.add_patch(Rectangle((x0, yk - 0.45), 0.46, 0.90, fc="white", ec=tint(GREY, 0.45), lw=0.8, zorder=3))
            say(x0 + 0.23, yk + 0.28, "ice", weight="bold", ha="center", fs=9.5, zorder=6)
            n = 46
            r = rng.random(n)
            px = x0 + 0.52 + 0.80 * (r**2.4 if k == 1 else 0.30 + 0.70 * r**0.8)
            ax.plot(px, yk - 0.40 + 0.80 * rng.random(n), ".", color=AMBER, ms=4.5, zorder=5)
            arrow(*(((x0 + 0.30, yk - 0.14), (x0 + 0.76, yk - 0.14)) if k == 1 else ((x0 + 0.44, yk - 0.14), (x0 + 0.06, yk - 0.14))), INK, lw=2.2)
        say(x0 + 1.50, yk + 0.26, name, weight="bold", fs=11)
        for m, line in enumerate(lines):
            say(x0 + 1.50, yk + 0.02 - 0.22 * m, line, GREY, fs=10.5)
    ax.plot(x3 - 0.62, 0.56, ".", color=AMBER, ms=7, zorder=8)
    say(x3 - 0.49, 0.56, "salt in the water", GREY, 10.5)


@picture(5.35)
def ice_flat():
    """Which call for which ice: a region, or the face of the box (user guide, ice)."""
    band(0.15, 5.20, "Two kinds of ice: one changes its shape, one stays flat")
    y, w, h = 2.50, 3.62, 4.30
    x1, x2, x3 = 2.12, 6.00, 9.88
    for x, colour, title in ((x1, BLUE, "The ice changes its shape"), (x2, RED, "The ice stays flat"), (x3, AMBER, "Next to flat ice in salt water")):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)
    say(x1, 4.05, "sim.add_ice(ball, ...)", BLUE, 11, ha="center", **MONO)
    say(x2, 4.05, 'sim.add_ice("y+", ...)', RED, 11, ha="center", **MONO)
    say(x3, 4.05, "the run finds both values at the ice", AMBER, 11, ha="center")

    a, y0, y1 = 1.50, 1.30, 3.78                         # half the width, bottom and top of the water
    water = tint(BLUE, 0.42)
    ax.add_patch(Rectangle((x1 - a, y0), 2 * a, y1 - y0, fc=water, ec="none", zorder=2))
    yc = 2.62
    ax.add_patch(Circle((x1, yc), 0.88, fc="none", ec=INK, lw=1.4, ls=(0, (4, 3)), zorder=4))
    s = np.linspace(0, 2 * np.pi, 200)
    ax.fill(x1 + 0.50 * np.sin(s) * (1 - 0.32 * np.cos(s)), yc + 0.02 + 0.54 * np.cos(s), fc="white", ec=INK, lw=2.4, zorder=5)
    say(x1, yc, "ice", ha="center", fs=11, weight="bold", zorder=6)
    say(x1 - 1.42, y0 + 0.17, "at the start", SLATE, 10, zorder=6)
    ax.plot([x1 - 0.80, x1 - 0.64], [y0 + 0.30, yc - 0.63], color=SLATE, lw=1.0, zorder=5)
    for angle in (25, 155, 205, 335):
        c, d = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        arrow((x1 + 1.32 * c, yc + 1.12 * d), (x1 + 0.66 * c, yc + 0.60 * d), RED, lw=2.2)
    say(x1 + 1.42, y1 - 0.17, "heat", RED, 10.5, ha="right", weight="bold", zorder=6)

    top = 3.22                                           # the surface of flat ice
    for x in (x2, x3):
        ax.add_patch(Rectangle((x - a, y0), 2 * a, top - y0, fc=water if x == x2 else "white", ec="none", zorder=2))
        ax.add_patch(Rectangle((x - a, top), 2 * a, 0.56, fc="white", ec=tint(GREY, 0.45), lw=0.8, zorder=3))
        ax.plot([x - a, x + a], [top] * 2, color=INK, lw=3, zorder=6, solid_capstyle="butt")
    say(x2, top + 0.29, "ice", ha="center", fs=11, weight="bold", zorder=6)
    for k in range(4):
        xk = x2 - 1.14 + 0.76 * k
        arrow((xk - 0.14, top - 0.92), (xk - 0.14, top - 0.04), RED, lw=2.2)
        arrow((xk + 0.14, top - 0.04), (xk + 0.14, top - 0.52), BLUE, lw=2.2)
    say(x2 - 1.38, top - 1.12, "heat from the water", RED, 10.5, weight="bold", zorder=6)
    say(x2 - 1.38, top - 1.38, "fresh meltwater", BLUE, 10.5, weight="bold", zorder=6)
    say(x2 - 1.38, top - 1.70, "one melting rate per cell", fs=10.5, zorder=6)

    say(x3, top + 0.29, "ice", ha="center", fs=11, weight="bold", zorder=6)
    depth = np.linspace(0, 1.44, 200)                    # the layers are not to scale
    for low, high, thick, colour, name in ((-0.95, 0.16, 0.55, RED, "temperature →"), (0.36, 1.32, 0.12, AMBER, "salinity →")):
        ax.plot(x3 + low + (high - low) * np.tanh(depth / thick), top - depth, color=colour, lw=2.8, zorder=5)
        ax.plot([x3 + low], [top], "o", color=colour, ms=8, zorder=8)
        say(x3 + high + 0.06, y0 + 0.20, name, colour, 10.5, ha="right", weight="bold", zorder=6)
    arrow((x3 - 1.18, top - 0.28), (x3 - 1.18, y0 + 0.62), GREY, lw=1.4)
    say(x3 - 1.34, (top + y0) / 2 + 0.17, "depth", GREY, 10.5, ha="center", rotation=90)
    for x, colour, lines, code in ((x1, BLUE, ("Its surface moves through the cells.", "Read the share of water:"), "sim.liquid_fraction()"),
                                   (x2, RED, ("It melts slowly: its surface stays.", "Read how fast it melts:"), 'sim.melting_rate("y+")'),
                                   (x3, AMBER, ("Salt spreads more slowly than heat.", "Its thin layer needs small cells:"), "finer=4")):
        for k, line in enumerate(lines):
            say(x, 1.08 - 0.23 * k, line, ha="center", fs=11)
        say(x, 0.60, code, colour, 11, ha="center", **MONO)


@picture(3.55)
def body_kinds():
    """The five ways in which a body can move, with the argument of each (user guide, bodies)."""
    band(0.12, 3.43, "How does your body move?")
    w, cy = 2.20, 1.84
    kinds = (("at rest", ("no argument",), SLATE), ("as you say", ("velocity=", "angular_velocity="), BLUE),
             ("on a spring", ("spring=dict(", "mass, stiffness)"), GREEN), ("the flow turns it", ("spring=dict(", "inertia, torsion)"), PINK),
             ("falls or rises", ("density=",), AMBER))
    t = np.linspace(0, 2 * np.pi, 80)

    def leaf(x, y, angle, **look):
        c, s = np.cos(angle), np.sin(angle)
        ax.add_patch(plt.Polygon(np.stack([0.40 * np.cos(t), 0.10 * np.sin(t)], axis=1) @ [[c, s], [-s, c]] + (x, y), **look))

    for k, (title, code, colour) in enumerate(kinds):
        x = 1.37 + k * 2.315
        ax.add_patch(FancyBboxPatch((x - w / 2, 0.27), w, 2.62, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, 2.68, title, weight="bold", ha="center", fs=12)
        for m, line in enumerate(code):
            ax.text(x, (0.70 if len(code) == 2 else 0.59) - 0.22 * m, line, fontsize=9.5, color=GREY if k == 0 else colour, ha="center", va="center", **MONO)
        solid, ghost = dict(fc=tint(colour, 0.55), ec=colour, lw=1.8, zorder=6), dict(fc="none", ec=tint(colour, 0.45), lw=1.4, zorder=5)
        if k in (0, 2, 3):                               # the stream
            for z in (-0.62, 0.62) if k == 0 else (-0.45, 0.0, 0.45):
                arrow((x - 0.98, cy + z - (0.0 if k == 0 else 0.10)), (x - (-0.90 if k == 0 else 0.56), cy + z - (0.0 if k == 0 else 0.10)), tint(BLUE, 0.6), lw=1.6)
        if k == 0:
            ax.add_patch(Circle((x, cy), 0.34, **solid))
        elif k == 1:
            s = np.linspace(0, 1, 40)
            px, py = x - 0.68 + 1.36 * s, cy - 0.28 + 0.62 * np.sin(np.pi * s * 0.75)
            ax.plot(px[:28], py[:28], color=colour, lw=1.6, ls=(0, (3, 2)), zorder=4)
            for j in (0, 13):
                ax.add_patch(Circle((px[j], py[j]), 0.25, **ghost))
            ax.add_patch(Circle((px[27], py[27]), 0.25, **solid))
            arrow((px[27] + 0.24, py[27] - 0.02), (px[39] + 0.14, py[39] + 0.06), colour, lw=2.2)
        elif k == 2:
            ax.plot([x - 0.10, x + 0.50], [2.36, 2.36], color=INK, lw=3, zorder=6)
            z = np.linspace(0, 1, 13)
            ax.plot(x + 0.20 + 0.10 * np.where(np.arange(13) % 2, 1, -1) * ((z > 0) & (z < 1)), 2.36 - 0.46 * z, color=INK, lw=1.5, zorder=6)
            ax.add_patch(Circle((x + 0.20, cy - 0.20), 0.26, **solid))
            arrow((x + 0.70, cy - 0.20), (x + 0.70, cy + 0.25), colour, lw=2.0)
            arrow((x + 0.70, cy - 0.20), (x + 0.70, cy - 0.65), colour, lw=2.0)
        elif k == 3:
            leaf(x + 0.22, cy - 0.06, 1.45, **ghost)
            leaf(x + 0.22, cy - 0.06, 0.35, **ghost)
            leaf(x + 0.22, cy - 0.06, 0.90, **solid)
            ax.plot(x + 0.22, cy - 0.06, "o", color=INK, ms=5, zorder=8)
            arrow((x + 0.72, cy + 0.02), (x + 0.36, cy + 0.44), colour, lw=2.0, connectionstyle="arc3,rad=0.35")
        else:
            path = ((-0.42, 0.42, 0.45), (-0.02, 0.20, -0.10), (0.34, -0.04, 0.55), (0.10, -0.38, -0.15), (-0.32, -0.66, -0.45))
            for j, (a, b, angle) in enumerate(path):
                leaf(x + a, cy + b, angle, **(solid if j == 4 else ghost))
            arrow((x + 0.84, cy + 0.45), (x + 0.84, cy - 0.45), INK, lw=2.0)
            say(x + 0.70, cy + 0.38, "g", fs=12, ha="center", style="italic")


@picture(5.20)
def finer_scalar():
    """Salt on finer cells than the flow (user guide, scalars; algorithms, fine_scalar)."""
    band(0.15, 5.05, "Only the salt gets smaller cells")
    y, w, h = 2.42, 3.62, 4.15
    x1, x2, x3 = 2.12, 6.00, 9.88
    for x, colour, title in ((x1, BLUE, "1  Salt has thin layers"), (x2, GREEN, "2  The flow carries the salt"), (x3, AMBER, "3  The flow gets the mean")):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)

    e, n, x0, y0, top = 0.35, 8, x1 - 4 * 0.35, 1.72, 2.10       # 1: heat and salt across the same layer
    ax.add_patch(Rectangle((x0, y0), n * e, top, fc="white", ec="none", zorder=2))
    for i in range(n + 1):
        ax.plot([x0 + i * e] * 2, [y0, y0 + top], color=tint(GREY, 0.45), lw=1.0, zorder=3)
    s = np.linspace(-4, 4, 801)
    for half, colour in ((2.0, RED), (0.2, BLUE)):
        ax.plot(x1 + e * s, y0 + 0.20 + 1.70 * (0.5 + 0.5 * np.tanh(s / half)), color=colour, lw=2.8, zorder=6)
    say(x0 + 0.62, y0 + 0.88, "heat", RED, 12, weight="bold", ha="center", zorder=7)
    say(x1 + 0.52, y0 + 0.62, "salt", BLUE, 12, weight="bold", ha="center", zorder=7)
    say(x1, y0 - 0.19, "cells of the flow", GREY, 10.5, ha="center")
    say(x1, 0.98, "Salt spreads 100 times more slowly", ha="center", fs=11)
    say(x1, 0.74, "than heat: layers 10 times thinner", ha="center", fs=11)

    a = 1.50                                                     # 2: the mass through the sides, shared out
    left, low = x2 - a / 2, 2.86 - a / 2
    ax.add_patch(Rectangle((left, low), a, a, fc="white", ec=INK, lw=2.4, zorder=3))
    ax.plot([left + a / 2] * 2, [low, low + a], color=BLUE, lw=1.4, zorder=4)
    ax.plot([left, left + a], [low + a / 2] * 2, color=BLUE, lw=1.4, zorder=4)
    for side, start, parts in ((left, left - 0.90, (0.66, 0.40)), (left + a, left + a + 0.44, (0.48, 0.58))):
        arrow((start, low + a / 2), (start + 0.50, low + a / 2), GREEN, lw=7, mutation_scale=22)
        for part, k in zip(parts, (0.25, 0.75)):
            arrow((side - part / 2, low + k * a), (side + part / 2, low + k * a), GREEN, lw=2.4)
    say(left - 0.66, low + a / 2 + 0.30, "flow", GREEN, 11, weight="bold", ha="center")
    say(x2, 1.80, "one cell of the flow,", GREY, 10.5, ha="center")
    say(x2, 1.58, "four cells of the salt", GREY, 10.5, ha="center")
    say(x2, 0.98, "The mass through a side of the cell", ha="center", fs=11)
    say(x2, 0.74, "is shared out to the small sides", ha="center", fs=11)

    b, xl, xr, ym = 1.12, x3 - 0.98, x3 + 0.98, 3.05             # 3: the mean
    for i, j, v in ((0, 1, 1.0), (1, 1, 0.7), (0, 0, 0.3), (1, 0, 0.0)):
        ax.add_patch(Rectangle((xl - b / 2 + i * b / 2, ym - b / 2 + j * b / 2), b / 2, b / 2, fc=tint(BLUE, 0.45 * v), ec=BLUE, lw=1.4, zorder=3))
        say(xl - b / 4 + i * b / 2, ym - b / 4 + j * b / 2, f"{v:g}", INK, 11, ha="center", zorder=5)
    ax.add_patch(Rectangle((xr - b / 2, ym - b / 2), b, b, fc=tint(BLUE, 0.45 * 0.5), ec=INK, lw=2.4, zorder=3))
    say(xr, ym, "0.5", INK, 13, ha="center", zorder=5, weight="bold")
    arrow((xl + b / 2 + 0.12, ym), (xr - b / 2 - 0.12, ym), AMBER, lw=2.4)
    say(x3, ym + 0.20, "mean", AMBER, 11, ha="center", weight="bold")
    say(xl, ym + b / 2 + 0.17, "salt", weight="bold", ha="center", fs=11)
    say(xr, ym + b / 2 + 0.17, "flow, heat", weight="bold", ha="center", fs=11)
    say(x3, 1.96, 'sim.scalar("S", finer=True)', BLUE, 10.5, ha="center", **MONO)
    say(x3, 1.72, "the small cells", GREY, 10.5, ha="center")
    say(x3, 1.36, 'sim["S"]', AMBER, 10.5, ha="center", **MONO)
    say(x3, 1.12, "the mean", GREY, 10.5, ha="center")
    say(x3, 0.74, "The mean also gives the buoyancy", ha="center", fs=11)


@picture(4.95)
def salt_cells():
    """Three ways to small cells for the salt (user guide, grid refinement). The run times are those of the table on the page
    (refinement_runs.py)."""
    band(0.15, 4.80, "Three ways to small cells for the salt, with nearly the same result")
    e, nx, ny, w, h, y = 0.08, 32, 24, 3.62, 3.92, 2.30          # the small cell, cells across the sketch, the frames
    edge = lambda x: 12 + 2.6 * np.cos(2 * np.pi * (x - 4) / 16) + 0.8 * np.cos(2 * np.pi * (x - 4) / 8)
    s = np.linspace(0, nx, 641)
    level = np.zeros((nx // 4, ny // 4), int)                    # blocks of 4 x 4 small cells: 2 at the edge, 1 beside it
    for i in range(nx // 4):
        at = edge(np.linspace(4 * i, 4 * i + 4, 41))
        for j in range(ny // 4):
            level[i, j] = 2 * (at.max() > 4 * j and at.min() < 4 * j + 4)
    near = np.pad(level, 1)
    near = np.max([near[1 + a:near.shape[0] - 1 + a, 1 + b:near.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], axis=0)
    level = np.maximum(level, near // 2)
    ways = ((2.12, SLATE, "Small cells everywhere", "cells=256", 15.9),
            (6.00, BLUE, "Blocks that follow the salt", 'scalars={"S": 0.1}', 13.3),
            (9.88, GREEN, "Small cells for the salt alone", "cells=128, finer=2", 3.6))
    for k, (x, colour, title, code, took) in enumerate(ways):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8,
                                    boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.23, title, fs=12.5, weight="bold", ha="center", zorder=6)
        say(x, y + h / 2 - 0.50, code, colour, 11, ha="center", **MONO)
        x0, y0 = x - nx * e / 2, 1.50                            # the box: salty water above, fresh water below
        ax.add_patch(Rectangle((x0, y0), nx * e, ny * e, fc="white", ec="none", zorder=2))
        ax.fill_between(x0 + e * s, y0 + e * edge(s), y0 + e * ny, color=tint(AMBER, 0.40), lw=0, zorder=3)
        for i in range(nx // 4):
            for j in range(ny // 4):
                n = (4, 2 ** level[i, j], 2)[k]                  # cells of the flow along a block
                for m in range(n):
                    a, b, c = x0 + 4 * e * i, y0 + 4 * e * j, 4 * e * m / n
                    ax.plot([a + c] * 2, [b, b + 4 * e], color=SLATE, lw=(0.6, 0.6, 1.2)[k], zorder=4)
                    ax.plot([a, a + 4 * e], [b + c] * 2, color=SLATE, lw=(0.6, 0.6, 1.2)[k], zorder=4)
        if k == 2:                                               # the cells of the salt between those of the flow
            for i in range(1, nx, 2):
                ax.plot([x0 + e * i] * 2, [y0, y0 + ny * e], color=AMBER, lw=0.7, zorder=4)
            for j in range(1, ny, 2):
                ax.plot([x0, x0 + nx * e], [y0 + e * j] * 2, color=AMBER, lw=0.7, zorder=4)
        ax.plot(x0 + e * s, y0 + e * edge(s), color=AMBER, lw=2.4, zorder=5)
        ax.add_patch(Rectangle((x0, y0), nx * e, ny * e, fc="none", ec=INK, lw=1.4, zorder=6))
        say(x, 1.26, ("all fields on small cells", "small cells where the salt changes", "flow and heat keep large cells")[k], GREY, 11, ha="center")
        ax.add_patch(Rectangle((x0, 0.66), 2.05 * took / 15.9, 0.26, fc=colour, ec="none", zorder=5))
        say(x0 + 2.05 * took / 15.9 + 0.10, 0.79, f"{took:.1f} s", INK, 12.5, weight="bold", zorder=6)
        say(x0, 0.50, "run time", GREY, 10.5)


@picture(5.30)
def warm_cylinder():
    """Box, levels and cell faces of examples/heated_cylinder.py with 32 cells (page of the example); regions as print(sim) gives them."""
    band(0.15, 5.15, "The box and its four cell sizes")
    s, x0, y0 = 0.088, 0.80, 0.66                                  # inches per diameter D, lower left corner

    def region(x, y, colour):
        ax.add_patch(Rectangle((x0 + (x[0] + 20) * s, y0 + (y[0] + 22) * s), (x[1] - x[0]) * s, (y[1] - y[0]) * s,
                               fc=colour, ec=BLUE, lw=1.2, zorder=3))

    def at(x, y):
        return x0 + (x + 20) * s, y0 + (y + 22) * s

    region((-20, 40), (-22, 22), "white")
    region((-10, 30), (-8, 8), tint(BLUE, 0.12))
    region((-4, 12), (-4, 4), tint(BLUE, 0.28))
    region((-2, 4), (-2, 2), tint(BLUE, 0.50))
    ax.add_patch(Circle(at(0, 0), 0.5 * s, fc=RED, ec=RED, zorder=5))
    for y in (-15, -9, -3, 3, 9):
        arrow(at(-20, y), at(-14, y), BLUE, lw=1.6)
    say(*at(-19, 15.6), "cool stream", BLUE, weight="bold")
    say(*at(-19, 12.8), "speed 1, temperature 0", BLUE)
    for y, line in ((2.9, "outlet:"), (0, "given"), (-2.9, "pressure")):
        say(*at(35, y), line, GREY, 11, ha="center")
    for y in (19.9, -19.9):
        say(*at(10, y), "free slip, no heat passes", GREY, 11, ha="center")
    say(*at(21, 0), "D/8", BLUE, 12, ha="center", zorder=6)
    say(*at(8, 0), "D/16", BLUE, 11, ha="center", zorder=6)
    say(*at(21, 12.8), "cells of D/4", BLUE, 12, ha="center")
    ax.plot(*zip(at(2.5, -1.2), at(5, -11.2)), color=INK, lw=1.0, zorder=6)
    say(*at(5, -12.8), "D/32 around the cylinder", BLUE, 12, ha="center")
    length(x0, x0 + 60 * s, 0.32, "60 D")
    arrow((0.58, y0), (0.58, y0 + 44 * s), INK, lw=1.1, style="<|-|>")
    say(0.40, y0 + 22 * s, "44 D", ha="center", rotation=90)

    ax.text(6.95, 4.90, "The edge of the cylinder, in cells of D/32", fontsize=14, color=INK, weight="bold", va="center")
    n, d, x1, y1 = 21, 0.19, 7.15, 0.56                            # cells of D/32: x from -21 to 0, y from 0 to 21
    inside = np.array([[(i - n + 0.5) ** 2 + (j + 0.5) ** 2 < 16 ** 2 for j in range(n)] for i in range(n)])
    for i in range(n):
        for j in range(n):
            xy = x1 + i * d, y1 + j * d
            ax.add_patch(Rectangle(xy, d, d, fc=tint(RED, 0.16) if inside[i, j] else "white",
                                   ec=tint(RED, 0.16) if inside[i, j] else "#d5dbe1", lw=0.6, zorder=3 + inside[i, j]))
            if inside[i, j] and (i == 0 or not inside[i - 1, j]):
                ax.plot([xy[0]] * 2, [xy[1], xy[1] + d], color=RED, lw=2.6, zorder=6, solid_capstyle="projecting")
            if inside[i, j] and (j == n - 1 or not inside[i, j + 1]):
                ax.plot([xy[0], xy[0] + d], [xy[1] + d] * 2, color=RED, lw=2.6, zorder=6, solid_capstyle="projecting")
    a = np.linspace(np.pi / 2, np.pi, 200)
    ax.plot(x1 + n * d + 16 * d * np.cos(a), y1 + 16 * d * np.sin(a), color=INK, lw=1.8, ls=(0, (4, 2)), zorder=7)

    def edge(angle, r):
        return x1 + n * d + r * d * np.cos(np.radians(angle)), y1 + r * d * np.sin(np.radians(angle))

    ax.plot(*zip(edge(118.5, 15.9), (9.62, 2.98)), color=INK, lw=1.0, zorder=8)
    say(9.42, 2.82, "the flow meets the", INK, zorder=9)
    say(9.42, 2.58, "circle itself", INK, zorder=9)
    ax.plot(*zip(edge(157, 16.3), (8.92, 1.62)), color=RED, lw=1.0, zorder=8)
    say(8.98, 1.62, "the temperature meets", RED, zorder=9)
    say(8.98, 1.38, "the faces of the cells", RED, zorder=9)
    say(x1 + n * d - 0.12, 0.76, "cylinder, temperature 1", RED, ha="right", weight="bold", zorder=9)


@picture(7.45)
def lattice_words():
    """The most common words of the method, each beside the thing it names (glossary)."""
    c, rest, f, feq = nine_numbers()
    band(2.57, 7.30, "On the grid")
    e, x0, y0, n = 0.78, 0.54, 3.42, 14                  # two rows of fluid above a row of wall cells

    def at(i, j):
        return np.array([x0 + (i + 0.5) * e, y0 + (j + 0.5) * e])

    def name(x, y, word, colour, lines, to):
        """A word centred at x with its meaning, and a line from it to the thing."""
        say(x, y, word, colour, 12.5, weight="bold", ha="center", zorder=9)
        for k, line in enumerate(lines):
            say(x, y - 0.24 - 0.21 * k, line, GREY, 10.6, ha="center", zorder=9)
        start = y - 0.24 - 0.21 * len(lines) + 0.04 if y > y0 else y + 0.15
        ax.plot([x, to[0]], [start, to[1]], color=colour, lw=1.2, zorder=7)

    top = y0 + 3 * e
    ax.add_patch(Rectangle((x0, y0), n * e, e, fc=tint(SLATE, 0.35), ec="none", zorder=2))
    ax.add_patch(Rectangle((x0, y0 + e), n * e, 2 * e, fc="white", ec="none", zorder=2))
    ax.add_patch(Rectangle((x0 + 11 * e, y0 + e), 3 * e, 2 * e, fc=tint(BLUE, 0.16), ec="none", zorder=2))
    for i in range(n + 1):
        ax.plot([x0 + i * e] * 2, [y0, top], color=tint(GREY, 0.5), lw=0.9, zorder=3)
    for j in range(4):
        ax.plot([x0, x0 + n * e], [y0 + j * e] * 2, color=tint(GREY, 0.5), lw=0.9, zorder=3)
    for k in range(3):
        ax.plot([x0 + (11.5 + k) * e] * 2, [y0 + e, top], color=tint(BLUE, 0.6), lw=0.9, zorder=3)
    for k in range(2):
        ax.plot([x0 + 11 * e, x0 + n * e], [y0 + (1.5 + k) * e] * 2, color=tint(BLUE, 0.6), lw=0.9, zorder=3)
    ax.plot([x0, x0 + n * e], [y0 + e] * 2, color=INK, lw=2.6, zorder=5)             # the wall itself

    ax.add_patch(Rectangle(at(1, 2) - e / 2, e, e, fc=tint(AMBER, 0.25), ec=AMBER, lw=1.8, zorder=4))
    ax.plot(*at(1, 2), "o", color=AMBER, ms=7, zorder=8)
    name(at(1, 2)[0], 6.66, "cell", AMBER, ("its values belong", "to its centre"), (at(1, 2)[0], top))
    m = at(4, 2)
    for i in range(1, 9):
        arrow(m, m + 0.28 * c[i] * np.sqrt(f[i] / rest[i]), BLUE, lw=1.7, mutation_scale=9)
    ax.plot(*m, "o", color=BLUE, ms=7, zorder=8)
    name(m[0], 6.66, "populations", BLUE, ("nine numbers in each cell,", "one for each velocity (D2Q9)"), (m[0], top - 0.10))
    a, b = at(7, 1), at(8, 2)
    ax.plot(*zip(a, b), color=PINK, lw=2.8, zorder=6)
    for p in (a, b):
        ax.plot(*p, "o", color=PINK, ms=7, zorder=8)
    name(b[0], 6.66, "link", PINK, ("from a cell to a neighbour", "along one velocity"), (b[0], b[1] + 0.08))
    name(x0 + 12.5 * e, 6.66, "refinement level 1", BLUE, ("cells and time steps", "of half the size"), (x0 + 12.5 * e, top))

    for x in (x0, x0 + n * e):                           # a population that leaves and comes in again
        ax.plot([x, x], [y0 + e, top], color=GREEN, lw=2.4, ls=(0, (4, 3)), zorder=6)
    z = at(0, 1)
    arrow(z, (x0 - 0.20, z[1]), GREEN, lw=2.0)
    arrow((x0 + n * e + 0.20, z[1]), (x0 + (n - 0.25) * e, z[1]), GREEN, lw=2.0)
    say(x0, 3.22, "periodic", GREEN, 12.5, weight="bold", zorder=9)
    for k, line in enumerate(("what leaves on one side", "enters on the other")):
        say(x0, 2.98 - 0.21 * k, line, GREY, 10.6, zorder=9)
    ax.plot([x0, x0], [3.37, y0 + e], color=GREEN, lw=1.2, zorder=7)
    s = at(5, 1)
    hit = s + (0.5 * e, -0.5 * e)
    ax.plot(*s, "o", color=RED, ms=7, zorder=8)
    arrow(s + (-0.02, -0.06), hit + (-0.07, 0.02), RED, lw=2.0, mutation_scale=10)
    arrow(hit + (0.05, 0.03), s + (0.10, 0.02), RED, lw=2.0, mutation_scale=10, ls=(0, (2.2, 1.2)))
    name(hit[0], 3.22, "bounce-back", RED, ("a population returns from the wall", "to the cell it came from"), (hit[0], y0 + e - 0.03))
    name(9.15, 3.22, "wall", INK, ("half-way between the last cell of", "fluid and the wall cell (grey)"), (9.15, y0 + e))

    band(0.15, 2.42, "In one time step")
    d, y = 0.66, 1.24                                    # streaming
    for k in range(3):
        ax.add_patch(Rectangle((0.60 + k * d, y - d / 2), d, d, fc="white", ec=tint(GREY, 0.5), lw=0.9, zorder=3))
    for k in (0, 1):
        arrow((0.60 + (k + 0.5) * d, y), (0.60 + (k + 1.5) * d - 0.05, y), tint(BLUE, 0.45) if k else BLUE, lw=2.0)
        ax.plot(0.60 + (k + 0.5) * d, y, "o", color=tint(BLUE, 0.45) if k else BLUE, ms=6, zorder=8)
    say(1.59, 1.83, "streaming", BLUE, 12.5, weight="bold", ha="center")
    say(1.59, 0.66, "each population moves to the", GREY, 10.6, ha="center")
    say(1.59, 0.44, "neighbour it points to", GREY, 10.6, ha="center")

    order, mixed = (3, 1, 7, 5, 6, 8, 2, 4), f - (f - feq) / 1.6                     # collision
    for k, i in enumerate(order):
        x = 4.02 + 0.30 * k
        scale = 0.62 / (feq[i] if feq[i] else 1)
        ax.add_patch(Rectangle((x, y - 0.33), 0.20, scale * f[i] - 0.16, fc="none", ec=AMBER, lw=1.3, zorder=5))
        ax.add_patch(Rectangle((x, y - 0.33), 0.20, scale * mixed[i] - 0.16, fc=tint(GREEN, 0.45), ec="none", zorder=4))
    ax.plot([3.95, 6.40], [y - 0.33 + 0.46] * 2, color=INK, lw=1.2, ls=(0, (4, 2)), zorder=6)
    say(5.17, 1.83, "collision", GREEN, 12.5, weight="bold", ha="center")
    say(5.17, 0.66, "the populations move towards the equilibrium", GREY, 10.6, ha="center")
    say(5.17, 0.44, "(dashed); the relaxation time \u03c4 says how fast", GREY, 10.6, ha="center")

    x1, cell = 7.72, 1.95                                # how far
    ax.add_patch(Rectangle((x1, 0.90), cell, 0.74, fc="white", ec=tint(GREY, 0.5), lw=0.9, zorder=3))
    for k, (far, word, colour) in enumerate(((1.0, "a population: 1 cell", BLUE), (1 / 3 ** 0.5, "sound: 0.577 cell", SLATE), (0.05, "the flow: 0.05 cell", RED))):
        yk = 1.50 - 0.23 * k
        arrow((x1, yk), (x1 + far * cell, yk), colour, lw=2.2, mutation_scale=9 if k < 2 else 6)
        say(x1 + cell + 0.12, yk, word, colour, 10.6, zorder=9)
    say(9.75, 1.83, "lattice velocity, Mach number", RED, 12.5, weight="bold", ha="center")
    say(9.75, 0.66, "by default the flow moves 0.05 cell per step;", GREY, 10.6, ha="center")
    say(9.75, 0.44, "0.05 / 0.577 = 0.087 is the Mach number", GREY, 10.6, ha="center")


@picture(4.75)
def first_channel():
    """The first script of the student quick start: what it describes and what it computes (first_channel_run.py makes the numbers)."""
    yc, u = np.loadtxt(HERE / "first_channel.csv", delimiter=",", skiprows=1).T      # mm, mm/s
    band(0.15, 4.60, "The first run: water between two plates, 1 mm apart")
    x0, x1, y0, h = 1.55, 6.35, 0.95, 2.55               # the gap: left and right end, lower plate, height
    ax.add_patch(Rectangle((x0, y0), x1 - x0, h, fc=tint(BLUE, 0.14), ec="none", zorder=2))
    for y, z in ((y0 - 0.20, y0), (y0 + h, y0 + h)):
        ax.add_patch(Rectangle((x0, y), x1 - x0, 0.20, fc=tint(SLATE, 0.45), ec="none", zorder=3))
        ax.plot([x0, x1], [z, z], color=INK, lw=2.4, zorder=5)
    start = 3.05
    for k in range(1, 9):                                # the flow
        s = k / 9
        arrow((start, y0 + s * h), (start + 1.75 * 4 * s * (1 - s), y0 + s * h), BLUE, lw=1.8)
    s = np.linspace(0, 1, 60)
    ax.plot(start + 1.75 * 4 * s * (1 - s), y0 + s * h, color=BLUE, lw=1.2, ls=(0, (4, 3)), zorder=4)
    ax.plot([start, start], [y0, y0 + h], color=tint(BLUE, 0.6), lw=1.0, zorder=4)
    for x in (x0, x1):
        ax.plot([x, x], [y0, y0 + h], color=GREEN, lw=2.2, ls=(0, (4, 3)), zorder=6)
    length_x = x0 - 0.28
    arrow((length_x, y0), (length_x, y0 + h), INK, lw=1.1, style="<|-|>")
    say(length_x - 0.10, y0 + h / 2 + 0.12, "1 mm", fs=11, ha="right")
    say(length_x - 0.10, y0 + h / 2 - 0.12, "32 cells", GREY, 10.5, ha="right")
    say(x0 + 0.12, y0 + h - 0.24, "higher", AMBER, 11, weight="bold", zorder=8)
    say(x0 + 0.12, y0 + h - 0.45, "pressure", AMBER, 11, weight="bold", zorder=8)
    say(x1 - 0.12, y0 + h - 0.24, "lower", AMBER, 11, weight="bold", ha="right", zorder=8)
    say(x1 - 0.12, y0 + h - 0.45, "pressure", AMBER, 11, weight="bold", ha="right", zorder=8)
    say((x0 + x1) / 2, y0 + h + 0.37, "a plate at rest: the water sticks to it", ha="center", fs=11)
    say((x0 + x1) / 2, 0.52, "pressure falls by 80 Pa per metre; what leaves on the right enters on the left", GREY, 10.5, ha="center")

    a = fig.add_axes((7.55 / W, 0.95 / 4.75, 3.95 / W, 2.55 / 4.75), facecolor="white", zorder=5)
    y = np.linspace(0, 1, 200)
    a.plot(40 * y * (1 - y), y, color=INK, lw=1.6, label="exact parabola")
    a.plot(u, yc, "o", color=BLUE, ms=5.5, mfc="white", mew=1.6, label="32 cells of LattiFlow")
    a.set(xlim=(0, 10.8), ylim=(0, 1), yticks=(0, 0.5, 1))
    a.set_xlabel("velocity (mm/s)", color=INK, fontsize=11.5)
    a.set_ylabel("height (mm)", color=INK, fontsize=11.5)
    a.tick_params(colors=GREY, labelsize=10.5)
    for side in a.spines.values():
        side.set_color(tint(GREY, 0.7))
    a.legend(loc="center left", fontsize=11, frameon=False, bbox_to_anchor=(0.02, 0.5))
    say(9.52, y0 + h + 0.37, f"largest velocity: {u.max() / 1e3:.5f} m/s, exact 0.01 m/s", ha="center", fs=11)


@picture(5.50)
def grain_step():
    """One step of a grain: the velocity at a point, the drag solved exactly, the stages (algorithms/particles)."""
    band(0.15, 5.35, "One step of a grain")
    y, w, h = 2.57, 3.62, 4.45
    for x, colour, title in ((2.12, BLUE, "1  Read the velocity of the water"), (6.00, AMBER, "2  Solve the drag exactly"), (9.88, GREEN, "3  Go along the path")):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.25, title, fs=12, weight="bold", ha="center", zorder=6)

    e, x0, y0 = 0.78, 0.98, 1.50                         # 1: cells above a wall, the velocity between their centres
    ax.add_patch(Rectangle((x0, y0), 3 * e, 0.24, fc=tint(SLATE, 0.45), ec="none", zorder=2))
    for j in range(3):
        for i in range(3):
            ax.add_patch(Rectangle((x0 + i * e, y0 + 0.24 + j * e), e, e, fc="white", ec=tint(GREY, 0.5), lw=0.9, zorder=2))
    ax.plot([x0, x0 + 3 * e], [y0 + 0.24] * 2, color=INK, lw=2.4, zorder=5)
    u, left = (0.62, 1.15, 1.36), x0 + 0.5 * e
    for j, v in enumerate(u):
        arrow((left, y0 + 0.24 + (j + 0.5) * e), (left + v, y0 + 0.24 + (j + 0.5) * e), BLUE, lw=1.8)
        ax.plot(left, y0 + 0.24 + (j + 0.5) * e, "o", color=BLUE, ms=5, zorder=8)
    knots = [(left, y0 + 0.24)] + [(left + v, y0 + 0.24 + (j + 0.5) * e) for j, v in enumerate(u)]
    ax.plot(*zip(*knots), color=AMBER, lw=1.6, ls=(0, (4, 2)), zorder=6)
    for k, line in enumerate(("linear between the cell centres;", "beside a wall it goes to the", "velocity of the wall")):
        say(2.12, 1.14 - 0.24 * k, line, fs=11, ha="center")

    a = fig.add_axes((4.72 / W, 1.78 / 5.50, 2.78 / W, 2.36 / 5.50), facecolor="white", zorder=5)          # 2: a grain set free at rest
    t = np.linspace(0, 8, 200)
    a.axhline(1, color=BLUE, lw=1.2, ls=(0, (4, 3)))
    a.plot(t, 1 - np.exp(-t), color=INK, lw=1.5)
    step_ = 2.4
    k = np.arange(4)
    a.plot(k * step_, 1 - np.exp(-k * step_), "o", color=AMBER, ms=8, zorder=6)
    a.plot(k[:3] * step_, 1 - (1 - step_) ** k[:3], "x--", color=RED, ms=7, mew=2, lw=1.1, zorder=5)
    a.set(xlim=(-0.3, 7.8), ylim=(-1.25, 2.75), xticks=(), yticks=())
    for side in a.spines.values():
        side.set_color(tint(GREY, 0.7))
    a.text(7.6, 1.12, "velocity of the water", color=BLUE, fontsize=10, ha="right")
    a.text(7.6, 0.28, "LattiFlow:\none exact step", color=AMBER, fontsize=10, weight="bold", ha="right", linespacing=1.25)
    a.text(2.80, 2.34, "a simple step overshoots", color=RED, fontsize=9.5)
    a.set_xlabel("time", fontsize=10.5, color=GREY, labelpad=3)
    a.set_ylabel("velocity of the grain", fontsize=10.5, color=GREY, labelpad=3)
    for k, line in enumerate(("here a step is 2.4 response times;", "the drag sets no limit to the time step")):
        say(6.00, 0.96 - 0.24 * k, line, fs=11, ha="center")

    p = np.array([[8.50, 3.58], [10.18, 2.66], [10.72, 2.92]])                                             # 3: start, first place, new place
    s = np.linspace(0, 1, 40)[:, None]
    path = (1 - s) ** 2 * p[0] + 2 * s * (1 - s) * np.array([9.55, 2.95]) + s ** 2 * p[2]
    ax.plot(*path.T, color=AMBER, lw=2.0, zorder=5)
    ax.plot(*zip(p[0], p[1]), color=GREY, lw=1.2, ls=(0, (3, 2)), zorder=4)
    ax.add_patch(Circle(p[0], 0.13, fc=tint(AMBER, 0.55), ec=AMBER, lw=1.6, zorder=8))
    ax.add_patch(Circle(p[1], 0.13, fc="white", ec=GREY, lw=1.4, ls="--", zorder=8))
    ax.add_patch(Circle(p[2], 0.13, fc=tint(AMBER, 0.55), ec=AMBER, lw=1.6, zorder=8))
    say(p[0][0] - 0.10, p[0][1] + 0.30, "start", GREY, 11)
    say(p[1][0], p[1][1] - 0.30, "first place", GREY, 11, ha="center")
    say(p[2][0] + 0.10, p[2][1] + 0.30, "new place", GREY, 11, ha="center")
    for k, line in enumerate(("a first place; the water there after its step;", "how fast the water speeds up on the way;", "the new place; the water there, read again")):
        say(9.88, 1.68 - 0.24 * k, line, fs=10.3, ha="center")
    say(9.88, 0.72, "dye: the same step with no weight and no lag", GREY, 10.3, ha="center")


@picture(5.75)
def phase_order():
    """The kernels of one two-phase step, and why there are two (algorithms/phase_step)."""
    band(0.15, 5.60, "Two fluids: first \u03c6 in every cell, then the flow")
    e, y = 0.52, 2.50
    fluid, other = tint(BLUE, 0.60), tint(AMBER, 0.45)

    def patch(x, marks):
        """4 x 4 cells with two fluids above a row of wall cells; x = left end."""
        for i in range(4):
            for j in range(4):
                s = np.clip(0.5 + 0.55 * (j + 0.5 * i - 2.1), 0, 1)
                ax.add_patch(Rectangle((x + i * e, y + j * e), e, e, fc=s * np.array(other) + (1 - s) * np.array(fluid), ec="white", lw=1.0, zorder=3))
            ax.add_patch(Rectangle((x + i * e, y - e), e, e, fc=tint(SLATE, 0.45), ec="white", lw=1.0, zorder=3))
        ax.plot([x, x + 4 * e], [y, y], color=INK, lw=2.4, zorder=5)
        return lambda i, j: np.array([x + (i + 0.5) * e, y + (j + 0.5) * e])

    for k, (x, title, code, colour, lines) in enumerate((
            (0.95, "1  The fluid of each cell", "PhaseSum", BLUE, ("\u03c6 = \u03a3 h\u1d62 after streaming,", "in every cell of fluid")),
            (4.96, "2  Behind the walls", "wall_phase()", SLATE, ("\u03c6 in the wall from the contact angle;", "only for cells beside a wall")),
            (8.97, "3  The flow and \u03c6 move", "PhaseStreamCollide", GREEN, ("gradients of \u03c6 from the neighbours,", "surface tension, collision of g and h")))):
        at = patch(x, k)
        m = x + 2 * e
        say(m, 4.84 - 0.02, title, fs=12.5, weight="bold", ha="center")
        ax.text(m, 1.72, code, fontsize=12, color=colour, ha="center", va="center", **MONO)
        for n, line in enumerate(lines):
            say(m, 1.44 - 0.23 * n, line, fs=10.8, ha="center")
        if k == 0:
            for i in range(4):
                for j in range(4):
                    ax.plot(*at(i, j), "o", color=INK, ms=4.5, zorder=6)
        elif k == 1:
            for i in range(4):
                ax.plot(*at(i, -1), "o", color=RED, ms=6.5, zorder=6)
                for d in (-1, 0, 1):
                    if 0 <= i + d < 4:
                        ax.plot(*zip(at(i, 0), at(i + d, -1)), color=RED, lw=1.1, zorder=5)
        else:
            c = at(1, 1)
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    if i or j:
                        n = at(1 + i, 1 + j)
                        ax.plot(*n, "o", color=INK, ms=4.5, zorder=6)
                        arrow(n + 0.18 * (c - n), c - 0.22 * (c - n), INK, lw=1.1, mutation_scale=7)
            ax.add_patch(Rectangle(c - e / 2, e, e, fc="none", ec=GREEN, lw=2.2, zorder=7))
        if k:
            arrow((x - 1.28, y + 1.5 * e), (x - 0.50, y + 1.5 * e), INK, lw=1.8)
    say(6.00, 0.72, "Step 1 is finished in all cells before step 3 begins: a gradient needs the \u03c6 of its neighbours at the same time.", GREY, 11, ha="center")
    t = say(2.05, 0.42, "With", GREY, 11)
    c = ax.text(2.05 + size(t)[0] + 0.10, 0.42, 'scheme="weno5"', fontsize=10.5, color=PINK, va="center", **MONO)
    say(2.25 + size(t)[0] + size(c)[0], 0.42, "there are no h\u1d62: finite volumes move \u03c6 in step 1 (PhaseMove).", GREY, 11)


@picture(6.35)
def restart_steps():
    """A run that stops and goes on: what the file holds and what the script sets again (algorithms/checkpoint)."""
    def chip(x, y, text, colour, w, code=False):
        ax.add_patch(FancyBboxPatch((x, y - 0.17), w, 0.34, zorder=5, fc="white", ec=colour, lw=1.2, boxstyle="round,pad=0,rounding_size=0.06"))
        ax.text(x + w / 2, y, text, fontsize=10.8, color=INK, ha="center", va="center", zorder=6, **(MONO if code else {}))

    band(3.60, 6.20, "Stop and go on: the same numbers as one long run")
    y1, y2, a, b, c = 5.30, 4.20, 2.35, 6.15, 10.95
    for y, x0, x1, name in ((y1, a, b, "first run"), (y2, b, c, "second run")):
        say(0.40, y + 0.13, name, weight="bold")
        ax.plot([x0, x1], [y, y], color=BLUE, lw=5, zorder=4, solid_capstyle="butt")
    say(0.40, y1 - 0.13, "script.py", GREY, 10.5)
    say(0.40, y2 - 0.13, "the same script.py", GREY, 10.5)
    for x, y, text, colour in ((a, y1, "set_fields(...)", BLUE), (b, y2, 'load_checkpoint("run.chk")', AMBER)):
        ax.plot([x, x], [y - 0.16, y + 0.16], color=INK, lw=2, zorder=6)
        ax.text(x - 0.12 if y == y2 else x + 0.08, y + (0 if y == y2 else 0.32), text, fontsize=11, color=colour, ha="right" if y == y2 else "left", va="center", **MONO)
    ax.plot([b, b], [y1 - 0.16, y1 + 0.16], color=INK, lw=2, zorder=6)
    ax.text(b + 0.12, y1, 'save_checkpoint("run.chk")', fontsize=11, color=AMBER, va="center", **MONO)
    arrow((b, y1 - 0.20), (b, y2 + 0.20), AMBER, lw=2.0)
    say(b + 0.14, (y1 + y2) / 2, "the state at this step", AMBER, 11, weight="bold")
    say((b + c) / 2, y2 - 0.30, "equal bit for bit (bodies with markers: to round-off)", GREY, 10.5, ha="center")

    band(0.15, 3.45, "What the file holds, and what it does not")
    for x, w, colour, title in ((0.40, 4.15, AMBER, "in the file: what changes in time"), (4.75, 3.70, BLUE, "in the script: the set-up"), (8.65, 2.95, GREEN, "compared on loading")):
        ax.add_patch(FancyBboxPatch((x, 0.36), w, 2.52, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.6, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x + w / 2, 2.63, title, fs=11.5, weight="bold", ha="center")
    for k, row in enumerate((("populations", "time step"), ("last force", "scalars"), ("two fluids: \u03c6, p, u", "averages *"), ("bodies: place, velocity, angle",))):
        x = 0.58
        for text, w in zip(row, ((3.79,) if len(row) == 1 else (2.15, 1.50))):
            chip(x, 2.17 - 0.45 * k, text, AMBER, w)
            x += w + 0.14
    for k, row in enumerate((("grid", "boundaries"), ("shapes", "springs"), ("viscosity", "sources, sponge"), ("porous zones", "force field"))):
        for m, text in enumerate(row):
            chip(4.91 + 1.72 * m, 2.17 - 0.45 * k, text, BLUE, 1.62)
    for k, text in enumerate(("lattice, grid size", "precision", "how many scalars, bodies")):
        chip(8.81, 2.17 - 0.45 * k, text, GREEN, 2.63)
    say(10.12, 0.84, "another viscosity: a warning", GREY, 10.5, ha="center")
    say(0.58, 0.50, "* only on a regular grid", GREY, 9.8)


@picture(4.70)
def level_outputs():
    """Reading a grid with two levels: averaged, repeated, with slopes, and as files for ParaView (algorithms/refined_output, vtk)."""
    band(0.15, 4.55, "One refined grid, four ways to read it")
    e, y0 = 0.47, 2.05                                   # edge of a coarse cell; 4 x 3 coarse cells, the right half is refined
    field = lambda x, y: 0.5 + 0.30 * np.sin(1.1 * x - 0.5) + 0.22 * np.cos(1.5 * y + 0.5 * x)
    shade = matplotlib.colors.LinearSegmentedColormap.from_list("", [tint(BLUE, 0.10), tint(BLUE, 0.95)])

    def cell(x, i, j, d, value, e=e, y=y0):
        """A cell of edge d (in coarse cells) whose lower left corner is at (i, j)."""
        ax.add_patch(Rectangle((x + i * e, y + j * e), d * e, d * e, fc=shade(np.clip(value, 0, 1)), ec="white", lw=0.9, zorder=3))

    coarse = [(i, j) for i in range(4) for j in range(3)]
    fine = [(i / 2, j / 2) for i in range(8) for j in range(6)]
    parts = (("the grid itself", INK, None, ("level 1 in the", "right half")),
             ("coarse everywhere", BLUE, "velocity(level=0)", ("the mean of the", "finer cells")),
             ("fine everywhere", AMBER, "velocity(level=1)", ("the value of the coarser", "cell, four times")),
             ("for derivatives", GREEN, "vorticity(level=1)", ("the value plus slope", "times distance")),
             ("for ParaView", PINK, "write_vtk(...)", ("one image per level,", "covered cells hidden")))
    for k, (title, colour, code, lines) in enumerate(parts):
        x = 0.42 + 2.32 * k
        m = x + 2 * e
        say(m, 3.83, title, colour, 12, weight="bold", ha="center")
        if k == 1:
            for i, j in coarse:
                cell(x, i, j, 1, field(i + 0.5, j + 0.5))
        elif k in (2, 3):
            for i, j in fine:
                own = i >= 2 or k == 3
                cell(x, i, j, 0.5, field(i + 0.25, j + 0.25) if own else field(int(i) + 0.5, int(j) + 0.5))
        else:
            s, y = (0.62 * e, y0 + 0.19 * 3 * e) if k == 4 else (e, y0)                # the two files: smaller, side by side
            for i, j in coarse:
                if i < 2:
                    cell(x, i, j, 1, field(i + 0.5, j + 0.5), s, y)
                elif k == 4:
                    ax.add_patch(Rectangle((x + i * s, y + j * s), s, s, fc="none", ec=tint(GREY, 0.6), lw=0.9, ls=(0, (2, 2)), zorder=3))
            for i, j in fine:
                if i >= 2:
                    cell(x + (4 * (e - s) if k == 4 else 0), i, j, 0.5, field(i + 0.25, j + 0.25), s, y)
            if k == 4:
                say(x + 2 * s, y + 3 * s + 0.16, "level 0", GREY, 10.5, ha="center")
                say(x + 4 * e - s, y + 3 * s + 0.16, "level 1", GREY, 10.5, ha="center")
        if code:
            ax.text(m, 1.72, code, fontsize=10.8, color=colour, ha="center", va="center", **MONO)
        for n, line in enumerate(lines):
            say(m, 1.42 - 0.23 * n, line, fs=10.5, ha="center")
        if k == 0:
            ax.plot([x + 4 * e + 0.22] * 2, [0.95, 4.00], color=tint(GREY, 0.35), lw=1.0, zorder=3)
    say(6.00, 0.58, "density(), velocity(), scalar() and the files read a cell with one function, block_cell_values(), so they agree exactly.", GREY, 11, ha="center")


@picture(4.60)
def fields_path():
    """What the user sets, what the solver stores and what the user reads (algorithms/fields)."""
    c, rest, f, feq = nine_numbers()
    band(0.15, 4.45, "You set and read density and velocity, the solver stores populations")
    e, y = 1.34, 2.62
    for k, (x, colour, title, code, lines) in enumerate((
            (2.05, BLUE, "you set", "set_fields(rho, u)", ("density \u03c1 and velocity u per cell;", "the equilibrium gives the populations")),
            (6.00, GREEN, "the solver stores", "f[x, y, i]", ("nine numbers per cell in 2D (D2Q9),", "after the collision, with the whole force")),
            (9.95, AMBER, "you read", "density(), velocity()", ("\u03c1 = the sum of the nine numbers;", "\u03c1u = their momentum less half the force")))):
        m = np.array([x, y])
        ax.add_patch(Rectangle(m - e / 2, e, e, fc="white", ec=colour, lw=1.8, zorder=3))
        say(x, 3.70, title, colour, 12.5, weight="bold", ha="center")
        ax.text(x, 1.64, code, fontsize=12, color=colour, ha="center", va="center", **MONO)
        for n, line in enumerate(lines):
            say(x, 1.33 - 0.24 * n, line, fs=10.8, ha="center")
        if k == 1:
            for i in range(1, 9):
                arrow(m, m + 0.46 * c[i] * np.sqrt(f[i] / rest[i]), GREEN, lw=1.8, mutation_scale=10)
            ax.plot(*m, "o", color=GREEN, ms=8, zorder=8)
        else:
            u = np.array([0.46, 0.20])
            ax.add_patch(Circle(m, 0.47, fc=tint(colour, 0.22), ec="none", zorder=4))
            if k == 2:
                arrow(m - u, m + u + (0, 0.24), tint(GREY, 0.55), lw=1.6, ls="--")
                arrow(m + u + (0, 0.24), m + u + (0, 0.02), RED, lw=1.8, mutation_scale=9)
                say(x + 0.80, y + 0.36, "half the", RED, 10.5)
                say(x + 0.80, y + 0.14, "force", RED, 10.5)
            arrow(m - u, m + u, colour, lw=2.4)
            say(x - 0.30, y + 0.30, "\u03c1", colour, 13, weight="bold", ha="center", zorder=9)
            say(x + 0.10, y - 0.26, "u", colour, 12.5, weight="bold", ha="center", zorder=9)
    arrow((2.95, y), (5.10, y), INK, lw=1.8)
    say(4.02, y + 0.22, "f = equilibrium", GREY, 10.8, ha="center")
    arrow((6.90, y), (9.05, y), INK, lw=1.8)
    say(7.97, y + 0.22, "sums over i", GREY, 10.8, ha="center")
    say(6.00, 0.62, "The velocity you read is the one that the last collision used. A probe of a cell gives exactly the same numbers.", GREY, 11, ha="center")


@picture(5.05)
def ice_step():
    """The four parts of one step of the ice (algorithms/ice)."""
    band(0.15, 4.90, "One step of the ice, after the step of the flow")
    y, w, h, water = 2.52, 2.70, 3.62, tint(BLUE, 0.38)
    parts = ((RED, "1  Stream", ("heat comes from the neighbours;", "ice or water, it is the same")),
             (AMBER, "2  Read the state", ("the heat gives the temperature", "and the share of water")),
             (BLUE, "3  Collide", ("in ice heat only diffuses;", "in water it also goes with the flow")),
             (GREEN, "4  Change cells", ("between the two limits", "a cell stays what it is")))
    centre = [1.70 + 2.87 * k for k in range(4)]
    for x, (colour, title, lines) in zip(centre, parts):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.25, title, fs=12, weight="bold", ha="center", zorder=6)
        for n, line in enumerate(lines):
            say(x, 1.24 - 0.24 * n, line, fs=10.4, ha="center")

    def cell(x, y, e, share, ec=GREY):
        """A cell of edge e with its lower left corner at (x, y), filled with water up to its share."""
        ax.add_patch(Rectangle((x, y), e, e, fc="white", ec="none", zorder=2))
        ax.add_patch(Rectangle((x, y), e, e * share, fc=water, ec="none", zorder=3))
        ax.add_patch(Rectangle((x, y), e, e, fc="none", ec=tint(ec, 0.6), lw=1.0, zorder=4))

    e, x0, y0 = 0.72, centre[0] - 1.08, 1.56                                    # 1: a cell of water beside ice
    for i in range(3):
        for j in range(3):
            cell(x0 + i * e, y0 + j * e, e, 0 if i == 0 else 1)
    c = np.array([x0 + 1.5 * e, y0 + 1.5 * e])
    for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        arrow(c + 0.95 * e * np.array(d), c + 0.28 * e * np.array(d), RED, lw=2.0, mutation_scale=12)
    say(x0 + 0.5 * e, y0 + 2.5 * e, "ice", GREY, 10.5, ha="center", zorder=8)
    say(x0 + 2.5 * e, y0 + 2.5 * e, "water", BLUE, 10.5, ha="center", zorder=8)

    for k, (heat, share, name, value) in enumerate((("1.3", 1, "water", "T = 0.3"), ("0.4", 0.4, "melting", "T = 0"), ("-0.2", 0, "ice", "T below 0"))):    # 2
        yy = 3.16 - 0.66 * k
        say(centre[1] - 1.20, yy + 0.24, "heat", GREY, 9.8)
        say(centre[1] - 1.20, yy + 0.03, heat.replace("-", "\u2212"), AMBER, 12, weight="bold")
        arrow((centre[1] - 0.68, yy + 0.14), (centre[1] - 0.40, yy + 0.14), INK, lw=1.3)
        cell(centre[1] - 0.34, yy - 0.10, 0.50, share)
        say(centre[1] + 0.27, yy + 0.24, name, INK, 11, weight="bold")
        say(centre[1] + 0.27, yy + 0.03, value, GREY, 10.5)
    say(centre[1], 1.56, "(melting point 0, latent heat 1)", GREY, 9.8, ha="center")

    for x, share in ((centre[2] - 1.16, 0), (centre[2] + 0.14, 1)):                                # 3
        m = np.array([x + 0.51, 2.66])
        cell(x, 2.15, 1.02, share)
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            arrow(m + 0.10 * np.array(d), m + 0.37 * np.array(d), RED, lw=1.8, mutation_scale=10)
        say(m[0], 3.37, "water" if share else "ice", BLUE if share else GREY, 11, ha="center")
        if share:
            arrow(m + (-0.40, -0.72), m + (0.48, -0.72), BLUE, lw=2.6)
            say(m[0], 1.71, "flow", BLUE, 10.5, ha="center")

    x0, x1, up, low = centre[3] - 1.08, centre[3] + 1.08, 3.02, 2.28                               # 4: water above, ice below
    at = lambda s: x0 + s * (x1 - x0)
    ax.plot([at(0.45), at(1)], [up, up], color=BLUE, lw=5, zorder=4, solid_capstyle="butt")
    ax.plot([at(0), at(0.55)], [low, low], color=tint(SLATE, 0.6), lw=5, zorder=4, solid_capstyle="butt")
    arrow((at(0.45), up), (at(0.45), low + 0.06), BLUE, lw=2.0)
    arrow((at(0.55), low), (at(0.55), up - 0.06), SLATE, lw=2.0)
    say(at(1), up + 0.22, "water cell", BLUE, 10.8, ha="right")
    say(at(0), low - 0.22, "ice cell", SLATE, 10.8)
    say(at(0.42), (up + low) / 2, "freezes", BLUE, 10.2, ha="right")
    say(at(0.59), (up + low) / 2, "melts", SLATE, 10.2)
    ax.plot([x0, x1], [1.84, 1.84], color=INK, lw=1.2, zorder=4)
    for s, text in ((0, "0"), (0.45, "0.45"), (0.55, "0.55"), (1, "1")):
        ax.plot([at(s)] * 2, [1.79, 1.89], color=INK, lw=1.2, zorder=4)
        say(at(s) - (0.14 if s == 0.45 else -0.14 if s == 0.55 else 0), 1.69, text, GREY, 9.8, ha="center")
    say(centre[3], 1.49, "share of water", GREY, 9.8, ha="center")
    say(6.00, 0.42, "Collisions keep the heat of a cell and streaming only moves it, so no heat is lost.", GREY, 11, ha="center")


@picture(5.30)
def phase_levels():
    """Two fluids on a refined grid: small cells around the interface, one fluid in every other block (algorithms/refined_phase)."""
    band(0.15, 5.15, "Two fluids on a refined grid: both fluids only on the finest level")
    nx, ny, s, x0, y0, c, R = 5, 4, 0.98, 0.45, 0.62, np.array([2.5, 1.9]), 0.86               # blocks of level 0, inches per block, bubble
    heavy, light = np.array(tint(BLUE, 0.55)), np.array(tint(AMBER, 0.40))
    # level of every block of level 2: 2 where the interface is closer than 12 of its 16 cells, whole parents, and the 2:1 balance
    t = (np.arange(8) + 0.5) / 8
    X, Y = ((np.arange(k * 4)[:, None] + t).ravel() / 4 for k in (nx, ny))
    near = np.abs(np.hypot(X[:, None] - c[0], Y[None] - c[1]) - R) < 12 / 64
    fine = near.reshape(nx * 4, 8, ny * 4, 8).any((1, 3))
    fine = fine.reshape(nx * 2, 2, ny * 2, 2).any((1, 3)).repeat(2, 0).repeat(2, 1)
    wide = np.pad(fine, 1)
    wide = np.any([np.roll(wide, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)[1:-1, 1:-1]
    middle = wide.reshape(nx, 4, ny, 4).any((1, 3)).repeat(4, 0).repeat(4, 1)
    level = np.where(fine, 2, np.where(middle, 1, 0))
    for L in range(3):
        d = 2.0 ** -L
        for i in range(nx * 2 ** L):
            for j in range(ny * 2 ** L):
                k = 4 // 2 ** L
                if level[i * k, j * k] != L:
                    continue
                inside = np.hypot((i + 0.5) * d - c[0], (j + 0.5) * d - c[1]) < R
                ax.add_patch(Rectangle((x0 + i * d * s, y0 + j * d * s), d * s, d * s, fc=light if inside else heavy, ec="white", lw=1.0, zorder=2 if L < 2 else 4,
                                       fill=L < 2))
    xx, yy = np.linspace(0, nx, 1000), np.linspace(0, ny, 800)
    phi = 0.5 + 0.5 * np.tanh((np.hypot(xx[:, None] - c[0], yy[None] - c[1]) - R) / 0.035)
    image = phi[..., None] * heavy + (1 - phi[..., None]) * light
    show = fine.repeat(50, 0).repeat(50, 1)
    ax.imshow(np.concatenate([image, show[..., None]], -1).transpose(1, 0, 2), origin="lower", extent=(x0, x0 + nx * s, y0, y0 + ny * s), zorder=3, aspect="auto")
    edge = np.pad(fine, 1)
    for i in range(nx * 4 + 1):                                                                # the edge of the finest level
        for j in range(ny * 4 + 1):
            p = np.array([x0 + i * s / 4, y0 + j * s / 4])
            if edge[i, j + 1] != edge[i + 1, j + 1]:
                ax.plot([p[0]] * 2, [p[1], p[1] + s / 4], color=GREEN, lw=2.2, zorder=6, solid_capstyle="round")
            if edge[i + 1, j] != edge[i + 1, j + 1]:
                ax.plot([p[0], p[0] + s / 4], [p[1]] * 2, color=GREEN, lw=2.2, zorder=6, solid_capstyle="round")
    say(x0 + 0.49, y0 + ny * s - 0.49, "heavy\nfluid", INK, 11.5, weight="bold", ha="center", zorder=9)
    say(x0 + c[0] * s, y0 + 1.75 * s, "light fluid", INK, 11.5, weight="bold", ha="center", zorder=9)

    rows = ((4.28, GREEN, "Finest level: around the interface", ("\u03c6 goes from 0 (light) to 1 (heavy);", "a cell stores g for the flow and h for \u03c6")),
            (3.27, BLUE, "Every other block: one fluid", ("\u03c6 is 0 or 1 in the whole block;", "a cell stores g alone")),
            (2.26, AMBER, "The edge of a level: in one fluid", ("at least 12 fine cells beside the interface;", "levels are coupled as for one fluid")),
            (1.25, SLATE, "Every 8 steps: the amount of fluid", ("what has passed the edge is given back at the", "interface, so each fluid keeps its amount")))
    for yy, colour, title, lines in rows:
        ax.plot([5.95, 5.95], [yy - 0.62, yy + 0.16], color=colour, lw=4, zorder=4, solid_capstyle="butt")
        say(6.15, yy + 0.04, title, colour, 13, weight="bold")
        for n, line in enumerate(lines):
            say(6.15, yy - 0.24 - 0.25 * n, line, fs=12)


@picture(4.95)
def newton_step():
    """One Newton iteration seen in the space of states (algorithms/ecs)."""
    band(0.15, 4.80, "One Newton step towards a steady state")
    y, w, h = 2.30, 3.62, 3.90
    for x, colour, title, lines in ((2.12, BLUE, "1  Run from x for T steps", ("the run does not come back to x;", "from a steady state", "the gap b would be zero")),
                                    (6.00, AMBER, "2  Try small changes of x", ("each try is one more run of T steps;", "it shows how the gap changes", "in this direction")),
                                    (9.88, GREEN, "3  Take the best step", ("the change that closes the gap best,", "no longer than r; r shrinks when", "the new gap is not smaller"))):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, y + h / 2 - 0.25, title, fs=12, weight="bold", ha="center", zorder=6)
        for n, line in enumerate(lines):
            say(x, 1.12 - 0.24 * n, line, fs=10.8, ha="center")
    star, x = np.array([0.95, 0.46]), np.array([-1.05, -0.66])                                    # the steady state and the state x, in every panel

    def points(m, name="x"):
        ax.plot(*(m + star), "*", color=GREEN, ms=17, zorder=8)
        ax.plot(*(m + x), "o", color=INK, ms=8, zorder=9)
        say(*(m + x + (-0.24, -0.04)), name, INK, 13, weight="bold", ha="center")

    m = np.array([2.12, 2.62])                                                                    # 1
    points(m)
    s = np.linspace(0, 1, 80)
    end = np.array([0.20, -0.64])
    loop = np.array([x + (end - x) * v + np.array([0.10, 1.10]) * np.sin(np.pi * v) ** 1.0 * (1 - 0.25 * v) for v in s])
    ax.plot(*(m + loop).T, color=BLUE, lw=2.2, zorder=5)
    arrow(m + loop[-4], m + loop[-1], BLUE, lw=2.2)
    ax.plot(*(m + end), "o", color=BLUE, ms=8, zorder=9)
    say(*(m + end + (0.14, -0.08)), "after T steps", BLUE, 10.8)
    arrow(m + end + (-0.08, 0), m + x + (0.09, 0), RED, lw=2.0, style="<|-|>")
    say(*(m + (x + end) / 2 + (0, 0.20)), "gap b", RED, 11.5, weight="bold", ha="center")
    say(*(m + star + (0.05, 0.30)), "steady state", GREEN, 10.8, ha="center")

    m = np.array([6.00, 2.62])                                                                    # 2
    points(m)
    for k, (d, name) in enumerate((((0.80, 0.02), "Q\u2080"), ((0.02, 0.80), "Q\u2081"), ((0.57, 0.57), "Q\u2082"))):
        d = np.array(d)
        arrow(m + x, m + x + d, AMBER, lw=2.0)
        run = np.array([x + d + np.array([0.55, 0.02]) * v + np.array([0.02, 0.20]) * np.sin(np.pi * v) for v in s])
        ax.plot(*(m + run).T, color=tint(BLUE, 0.6), lw=1.6, zorder=4)
        ax.plot(*(m + run[-1]), "o", color=tint(BLUE, 0.7), ms=5, zorder=6)
        say(*(m + x + d * 0.62 + ((0.02, -0.17) if k == 0 else (-0.20, 0.02) if k == 1 else (-0.02, 0.17))), name, AMBER, 10.8, ha="center")

    m = np.array([9.88, 2.62])                                                                    # 3
    points(m)
    r = 1.42
    a = np.linspace(-0.25, 1.35, 60)
    ax.plot(*(m + x + r * np.stack([np.cos(a), np.sin(a)], 1)).T, color=GREY, lw=1.4, ls=(0, (4, 3)), zorder=4)
    b = np.radians(36)
    new = x + r * np.array([np.cos(b), np.sin(b)])
    arrow(m + x, m + new, GREEN, lw=2.6)
    ax.plot(*(m + new), "o", color=GREEN, ms=8, zorder=9)
    say(*(m + new + (0.14, -0.12)), "new x", GREEN, 11.5, weight="bold")
    say(*(m + x + (r * np.cos(1.35) - 0.02, r * np.sin(1.35) + 0.15)), "radius r", GREY, 10.8, ha="center")


@picture(5.75)
def scalar_window():
    """A window of a finite-volume scalar: many steps of the flow, one of the scalar (algorithms/weno_scalar)."""
    band(1.95, 5.60, "One window: the flow takes many steps, the scalar takes one")
    x0, e, n = 2.45, 0.70, 10                              # start of the window, width of a flow step, steps in it
    x1 = x0 + n * e
    for k in range(n + 3):
        a = 1.0 if k < n else 0.35
        ax.add_patch(FancyBboxPatch((x0 + k * e + 0.04, 4.02), e - 0.08, 0.40, zorder=3, fc=tint(BLUE, 0.16 * a), ec=tint(BLUE, a), lw=1.3, boxstyle="round,pad=0,rounding_size=0.05"))
        say(x0 + (k + 0.5) * e, 4.22, str(k % n + 1), tint(BLUE, a), 11, ha="center", zorder=5)
        if k < n:
            arrow((x0 + (k + 0.5) * e, 3.98), (x0 + (k + 0.5) * e, 3.66), GREEN, lw=1.2, mutation_scale=8)
    say(0.40, 4.22, "steps of the flow", BLUE, 11.5, weight="bold")
    ax.add_patch(Rectangle((x0 + 0.04, 3.24), n * e - 0.08, 0.40, fc=tint(GREEN, 0.16), ec=GREEN, lw=1.3, zorder=3))
    say((x0 + x1) / 2, 3.44, "the mass that crossed each face, added up over the steps", fs=11.5, ha="center", zorder=5)
    say(0.40, 3.44, "mass flux J", GREEN, 11.5, weight="bold")
    arrow((x1 - 0.5 * e, 3.20), (x1 - 0.5 * e, 2.86), AMBER, lw=1.8)
    ax.add_patch(Rectangle((x0 + 0.04, 2.42), n * e - 0.08, 0.40, fc=tint(AMBER, 0.18), ec=AMBER, lw=1.3, zorder=3))
    say((x0 + x1) / 2, 2.62, "one Runge\u2013Kutta step over the whole window, in 2 or 3 stages", fs=11.5, ha="center", zorder=5)
    say(0.40, 2.62, "step of the scalar", AMBER, 11.5, weight="bold")
    for x, text in ((x0, "density \u03c1\u2080"), (x1, "density \u03c1\u2081")):
        ax.plot([x, x], [2.30, 4.62], color=INK, lw=1.6, zorder=6)
        say(x, 4.76, text, INK, 11, ha="center")
    say(x1 + 0.12, 3.44, "next window", GREY, 11)
    m = (x0 + x1) / 2
    say(m, 4.98, "buoyancy in the flow: the scalar at the middle of the window,", RED, 10.8, ha="center")
    say(m, 4.76, "extrapolated from now and one window ago", RED, 10.8, ha="center")
    arrow((m, 4.64), (m, 4.44), RED, lw=1.8, mutation_scale=10)
    band(0.15, 1.80, "How many steps a window has: the smallest of these")
    for x, w, head, line in ((0.40, 1.45, "16", "never more"), (2.00, 4.35, "the flow: 0.5 / s", "fastest cell s = 0.05 per step: 10 steps, as above"), (6.50, 2.55, "diffusion: 1 / (4 d D)", "d = dimension"),
                             (9.20, 2.40, "the steps left", "in this call of run()")):
        ax.add_patch(FancyBboxPatch((x, 0.38), w, 0.84, zorder=1, fc="white", ec=tint(GREY, 0.7), lw=1.3, boxstyle="round,pad=0,rounding_size=0.08"))
        say(x + w / 2, 0.97, head, INK, 12, weight="bold", ha="center")
        say(x + w / 2, 0.63, line, GREY, 10.8, ha="center")


@picture(5.45)
def follow_blocks():
    """What a block gets when the grid changes during a run: copied, interpolated or averaged (algorithms/refined_follow)."""
    band(0.15, 5.30, "The blocks change during a run: what each new block gets")
    y, w, h = 2.62, 3.62, 3.92
    parts = ((SLATE, "The block stays", ("copied, bit for bit",)),
             (AMBER, "A finer block", ("each value plus its slope times", "a quarter of a coarse cell")),
             (BLUE, "A coarser block", ("the mean of the fine cells:", "four in 2D, eight in 3D")))
    field = lambda x, y: 0.48 + 0.30 * np.sin(1.3 * x - 0.4) + 0.20 * np.cos(1.7 * y)
    shade = matplotlib.colors.LinearSegmentedColormap.from_list("", [tint(BLUE, 0.08), tint(BLUE, 0.95)])

    def patch(x, y, e, n, size_=2.0):
        """n x n cells of edge e with its lower left corner at (x, y); they cover size_ coarse cells."""
        d = size_ / n
        for i in range(n):
            for j in range(n):
                ax.add_patch(Rectangle((x + i * e, y + j * e), e, e, fc=shade(np.clip(field((i + 0.5) * d, (j + 0.5) * d), 0, 1)), ec="white", lw=1.0, zorder=3))

    for k, (colour, title, lines) in enumerate(parts):
        x = 2.12 + 3.88 * k
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, 4.32, title, fs=12.5, weight="bold", ha="center")
        for n, (a, b) in enumerate([((0.28, 4), (0.28, 4)), ((0.56, 2), (0.28, 4)), ((0.28, 4), (0.56, 2))][k:k + 1]):
            patch(x - 1.42, 2.86, *a)
            patch(x + 0.30, 2.86, *b)
            arrow((x - 0.20, 3.42), (x + 0.22, 3.42), INK, lw=1.8)
        for n, line in enumerate(lines):
            say(x, 1.16 - 0.24 * n + (-0.12 if len(lines) == 1 else 0), line, fs=11.2, ha="center")

    v = np.array([0.30, 0.52, 1.02])                                                   # the values in three coarse cells along a line
    for x in (6.00, 9.88):
        for s in (-1.5, -0.5, 0.5, 1.5):
            ax.plot([x + 0.92 * s] * 2, [1.38, 2.62], color=tint(GREY, 0.35), lw=0.9, zorder=2)
        say(x - 1.62, 2.50, "along a line", GREY, 10)
    fine = np.array([0.20, 0.40, 0.44, 0.60, 0.92, 1.12])                              # two fine cells in each of them, with the same means
    for i in range(3):
        ax.plot([9.88 + 0.92 * (i - 1.5), 9.88 + 0.92 * (i - 0.5)], [1.38 + v[i]] * 2, color=BLUE, lw=2.0, zorder=4)
        ax.plot(9.88 + 0.92 * (i - 1 + np.array([-0.25, 0.25])), 1.38 + fine[2 * i:2 * i + 2], "s", color=GREY, ms=6, zorder=6)
        ax.plot(9.88 + 0.92 * (i - 1), 1.38 + v[i], "o", color=BLUE, ms=7, zorder=7)
    x = 6.00
    at = lambda s: x + 0.92 * s
    for i in range(3):
        ax.plot([at(i - 1.5), at(i - 0.5)], [1.38 + v[i]] * 2, color=tint(GREY, 0.6), lw=1.6, zorder=4)
        ax.plot(at(i - 1), 1.38 + v[i], "o", color=GREY, ms=6, zorder=6)
    slope = (v[2] - v[0]) / 2
    ax.plot([at(-0.5), at(0.5)], [1.38 + v[1] - slope / 2, 1.38 + v[1] + slope / 2], color=AMBER, lw=1.8, zorder=5)
    for s in (-0.25, 0.25):
        ax.plot(at(s), 1.38 + v[1] + s * slope, "s", color=AMBER, ms=7, zorder=7)
    say(2.12, 2.20, "its values only go to their", GREY, 10.8, ha="center")
    say(2.12, 1.96, "new place in the arrays", GREY, 10.8, ha="center")
    say(6.00, 0.40, "Moments are passed on, so density and momentum add up to the same before and after, to round-off.", GREY, 11, ha="center")


@picture(4.70)
def trt_pair():
    """TRT: a pair of opposite populations as its mean and half its difference; right: the place of a bounce-back wall (formula of section 2.4)."""
    band(0.15, 4.55, "TRT: each pair of opposite populations has two parts, and each part has its own rate")
    y0, scale = 2.62, 3.7                                # baseline of the bars, inches per unit
    pair, mean, half = (0.30, 0.18), (0.24, 0.24), (0.06, -0.06)
    for x, values, colour in ((0.85, pair, SLATE), (2.95, mean, BLUE), (5.20, half, AMBER)):
        for k, v in enumerate(values):
            xk = x + 0.55 * k
            ax.add_patch(Rectangle((xk - 0.19, y0), 0.38, scale * v, fc=tint(colour, 0.45), ec=colour, lw=1.5, zorder=5))
            say(xk, y0 + scale * v + (0.15 if v > 0 else -0.15), f"{v:.2f}".replace("-", "\N{MINUS SIGN}"), colour, 11, ha="center")
        ax.plot([x - 0.35, x + 0.90], [y0, y0], color=INK, lw=1.1, zorder=6)
        for k, d in enumerate((0.16, -0.16)):            # the two directions
            arrow((x + 0.55 * k - d, y0 - 0.70), (x + 0.55 * k + d, y0 - 0.70), INK, lw=1.6)
    say(2.18, y0 + 0.50, "=", INK, 17, ha="center")
    say(4.36, y0 + 0.50, "+", INK, 17, ha="center")
    for x, colour, lines in ((1.125, SLATE, ("the pair", "", "")),
                             (3.225, BLUE, ("the mean", "carries density and stress", "rate 1/\N{GREEK SMALL LETTER TAU}: sets the viscosity")),
                             (5.475, AMBER, ("half the difference", "carries momentum", "rate from \N{GREEK CAPITAL LETTER LAMDA}: places the wall"))):
        say(x, 1.55, lines[0], colour, 12, ha="center", weight="bold")
        say(x, 1.25, lines[1], GREY, 10.8, ha="center")
        say(x, 0.95, lines[2], colour, 10.8, ha="center")
    say(3.225, 0.45, "BGK uses the same rate for both parts.", GREY, 11, ha="center")

    a = fig.add_axes((7.65 / W, 0.92 / 4.70, 3.95 / W, 2.78 / 4.70), facecolor="white", zorder=5)
    H, tau = 16, np.linspace(0.5, 2.5, 200)
    place = lambda magic: -(np.sqrt(H ** 2 + (16 * magic - 3) / 3) - H) / 2      # cells above the half-way line, each wall
    a.axhspan(0, 0.5, color=tint(BLUE, 0.16), lw=0)
    a.axhspan(-0.5, 0, color=tint(SLATE, 0.35), lw=0)
    a.axhline(0, color=INK, lw=1.0, ls=(0, (4, 3)))
    a.plot(tau, place((tau - 0.5) ** 2), color=RED, lw=2.4)
    a.plot(tau[tau >= 0.6], place(3 / 16) + 0 * tau[tau >= 0.6], color=GREEN, lw=2.4)
    a.plot(0.5 + 3 ** 0.5 / 4, 0, "o", color=RED, ms=6, zorder=9)
    a.set(xlim=(0.5, 2.5), ylim=(-0.5, 0.5), xticks=(0.5, 1, 1.5, 2, 2.5), yticks=(-0.5, 0, 0.5),
          yticklabels=("centre of the\nfirst wall cell", "half-way", "centre of the\nlast fluid cell"))
    a.set_xlabel("relaxation time \N{GREEK SMALL LETTER TAU}", color=INK, fontsize=11.5)
    a.tick_params(colors=GREY, labelsize=10)
    for label, place_of_text in zip(a.get_yticklabels(), ("bottom", "center", "top")):
        label.set_va(place_of_text)
    for side in a.spines.values():
        side.set_color(tint(GREY, 0.7))
    a.text(2.44, 0.045, "TRT, \N{GREEK CAPITAL LETTER LAMDA} = 3/16", color=GREEN, fontsize=11.5, ha="right", va="bottom", weight="bold")
    a.text(1.78, -0.235, "BGK", color=RED, fontsize=11.5, ha="right", va="center", weight="bold")
    a.text(0.97, 0.19, "BGK is exact\nonly here", color=RED, fontsize=10.5, ha="center", va="bottom")
    a.annotate("", (0.935, 0.025), (0.95, 0.185), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.1))
    say(9.62, 3.95, "Where a channel of 16 cells feels its wall", ha="center", fs=12, weight="bold")


@picture(4.05)
def adjoint_order():
    """One time step and its discrete adjoint: the same kernels, transposed, in reverse order."""
    band(2.20, 3.90, "A time step, forward: populations")
    band(0.15, 2.05, "The adjoint step, backward: how much each population matters for the goal")
    y, z, w, h = 2.98, 1.08, 2.55, 0.86
    forward = ((3.35, "stream, walls, inlets", "P"), (7.25, "collide, force, drag", "C"))
    for (x, title, name), colour in zip(forward, (BLUE, GREEN)):
        for yk, text, letter in ((y, title, f"${name}$"), (z, "its transpose", f"${name}^{{\\mathsf{{T}}}}$")):
            ax.add_patch(FancyBboxPatch((x - w / 2, yk - h / 2), w, h, zorder=5, fc=tint(colour, 0.10), ec=colour, lw=1.7,
                                        boxstyle="round,pad=0,rounding_size=0.10"))
            ax.text(x, yk + 0.17, letter, fontsize=17, color=colour, ha="center", va="center", zorder=6, family="STIXGeneral")
            say(x, yk - 0.20, text, INK, 11.5, ha="center", zorder=6)
    left, a, b, c, d, right = 1.52, 3.35 - w / 2, 3.35 + w / 2, 7.25 - w / 2, 7.25 + w / 2, 9.45
    for p, q in ((left, a), (b, c), (d, right)):
        arrow((p + 0.05, y), (q - 0.05, y), INK, lw=1.8)
        arrow((q - 0.05, z), (p + 0.05, z), AMBER, lw=1.8)
    say(0.45, y + 0.14, "before", GREY, 11.5)
    say(0.45, y - 0.14, "the step", GREY, 11.5)
    say((b + c) / 2, y + 0.22, "$f$", INK, 15, ha="center")
    say(9.58, y + 0.14, "after the step;", GREY, 11.5)
    say(9.58, y - 0.14, "the goal $J$, such as drag", GREY, 11.5)
    say(0.45, z + 0.14, "the next", AMBER, 11.5)
    say(0.45, z - 0.14, "adjoint step", AMBER, 11.5)
    say((b + c) / 2, z + 0.22, "$\\nu$", AMBER, 16, ha="center")
    say(9.58, z + 0.14, "$\\lambda$, and in every step", AMBER, 11.5)
    say(9.58, z - 0.14, "the derivative of the goal", AMBER, 11.5)
    say(3.35, 0.38, "gradient for the values at walls and inlets", BLUE, 11, ha="center")
    say(7.25, 0.38, "gradient for the drag $\\alpha$ of every cell", GREEN, 11, ha="center")


@picture(3.95)
def les_cell():
    """The Smagorinsky model: what the grid cannot hold, and the chain from the populations to the relaxation time of the cell."""
    band(0.15, 3.80, "Smagorinsky: every cell gets its own relaxation time, in every step")
    x0, y0, e = 0.55, 0.95, 2.15
    cells(x0, y0, e, 5, SLATE)
    swirl(x0 + 0.40 * e, y0 + 0.60 * e, 0.74, BLUE)
    swirl(x0 + 0.90 * e, y0 + 0.10 * e, 0.15, RED)
    say(x0 + e / 2, y0 + e + 0.17, "larger than a cell: computed", BLUE, 11, ha="center")
    say(x0 + e / 2, y0 - 0.20, "smaller than a cell: the model", RED, 11, ha="center")
    say(x0 + e / 2, y0 - 0.43, "adds their viscosity", RED, 11, ha="center")
    y, w = 2.12, 1.86
    xs = [4.22 + k * 2.17 for k in range(4)]
    step(xs[0], y, w, BLUE, "stress", r"$\Vert\Pi\Vert$", "from the populations")
    step(xs[1], y, w, BLUE, "strain rate", r"$|S|$", "how fast it is sheared")
    step(xs[2], y, w, RED, "eddy viscosity", r"$\nu_t=(C_s\Delta)^2|S|$", "\N{GREEK CAPITAL LETTER DELTA} = one cell", ("$C_s$", "smagorinsky="))
    step(xs[3], y, w, GREEN, "relaxation time", r"$\tau\ \geq\ \tau_0$", "of this cell")
    for p, q in zip(xs, xs[1:]):
        arrow((p + w / 2 + 0.04, y), (q - w / 2 - 0.04, y), INK, lw=1.8)
    say((xs[0] + xs[3]) / 2, 0.72, "One formula per cell: no finite differences, no iteration.", GREY, 11, ha="center")
    say((xs[0] + xs[3]) / 2, 0.44, r"Example: $|S|$ = 0.01 and $C_s$ = 0.17 give $\nu_t$ = 0.00029, 1.7 times the viscosity of $\tau_0$ = 0.5005.", GREY, 11, ha="center")


@picture(4.45)
def bytes_per_update():
    """The bytes that one update of a D2Q9 cell in double precision moves, and what each feature adds (sections 3.1, 3.2 and 3.4 of gpu-guide.md)."""
    band(0.15, 4.30, "What one cell update moves through the memory (D2Q9, double precision)")
    for x, w, title, lines, colour in ((0.45, 1.75, "memory", ("9 populations", "per cell"), SLATE), (3.75, 1.55, "chip", ("collide", "and stream"), GREEN)):
        ax.add_patch(FancyBboxPatch((x, 1.55), w, 1.75, zorder=5, fc=tint(colour, 0.10), ec=colour, lw=1.7, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x + w / 2, 2.92, title, colour, 13, ha="center", weight="bold", zorder=6)
        for k, s in enumerate(lines):
            say(x + w / 2, 2.45 - 0.27 * k, s, INK, 11, ha="center", zorder=6)
    arrow((2.25, 2.80), (3.70, 2.80), BLUE, lw=2.4)
    arrow((3.70, 1.95), (2.25, 1.95), AMBER, lw=2.4)
    say(2.975, 3.02, "read 9 × 8 bytes", BLUE, 10.8, ha="center")
    say(2.975, 1.72, "write 9 × 8 bytes", AMBER, 10.8, ha="center")
    say(2.875, 1.10, "72 + 72 = 144 bytes per update", INK, 12, ha="center", weight="bold")
    say(2.875, 0.80, "fastest possible = bandwidth / bytes", GREY, 11, ha="center")

    left, scale, top = 8.25, 2.95 / 240, 3.62               # bars: left end, inches per byte, first row
    rows = (("plain flow", 144, 0), ("plain flow in single precision", 72, 0), ("TRT, MRT or an eddy viscosity", 144, 0), ("walls or a force", 144, 1),
            ("a body on springs or moving (IBM)", 144, 48), ("a scalar", 144, 80), ("a scalar with buoyancy", 144, 96))
    for k, (name, base, more) in enumerate(rows):
        y = top - 0.44 * k
        say(left - 0.15, y, name, INK, 11.2, ha="right")
        ax.add_patch(Rectangle((left, y - 0.14), scale * base, 0.28, fc=tint(BLUE, 0.55), ec=BLUE, lw=1.2, zorder=5))
        if more:
            ax.add_patch(Rectangle((left + scale * base, y - 0.14), scale * more, 0.28, fc=tint(RED, 0.55), ec=RED, lw=1.2, zorder=6))
        say(left + scale * (base + more) + 0.10, y, str(base + more), RED if more else BLUE, 11.2, weight="bold")
    say(11.60, 0.45, "RTX 2000 Ada, single precision: limit 2546, measured 2499 million updates per second", GREY, 10.8, ha="right")


@picture(4.60)
def background_gradient():
    """The full field as a fixed linear background and the departure that the solver computes (section 1.2 of source-sponge-guide.md).
    The fields are drawn from formulas, not computed."""
    band(0.15, 4.45, "A background gradient: the solver computes only the departure from it")
    e, y0 = 2.0, 1.50
    X, Y = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
    part = 0.17 * np.sin(6 * np.pi * X + 0.9 * np.sin(2 * np.pi * Y)) * (0.8 + 0.2 * np.cos(2 * np.pi * Y + 1))
    colours = matplotlib.colors.LinearSegmentedColormap.from_list("t", [BLUE, "white", RED])
    for x, field, top, title, code, note, colour in (
            (1.55, Y + part, 1, "temperature T", 'sim.scalar("T", total=True)', "warm above, cold below", INK),
            (4.10, Y, 1, "background", "background_gradient=(0, 1)", "fixed, a straight line in y", SLATE),
            (6.65, part, 0, "departure T′", 'sim.scalar("T")', "computed; can be periodic", RED)):
        box_ = (x - e / 2, x + e / 2, y0, y0 + e)
        middle, half_range = (0.5, 0.62) if top else (0.0, 0.24)
        ax.imshow(field, extent=box_, origin="lower", aspect="auto", cmap=colours, vmin=middle - half_range, vmax=middle + half_range, zorder=3)
        if top:
            ax.contour(box_[0] + e * X, y0 + e * Y, field, levels=np.arange(0.1, 1, 0.2), colors=INK, linewidths=0.7, zorder=4)
        ax.add_patch(Rectangle((box_[0], y0), e, e, fc="none", ec=INK, lw=1.2, zorder=5))
        say(x, y0 + e + 0.22, title, colour, 12.5, ha="center", weight="bold")
        say(x, 1.24, code, colour, 9.8, ha="center", **MONO)
        say(x, 0.94, note, GREY, 11, ha="center")
    say(2.825, y0 + e / 2, "=", INK, 18, ha="center")
    say(5.375, y0 + e / 2, "+", INK, 18, ha="center")

    left, right, low, high = 8.60, 11.25, 1.50, 3.50              # the profile: temperature to the right, height upwards
    say((left + right) / 2, high + 0.22, "where T′ comes from", INK, 12.5, ha="center", weight="bold")
    arrow((left, low), (left, high), GREY, lw=1.2)
    arrow((left, low), (right + 0.15, low), GREY, lw=1.2)
    say(left - 0.13, high - 0.35, "height", GREY, 10.5, ha="center", rotation=90)
    say(right + 0.10, low - 0.17, "temperature", GREY, 10.5, ha="right")
    at = lambda y: left + 0.25 + 2.15 * (y - low) / (high - low)
    ax.plot([at(low), at(high)], [low, high], color=SLATE, lw=2.2, zorder=5)
    say(at(3.30) + 0.12, 3.20, "background", SLATE, 10.5, ha="left")
    a, b = 1.95, 2.95                                            # the fluid rises from a to b
    ax.add_patch(Circle((at(a), a), 0.10, fc="white", ec=BLUE, lw=1.8, zorder=8))
    ax.add_patch(Circle((at(a), b), 0.10, fc=tint(BLUE, 0.55), ec=BLUE, lw=1.8, zorder=8))
    arrow((at(a), a + 0.13), (at(a), b - 0.13), BLUE, lw=2.0)
    arrow((at(b), b), (at(a) + 0.13, b), RED, lw=1.8)
    say((at(a) + at(b)) / 2 + 0.05, b + 0.19, "T′ < 0", RED, 11.5, ha="center", weight="bold")
    say(at(a) + 0.95, a - 0.02, "rises and keeps\nits temperature", BLUE, 10.5, ha="left", linespacing=1.3)
    say((left + right) / 2, 0.94, "Fluid that rises is colder than around it.", GREY, 11, ha="center")
    say(6.0, 0.50, r"The equation of T′ is that of T with one term more:  $-\,\mathbf{u}\cdot\mathbf{G}$,  where $\mathbf{G}$ is the gradient of the background.", INK, 12, ha="center")


@picture(4.55)
def scalar_levels():
    """A finite-volume scalar at the edge of two levels: the coarse cell gives, the fine cells take, the difference goes back
    (refluxing, section "Refined grids" of algorithms/weno_scalar.md). The amounts are an example."""
    band(0.15, 4.40, "Two levels: in the end the coarse cell has given exactly what the fine cells took")
    e, y0 = 1.30, 1.95
    for k, (x, colour, title, *lines) in enumerate((
            (0.45, SLATE, "1  The coarse level moves", "One step. What the fine cells will", "take is not known yet: it is estimated."),
            (4.25, BLUE, "2  The fine level follows", "One or more steps of its own. Each fine", "cell takes what its scheme gives."),
            (8.05, GREEN, "3  The coarse cell is corrected", "It gets back what was not taken.", "The total of the scalar stays the same."))):
        ax.add_patch(FancyBboxPatch((x, 0.40), 3.50, 3.45, zorder=1, fc=tint(colour, 0.06), ec=colour, lw=1.6, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x + 1.75, 3.58, title, INK, 12.5, ha="center", weight="bold")
        a = x + 0.40
        ax.add_patch(Rectangle((a, y0), e, e, fc=tint(SLATE, 0.28 if k != 1 else 0.14), ec=INK, lw=1.2, zorder=3))
        for i in range(2):
            for j in range(2):
                ax.add_patch(Rectangle((a + e + 0.70 * i * 0.93, y0 + e / 2 * j), e / 2, e / 2, fc=tint(BLUE, 0.28 if k == 1 else 0.12), ec=INK, lw=1.0, zorder=3))
        ax.plot([a + e, a + e], [y0 - 0.10, y0 + e + 0.10], color=INK, lw=2.6, zorder=6)
        if k == 0:
            arrow((a + 0.62, y0 + e / 2), (a + e + 0.62, y0 + e / 2), SLATE, lw=5, mutation_scale=22)
            say(a + 0.36, y0 + e / 2, "10", SLATE, 15, ha="center", weight="bold", zorder=8)
        elif k == 1:
            for j, n in enumerate(("2 + 3", "3 + 1")):
                arrow((a + e - 0.30, y0 + e / 4 + e / 2 * j), (a + e + 0.24, y0 + e / 4 + e / 2 * j), BLUE, lw=2.6, mutation_scale=15)
                say(a + e - 0.68, y0 + e / 4 + e / 2 * j, n, BLUE, 12.5, ha="center", weight="bold", zorder=8)
        else:
            arrow((a + e + 0.42, y0 + e / 2), (a + e - 0.34, y0 + e / 2), GREEN, lw=3, mutation_scale=17)
            say(a + e - 0.66, y0 + e / 2, "+ 1", GREEN, 15, ha="center", weight="bold", zorder=8)
        say(x + 1.75, 1.60, ("gives 10", "take 2 + 3 + 3 + 1 = 9", "10 − 9 = 1 comes back")[k], colour, 12.5, ha="center", weight="bold")
        say(x + 1.75, 1.13, lines[0], GREY, 11, ha="center")
        say(x + 1.75, 0.83, lines[1], GREY, 11, ha="center")
    arrow((3.98, 2.60), (4.22, 2.60), INK, lw=1.8)
    arrow((7.78, 2.60), (8.02, 2.60), INK, lw=1.8)


@picture(4.55)
def wind_and_waves():
    """The Stokes drift of surface waves, the flat surface that stands for them, and the rolls that wind and waves make together
    (section 8 of source-sponge-guide.md). A sketch, not a computed flow."""
    band(0.15, 4.40, "Wind and waves on a flat surface")
    w, low, top = 3.55, 1.45, 3.05                               # a panel, the bottom and the surface of the water
    for x, colour, title, *lines in (
            (0.40, BLUE, "1  Waves carry water along", "A parcel of water circles, but the circle", "does not close: it drifts with the waves."),
            (4.22, GREEN, "2  What the solver gets", "The surface stays flat. The waves are", "there only through their drift."),
            (8.05, AMBER, "3  Wind and waves make rolls", "Langmuir cells, seen along the wind.", "Water sinks below the lines of foam.")):
        ax.add_patch(FancyBboxPatch((x, 0.40), w, 3.45, zorder=1, fc=tint(colour, 0.05), ec=colour, lw=1.6, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x + w / 2, 3.60, title, INK, 12.5, ha="center", weight="bold")
        say(x + w / 2, 1.05, lines[0], GREY, 10.8, ha="center")
        say(x + w / 2, 0.76, lines[1], GREY, 10.8, ha="center")
    k, a = 1.15, 0.20                                            # the wave number per inch and the height of the waves
    drift = lambda d: np.exp(-2 * k * d)                         # the drift at the depth d, 1 at the surface

    x0, x1 = 0.60, 3.75                                          # 1: the waves and three parcels of water
    s = np.linspace(x0, x1, 300)
    surface = top - 0.10 + a * 0.75 * np.cos(2 * np.pi * (s - x0) / 1.05)
    ax.fill_between(s, low, surface, color=tint(BLUE, 0.16), lw=0, zorder=2)
    ax.plot(s, surface, color=BLUE, lw=1.8, zorder=4)
    for d in (0.46, 0.90, 1.32):
        angle = np.linspace(0, 6 * np.pi, 400)
        r, go = 1.05 * a * np.exp(-k * (d - 0.46)), 0.48 * drift(d - 0.46)
        px = 0.98 + go * angle / (2 * np.pi) + r * np.sin(angle)
        py = top - 0.10 - d + r * np.cos(angle)
        ax.plot(px, py, color=INK, lw=1.3, zorder=5)
        ax.plot(px[0], py[0], "o", color=INK, ms=4, zorder=6)
        arrow((2.75, top - 0.10 - d), (2.75 + 0.95 * drift(d - 0.46) + 0.06, top - 0.10 - d), BLUE, lw=2.2)
    say(3.02, top - 0.10 - 0.69, "drift", BLUE, 11, ha="left", weight="bold")

    x0, x1 = 4.42, 7.57                                          # 2: a box of water with the wind and the drift
    ax.add_patch(Rectangle((x0, low), x1 - x0, top - low, fc=tint(BLUE, 0.16), ec="none", zorder=2))
    ax.plot([x0, x1], [top, top], color=BLUE, lw=2.2, zorder=4)
    for i in range(4):
        arrow((x0 + 0.12 + 0.42 * i, top + 0.14), (x0 + 0.46 + 0.42 * i, top + 0.14), GREEN, lw=2.0)
    say(x1, top + 0.16, "wind:  stress=", GREEN, 10.3, ha="right", **MONO)
    z = np.linspace(0, top - low, 100)
    ax.plot([x0 + 0.35] * 2, [low, top], color=GREY, lw=1.0, zorder=4)
    ax.plot(x0 + 0.35 + 1.15 * drift(z), top - z, color=BLUE, lw=2.0, zorder=5)
    for d in (0.02, 0.22, 0.45, 0.72, 1.05):
        arrow((x0 + 0.35, top - d), (x0 + 0.35 + 1.15 * drift(d), top - d), BLUE, lw=1.3)
    say(x0 + 1.15, low + 0.62, r"$u_s(z)$", BLUE, 15, ha="left")
    say(x1 - 0.08, low + 0.25, "set_stokes_drift()", BLUE, 10.3, ha="right", **MONO)

    x0, x1 = 8.25, 11.40                                         # 3: four rolls, the wind towards the reader
    ax.add_patch(Rectangle((x0, low), x1 - x0, top - low, fc=tint(BLUE, 0.16), ec="none", zorder=2))
    ax.plot([x0, x1], [top, top], color=BLUE, lw=2.2, zorder=4)
    e, mid, high = (x1 - x0) / 4, (low + top) / 2, (top - low) / 2
    t = np.linspace(0.12 * np.pi, 1.90 * np.pi, 200)
    for i in range(4):
        turn = 1 if i % 2 == 0 else -1                           # neighbours turn against each other
        cx = x0 + e * (i + 0.5)
        for f in (0.42, 0.82):
            px, py = cx + turn * f * e / 2 * np.sin(t), mid + f * high * np.cos(t)
            ax.plot(px, py, color=AMBER, lw=1.7, zorder=5)
            arrow((px[-2], py[-2]), (px[-1], py[-1]), AMBER, lw=1.7)
    for i in (1, 3):
        ax.add_patch(Rectangle((x0 + e * i - 0.10, top - 0.03), 0.20, 0.08, fc="white", ec=INK, lw=0.9, zorder=8))
        arrow((x0 + e * i, top - 0.10), (x0 + e * i, low + 0.28), INK, lw=1.5)
    say(x0 + e, top + 0.20, "foam", INK, 10.5, ha="center")
    say(x0 + 3 * e, top + 0.20, "foam", INK, 10.5, ha="center")


@picture(3.85)
def outlet_pulse():
    """A weak pulse of pressure before and after it meets an outlet (section 1.1 of boundaries/outflow-guide.md).
    The curves are computed: outlet_pulse_run.py."""
    band(0.15, 3.70, "A pulse of pressure meets an outlet")
    with open(HERE / "outlet_pulse.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    w, high = 5.20, 0.62                                         # a strip, and the height of the pulse at the start
    for x0, colour, kind, title, after in (
            (0.50, RED, "pressure", "Pressure outlet", "after:  62 % of it comes back, upside down"),
            (6.30, GREEN, "outflow", "Convective outflow", "after:  18 % of it comes back, then a low tail")):
        code_after(x0, 3.07, title, f'"{kind}"', colour)
        for step_, zero, text, c in (("150", 2.00, "before:  the pulse runs to the outlet", BLUE), ("650", 1.12, after, colour)):
            line = [(float(r["x"]), float(r[kind])) for r in rows if r["step"] == step_]
            x, p = np.array(line).T
            x = x0 + (x - 360) / (599 - 360) * w
            up = step_ == "150"
            ax.add_patch(Rectangle((x0, zero - (0.14 if up else 0.52)), w, 1.02 if up else 0.94, fc="white", ec="none", zorder=1))
            ax.plot([x0, x0 + w], [zero, zero], color=GREY, lw=1.0, zorder=3)
            ax.fill_between(x, zero, zero + high * p, color=tint(c, 0.25), lw=0, zorder=2)
            ax.plot(x, zero + high * p, color=c, lw=2.2, zorder=4)
            say(x0 + 0.08, zero + (0.70 if up else 0.27), text, c, 11.3, weight="bold")
            peak = np.argmax(np.abs(p))
            if up:
                arrow((x[peak] + 0.35, zero + 0.30), (x[peak] + 1.15, zero + 0.30), c, lw=2.4)
            else:
                arrow((x[peak] + 1.45, zero - 0.32), (x[peak] + 0.65, zero - 0.32), c, lw=2.4)
        ax.plot([x0 + w] * 2, [0.56, 2.90], color=INK, lw=4, zorder=5, solid_capstyle="butt")
        say(x0 + w, 3.04, "outlet", INK, 11, ha="center")


@picture(4.05)
def hrr_rebuild():
    """HRR: the part of the populations outside the equilibrium is split into the stress and the rest; the rest is dropped and the part rebuilt
    from the stress (section 6 of collision-guide.md). The bars are computed for one set of nine numbers."""
    band(0.15, 3.90, "HRR: in every step, keep the stress and drop the rest")
    c, weight, _, _ = nine_numbers()
    x, y = c.T
    hxx, hyy, hxy, hxxy, hxyy = x * x - 1 / 3, y * y - 1 / 3, x * y, (x * x - 1 / 3) * y, (y * y - 1 / 3) * x
    axx, ayy, axy, u = -0.55, 0.35, 0.50, 0.1                    # a stress, and the velocity (0.1, 0)
    stress = 4.5 * weight * (axx * hxx + ayy * hyy + 2 * axy * hxy)
    rest = weight * (2.6 * hxxy - 3.4 * hxyy + 3.0 * hxx * hyy)   # changes neither mass nor momentum nor stress
    third = 13.5 * weight * (hxxy * 2 * u * axy + hxyy * u * ayy)  # the third-order terms follow from stress and velocity
    w, y0, h = 2.42, 1.62, 1.42
    for x0, colour, values, title, line, sign in (
            (0.45, SLATE, stress + rest, "after streaming", r"$f_i - f_i^{eq}$,  nine numbers", "="),
            (3.33, BLUE, stress, "the stress", "three numbers:  keep", "+"),
            (6.21, RED, rest, "the rest", "three numbers:  drop", r"$\rightarrow$"),
            (9.09, GREEN, stress + third, "rebuilt", "from the stress alone", "")):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, zorder=1, fc=tint(colour, 0.06), ec=colour, lw=1.6, boxstyle="round,pad=0,rounding_size=0.08"))
        say(x0 + w / 2, y0 + h + 0.24, title, INK, 12.5, ha="center", weight="bold")
        say(x0 + w / 2, y0 - 0.25, line, colour, 11.5, ha="center", weight="bold" if "three" in line else None)
        zero = y0 + 0.52 * h
        ax.plot([x0 + 0.12, x0 + w - 0.12], [zero, zero], color=GREY, lw=1.0, zorder=3)
        for i, v in enumerate(values):
            ax.add_patch(Rectangle((x0 + 0.17 + 0.235 * i, zero), 0.18, 1.5 * v, fc=colour, ec="none", zorder=4, alpha=0.85))
        say(x0 + w + 0.23, y0 + h / 2, sign, INK, 20, ha="center")
    ax.plot([6.21 + 0.10, 6.21 + w - 0.10], [y0 + 0.08, y0 + h - 0.08], color=RED, lw=3, zorder=6, alpha=0.75)
    ax.plot([6.21 + 0.10, 6.21 + w - 0.10], [y0 + h - 0.08, y0 + 0.08], color=RED, lw=3, zorder=6, alpha=0.75)
    t = say(0.50, 0.78, "stress  =", INK, 12, weight="bold")
    xk = 0.50 + size(t)[0] + 0.14
    for text, colour, fs in ((r"$\sigma$", AMBER, 16), ("\N{MULTIPLICATION SIGN} from the populations", BLUE, 12), ("+", INK, 13),
                             (r"$(1-\sigma)$", AMBER, 15), ("\N{MULTIPLICATION SIGN} from the velocities of the neighbours", GREEN, 12)):
        t = say(xk, 0.78, text, colour, fs)
        xk += size(t)[0] + 0.12
    code_after(xk + 0.10, 0.78, "", "hrr_sigma=", AMBER)
    say(0.50, 0.42, "The rest carries no flow. It is what lets a run blow up when the relaxation time is close to ½.", GREY, 11)


@picture(4.00)
def interface_balance():
    """Why the layer between two fluids keeps its width: the two fluxes of the phase field, alone and together (section 2.2 of
    multiphase-guide.md). The curves are solutions of equation (2.2) in one dimension, with the width and W^2/M as units."""
    band(0.15, 3.85, "Why the interface keeps its width")
    e = 0.01
    at = np.arange(-3 + e / 2, 3, e)                             # the distance from the middle of the layer

    def later(spread, sharpen, times=(0.05, 0.25)):
        phi, now, lines = 0.5 + 0.5 * np.tanh(2 * at), 0, []
        for time in times:
            for _ in range(round((time - now) / (0.2 * e * e))):
                f = 4 * phi * (1 - phi)
                flux = -spread * np.diff(phi) / e + sharpen * np.minimum(f[1:], f[:-1])
                phi[1:-1] -= 0.2 * e * np.diff(flux)
            now = time
            lines.append(phi.copy())
        return lines

    w, h, y0 = 2.95, 1.45, 1.18
    for x0, colour, title, formula, text, spread, sharpen, sign in (
            (0.45, RED, "Diffusion spreads it", r"$-M\,\nabla\phi$", "the flux of diffusion", 1, 0, "+"),
            (4.53, BLUE, "A second flux pulls it together", r"$+M\,\frac{4\phi(1-\phi)}{W}\,\mathbf{n}$", "strongest in the middle", 0, 1, "="),
            (8.61, GREEN, "Both: it keeps the width W", r"$0$", "they cancel in every point", 1, 1, "")):
        say(x0 + w / 2, y0 + h + 0.50, title, INK, 12.3, ha="center", weight="bold")
        ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec="none", zorder=1))
        sx, sy = (lambda d: x0 + w * (d + 1.6) / 3.2), (lambda p: y0 + 0.12 + (h - 0.24) * p)
        show = np.abs(at) < 1.6
        ax.plot(sx(at[show]), sy(0.5 + 0.5 * np.tanh(2 * at[show])), color=GREY, lw=1.6, ls=(0, (4, 3)), zorder=5)
        for phi, a in zip(later(spread, sharpen), (0.45, 1)):
            ax.plot(sx(at[show]), sy(phi[show]), color=colour, lw=2.4, alpha=a, zorder=4)
        for s in (-1, 1):                                        # the layer gets wider, thinner, or stays
            ends = {(1, 0): (0.55, 1.05), (0, 1): (1.05, 0.55)}.get((spread, sharpen))
            if ends:
                arrow((sx(s * ends[0]), y0 + h + 0.18), (sx(s * ends[1]), y0 + h + 0.18), colour, lw=2.2)
        if spread and sharpen:
            length(sx(-0.5), sx(0.5), y0 + h + 0.12, "", colour)
            say(sx(0.62), y0 + h + 0.14, "W", colour, 12, weight="bold")
        say(x0 + w / 2, 0.80, formula, colour, 17, ha="center")
        say(x0 + w / 2, 0.42, text, GREY, 11, ha="center")
        say(x0 + w + 0.56, y0 + h / 2, sign, INK, 22, ha="center")
    say(0.53, y0 + 0.42, r"$\phi=0$", GREY, 12)
    say(0.45 + w - 0.08, y0 + h - 0.42, r"$\phi=1$", GREY, 12, ha="right")


@picture(4.95)
def molecules_to_nine():
    """From kinetic theory to the lattice (section 1 of lbm-guide.md): the molecules of one spot, how many have which velocity (the
    Maxwellian with c_s^2 = 1/3), and the nine velocities of D2Q9 with the equilibrium of the same density and velocity."""
    band(0.15, 4.80, "From many molecules to nine numbers")
    u, cs2, e, y0 = np.array([0.22, 0.12]), 1 / 3, 2.45, 1.38
    rng = np.random.default_rng(4)
    xi = u + np.sqrt(cs2) * rng.standard_normal((64, 2))         # a velocity for each molecule drawn
    c = np.array([(a, b) for b in (-1, 0, 1) for a in (-1, 0, 1)])
    w = np.array([{0: 4 / 9, 1: 1 / 9, 2: 1 / 36}[int(abs(a) + abs(b))] for a, b in c])
    f = w * (1 + 3 * c @ u + 4.5 * (c @ u) ** 2 - 1.5 * u @ u)   # equilibrium with density 1
    assert abs(f.sum() - 1) < 1e-12 and np.allclose(f @ c, u)
    left = (0.62, 4.78, 8.94)
    for x0, title in zip(left, ("1  The molecules of one spot", "2  How many have which velocity", "3  Nine velocities are enough")):
        say(x0 + e / 2, y0 + e + 0.24, title, INK, 12.3, ha="center", weight="bold")
        ax.add_patch(Rectangle((x0, y0), e, e, fc="white", ec="none", zorder=1))

    # 1: places and velocities
    at = np.array([(a, b) for b in range(8) for a in range(8)]) + 0.2 + 0.6 * rng.random((64, 2))
    at = np.array([left[0], y0]) + 0.10 + (e - 0.20) * at / 8
    for p, v in zip(at, xi):
        q = p + 0.17 * v
        if left[0] < q[0] < left[0] + e and y0 < q[1] < y0 + e:
            ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=4)
    ax.scatter(*at.T, s=15, color=BLUE, zorder=5, lw=0)

    # 2 and 3: the plane of velocities, from -1.75 to 1.75
    r = 1.75
    g = np.linspace(-r, r, 240)
    X, Y = np.meshgrid(g, g)
    fM = np.exp(-((X - u[0]) ** 2 + (Y - u[1]) ** 2) / (2 * cs2)) / (2 * np.pi * cs2)
    for x0, strong in ((left[1], 0.75), (left[2], 0.22)):
        place = lambda v, x0=x0: (x0 + e * (v[0] + r) / (2 * r), y0 + e * (v[1] + r) / (2 * r))
        shade = np.ones(fM.shape + (4,))
        shade[..., :3] = [int(BLUE[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        shade[..., 3] = strong * fM / fM.max()
        ax.imshow(shade, extent=(x0, x0 + e, y0, y0 + e), origin="lower", zorder=2, aspect="auto", interpolation="bilinear")
        for a, b in (((-r, 0), (r, 0)), ((0, -r), (0, r))):
            ax.plot(*zip(place(a), place(b)), color=GREY, lw=0.8, alpha=0.6, zorder=3)
        say(x0 + e - 0.05, place((0, 0))[1] - 0.13, r"$\xi_x$", GREY, 11.5, ha="right")
        say(place((0, 0))[0] - 0.08, y0 + e - 0.16, r"$\xi_y$", GREY, 11.5, ha="right")
        if strong > 0.5:
            inside = np.abs(xi).max(1) < r
            ax.scatter(*zip(*[place(v) for v in xi[inside]]), s=7, color=SLATE, zorder=4, lw=0)
            arrow(place((0, 0)), place(u), RED, lw=2.2)
            say(place(u)[0] + 0.06, place(u)[1] + 0.10, r"$\mathbf{u}$", RED, 14)
        else:
            for v, n in zip(c, f):
                ax.scatter(*place(v), s=2300 * n, color=GREEN, zorder=5, lw=0, alpha=0.9)
                say(place(v)[0], place(v)[1] - (0.13 + 0.215 * np.sqrt(n / 0.44)), f"{n:.3f}", INK, 9.5, ha="center",
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6))
    for x0, text in ((left[0], "count the\nvelocities"), (left[1], "keep nine\nof them")):
        arrow((x0 + e + 0.35, y0 + e / 2), (x0 + e + 1.36, y0 + e / 2), INK, lw=2)
        for k, line in enumerate(text.split("\n")):
            say(x0 + e + 0.855, y0 + e / 2 + 0.44 - 0.23 * k, line, GREY, 10.5, ha="center")
    say(left[0] + e / 2, 1.02, "every molecule has its own", INK, 11.5, ha="center")
    say(left[0] + e / 2, 0.72, r"velocity $\xi$", INK, 11.5, ha="center")
    say(left[1] + e / 2, 1.02, r"$\rho=\int\;f\,d\xi \qquad \rho\mathbf{u}=\int\;\xi f\,d\xi$", INK, 13, ha="center")
    say(left[1] + e / 2, 0.64, r"the cloud $f$ lies around the velocity $\mathbf{u}$ of the fluid", GREY, 10.5, ha="center")
    say(left[2] + e / 2, 1.02, r"$\rho=\sum_i\;f_i \qquad \rho\mathbf{u}=\sum_i\;\mathbf{c}_i f_i$", INK, 13, ha="center")
    say(left[2] + e / 2, 0.64, "the same density and momentum, exactly", GREY, 10.5, ha="center")
    say(6.0, 0.34, r"The speed $\mathbf{u}$ is drawn larger than in a real run.", GREY, 10, ha="center")


@picture(4.75)
def adjoint_cost():
    """Why adjoints (section 1 of adjoint-guide.md): one result J and a parameter in every cell. The shades are exact for a channel:
    the flow rate falls with the drag of a cell like the square of the velocity there."""
    band(0.15, 4.60, "How does one result J change with a parameter in every cell?")
    nx, ny = 7, 5
    u = lambda j: 4 * (j + 0.5) / ny * (1 - (j + 0.5) / ny)

    def channel(x0, y0, e, shown=(), changed=None):
        """Cells between two walls. shown: cells whose number is known; changed: the cell with more drag."""
        for i in range(nx):
            for j in range(ny):
                ax.add_patch(Rectangle((x0 + i * e, y0 + j * e), e, e, fc="white", ec="#c9d2dc", lw=0.6, zorder=2))
                if (i, j) in shown:
                    ax.add_patch(Rectangle((x0 + i * e, y0 + j * e), e, e, fc=GREEN, ec="#c9d2dc", lw=0.6, alpha=0.95 * u(j) ** 2, zorder=3))
                if (i, j) == changed:
                    ax.add_patch(Rectangle((x0 + i * e, y0 + j * e), e, e, fc=RED, ec=RED, lw=0.6, zorder=3))
        for y in (y0, y0 + ny * e):
            ax.plot((x0, x0 + nx * e), (y, y), color=INK, lw=2.2, zorder=4)

    say(3.15, 3.90, "Finite differences: change one cell, run again", RED, 12.3, ha="center", weight="bold")
    e = 0.165
    for x0, name, cell in ((0.45, "run 1", (0, 4)), (1.79, "run 2", (0, 3)), (3.13, "run 3", (0, 2)), (4.70, "run P", (6, 0))):
        say(x0 + nx * e / 2, 3.53, name, INK, 11, ha="center")
        channel(x0, 2.52, e, changed=cell)
        arrow((x0 + nx * e / 2, 2.44), (x0 + nx * e / 2, 2.12), RED, lw=1.8)
        channel(x0, 1.22, e, shown=[cell])
    for y in (2.52 + ny * e / 2, 1.22 + ny * e / 2):
        say(4.49, y, "…", INK, 15, ha="center")
    say(3.15, 0.84, "P + 1 runs, one number from each", RED, 12, ha="center", weight="bold")

    say(9.02, 3.90, "Adjoint: one run forward, one run backward", GREEN, 12.3, ha="center", weight="bold")
    e, y0 = 0.27, 1.72
    for x0, name in ((6.50, "the flow"), (9.65, "the numbers of all cells")):
        say(x0 + nx * e / 2, y0 + ny * e + 0.22, name, INK, 11, ha="center")
    channel(6.50, y0, e)
    for j in range(ny):
        arrow((6.62, y0 + (j + 0.5) * e), (6.62 + 1.55 * u(j), y0 + (j + 0.5) * e), BLUE, lw=1.8)
    channel(9.65, y0, e, shown=[(i, j) for i in range(nx) for j in range(ny)])
    yc = y0 + ny * e / 2
    ax.add_patch(Circle((9.02, yc), 0.19, fc="white", ec=INK, lw=1.8, zorder=4))
    say(9.02, yc, r"$J$", INK, 14, ha="center", zorder=6)
    arrow((8.44, yc), (8.79, yc), BLUE, lw=2.2)
    arrow((9.25, yc), (9.60, yc), GREEN, lw=2.2)
    say(9.02, 0.84, "the work of 2 to 3 runs, whatever P is", GREEN, 12, ha="center", weight="bold")
    say(6.0, 0.42, "One parameter in each of 256 x 256 x 256 cells: 16 777 217 runs against 2 to 3.", GREY, 11, ha="center")


@picture(5.35)
def state_space():
    """States as points: a run in the model of convection by Lorenz (1963), and the three kinds of exact coherent
    structures (section 1 of ecs-guide.md)."""
    def rate(v):
        x, y, z = v                                      # Lorenz's model with his numbers 10, 28 and 8/3
        return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

    def run(v, time, n):
        """n steps of the classical Runge-Kutta method."""
        h, states = time / n, [np.array(v)]
        for _ in range(n):
            v = states[-1]
            a = rate(v)
            b = rate(v + h / 2 * a)
            c = rate(v + h / 2 * b)
            states.append(v + h / 6 * (a + 2 * b + 2 * c + rate(v + h * c)))
        return np.array(states)

    def place(states):
        return 3.60 + 0.140 * states[..., 0], 1.10 + 0.0735 * states[..., 2]

    band(0.15, 5.20, "A state of the flow is a point, a run is a line")
    path = run((-5.8194591989, 0.7249185723, 31.5768262120), 7.0, 1400)[60:]
    x, z = place(path)
    ax.plot(x, z, color=BLUE, lw=1.0, alpha=0.75, zorder=3)
    ax.plot(x[::10], z[::10], "o", color=BLUE, ms=2.6, zorder=4)                    # one dot every 0.05 time units
    for n in (150, 192, 226):
        arrow((x[n - 1], z[n - 1]), (x[n], z[n]), BLUE, lw=1.4, mutation_scale=14)
    orbit = run((-13.763610681833, -19.578751942154, 27.0), 1.558652210882, 400)    # found with Newton's method
    u, w = place(orbit)
    ax.plot(u, w, color=AMBER, lw=2.6, zorder=5)
    arrow((u[30], w[30]), (u[31], w[31]), AMBER, lw=2.0, mutation_scale=18)
    for state in ((0, 0, 0), (72 ** 0.5, 72 ** 0.5, 27), (-72 ** 0.5, -72 ** 0.5, 27)):
        ax.plot(*place(np.array(state)), "*", color=GREEN, ms=17, zorder=8)
    say(3.82, 1.08, "at rest", GREEN, 11.5, weight="bold")
    say(2.68, 2.68, "rolls that turn\none way", GREEN, 10.8, weight="bold", ha="center")
    say(5.72, 1.98, "rolls that turn\nthe other way", GREEN, 10.8, weight="bold")
    ax.plot((5.95, 4.90), (2.20, 3.00), color=GREEN, lw=1.2, zorder=7)
    say(4.66, 4.42, "a periodic orbit", AMBER, 11.5, weight="bold")
    say(1.95, 4.42, "a run", BLUE, 11.5, weight="bold")
    say(1.55, 1.32, "dots at equal times:\nclose dots = slow", BLUE, 10.8, ha="center")
    arrow((0.45, 0.62), (1.55, 0.62), GREY, lw=1.3)
    arrow((0.45, 0.62), (0.45, 1.72), GREY, lw=1.3)
    say(1.63, 0.62, "how fast the rolls turn, and which way", GREY, 10.5)
    say(0.45, 3.02, "change of the mean temperature", GREY, 10.5, rotation=90, ha="center")

    s = np.linspace(0, 1, 90)
    for k, (colour, title, line, formula) in enumerate((
            (GREEN, "Steady state", "the run stays at its point", r"$\mathbf{q}(t)=\mathbf{q}^{*}$"),
            (AMBER, "Periodic orbit", "the run closes after a time T", r"$\mathbf{q}(t+T)=\mathbf{q}(t)$"),
            (SLATE, "Travelling wave", "the same shape, moved by c t", r"$\mathbf{q}(x,t)=\mathbf{q}^{*}(x-c\,t)$"))):
        y = 4.02 - 1.43 * k
        ax.add_patch(FancyBboxPatch((7.62, y - 0.64), 4.08, 1.28, zorder=1, fc=tint(colour, 0.08), ec=colour, lw=1.8, boxstyle="round,pad=0,rounding_size=0.10"))
        say(9.02, y + 0.38, title, fs=12.5, weight="bold")
        say(9.02, y + 0.07, line, fs=10.8)
        say(9.02, y - 0.31, formula, fs=16)
        if k == 0:
            ax.plot(8.30, y, "*", color=colour, ms=21, zorder=6)
        elif k == 1:
            a = 2 * np.pi * s
            loop = np.array([8.30 + 0.44 * np.cos(a) + 0.07 * np.cos(2 * a), y + 0.36 * np.sin(a) - 0.06 * np.sin(2 * a)])
            ax.plot(*loop, color=colour, lw=2.4, zorder=6)
            arrow(loop[:, 10], loop[:, 11], colour, lw=2.0, mutation_scale=18)
        else:
            for shift, shade, lw in ((0.0, tint(colour, 0.45), 1.8), (0.19, colour, 2.4)):
                ax.plot(7.78 + 1.02 * s, y - 0.10 + 0.20 * np.sin(2 * np.pi * (1.02 * s - shift) / 0.68), color=shade, lw=lw, zorder=6)
            arrow((7.95, y + 0.22), (8.14, y + 0.22), colour, lw=1.6, mutation_scale=9)
            say(8.045, y + 0.39, "c t", colour, 10.8, ha="center")


@picture(6.85)
def steps_of_map():
    """How many steps T one run of the flow map takes (sections 2.3 and 2.4 of ecs-guide.md): what is left of six small
    changes after T steps, and why T is odd."""
    band(2.95, 6.70, "How many steps: what is left of a small change of the state after T steps")
    unit = 0.2 / 511                                     # one step in units of H^2/kappa: 511 steps are 0.2 (section 2.3)
    rates = [1.4353, *(-(np.pi * n) ** 2 for n in range(1, 6))]                     # the roll at Ra 1900 (section 4.7), and heat between two walls
    for k, (colour, steps, title, lines) in enumerate((
            (RED, 5, "T = 5: too few", ("hardly anything has changed: one run", "says little, so many runs are needed")),
            (GREEN, 511, "T = 511: a good choice", ("most changes are gone: the solver", "has only a few left to work on")),
            (RED, 5111, "T = 5111: too many", ("the growing one is 18 times as large,", "and each run costs ten times as much")))):
        x = 2.10 + 3.90 * k
        ax.add_patch(FancyBboxPatch((x - 1.80, 3.10), 3.60, 3.05, zorder=1, fc="white", ec=colour, lw=1.8, boxstyle="round,pad=0,rounding_size=0.10"))
        say(x, 5.93, title, colour, 12.5, weight="bold", ha="center", zorder=6)
        ax.plot((x - 1.50, x + 1.50), (5.00, 5.00), color=GREY, lw=1.2, ls=(0, (4, 3)), zorder=4)
        for n, rate in enumerate(rates):
            left = np.exp(rate * steps * unit)
            shown = min(left, 1.55)
            ax.add_patch(Rectangle((x - 1.41 + 0.49 * n, 4.02), 0.37, max(0.98 * shown, 0.015), zorder=5, fc=AMBER if n == 0 else BLUE, ec="none"))
            say(x - 1.225 + 0.49 * n, 3.90, "roll" if n == 0 else f"{n}", AMBER if n == 0 else BLUE, 10, ha="center")
            if left > 1.55:
                arrow((x - 1.225, 5.30), (x - 1.225, 5.72), AMBER, lw=2.4)
        for n, line in enumerate(lines):
            say(x, 3.58 - 0.24 * n, line, fs=10.3, ha="center")
    say(1.92, 5.13, "as large as at the start", GREY, 9.5)

    band(0.15, 2.80, "Why an odd number: some patterns of the grid turn round at every step and never fade")
    for n in range(6):
        x, y = 0.60 + 1.86 * n, 1.38
        for c in range(6):
            right = (c + n) % 2 == 0
            for r in range(3):
                ax.add_patch(Rectangle((x + 0.25 * c, y + 0.25 * r), 0.25, 0.25, zorder=3, fc=tint(BLUE if right else AMBER, 0.30), ec="white", lw=0.8))
                a, b = x + 0.25 * c + 0.05, x + 0.25 * c + 0.20
                arrow((a, y + 0.125 + 0.25 * r) if right else (b, y + 0.125 + 0.25 * r), (b, y + 0.125 + 0.25 * r) if right else (a, y + 0.125 + 0.25 * r),
                      BLUE if right else AMBER, lw=1.2, mutation_scale=8)
        say(x + 0.75, 2.27, "start" if n == 0 else f"step {n}", GREY, 10.5, ha="center")
    for end, y, colour, text in ((4, 0.98, RED, "4 steps: the same pattern, so it would pass as a steady state"),
                                 (5, 0.56, GREEN, "5 steps: turned round, so Newton's method removes it")):
        x0, x1 = 1.35, 1.35 + 1.86 * end
        ax.plot((x0 + (0.10 if end == 5 else 0), x0 + (0.10 if end == 5 else 0)), (1.32, y), color=colour, lw=1.4, zorder=4)
        arrow((x0 + (0.10 if end == 5 else 0), y), (x1, y), colour, lw=1.6)
        ax.plot((x1, x1), (y, 1.32), color=colour, lw=1.4, zorder=4)
        say((x0 + x1) / 2, y, text, colour, 11.5, weight="bold", ha="center", zorder=9, bbox=dict(fc=PANEL, ec="none", pad=2.5))


@picture(5.35)
def layer_viscosity():
    """The dynamic viscosity across the interface, and why it is the one that is interpolated (two-phase guide)."""
    band(0.15, 5.20, "Across the interface the dynamic viscosity stays between those of the two fluids")
    rho_l, rho_h, nu_l, nu_h, Wd = 1.0, 1000.0, 10.0, 1.0, 4.0      # density ratio 1000, light fluid 10 times the kinematic viscosity
    px, py, pw, ph, top = 1.05, 1.85, 5.35, 2.45, 3.0
    H = lambda q: px + (q + 6) / 12 * pw
    V = lambda f: py + f / top * ph
    ax.add_patch(matplotlib.patches.Rectangle((H(-Wd / 2), py), Wd / 12 * pw, ph, color=tint(BLUE, 0.10), lw=0, zorder=2))
    ax.plot([px, px + pw], [py, py], color=INK, lw=1.0, zorder=4)
    ax.plot([px, px], [py, py + ph], color=INK, lw=1.0, zorder=4)
    for q in range(-6, 7, 2):
        ax.plot([H(q), H(q)], [py - 0.06, py], color=INK, lw=1.0)
        say(H(q), py - 0.21, str(q).replace("-", "−"), GREY, 10, ha="center")
    say(px + pw / 2, py - 0.47, "distance from the middle of the interface, in cells", GREY, 10.5, ha="center")
    for f in range(4):
        ax.plot([px - 0.06, px], [V(f), V(f)], color=INK, lw=1.0)
        say(px - 0.12, V(f), str(f), GREY, 10, ha="right")
    say(px - 0.12, V(top) + 0.28, r"$\mu\,/\,\mu_H$", fs=13, ha="center")
    q = np.linspace(-6, 6, 601)
    phi = 0.5 + 0.5 * np.tanh(2 * q / Wd)
    rho, mu_h = rho_l + phi * (rho_h - rho_l), rho_h * nu_h
    straight = (rho_l * nu_l + phi * (mu_h - rho_l * nu_l)) / mu_h
    shell = rho * (nu_l + phi * (nu_h - nu_l)) / mu_h
    ax.plot([px, px + pw], [V(1), V(1)], color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=3)
    ax.plot(H(q), V(shell), color=RED, lw=2.0, ls=(0, (5, 2)), zorder=5)
    ax.plot(H(q), V(straight), color=BLUE, lw=2.6, zorder=6)
    say(H(-5.8), V(0.52), "light fluid", GREY, 10.5)
    say(H(5.8), V(1) - 0.19, "heavy fluid", GREY, 10.5, ha="right")
    k = shell.argmax()
    say(H(q[k]) + 0.62, V(shell[k]) - 0.06, f"{shell[k]:.1f} times the heavy fluid", RED, 10.5)
    length(H(-Wd / 2), H(Wd / 2), py + ph + 0.16, "interface", INK)

    for xc, ring, up, name, note in ((8.05, False, 1.00, "used here", "μ linear in φ"),
                                     (10.25, True, 0.50, "not used", "ν linear in φ")):
        yc = 2.75                                            # a light bubble that rises, without and with a viscous shell
        ax.add_patch(matplotlib.patches.Circle((xc, yc), 0.98, color=tint(BLUE, 0.30), lw=0, zorder=2))
        if ring:
            ax.add_patch(matplotlib.patches.Circle((xc, yc), 0.66, color=tint(RED, 0.62), lw=0, zorder=3))
        ax.add_patch(matplotlib.patches.Circle((xc, yc), 0.50, color="white", lw=0, zorder=4))
        ax.annotate("", (xc, yc - 0.30 + up * 0.78), (xc, yc - 0.30), zorder=6,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.36", color=INK, lw=2.2, shrinkA=0, shrinkB=0))
        say(xc, 4.28, name, RED if ring else BLUE, 11.5, ha="center", weight="bold")
        say(xc, 4.02, note, INK, 10.5, ha="center")
        say(xc, 1.42, "a viscous shell:\nthe bubble rises half as fast" if ring else "the bubble rises\nas in the benchmark", INK, 10.5,
            ha="center", linespacing=1.35)
    t = say(0.50, 0.92, "Used here:", fs=11, weight="bold")
    say(0.50 + size(t)[0] + 0.14, 0.92, r"$\mu = \mu_L + \phi\,(\mu_H - \mu_L)$,   $\nu = \mu\,/\,\rho$", fs=13)
    say(0.50, 0.50, "Fluids of this picture: the heavy one has 1000 times the density, the light one 10 times the kinematic viscosity ν.", GREY, 10.5)


@picture(5.95)
def drop_pressure():
    """Why the pressure in a drop at rest is higher: the force of surface tension in the interface (two-phase guide)."""
    band(0.15, 5.80, "Surface tension is a force in the interface, and it holds a higher pressure inside the drop")
    n, R, Wd, d = 36, 12.0, 4.0, 0.110                  # cells, radius and width W in cells, inches per cell
    x0, y0 = 0.50, 1.02
    i, j = np.indices((n, n)) + 0.5
    X, Y = i - n / 2, j - n / 2
    r = np.hypot(X, Y)
    shade = matplotlib.colors.LinearSegmentedColormap.from_list("phase", [tint(BLUE, 0.07), tint(BLUE, 0.62)])
    ax.imshow((0.5 - 0.5 * np.tanh(2 * (r - R) / Wd)).T, extent=(x0, x0 + n * d, y0, y0 + n * d), origin="lower",
              aspect="auto", cmap=shade, vmin=0, vmax=1, zorder=3)
    for k in range(n + 1):
        ax.plot([x0 + k * d, x0 + k * d], [y0, y0 + n * d], color="white", lw=0.4, zorder=4)
        ax.plot([x0, x0 + n * d], [y0 + k * d, y0 + k * d], color="white", lw=0.4, zorder=4)
    # mu_phi grad(phi) of this profile, kappa = 3 sigma W / 2: along r, towards the centre, in units of sigma / R per cell
    pull = lambda q: 1.5 * Wd * R * (np.cosh(2 * (q - R) / Wd) ** -2 / Wd) ** 2 / q
    F = pull(r)
    for a, b in zip(*np.nonzero((F > 0.12 * F.max()) & ((i.astype(int) + j.astype(int)) % 2 == 0))):
        q, s = r[a, b], 0.23 * F[a, b] / F.max()
        xc, yc = x0 + (a + 0.5) * d, y0 + (b + 0.5) * d
        ax.annotate("", (xc - s * X[a, b] / q, yc - s * Y[a, b] / q), (xc, yc), zorder=6,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.20", color=RED, lw=1.1, shrinkA=0, shrinkB=0))
    xm, ym = x0 + n * d / 2, y0 + n * d / 2
    say(xm, ym + 0.17, "heavy drop", INK, 11.5, ha="center", weight="bold", zorder=7)
    say(xm, ym - 0.13, "higher pressure", INK, 10.5, ha="center", zorder=7)
    say(x0 + 0.10, y0 + n * d - 0.19, "light fluid", INK, 11.5, weight="bold", zorder=7)
    say(x0, 0.76, "arrows: the force in each second cell of the layer.", GREY, 10.5)
    say(x0, 0.52, "It points to the centre, also in a light bubble; elsewhere it is zero.", GREY, 10.5)

    px, py, pw, ph, rmax = 5.55, 2.75, 5.70, 2.10, 20.0    # the pressure from the centre outwards
    H = lambda q: px + q / rmax * pw
    V = lambda f: py + f / 1.1 * ph
    ax.add_patch(matplotlib.patches.Rectangle((H(R - Wd / 2), py), Wd / rmax * pw, ph + 0.05, color=tint(RED, 0.10), lw=0, zorder=2))
    ax.plot([px, px + pw], [py, py], color=INK, lw=1.0, zorder=4)
    ax.plot([px, px], [py, py + ph + 0.05], color=INK, lw=1.0, zorder=4)
    for q in range(0, 21, 4):
        ax.plot([H(q), H(q)], [py - 0.06, py], color=INK, lw=1.0)
        say(H(q), py - 0.21, str(q), GREY, 10, ha="center")
    say(px + pw / 2, py - 0.47, "distance from the centre of the drop, in cells", GREY, 10.5, ha="center")
    for f, t in ((0, "0"), (1, r"$\sigma/R$")):
        ax.plot([px - 0.06, px], [V(f), V(f)], color=INK, lw=1.0)
        say(px - 0.12, V(f), t, GREY, 10 if f == 0 else 12, ha="right")
    q = np.linspace(0.01, 34, 6801)
    f = pull(q)
    P = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(q))])
    P = P[-1] - P                                          # dp/dr = - force towards the centre
    keep = q <= rmax
    ax.plot(H(q[keep]), V(P[keep]), color=RED, lw=2.4, zorder=5)
    say(H(0.5), V(0.86), "pressure inside", INK, 11)
    say(H(19.8), V(0.14), "pressure outside", INK, 11, ha="right")
    say(H(R + Wd / 2 + 0.3), V(0.72), "in the layer the force\nholds the slope:", INK, 10.5, linespacing=1.35)
    say(H(R + Wd / 2 + 0.3), V(0.47), r"$\nabla p = \mathbf{F}_s$", fs=14)
    length(H(R - Wd / 2), H(R + Wd / 2), py + ph + 0.20, "interface, W = 4 cells", INK)
    t = say(px, 1.74, "Laplace law:", fs=11, weight="bold")
    xt = px + size(t)[0] + 0.14
    for text, fs in ((r"$p_\mathrm{in} - p_\mathrm{out} = \sigma/R$", 13.5), ("in 2D,", 11), (r"$2\,\sigma/R$", 13.5), ("in 3D", 11)):
        xt += size(say(xt, 1.74, text, fs=fs))[0] + 0.13
    say(px, 1.34, "Half the radius, twice the pressure.", fs=11)
    say(px, 1.00, "A water drop in air, 2 mm across:  2 × 0.072 N/m / 1 mm = 144 Pa.", fs=11)
    t = say(px, 0.52, "sigma", SLATE, 10.5, **MONO)
    say(px + size(t)[0] + 0.12, 0.52, "is the input σ; the solver computes the force in the layer from it.", GREY, 10.5)


@picture(5.25)
def mrt_moments():
    """MRT: the nine moments of D2Q9 as weights on the nine directions, and the rate of each group in BGK, TRT and MRT (collision guide)."""
    band(0.15, 5.10, "MRT: nine numbers become nine moments, and each group of moments has its own rate")
    cx, cy = np.meshgrid((-1, 0, 1), (-1, 0, 1), indexing="ij")
    c2 = cx ** 2 + cy ** 2
    groups = (("density and momentum", SLATE, ((r"$\rho$", 1 + 0 * cx), (r"$j_x$", cx), (r"$j_y$", cy)), ("kept", "kept", "kept")),
              ("shear stress", BLUE, ((r"$p_{xx}$", cx ** 2 - cy ** 2), (r"$p_{xy}$", cx * cy)), ("1/τ", "1/τ", "1/τ")),
              ("energy flux", AMBER, ((r"$q_x$", (3 * c2 - 5) * cx), (r"$q_y$", (3 * c2 - 5) * cy)), ("1/τ", "from Λ", "from Λ")),
              ("energy", GREEN, ((r"$e$", 3 * c2 - 4), (r"$\varepsilon$", 4 - 21 * c2 // 2 + 9 * c2 ** 2 // 2)),
               ("1/τ", "1/τ", "1.64 and 1.54")))
    d, x, y0 = 0.285, 1.62, 3.10                           # side of a square, left edge, lower edge of the patterns
    rows = (("BGK", 2.02), ("TRT", 1.62), ("MRT", 1.22))
    for name, y in rows:
        say(0.50, y, name, INK, 12, weight="bold")
        ax.plot([0.50, 11.52], [y + 0.20, y + 0.20], color=tint(SLATE, 0.35), lw=0.8, zorder=2)
    say(0.50, y0 + 1.5 * d, "weight of each\ndirection", GREY, 10.5, linespacing=1.3)
    say(0.50, 2.42, "rate", GREY, 10.5)
    for title, colour, moments, rates in groups:
        x_start = x
        for name, m in moments:
            for a, b in np.ndindex(3, 3):
                v = int(m[a, b])
                fill = tint(colour, 0.20 + 0.45 * v / m.max()) if v > 0 else tint(SLATE, 0.16 + 0.22 * v / m.min()) if v < 0 else "white"
                ax.add_patch(Rectangle((x + a * d, y0 + b * d), d, d, fc=fill, ec="white" if v else tint(SLATE, 0.25), lw=1.0, zorder=3 + (v != 0)))
                say(x + (a + 0.5) * d, y0 + (b + 0.5) * d, str(v).replace("-", "−"), INK if v else GREY, 10, ha="center", zorder=6)
            say(x + 1.5 * d, y0 - 0.23, name, fs=14, ha="center")
            x += 3 * d + 0.14
        xm = (x_start + x - 0.14) / 2
        say(xm, y0 + 3 * d + 0.27, title, colour, 11.5, ha="center", weight="bold")
        for (_, y), rate in zip(rows, rates):
            other = rate in ("from Λ", "1.64 and 1.54")
            say(xm, y, rate, colour if other else INK if rate != "kept" else GREY, 11.5, ha="center", weight="bold" if other else "normal")
        x += 0.36
    say(0.50, 0.62, "1/τ sets the viscosity, Λ places the wall. In 3D (D3Q19) there are 19 moments in the same four groups, with fixed rates 1.19 and 1.4.",
        GREY, 10.5)


@picture(5.05)
def ibm_substeps():
    """A body on level 2: forced and moved in each of its four small steps, and the factors between the units of the levels (guide on immersed bodies in refined grids)."""
    band(0.15, 4.90, "A body on level 2 is forced and moved four times in one step of level 0")
    x0, w, h = 1.50, 5.76, 0.36                            # start and length of one step of level 0, height of a bar
    parts = (("1", "fill the halos", SLATE), ("2", "force of the body", RED), ("3", "stream and collide", BLUE), ("4", "move the body", GREEN))
    for level, y, text in ((0, 3.80, "one step"), (1, 3.22, "half a step"), (2, 2.64, None)):
        say(0.50, y + h / 2, f"level {level}", INK, 11.5, weight="bold" if level == 2 else "normal")
        n = 2 ** level
        for k in range(n):
            xa = x0 + k * w / n
            if text:
                ax.add_patch(Rectangle((xa + 0.03, y), w / n - 0.06, h, fc=tint(SLATE, 0.14), ec=tint(SLATE, 0.60), lw=1.0, zorder=3))
                say(xa + w / n / 2, y + h / 2, text, GREY, 10.5, ha="center", zorder=5)
                continue
            for j, (number, _, colour) in enumerate(parts):
                d = (w / n - 0.06) / 4
                ax.add_patch(Rectangle((xa + 0.03 + j * d, y), d, h, fc=tint(colour, 0.42), ec="white", lw=1.0, zorder=3))
                say(xa + 0.03 + (j + 0.5) * d, y + h / 2, number, INK, 10.5, ha="center", zorder=5)
    say(0.50, 2.12, "the body", INK, 11.5, weight="bold")
    R, rise = 0.20, 0.11
    centres = [(x0 + k * w / 4, 1.62 + k * rise) for k in range(5)]
    ax.plot(*zip(*centres), color=GREEN, lw=1.3, ls=(0, (4, 3)), zorder=3)
    for k, (xc, yc) in enumerate(centres):
        ax.plot([xc, xc], [yc + R, 2.60], color=tint(SLATE, 0.40), lw=0.9, ls=(0, (2, 2)), zorder=2)
        ax.add_patch(matplotlib.patches.Circle((xc, yc), R, fc=tint(SLATE, 0.22), ec=INK, lw=1.2, zorder=4))
        a = np.arange(12) * np.pi / 6
        ax.plot(xc + 0.155 * np.cos(a), yc + 0.155 * np.sin(a), "o", color=RED, ms=2.4, zorder=5)
    say(x0 - 0.10, 1.20, "start", GREY, 10.5)
    say(x0 + w + 0.10, 1.20, "one step of level 0 later", GREY, 10.5, ha="right")
    x = 0.50
    for number, text, colour in parts:
        ax.add_patch(Rectangle((x, 0.50), 0.24, 0.24, fc=tint(colour, 0.42), ec="white", lw=1.0, zorder=3))
        say(x + 0.12, 0.62, number, INK, 10.5, ha="center", zorder=5)
        x += 0.32 + size(say(x + 0.32, 0.62, text, INK, 10.5))[0] + 0.22

    xl, xr = 7.95, 11.45                                   # the factors between the units
    say(xl, 4.16, "From the units of level 2 to those of level 0", fs=11, weight="bold")
    say(xl + 2.38, 3.80, "2D", GREY, 10.5, ha="center")
    say(xl + 3.16, 3.80, "3D", GREY, 10.5, ha="center")
    y = 3.47
    for name, two, three in (("velocity", "same", "same"), ("position", "÷ 4", "÷ 4"), ("force", "÷ 4", "÷ 16"), ("torque", "÷ 16", "÷ 64"),
                             ("angular velocity", "× 4", "× 4")):
        ax.plot([xl, xr], [y + 0.17, y + 0.17], color=tint(SLATE, 0.35), lw=0.8, zorder=2)
        say(xl, y, name, INK, 11)
        say(xl + 2.38, y, two, INK, 11, ha="center")
        say(xl + 3.16, y, three, INK, 11, ha="center")
        y -= 0.34
    say(xl, 1.52, "All calls use the units of level 0;\\nthe solver converts.".replace("\\n", "\n"), INK, 10.5, linespacing=1.35)
    t = say(xl, 0.98, "boundary_force()", SLATE, 10.5, **MONO)
    say(xl, 0.72, "is the mean over the four small steps.", GREY, 10.5)


@picture(6.35)
def bifurcation_kinds():
    """Fold, pitchfork, transcritical and Hopf bifurcation: the states against the parameter, and what the leading
    growth rate does (section 5.2 of ecs-guide.md). Each curve is the exact solution of the equation under it."""
    band(2.42, 6.20, "Four kinds of bifurcations: states A against a parameter")
    band(0.15, 2.27, "How to tell them apart: the leading growth rate and its mode")
    for x, words, style in ((8.15, "stable", "-"), (9.75, "unstable", (0, (2.2, 1.5)))):
        ax.plot((x, x + 0.55), (5.97, 5.97), color=INK, lw=2.6, ls=style)
        say(x + 0.66, 5.97, words, fs=11.5)
    m = np.linspace(0, 1, 120)
    root = np.sqrt(m)
    kinds = (("Fold", "the parameter turns back", "two states meet and end:\nno state on the other side", r"$\dot A=\mu-A^2$"),
             ("Pitchfork", "the mode breaks a symmetry", "two new states begin, each\nthe mirror image of the other", r"$\dot A=\mu A-A^3$"),
             ("Transcritical", "the mode breaks no symmetry", "two states meet and\nexchange their stability", r"$\dot A=\mu A-A^2$"),
             ("Hopf", "a pair with a frequency", "a periodic orbit begins", r"$\dot A=(\mu+i\omega)A-|A|^2A$"))
    for k, (name, sign, words, equation) in enumerate(kinds):
        x0 = 1.72 + 2.86 * k                                       # the place of the bifurcation
        y0 = 4.42
        at = lambda mu, a: (x0 + 1.02 * np.asarray(mu), y0 + 0.66 * np.asarray(a))
        stable, unstable = dict(lw=2.8, zorder=5), dict(lw=2.2, ls=(0, (2.2, 1.5)), zorder=5)
        arrow((x0 - 1.14, y0 - 0.88), (x0 + 1.16, y0 - 0.88), GREY, lw=1.2, mutation_scale=11)
        arrow((x0 - 1.14, y0 - 0.88), (x0 - 1.14, y0 + 0.88), GREY, lw=1.2, mutation_scale=11)
        say(x0 - 1.27, y0 + 0.74, "A", GREY, 11, ha="center")
        say(x0 + 1.08, y0 - 0.72, r"$\mu$", GREY, 13, ha="center")
        if k == 0:
            ax.plot(*at(m, root), color=BLUE, **stable)
            ax.plot(*at(m, -root), color=AMBER, **unstable)
        else:
            ax.plot(*at(-m, 0 * m), color=BLUE, **stable)
            ax.plot(*at(m, 0 * m), color=BLUE, **unstable)
        if k == 1:
            ax.plot(*at(m, root), color=AMBER, **stable)
            ax.plot(*at(m, -root), color=AMBER, **stable)
        if k == 2:
            ax.plot(*at(m, m), color=AMBER, **stable)
            ax.plot(*at(-m, -m), color=AMBER, **unstable)
        if k == 3:
            turn = np.linspace(0, 2 * np.pi, 90)
            ax.plot(*at(m, root), color=AMBER, lw=1.2, zorder=4)
            ax.plot(*at(m, -root), color=AMBER, lw=1.2, zorder=4)
            for mu in (0.22, 0.52, 0.86):
                ax.plot(*at(mu + 0.13 * mu ** 0.5 * np.cos(turn), mu ** 0.5 * np.sin(turn)), color=AMBER, lw=2.4, zorder=6)
        ax.plot(*at(0, 0), "o", color=RED, ms=9, zorder=8)
        say(x0, 5.58, name, fs=13.5, weight="bold", ha="center")
        say(x0, 3.20, words, fs=10.8, ha="center")
        say(x0, 2.69, equation, fs=14.5, ha="center")

        y1, h = 1.04, 0.52                                         # the plane of the growth rates
        ax.add_patch(Rectangle((x0 - 1.14, y1 - h), 1.14, 2 * h, fc=tint(GREEN, 0.13), ec="none", zorder=1))
        ax.add_patch(Rectangle((x0, y1 - h), 1.14, 2 * h, fc=tint(RED, 0.13), ec="none", zorder=1))
        ax.plot((x0, x0), (y1 - h, y1 + h), color=INK, lw=1.3, zorder=2)
        ax.plot((x0 - 1.14, x0 + 1.14), (y1, y1), color=GREY, lw=0.9, zorder=2)
        for side in ((0.30, -0.30) if k == 3 else (0.0,)):
            ax.plot(x0 - 0.55, y1 + side, "o", mfc="white", mec=INK, mew=1.8, ms=9, zorder=6)
            arrow((x0 - 0.42, y1 + side), (x0 + 0.42, y1 + side), INK, lw=1.8, mutation_scale=14)
            ax.plot(x0 + 0.55, y1 + side, "o", color=INK, ms=9.5, zorder=6)
        say(x0 - 1.12, y1 + h + 0.13, "decays", GREEN, 10.8, weight="bold")
        say(x0 + 1.12, y1 + h + 0.13, "grows", RED, 10.8, weight="bold", ha="right")
        say(x0, 0.33, sign, fs=10.8, ha="center")


if __name__ == "__main__":
    for name in sys.argv[1:] or PICTURES:
        height, draw = PICTURES[name]
        fig = plt.figure(figsize=(W, height), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(0, height))
        ax.axis("off")
        draw()
        fig.savefig(HERE / f"{name}.png", dpi=160)
        plt.close(fig)
        print(f"saved {HERE / (name + '.png')}")
