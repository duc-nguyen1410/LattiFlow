"""The wake of a cylinder at Re = 100 on uniform and refined grids, and with levels that follow the flow: the table and the
picture of "Adaptive refinement" in the grid refinement guide. One line per call: cells (mean over the run), cell
updates, drag coefficient, lift amplitude, Strouhal number (whole periods in the last 60 D / U) and seconds in the solver.

    python docs/user-guide/cylinder_follow.py GRID [--device gpu] [--time 150]
    python docs/user-guide/cylinder_follow.py 0.1 --device gpu --picture docs/cylinder_follow.png

GRID  uniform     a uniform grid with 64 cells per diameter
      everywhere  a refined grid, 16 cells per diameter on level 0, with level 2 (64 cells per diameter) in the whole domain
      wake        level 2 from 2 D in front of the cylinder to the outlet, 4 D high
      boxes       level 1 there, level 2 only around the cylinder
      0.1 ...     set_adaptive_refinement(vorticity=0.1, max_level=2)
The numbers of the guide: cylinder_follow_runs.txt.
"""
import argparse
import time

import numpy as np

import lattiflow as lf

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("grid", metavar="GRID")
p.add_argument("--device", default="auto")
p.add_argument("--time", type=float, default=150.0, help="length of the run, D / U")
p.add_argument("--picture", metavar="PATH", help="draw the vorticity and the blocks at three times of the last period")
a = p.parse_args()

h = 1 / 16                                          # cell size of level 0; every box ends one such cell inside its blocks
low = ((-2 + h, -2 + h), (17 - h, 2 - h), 1)
boxes = {"everywhere": [((-5, -3), (19, 3), 2)], "wake": [((-2 + h, -2 + h), (19, 2 - h), 2)],
         "boxes": [low, ((-1.5 + h, -1.5 + h), (2.5 - h, 1.5 - h), 2)]}
uniform, follow = a.grid == "uniform", a.grid not in ("uniform", *boxes)
sim = lf.Simulation(
    x=(-5 + h, 19 - h), y=(-3 + h, 3 - h), ref_length=1.0, cells=64 if uniform else 16, ref_velocity=1.0,
    viscosity=0.01, density=1.0, lattice_velocity=0.06, periodic=(False, False), device=a.device,
    refine=None if uniform else boxes.get(a.grid, []))
inlet = sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
sim.set_boundary("x+", "pressure_extrapolated")
sim.set_boundary("y-", "free_slip")
sim.set_boundary("y+", "free_slip")
cylinder = sim.add_geometry(lf.circle((0.0, h / 2), 0.5))
if follow:
    sim.set_adaptive_refinement(vorticity=float(a.grid), max_level=2)

RAMP, PIECE, PERIOD = 22.5, 0.075, 5.17             # D / U: start of the inflow, time between two samples, shedding period
t, drag, lift, cells, updates, seconds, frames = [], [], [], [], 0.0, 0.0, []
pieces = round(a.time / PIECE)
start = time.perf_counter()
for k in range(pieces):
    if k * PIECE <= RAMP:                           # the flow starts slowly from rest, with a cross-flow that starts the shedding
        s = min(1.0, (k + 0.5) * PIECE / RAMP) if (k + 1) * PIECE <= RAMP else 1.0
        sim.solver.update_boundary(inlet, "velocity", velocity=(0.03 * (1 - np.cos(np.pi * s)), 0.006 * np.sin(np.pi * s) ** 2))
    sim.run(time=PIECE)
    seconds += sim.solver.run_seconds
    updates += sim.solver.run_seconds * sim.solver.mlups * 1e6
    force = sim.force(cylinder)
    t.append(sim.time), drag.append(2 * force[0]), lift.append(2 * force[1])
    cells.append(np.prod(sim.solver.shape) if uniform else sim.solver.num_cells)
    if a.picture and pieces - 1 - k in [round(j * PERIOD / 3 / PIECE) for j in range(3)]:
        frames.append((sim.time, sim.velocity(), sim.blocks))
wall = time.perf_counter() - start

t, cd, cl = np.array(t), np.array(drag), np.array(lift)
late = t > a.time - 60
v, tl = cl[late] - cl[late].mean(), t[late]
up, below = [], False                               # upward zero crossings, each after a lift below -0.3 of the amplitude
for i in range(len(v) - 1):
    below = below or v[i] < -0.15 * np.ptp(v)
    if below and v[i] < 0 <= v[i + 1]:
        up.append(tl[i] - v[i] * (tl[i + 1] - tl[i]) / (v[i + 1] - v[i]))
        below = False
row = [f"{a.grid:10s} time {a.time:g} cells {np.mean(cells):8.0f} updates {updates:.4e}"]
if len(up) > 2:
    whole = (t > up[0]) & (t <= up[-1])
    row.append(f"periods {len(up) - 1:2d} Cd {cd[whole].mean():.5f} Cl_amp {np.ptp(cl[whole]) / 2:.5f} St {1 / np.diff(up).mean():.5f}")
row.append(f"solver_s {seconds:7.2f} wall_s {wall:7.2f} {sim.solver.device}")
if follow:
    r = sim.solver._c.adaptive_report()               # its parts: looking at the flow, new blocks
    spent = sum(r[k] for k in ("find", "leaves", "tables", "arrays", "transfer"))
    row.append(f"looks {r['checks']} changes {r['changes']} in {spent:.2f} s ({spent / seconds:.1%})")
print(" ".join(row), flush=True)

if a.picture:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), layout="constrained")
    for ax, (time_, u, blocks) in zip(axes, frames):
        w = (np.roll(u[1], -2, 0) - np.roll(u[1], 2, 0) - np.roll(u[0], -2, 1) + np.roll(u[0], 2, 1)) * 16  # over 1/16 D
        w[[0, 1, -2, -1]] = w[:, [0, 1, -2, -1]] = 0
        ax.imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-6, vmax=6, extent=(-5 + h, 19 - h, -3 + h, 3 - h))
        for level, corner, size in blocks:
            ax.add_patch(Rectangle(corner, size, size, fill=False, lw=0.5, ec=("0.6", "0.4", "0.15")[level]))
        ax.add_patch(Circle((0, h / 2), 0.5, fc="0.5"))
        ax.set(xlim=(-3, 19), ylim=(-3, 3), xticks=[], yticks=[])
        ax.set_title(f"t = {time_:.1f} D / U", fontsize=9)
    fig.savefig(a.picture, dpi=110)
    print("saved", a.picture)
