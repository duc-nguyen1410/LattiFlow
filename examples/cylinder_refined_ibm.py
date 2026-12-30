"""Cylinder at Re = 100 as an immersed (IBM) body on a refined grid.

    python examples/cylinder_refined_ibm.py [--steps 20000] [--moving] [--snapshot PATH]

A cylinder of diameter D in a channel between two no-slip walls, Reynolds
number Re = U D / nu = 100. The channel is a coarse level-0 grid (10 cells
per diameter, 38.4 D long and 6.4 D high with its layer of boundary cells); a
level-1 box covers the cylinder and its near wake, and the cylinder's markers
live on level 1 (D = 20 fine cells). The flow is set up with
lattiflow.Simulation and refine=: lengths in D, velocities in U and times in
D / U, so the equations are

    du/dt + u.grad u = -grad p + 1 / Re lap u,    div u = 0,
    u = (1, 0) at the inlet, p = 0 at the outlet, u = 0 on the walls and on
    the cylinder.

Prints the drag coefficient, lift amplitude and Strouhal number.
With --moving the cylinder instead crosses fluid at rest at speed U (towed
cylinder: u = 0 at the inlet, (1, 0) on the cylinder), covered by a
refinement box along its whole path. --steps counts the time steps of the
coarse grid (0.006 D / U each: U is 0.06 cells per step). The level that
holds the body is read from sim.solver (body_level).
With --snapshot PATH the script also saves a picture of the vorticity at the
end of the run, with the outlines of the blocks (needs matplotlib).
Guide: docs/refined-ibm-guide.md.
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--steps", type=int, default=20_000, help="level-0 time steps")
p.add_argument("--moving", action="store_true", help="towed cylinder in fluid at rest")
p.add_argument("--snapshot", metavar="PATH", help="also save a picture of the vorticity at the end")
args = p.parse_args()

RE = 100.0                            # Reynolds number U D / nu
h = 0.1                               # cell size of the coarse grid: 10 cells per diameter
dt = 0.06 * h                         # its time step: U is 0.06 cells per step
x0, y0 = (-2.0 if args.moving else 0.0), h / 2    # the cylinder at the start, half a cell off the centre line
if args.moving:  # stop 6 diameters before the end of the grid
    args.steps = min(args.steps, int(28.4 / dt))
path = args.steps * dt if args.moving else 0.0
box = ((x0 - 2, y0 - 2), (x0 + path + 8, y0 + 2), 1)        # (lower corner, upper corner, level)

sim = lf.Simulation(
    x=(-6 + h, 32.4 - h), y=(-3.2 + h, 3.2 - h),   # the channel without its layer of boundary cells
    ref_length=1.0, cells=10,         # reference length: the diameter; cells of the coarse grid
    ref_velocity=1.0,                 # reference velocity: the inflow or towing speed
    viscosity=1.0 / RE, density=1.0, lattice_velocity=0.06,
    periodic=(False, False),          # no periodic axis: the y faces are walls
    refine=[box], device=args.device)
sim.set_boundary("x-", "velocity", velocity=(0.0 if args.moving else 1.0, 0.0))   # inlet
sim.set_boundary("x+", "pressure_extrapolated")                                   # outlet
if not args.moving:
    sim.set_velocity((1.0, 0.0))
cyl = sim.add_geometry(lf.circle((x0, y0), 0.5), method="ibm",
                       velocity=(1.0, 0.0) if args.moving else None)
print(f"{sim.levels} levels, {len(sim.blocks)} blocks, body on level {sim.solver.body_level(cyl)}, "
      f"tau_0 = {sim.tau(0):.4f}, tau_1 = {sim.tau(1):.4f}")

every, t, cd, cl = 10, [], [], []


def record(run):
    fx, fy = sim.force(cyl)           # of the last coarse step; coefficient = force / (rho U^2 D / 2)
    t.append(sim.time)
    cd.append(-2 * fx if args.moving else 2 * fx)
    cl.append(2 * fy)


run = runner.Runner(sim, stop_step=args.steps // every * every)   # prints the progress lines
run.add_callback(record, runner.EverySteps(every))
run.run()
t, cd, cl = map(np.array, (t, cd, cl))
half = t > t[-1] / 2
print(f"mean C_D (second half) = {cd[half].mean():.4f}, C_L amplitude = "
      f"{0.5 * np.ptp(cl[half]):.4f}")
v = cl[half] - cl[half].mean()
up = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
if not args.moving and len(up) > 2:  # needs a developed wake (default 20 000 steps)
    print(f"St = {1 / np.diff(t[half][up]).mean():.4f}")
if args.moving:
    print(f"body moved {(sim.body_position(cyl)[0] - x0) / h:.1f} level-0 cells")

if args.snapshot:                     # vorticity at the end, on the grid of level 1
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the picture")
        raise SystemExit
    from matplotlib.patches import Circle, Rectangle
    w = viz.vorticity(sim.velocity(), sim.cell_size())                          # in U / D
    fig, ax = plt.subplots(figsize=(12, 2.9), layout="constrained")
    im = ax.imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3,
                   extent=(-6 + h, 32.4 - h, -3.2 + h, 3.2 - h))
    for lv, lo, size in sim.blocks:   # outlines of the blocks, darker on level 1
        ax.add_patch(Rectangle(lo, size, size, fill=False, lw=0.4, ec=("0.6", "0.3")[lv]))
    ax.add_patch(Circle(sim.body_position(cyl) if args.moving else (x0, y0), 0.5, fc="0.6", ec="k", lw=0.6))
    ax.set(xlabel="x / D", ylabel="y / D",
           title=f"Vorticity after {sim.steps} level-0 steps (t = {sim.time:.0f} D / U), Re = {RE:g}")
    fig.colorbar(im, label="vorticity, in U / D", shrink=0.9)
    fig.savefig(args.snapshot, dpi=110)
    print("saved", args.snapshot)
