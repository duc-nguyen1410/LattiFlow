"""Flow past a cylinder at Re = 100 on a refined grid, set up like a uniform one.

    python examples/cylinder_refined_si.py [--device gpu|cpu] [--precision single|double]
                                           [--cells 10] [--levels 2|3] [--time 60] [--gif PATH]

The flow of examples/cylinder.py with the same inputs: lattiflow.Simulation,
lengths in cylinder diameters D, velocities in the inflow speed U, so times
are in D / U and the viscosity is 1 / Re. The one extra input is refine=, a
list of boxes (lower corner, upper corner, level) in the same coordinates:

    level 1 (cell size halved) around the cylinder and along the wake,
    level 2 (halved again) around the cylinder, with --levels 3.

--cells is the number of cells across the diameter on the coarsest level, so
the cylinder has 2 x cells of them with --levels 2 and 4 x cells with
--levels 3. Each finer level halves its time step too. Without the refine=
argument the same script is the uniform run with --cells cells per diameter.

On a refined grid the cylinder is a staircase of wall cells at the
resolution of the level around it (plain bounce-back); the wall at its exact
position (interpolated bounce-back), which the uniform grid uses, is not
available there yet. The top and bottom of the channel are no-slip walls as
in examples/cylinder.py (blockage D/H = 0.2).

Saves cylinder_refined_si.png (the vorticity with the outlines of the blocks)
and prints the grid, the drag coefficient, the lift amplitude and the
Strouhal number St = f D / U, from the second half of the run. With --gif
PATH it also saves an animation of the vorticity during the last 12 D / U
(48 frames; needs Pillow).

The default (2 levels, 60 D / U) takes about 20 s on 8 CPU threads and prints
a drag coefficient of 2.114 and St = 0.238; the lift amplitude has not
settled by then. Longer and finer:

    python examples/cylinder_refined_si.py --levels 3 --time 150 --device gpu
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import post, runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--time", type=float, default=60.0, help="length of the run in D / U")
p.add_argument("--cells", type=int, default=10,
               help="cells across the cylinder diameter on the coarsest level")
p.add_argument("--levels", type=int, default=2, choices=(2, 3))
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
args = p.parse_args()

boxes = [((-1.5, -1.5), (12.0, 1.5), 1)]              # (lower, upper, level): the wake
if args.levels == 3:
    boxes.append(((-1.0, -1.0), (1.5, 1.0), 2))       # the cylinder

sim = lattiflow.Simulation(
    x=(-5, 15), y=(-2.5, 2.5),      # domain: (min, max) along each axis
    length=1.0, cells=args.cells,   # reference length: the diameter; cells of the coarsest level
    velocity=1.0,                   # reference velocity: the inflow speed
    viscosity=1.0 / args.re,        # kinematic viscosity = 1 / Reynolds number
    density=1.0,
    periodic=(False, False),        # no periodic axis: the y faces are walls
    refine=boxes,                   # the refinement: the only input a uniform run does not have
    device=args.device, precision=args.precision)
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))    # inlet
sim.set_boundary("x+", "pressure", pressure=0.0)           # outlet
sim.set_velocity((1.0, 0.05))   # initial velocity; the small cross-flow starts the vortex shedding
cylinder = sim.add_geometry(lattiflow.circle(centre=(0.0, 0.0), radius=0.5))
print(sim)                      # the levels: cell size, time step, relaxation time, region

# Run, sampling the force on the cylinder, as in examples/cylinder.py.
sample = 0.05                                   # D / U between force samples
t, cd, cl = [], [], []


def record(run):
    drag, lift = sim.force(cylinder)            # per unit length; coefficient = force / (rho U^2 D / 2)
    t.append(sim.time), cd.append(2 * drag), cl.append(2 * lift)


run = runner.Runner(sim, stop_time=args.time)   # prints the progress lines
run.add_callback(record, runner.EveryTime(sample))


def vorticity(top=None):
    """The vorticity on the uniform grid of level `top` (default: the finest).
    Each region takes it from the velocity on the grid of its own level, so a
    coarse region is not differentiated across the repeated values of its
    coarse cells."""
    owner = np.minimum(sim.level_map(top), sim.levels - 1 if top is None else top)
    w = np.zeros(owner.shape)
    for level in range(owner.max() + 1):
        part = viz.vorticity(sim.velocity(level=level), sim.cell_size(level))
        for axis in (0, 1):
            part = part.repeat(2 ** (owner.max() - level), axis=axis)
        w[owner == level] = part[owner == level]
    return w


frames = []                                     # vorticity on the grid of level 1 for --gif
if args.gif:
    run.add_callback(lambda run: sim.time > args.time - 12 and frames.append(vorticity(1)),
                     runner.EveryTime(0.25))
run.run()
print(f"{sim.solver.time_step} coarse steps, {sim.solver.num_cells} cells on {sim.levels} levels, "
      f"{run.solver_seconds:.1f} s in the solver, {run.wall_seconds:.1f} s total")

# Drag and shedding frequency from the second half of the run, after the wake has developed.
late = slice(len(t) // 2, None)
amplitude = np.ptp(cl[late]) / 2
print(f"drag coefficient {np.mean(cd[late]):.3f} (mean), lift coefficient +-{amplitude:.3f}")
if amplitude > 1e-3:
    print(f"Strouhal number St = f D / U = {post.strouhal(cl[late], sample, 1.0, 1.0):.3f}  "
          f"(blockage D/H = 0.20)")
else:
    print("no periodic shedding detected (run longer?)")

# Picture: the vorticity on the uniform grid of the finest level, with the blocks.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    def outlines(ax):
        """The blocks (darker: finer level), cut at the faces of the domain."""
        for level, (x0, y0), size in sim.blocks:
            x1, y1 = min(x0 + size, 15.0), min(y0 + size, 2.5)
            x0, y0 = max(x0, -5.0), max(y0, -2.5)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.4,
                                   ec=("0.65", "0.4", "0.0")[level]))

    x, y = sim.coordinates()                    # of the finest level, as the fields
    w = vorticity()
    w[np.hypot(*np.meshgrid(x, y, indexing="ij")) < 0.5 + sim.cell_size()] = np.nan
    fig, ax = plt.subplots(figsize=(12, 3.3), constrained_layout=True)
    limit = np.nanpercentile(np.abs(w), 99)
    im = ax.imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit,
                   extent=(-5, 15, -2.5, 2.5))
    fig.colorbar(im, ax=ax, shrink=0.8, label="vorticity")
    outlines(ax)
    ax.set_title(f"Lattiflow: vorticity behind a cylinder, Re = {args.re:g}, on {sim.levels} "
                 f"levels ({sim.solver.device}, {sim.solver.precision})")
    ax.set_xlabel("x / D"), ax.set_ylabel("y / D")
    fig.savefig("cylinder_refined_si.png", dpi=110)
    print("saved cylinder_refined_si.png")

    if args.gif:                                # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(6.4, 6.4 * 5 / 20), dpi=100)             # 640 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 32),
                       vmin=-3, vmax=3, extent=(-5, 15, -2.5, 2.5))
        outlines(ax)
        ax.add_patch(plt.Circle((0, 0), 0.5 + 1.5 * sim.cell_size(level=1),
                                color="0.35"))                              # hides the wall cells
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k].T),
                                        frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=12))
        print(f"saved {args.gif} ({len(frames)} frames)")
