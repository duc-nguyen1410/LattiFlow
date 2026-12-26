"""Flow past a cylinder at Re = 100 on a refined grid.

    python examples/cylinder_refined.py [--device gpu|cpu] [--precision single|double]
                                        [--levels 2|3|4] [--adaptive] [--steps 4000] [--gif PATH]

A cylinder of diameter D in a channel 24 D long and 6 D high, Reynolds number
Re = U D / nu = 100. The top and bottom of the channel are free-slip
(symmetry) planes, so no boundary layers grow along them. The script runs
the same flow twice and compares the two:

  uniform : a uniform grid with 32 cells per diameter
  refined : a coarse grid (16 cells per diameter) with a level-1 box (32
            cells per diameter) around the cylinder and the whole wake; with
            --levels 3 or 4 a level-2 box (64 cells per diameter) around the
            cylinder, and with --levels 4 a level-3 box (128 cells per
            diameter) on the cylinder

With --adaptive the refined grid has no boxes (adaptive refinement):
sim.set_adaptive_refinement() puts the finer levels, up to --levels, where the
vorticity is large, and the blocks move with the wake during the run; the
cylinder is on the finest level all the time.

--levels is the resolution option: the coarse grid itself is fixed, because
the refinement boxes are placed on its blocks of 16 x 16 cells.

Each finer level halves the cell size and the time step. With the default two
levels the cells at the cylinder have the size of the uniform grid, with about
two thirds of its cells; more levels resolve the cylinder better.

Both runs are set up with lattiflow.Simulation by the same calls; the refined
one has one more argument, refine=. Lengths are in D, velocities in the inflow
speed U and times in D / U, so the equations are

    du/dt + u.grad u = -grad p + 1 / Re lap u,    div u = 0,
    u = (1, 0) at the inlet, p = 0 at the outlet, free slip at the top and the
    bottom, u = 0 on the cylinder.

The inflow is 0.06 cells per time step on every level, and --steps counts the
time steps of the coarse grid (0.00375 D / U each). The cylinder is the set
of cells whose centre lies inside it (method="staircase"), which is the same
body on the uniform grid and on level 1; examples/cylinder_refined_si.py has
the wall at its exact position, and no-slip channel walls.

Both runs sample the velocity at a probe 2 D behind the cylinder during the
second half of the run. The script prints, for each run, the mean streamwise
velocity there (negative inside the recirculation zone), the amplitude of
the cross-stream velocity, the Strouhal number St = f D / U of the vortex
shedding once the wake sheds, the number of cells (with --adaptive: at the end)
and the solver time. It saves cylinder_refined.png (vorticity with the block outlines).

With --gif PATH the script also saves an animation of the vorticity on the
refined grid during the second half of the run (needs Pillow). With --vtk
PREFIX it writes 30 snapshots of the refined run for ParaView with
lattiflow.VtkSeries, which takes sim.solver: these files are in lattice units
(lengths in coarse cells, velocities in cells per time step). The numbers of
cells in the table are read from sim.solver too (num_cells).

The default (2 levels, 4000 coarse steps = 15 D / U) takes about 10 s on 8
CPU cores; the wake is still symmetric then and has not started to shed.
Longer runs:

    python examples/cylinder_refined.py --steps 16000                # 60 D / U, about 30 s on 8 CPU cores
    python examples/cylinder_refined.py --levels 4 --steps 30000 --device gpu    # 112 D / U

The first one sheds vortices and prints St = 0.184 for both grids. The second
has 128 cells per diameter on the cylinder; on 8 CPU cores it takes about
2 minutes.
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--steps", type=int, default=4_000, help="level-0 (coarse) time steps")
p.add_argument("--levels", type=int, default=2, choices=(2, 3, 4))
p.add_argument("--adaptive", action="store_true",
               help="adaptive refinement: no boxes, the finer levels follow the wake "
                    "(Simulation.set_adaptive_refinement)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
p.add_argument("--vtk", metavar="PREFIX",
               help="write a ParaView time series of the refined run: PREFIX.pvd + "
                    "PREFIX_*.vtm (one ImageData file per level), 30 snapshots")
args = p.parse_args()

h = 1 / 16                       # cell size of the coarse grid: 16 cells per diameter
y0 = h / 2                       # the cylinder, slightly off the centre line to trigger shedding


def channel(cells, refine=None):
    """The channel with the cylinder at (0, y0), on a grid with `cells` cells per
    diameter (with `refine`: on its coarsest level)."""
    sim = lf.Simulation(
        x=(-5 + h, 19 - h), y=(-3 + h, 3 - h),   # the channel without its layer of coarse boundary cells
        ref_length=1.0, cells=cells,    # reference length: the diameter
        ref_velocity=1.0,               # reference velocity: the inflow speed
        viscosity=1.0 / args.re, density=1.0, lattice_velocity=0.06,
        periodic=(False, False), refine=refine,
        device=args.device, precision=args.precision)
    sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))    # inlet
    sim.set_boundary("x+", "pressure_extrapolated")            # outlet
    sim.set_boundary("y-", "free_slip")
    sim.set_boundary("y+", "free_slip")
    sim.set_velocity((1.0, 0.0))
    sim.add_geometry(lf.circle((0.0, y0), 0.5), method="staircase")
    return sim


def strouhal(t, v):
    """Shedding frequency from upward zero crossings of the probe signal
    (nan while the wake does not shed: fewer than three crossings)."""
    v = v - v.mean()
    up = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    if len(up) < 3 or np.ptp(v) < 1e-3:
        return np.nan
    tc = t[up] - v[up] * (t[up + 1] - t[up]) / (v[up + 1] - v[up])
    return 1 / np.mean(np.diff(tc))


def probe(sim, level=None):
    """The lists t, u, v and a callback that adds to them, in the second half of
    the run, the time and the velocity 2 D behind the cylinder on the grid of `level`."""
    x, y = sim.coordinates(level)
    i, j = np.searchsorted(x, 2.0), np.searchsorted(y, y0)
    t, u, v = [], [], []

    def sample(run):
        if 2 * run.step > run.stop_step:
            ux, uy = sim.velocity(level)[:, i, j]
            t.append(sim.time), u.append(ux), v.append(uy)

    return (t, u, v), sample


def table_row(sim, run, t, u, v):
    return dict(St=strouhal(np.array(t), np.array(v)), u=np.mean(u), amp=np.ptp(v),
                cells=sim.solver.num_cells, seconds=run.solver_seconds)


pieces = args.steps // 50        # the probe is read every 50 coarse steps
results = {}

# ---- uniform fine grid --------------------------------------------------------
print("uniform grid:")
uniform = channel(32)
run = runner.Runner(uniform, stop_step=100 * pieces)       # two steps of this grid per coarse step
signal, sample = probe(uniform)
run.add_callback(sample, runner.EverySteps(100))
run.run()                                                  # prints the progress lines
results["uniform"] = table_row(uniform, run, *signal)

# ---- refined grid ------------------------------------------------------------
# (lower corner, upper corner, level). Every block of 16 x 16 coarse cells that a box
# touches is refined, so the edges are put one coarse cell inside the blocks wanted.
# Level 1 over the cylinder and the whole wake, up to 2 D before the outlet.
boxes = [((-2 + h, -2 + h), (17 - h, 2 - h), 1)]
# Nested boxes around the cylinder. The finest level covers the cylinder with
# half a diameter to spare, so its wall never crosses a level interface.
if args.levels >= 3:   # level 2: x from -1.5 to 2.5, y from -1.5 to 1.5
    boxes.append(((-1.5 + h, -1.5 + h), (2.5 - h, 1.5 - h), 2))
if args.levels >= 4:   # level 3: x and y from -1 to 1
    boxes.append(((-1 + h, -1 + h), (1 - h, 1 - h), 3))
print("refined grid:")
ref = channel(16, refine=[] if args.adaptive else boxes)
if args.adaptive:
    ref.set_adaptive_refinement(vorticity=0.1, max_level=args.levels - 1)
M = 1  # sample the probe on the level-1 grid
run = runner.Runner(ref, stop_step=50 * pieces)
signal, sample = probe(ref, M)
run.add_callback(sample, runner.EverySteps(50))
if args.vtk:           # 30 snapshots, written by the solver in level-0 lattice units
    run.add_output(lf.VtkSeries(args.vtk), runner.AtSteps(
        [50 * (k + 1) for k in range(0, pieces, max(1, pieces // 30))]))
frames = []                                    # level-1 velocity fields and the blocks for --gif
if args.gif:           # about 50 frames, in the second half of the run
    run.add_callback(lambda run: 2 * run.step > run.stop_step
                     and frames.append((ref.velocity(M), ref.blocks)),
                     runner.AtSteps([50 * (k + 1) for k in range(0, pieces, max(1, pieces // 100))]))
run.run()
results["refined"] = table_row(ref, run, *signal)

print(f"Re = {args.re:g}, {args.steps} level-0 steps, {args.precision} on {ref.solver.device}")
print(f"{'':10s} {'wake u/U':>9s} {'wake v amp/U':>13s} {'St':>7s} {'cells':>9s} {'solver s':>9s}")
for name, r in results.items():
    print(f"{name:10s} {r['u']:9.4f} {r['amp']:13.4f} {r['St']:7.4f} {r['cells']:9d} "
          f"{r['seconds']:9.2f}")
if np.isnan(results["refined"]["St"]):
    print("the wake does not shed yet (St nan): run longer, e.g. --steps 30000")
print(f"refined grid: {ref.levels} levels, {len(ref.blocks)} blocks, "
      f"{results['refined']['cells'] / results['uniform']['cells']:.0%} of the uniform grid's cells")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    def vorticity(u):
        """Vorticity of a level-M velocity field, in U / D."""
        return viz.vorticity(u, ref.cell_size(M))

    def outline(ax, blocks):
        """The outlines of the blocks (darker: finer level)."""
        for old in list(ax.patches):
            old.remove()
        for lv, lo, size in blocks:
            ax.add_patch(Rectangle(lo, size, size, fill=False, lw=0.4,
                                   ec=("0.6", "0.4", "0.2", "0.0")[lv]))

    def draw(ax, w, blocks, cmap):
        """The vorticity with the outlines of the blocks."""
        limit = 32 / 3      # U / D: 0.02 per time step of level 1
        im = ax.imshow(w.T, origin="lower", cmap=cmap, vmin=-limit, vmax=limit,
                       extent=(-5 + h, 19 - h, -3 + h, 3 - h))
        outline(ax, blocks)
        ax.set(xlim=(-5, 19), ylim=(-3, 3))    # with the layer of boundary cells
        return im

    fig, ax = plt.subplots(figsize=(12, 3.4))
    draw(ax, vorticity(ref.velocity(M)), ref.blocks, "RdBu_r")
    ax.set_title(f"Re = {args.re:g}: vorticity on the refined grid ({ref.levels} levels, "
                 f"16 x 16 blocks)")
    ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig("cylinder_refined.png", dpi=120)
    print("saved cylinder_refined.png")

    if args.gif:                                # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(6.4, 6.4 * 6 / 24), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = draw(ax, vorticity(frames[0][0]), frames[0][1], plt.get_cmap("RdBu_r", 32))

        def show(k):
            im.set_data(vorticity(frames[k][0]).T)
            if args.adaptive:
                outline(ax, frames[k][1])

        movie = animation.FuncAnimation(fig, show, frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=12))
        print(f"saved {args.gif} ({len(frames)} frames)")
