"""Flow past a cylinder at Re = 100: von Karman vortex street.

    python examples/cylinder.py [--device gpu|cpu] [--precision single|double]
                                [--cells 40] [--time 90] [--gif PATH]

The flow is set up with lattiflow.Simulation, as in the readme. Lengths are in
cylinder diameters D and velocities in the inflow speed U, so times are in
D / U and the viscosity is 1 / Re. The cylinder centre is the origin.

Saves cylinder.png (the vorticity) and prints the drag coefficient and the
vortex-shedding Strouhal number St = f D / U. An unconfined cylinder at
Re = 100 sheds at St = 0.164-0.166 (Williamson 1996); channel walls raise it,
by more the larger the blockage D/H. Use --height to change the channel height.
With --gif PATH the script also saves an animation of the vorticity during
the last 12 D / U of the run (48 frames; needs Pillow):

    python examples/cylinder.py --device gpu --gif cylinder.gif
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import post, runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--time", type=float, default=90.0, help="length of the run in D / U")
p.add_argument("--cells", type=int, default=40, help="cells across the cylinder diameter")
p.add_argument("--height", type=float, default=5.0, help="channel height in diameters")
p.add_argument("--vtk", metavar="PREFIX",
               help="write a ParaView time series PREFIX.pvd + PREFIX_*.vti (100 snapshots)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
args = p.parse_args()

half = args.height / 2
sim = lattiflow.Simulation(
    x=(-5, 15), y=(-half, half),    # domain: (min, max) along each axis
    length=1.0, cells=args.cells,   # reference length: the diameter
    velocity=1.0,                   # reference velocity: the inflow speed
    viscosity=1.0 / args.re,        # kinematic viscosity = 1 / Reynolds number
    density=1.0,
    periodic=(False, False),        # no periodic axis: the y faces are walls
    device=args.device, precision=args.precision)
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))    # inlet
sim.set_boundary("x+", "pressure", pressure=0.0)           # outlet
sim.set_velocity((1.0, 0.05))   # initial velocity; the small cross-flow starts the vortex shedding
print(sim)

solver, units = sim.solver, sim.units
cylinder = sim.add_geometry(lattiflow.circle(centre=(0.0, 0.0), radius=0.5))

# Run, sampling the force on the cylinder: the runner (docs/user-guide/running.md)
# owns the time loop and calls what is attached.
sample = 0.05                                   # D / U between force samples
t, cd, cl = [], [], []


def record(run):
    drag, lift = sim.force(cylinder)            # per unit length; coefficient = force / (rho U^2 D / 2)
    t.append(sim.time), cd.append(2 * drag), cl.append(2 * lift)


run = runner.Runner(sim, stop_time=args.time)   # prints the progress lines
run.add_callback(record, runner.EveryTime(sample))
frames = []                                     # velocity fields for --gif
if args.gif:
    run.add_callback(lambda run: sim.time > args.time - 12 and frames.append(sim.velocity()),
                     runner.EveryTime(0.25))
series = None
if args.vtk:
    series = lattiflow.VtkSeries(args.vtk, fields=("density", "velocity", "pressure", "cell_id"),
                                 spacing=units.dx, dt=units.dt)
    run.add_output(series, runner.EveryTime(args.time / 100))
run.run()
steps = solver.time_step
if series is not None:
    print(f"wrote {len(series)} VTK snapshots; open {series.pvd_path} in ParaView")
print(f"{steps} steps: {solver.num_fluid_cells * steps / run.solver_seconds / 1e6:.0f} MLUPS "
      f"in the solver, {run.wall_seconds:.1f} s total")

# Drag and shedding frequency from the second half of the run, after the wake has developed.
late = slice(len(t) // 2, None)
amplitude = np.ptp(cl[late]) / 2
print(f"drag coefficient {np.mean(cd[late]):.3f} (mean), lift coefficient +-{amplitude:.3f}")
if amplitude > 1e-3:
    print(f"Strouhal number St = f D / U = {post.strouhal(cl[late], sample, 1.0, 1.0):.3f}  "
          f"(blockage D/H = {1 / args.height:.2f})")
else:
    print("no periodic shedding detected (run longer?)")

# Picture: the vorticity, from the velocity and the coordinates.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    x, y = sim.coordinates()
    solid = np.hypot(*np.meshgrid(x, y, indexing="ij")) < 0.5
    u = sim.velocity()
    u[:, solid] = np.nan
    fig, ax = plt.subplots(figsize=(12, 3.3), constrained_layout=True)
    w = viz.vorticity(u, units.dx)
    viz.plot_vorticity(u, units.dx, ax=ax, x=x, y=y, limit=np.nanpercentile(np.abs(w), 99))
    ax.set_title(f"Lattiflow: vorticity behind a cylinder, Re = {args.re:g} "
                 f"({solver.lattice}, {solver.device}, {solver.precision})")
    ax.set_xlabel("x / D"), ax.set_ylabel("y / D")
    fig.savefig("cylinder.png", dpi=110)
    print("saved cylinder.png")

    if args.gif:                                # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(4.8, 4.8 * args.height / 20), dpi=100)   # 480 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(viz.vorticity(frames[0], units.dx).T, origin="lower",
                       cmap=plt.get_cmap("RdBu_r", 32), vmin=-3, vmax=3,
                       extent=(-5, 15, -half, half))
        ax.add_patch(plt.Circle((0, 0), 0.5 + 1.5 * units.dx, color="0.35"))  # hides the wall cells
        movie = animation.FuncAnimation(
            fig, lambda k: im.set_data(viz.vorticity(frames[k], units.dx).T), frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=12))
        print(f"saved {args.gif} ({len(frames)} frames)")
