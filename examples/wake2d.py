"""Animated 2D cylinder wake at Re = 100: the von Karman vortex street.

    python examples/wake2d.py [--device gpu|cpu] [--precision single|double]

The case of examples/cylinder.py (the first example of the readme): a channel
20 diameters long and 5 high, the cylinder at the origin, lengths in
diameters and velocities in inflow speeds. Saves vorticity frames to
build/media/wake2d/frame_*.png and build/media/wake2d/meta.json (grid, steps,
run time). Combine with the 3D convection examples using
examples/make_3d_animation.py.
"""
import argparse
import json
import pathlib
import time

import numpy as np

import lattiflow as lf
from lattiflow import runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--cells", type=int, default=40, help="cells across the diameter")
p.add_argument("--warmup", type=float, default=60.0, help="time before the first frame (D / U)")
p.add_argument("--frames", type=int, default=60)
p.add_argument("--every", type=float, default=0.5, help="time between frames (D / U)")
args = p.parse_args()
out = pathlib.Path("build/media/wake2d")
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("frame_*.png"):      # of an earlier run
    old.unlink()

sim = lf.Simulation(
    x=(-5, 15), y=(-2.5, 2.5), ref_length=1.0, cells=args.cells, ref_velocity=1.0,
    viscosity=1.0 / args.re, density=1.0, periodic=(False, False),
    device=args.device, precision=args.precision)
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))    # inlet
sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)  # outlet
sim.set_velocity((1.0, 0.05))   # the small cross-flow starts the vortex shedding
sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5))
print(sim)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

x, y = sim.coordinates()
solid = np.hypot(*np.meshgrid(x, y, indexing="ij")) < 0.5
saved = 0


def save_frame(run):
    global saved
    if sim.time < args.warmup + 0.5 * args.every or saved == args.frames:
        return
    u = sim.velocity()
    u[:, solid] = np.nan
    w = viz.vorticity(u, sim.units.dx)                          # du_y/dx - du_x/dy, in U / D
    fig = plt.figure(figsize=(9.6, 2.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.ma.masked_invalid(w).T, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3,
              interpolation="bilinear", extent=(-5, 15, -2.5, 2.5))
    ax.add_patch(plt.Circle((0.0, 0.0), 0.5 + 1.5 * sim.units.dx, color="0.35"))   # covers the cells without a derivative
    ax.set_axis_off()
    fig.savefig(out / f"frame_{saved:03d}.png")
    plt.close(fig)
    saved += 1


t0 = time.time()
run = runner.Runner(sim, stop_time=args.warmup + args.frames * args.every)   # prints the progress lines
run.add_callback(save_frame, runner.EveryTime(args.every))
run.run()

steps = sim.steps
meta = dict(case="Cylinder wake, Re = %g" % args.re, lattice=sim.solver.lattice, grid=list(sim.shape),
            cells=int(np.prod(sim.shape)), steps=steps, precision=sim.precision,
            device=sim.device, solver_seconds=round(run.solver_seconds, 1),
            total_seconds=round(time.time() - t0, 1),
            mlups=round(sim.num_fluid_cells * steps / run.solver_seconds / 1e6))
(out / "meta.json").write_text(json.dumps(meta, indent=2))
print(saved, "frames;", meta)
