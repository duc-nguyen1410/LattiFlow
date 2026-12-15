"""Flow past a cylinder at Re = 100: von Karman vortex street, with dye.

    python examples/cylinder.py [--device gpu|cpu] [--precision single|double]

The upper half of the inlet injects dye (a passive scalar, C = 1), the lower
half clear fluid (C = 0); the vortex street mixes the two streams.

Saves cylinder.png (vorticity + dye) and prints the vortex-shedding Strouhal
number St = f D / U. An unconfined cylinder at Re = 100 sheds at
St = 0.164-0.166 (Williamson 1996); channel walls raise it, by more the larger
the blockage D/H. Use --ny to change the channel height.
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--steps", type=int, default=60_000)
p.add_argument("--ny", type=int, default=200, help="channel height in cells (nx = 4 ny)")
p.add_argument("--diameter", type=int, default=40, help="cylinder diameter in cells")
p.add_argument("--dye-diffusivity", type=float, default=0.02,
               help="dye diffusivity in lattice units (0 disables the dye)")
p.add_argument("--vtk", metavar="PREFIX",
               help="write a ParaView time series PREFIX.pvd + PREFIX_*.vti (100 snapshots)")
args = p.parse_args()

ny, D, U = args.ny, args.diameter, 0.06      # height, cylinder diameter, inflow speed
nx = 4 * ny
nu = U * D / args.re
sim = lattiflow.Solver((nx, ny), tau=3 * nu + 0.5, device=args.device, precision=args.precision)
print(sim, f"Re={args.re:g}, nu={nu:.4f}")

cx, cy = 5 * D, ny // 2 + 1                    # slightly off-centre to trigger shedding
wall = sim.add_boundary("wall")
inlet_dye = sim.add_boundary("velocity", velocity=(U, 0), scalar=1.0)
inlet_clear = sim.add_boundary("velocity", velocity=(U, 0), scalar=0.0)
outlet = sim.add_boundary("pressure", density=1.0)   # dye leaves with the flow
ids = np.zeros(sim.shape, dtype=np.uint8)
ids[:, 0] = ids[:, -1] = wall                  # channel walls (insulated for the dye)
ids[0, 1:-1] = inlet_clear
ids[0, cy:-1] = inlet_dye
ids[-1, 1:-1] = outlet
x, y = np.indices(sim.shape)
ids[(x - cx) ** 2 + (y - cy) ** 2 <= (D / 2) ** 2] = wall
sim.geometry = ids
sim.set_uniform(1.0, (U, 0))
dye = args.dye_diffusivity > 0
if dye:
    sim.add_scalar(args.dye_diffusivity)
    print(f"dye: diffusivity {args.dye_diffusivity:g}, Peclet U D / kappa = "
          f"{U * D / args.dye_diffusivity:.0f}")

# Run, sampling the cross-stream velocity behind the cylinder: the runner
# (docs/user-guide/running.md) owns the time loop and calls what is attached.
probe = (cx + 3 * D, cy)
every = 20
samples = []
series = lattiflow.VtkSeries(args.vtk, fields=("density", "velocity", "pressure", "cell_id", "scalar"),
                             spacing=1.0 / D, dt=U / D) if args.vtk else None   # lengths in D
vtk_every = max(1, (args.steps // every) // 100)
run = runner.Runner(sim, stop_step=args.steps // every * every)   # prints the progress lines
run.add_callback(lambda run: samples.append(sim.velocity()[1][probe]), runner.EverySteps(every))
if series is not None:
    run.add_output(series, runner.EverySteps(every * vtk_every))
run.run()
solver_time, wall_time = run.solver_seconds, run.wall_seconds
if series is not None:
    print(f"wrote {len(series)} VTK snapshots; open {series.pvd_path} in ParaView")
print(f"{args.steps} steps: {sim.num_fluid_cells * args.steps / solver_time / 1e6:.0f} MLUPS "
      f"in the solver{' (flow + dye)' if dye else ''}, {wall_time:.1f} s total including "
      f"{len(samples)} field copies")

# Shedding period from upward zero crossings of the probe signal (second
# half of the run, after the wake has developed), linearly interpolated.
sig = np.asarray(samples[len(samples) // 2:])
sig = sig - sig.mean()
up = np.where((sig[:-1] < 0) & (sig[1:] >= 0))[0]
t_cross = (up + sig[up] / (sig[up] - sig[up + 1])) * every
if len(t_cross) >= 3:
    period = np.diff(t_cross).mean()
    print(f"Strouhal number St = D / (U T) = {D / (U * period):.3f}  "
          f"({len(t_cross) - 1} periods, blockage D/H = {D / (ny - 2):.2f})")
else:
    print("no periodic shedding detected (run longer?)")
if dye:
    c = sim.scalar()[ids == 0]
    print(f"dye range in the fluid: [{c.min():.3f}, {c.max():.3f}]")

# Picture: vorticity, and the dye if enabled.
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    w = sim.vorticity() * D / U                 # in units of U / D
    w[ids != 0] = np.nan
    # axes in cylinder diameters, with the cylinder centre at (0, 0)
    box = [(-0.5 - cx) / D, (nx - 0.5 - cx) / D, (-0.5 - cy) / D, (ny - 0.5 - cy) / D]
    lim = np.nanpercentile(np.abs(w), 99)
    rows = 2 if dye else 1
    fig, axes = plt.subplots(rows, 1, figsize=(12, 3.3 * rows), constrained_layout=True,
                             squeeze=False)
    ax = axes[0, 0]
    im = ax.imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim, extent=box)
    ax.set_title(f"Lattiflow: vorticity behind a cylinder, Re = {args.re:g} "
                 f"({sim.lattice}, {sim.device}, {sim.precision})")
    ax.set_ylabel("y / D")
    fig.colorbar(im, ax=ax, label="vorticity D / U", shrink=0.8)
    if dye:
        cfield = sim.scalar().astype(float)
        cfield[ids != 0] = np.nan
        ax = axes[1, 0]
        im = ax.imshow(cfield.T, origin="lower", cmap="viridis", vmin=0, vmax=1, extent=box)
        ax.set_title(f"dye (passive scalar, D2Q5), Peclet {U * D / args.dye_diffusivity:.0f}")
        ax.set_ylabel("y / D")
        fig.colorbar(im, ax=ax, label="dye concentration", shrink=0.8)
    axes[-1, 0].set_xlabel("x / D")
    fig.savefig("cylinder.png", dpi=110)
    print("saved cylinder.png")
