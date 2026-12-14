"""Animated 2D cylinder wake at Re = 150 (D2Q9): the von Karman vortex street.

    python examples/wake2d.py [--device gpu|cpu] [--precision single|double]

Channel 2048 x 512 (walls at y = 0 and ny - 1), cylinder of diameter 48.
Saves vorticity frames to build/media/wake2d/frame_*.png and
build/media/wake2d/meta.json (grid, steps, run time). Combine with the 3D
convection examples using examples/make_3d_animation.py.
"""
import argparse
import json
import pathlib
import time

import numpy as np

import lattiflow
from progress import Progress, run

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--re", type=float, default=150.0)
p.add_argument("--warmup", type=int, default=50_000, help="steps before the first frame")
p.add_argument("--frames", type=int, default=60)
p.add_argument("--every", type=int, default=400, help="steps between frames")
args = p.parse_args()
out = pathlib.Path("build/media/wake2d")
out.mkdir(parents=True, exist_ok=True)

nx, ny, D, U = 2048, 512, 48, 0.06
nu = U * D / args.re
sim = lattiflow.Solver((nx, ny), tau=3 * nu + 0.5, device=args.device, precision=args.precision)
print(sim, f"Re={args.re:g}, nu={nu:.4f}")

cx, cy = 5 * D, ny // 2 + 1                    # slightly off-centre to trigger shedding
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(U, 0))
outlet = sim.add_boundary("pressure", density=1.0)
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0] = ids[:, -1] = wall
ids[0, 1:-1] = inlet
ids[-1, 1:-1] = outlet
x, y = np.indices(sim.shape)
solid = (x - cx) ** 2 + (y - cy) ** 2 <= (D / 2) ** 2
ids[solid] = wall
sim.geometry = ids
sim.set_uniform(1.0, (U, 0))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_frame(path):
    w = sim.vorticity()                                         # du_y/dx - du_x/dy
    w = np.ma.masked_where(solid, w * D / U)                    # in units of U / D
    fig = plt.figure(figsize=(9.6, 2.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="bilinear")
    ax.add_patch(plt.Circle((cx, cy), D / 2, color="0.35"))
    ax.set_axis_off()
    fig.savefig(path)
    plt.close(fig)


solver_s, t0 = 0.0, time.time()
solver_s += run(sim, args.warmup, "warm-up: ")
print(f"warm-up {args.warmup} steps: {solver_s:.1f} s ({sim.mlups:.0f} MLUPS)")
progress = Progress(args.frames * args.every, "frames: ")
for k in range(args.frames):
    sim.run(args.every)
    solver_s += sim.run_seconds
    progress.update(sim, args.every)
    save_frame(out / f"frame_{k:03d}.png")
    print(f"frame {k + 1}/{args.frames}, step {sim.time_step}", end="\r")

steps = sim.time_step
meta = dict(case="Cylinder wake, Re = %g" % args.re, lattice="D2Q9", grid=[nx, ny],
            cells=nx * ny, steps=steps, precision=args.precision, device=sim.device,
            solver_seconds=round(solver_s, 1), total_seconds=round(time.time() - t0, 1),
            mlups=round(nx * ny * steps / solver_s / 1e6))
(out / "meta.json").write_text(json.dumps(meta, indent=2))
print("\n", meta)
