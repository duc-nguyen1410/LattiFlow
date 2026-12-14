"""3D buoyancy-driven flows (D3Q19): Rayleigh-Benard convection or salt fingers.

    python examples/convection3d.py --case rbc      [--device gpu|cpu] [--precision ...]
    python examples/convection3d.py --case fingers

Layer of height H = 96 between two walls, 192 x 192 periodic in x and y,
gravity -z.
  rbc     : heated from below (one scalar, temperature), Ra = 3e5, Pr = 0.71.
            Renders the temperature field as a volume: hot (red) and cold
            (blue) plumes.
  fingers : warm salty water over cold fresh water (two scalars), Le = 4,
            density ratio 2, Ra_S = 2e5. Stably stratified overall, yet salt
            fingers grow because heat diffuses 4x faster than salt. Renders
            the salinity field as a volume: salty (orange), fresh (blue).
Fields (uint8) and frames go to build/media/<case>3d/field_*.npy and
frame_*.png, with meta.json (grid, steps, run time). Re-render with
examples/render3d.py; combine the examples with examples/make_3d_animation.py.
"""
import argparse
import json
import pathlib
import time

import numpy as np

import lattiflow
from progress import Progress, run
from render3d import render_volume, to_uint8

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--case", choices=["rbc", "fingers"], required=True)
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--height", type=int, default=96, help="layer height H (width 2H)")
p.add_argument("--warmup", type=int, help="steps before the first frame")
p.add_argument("--frames", type=int, default=60)
p.add_argument("--every", type=int, help="steps between frames")
args = p.parse_args()
H = args.height
out = pathlib.Path(f"build/media/{args.case}3d")
out.mkdir(parents=True, exist_ok=True)

if args.case == "rbc":
    # Ra = g beta dT H^3 / (nu kappa), dT = 1; free-fall speed sqrt(g beta dT H) = 0.05
    Ra, Pr, Uf = 3e5, 0.71, 0.05
    nu = Uf * H * np.sqrt(Pr / Ra)
    kappa = nu / Pr
    scalars = [(kappa, Ra * nu * kappa / H**3, 1.0, 0.0)]  # hot bottom, cold top
    title = "Rayleigh-Benard convection, Ra = 3e5"
    warmup, every = args.warmup or 30_000, args.every or 400
else:
    nu, Le, R, RaS = 0.05, 4.0, 2.0, 2e5
    kT, kS = nu, nu / Le
    gbS = RaS * nu * kS / H**3
    scalars = [(kT, R * gbS, 0.0, 1.0),   # temperature: warm on top (stable)
               (kS, -gbS, 0.0, 1.0)]      # salinity: salty on top (unstable; salt is heavy)
    title = "Salt fingers, Ra_S = 2e5, Le = 4"
    warmup, every = args.warmup or 40_000, args.every or 2_000

nx = ny = 2 * H
nz = H + 2
sim = lattiflow.Solver((nx, ny, nz), lattice="D3Q19", tau=3 * nu + 0.5, device=args.device,
                       precision=args.precision)
print(sim, title)
bottom = sim.add_boundary("wall", scalar=[s[2] for s in scalars])
top = sim.add_boundary("wall", scalar=[s[3] for s in scalars])
ids = np.zeros(sim.shape, np.uint8)
ids[:, :, 0], ids[:, :, -1] = bottom, top
sim.geometry = ids
z = np.clip((np.indices(sim.shape)[2] - 0.5) / H, 0, 1)  # 0 at the bottom wall, 1 at the top
noise = np.random.default_rng(1).standard_normal(sim.shape) * np.sin(np.pi * z)
for i, (kap, beta, cb, ct) in enumerate(scalars):
    sim.add_scalar(kap, expansion=beta, reference=0.5 * (cb + ct))
    sim.set_scalar(cb + (ct - cb) * z + 1e-2 * noise, i)  # conduction profile + noise
sim.gravity = (0.0, 0.0, -1.0)

solver_s, t0 = 0.0, time.time()
solver_s += run(sim, warmup, "warm-up: ")
print(f"warm-up {warmup} steps: {solver_s:.1f} s ({sim.mlups:.0f} MLUPS)")
progress = Progress(args.frames * every, "frames: ")
for k in range(args.frames):
    sim.run(every)
    solver_s += sim.run_seconds
    progress.update(sim, every)
    # temperature (rbc) or salinity (fingers), fluid cells only, saved as uint8
    c = to_uint8(sim.scalar(len(scalars) - 1)[:, :, 1:-1])
    np.save(out / f"field_{k:03d}.npy", c)
    render_volume(out / f"frame_{k:03d}.png", c, args.case)
    print(f"frame {k + 1}/{args.frames}, step {sim.time_step}", end="\r")

steps = sim.time_step
meta = dict(case=title, preset=args.case, lattice="D3Q19", grid=[nx, ny, nz], cells=nx * ny * nz, steps=steps,
            precision=args.precision, device=sim.device, scalars=len(scalars),
            solver_seconds=round(solver_s, 1), total_seconds=round(time.time() - t0, 1),
            mlups=round(nx * ny * nz * steps / solver_s / 1e6))
(out / "meta.json").write_text(json.dumps(meta, indent=2))
print("\n", meta)
