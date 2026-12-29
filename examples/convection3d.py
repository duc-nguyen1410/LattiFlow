"""3D buoyancy-driven flows (D3Q19): Rayleigh-Benard convection or salt fingers.

    python examples/convection3d.py --case rbc      [--device gpu|cpu] [--precision ...]
    python examples/convection3d.py --case fingers

Layer of height H (96 cells) between two walls, 2 H x 2 H periodic in x and
y, gravity -z.
  rbc     : heated from below (one scalar, temperature), Ra = 3e5, Pr = 0.71.
            Renders the temperature field as a volume: hot (red) and cold
            (blue) plumes.
  fingers : warm salty water over cold fresh water (two scalars), Le = 4,
            density ratio R = 2, Ra_S = 2e5. Stably stratified overall, yet salt
            fingers grow because heat diffuses 4x faster than salt. Renders
            the salinity field as a volume: salty (orange), fresh (blue).

Both are set up with lattiflow.Simulation in free-fall units of the
temperature: lengths in H, velocities in U = sqrt(g beta_T dT H), times in
H / U, T in the difference dT between the walls and S in dS. With
Ra = g beta_T dT H^3 / (nu kappa_T), Pr = nu / kappa_T, Le = kappa_T / kappa_S
and R = beta_T dT / (beta_S dS) (so Ra_S = Ra Le / R) the equations are

    du/dt + u.grad u = -grad p + sqrt(Pr / Ra) lap u + [(T - 1/2) - (S - 1/2) / R] e_z
    dT/dt + u.grad T = 1 / sqrt(Ra Pr) lap T
    dS/dt + u.grad S = 1 / (Le sqrt(Ra Pr)) lap S      (fingers only; rbc has no S)
    rbc: T = 1 on the bottom wall, 0 on the top; fingers: T = S = 0 on the bottom, 1 on the top

Fields (uint8) and frames go to build/media/<case>3d/field_*.npy and
frame_*.png, with meta.json (grid, steps, run time; the grid with its two
layers of wall cells is that of sim.solver).
Re-render with examples/render3d.py; combine the examples with
examples/make_3d_animation.py. Needs the Python package vtk.
"""
import argparse
import json
import pathlib
import time

import numpy as np

import lattiflow as lf
from lattiflow import runner
from render3d import render_volume, to_uint8

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--case", choices=["rbc", "fingers"], required=True)
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--height", type=int, default=96, help="cells across the layer height H (width 2H)")
p.add_argument("--warmup", type=int, help="steps before the first frame")
p.add_argument("--frames", type=int, default=60)
p.add_argument("--every", type=int, help="steps between frames")
args = p.parse_args()
H = args.height
out = pathlib.Path(f"build/media/{args.case}3d")
out.mkdir(parents=True, exist_ok=True)
for old in [*out.glob("field_*.npy"), *out.glob("frame_*.png")]:      # of an earlier run
    old.unlink()

if args.case == "rbc":
    Ra, Pr = 3e5, 0.71
    nu = (Pr / Ra) ** 0.5                 # viscosity: the coefficient in front of lap u
    kappa = (Ra * Pr) ** -0.5             # diffusivity: the coefficient in front of lap T
    # name, diffusivity, buoyancy coefficient, value on the bottom wall, value on the top wall
    scalars = [("T", kappa, 1.0, 1.0, 0.0)]            # hot bottom, cold top
    speed, lattice_speed = 1.0, 0.05      # the free-fall speed is 0.05 cells per time step
    title = "Rayleigh-Benard convection, Ra = 3e5"
    warmup, every = 30_000 if args.warmup is None else args.warmup, args.every or 400
else:
    Ra, Pr, Le, R = 1e5, 1.0, 4.0, 2.0    # Rayleigh number of the salt: Ra Le / R = 2e5
    nu = (Pr / Ra) ** 0.5                 # viscosity: the coefficient in front of lap u
    kappa = (Ra * Pr) ** -0.5             # diffusivity of the temperature: in front of lap T
    scalars = [("T", kappa, 1.0, 0.0, 1.0),            # temperature: warm on top (stable)
               ("S", kappa / Le, -1.0 / R, 0.0, 1.0)]  # salinity: salty on top (unstable; salt is heavy)
    # The time step is the one that makes the viscosity 0.05 cells^2 per step. The speed
    # 0.4 U is then lattice_speed cells per step (0.066 with 96 cells; fewer than 64 cells
    # put it above 0.1 and Simulation warns). The fingers are much slower than U.
    speed = 0.4
    lattice_speed = speed * 0.05 / (nu * H)
    title = "Salt fingers, Ra_S = 2e5, Le = 4"
    warmup, every = 40_000 if args.warmup is None else args.warmup, args.every or 2_000

# ref_length, ref_velocity: the reference length (the layer height) and the largest speed
# expected, which is lattice_velocity cells per time step.
sim = lf.Simulation((2.0, 2.0, 1.0), ref_length=1.0, cells=H, ref_velocity=speed,
                    lattice_velocity=lattice_speed, viscosity=nu, density=1.0,
                    periodic=(True, True, False),      # periodic in x and y, walls in z
                    lattice="D3Q19", device=args.device, precision=args.precision)
for name, diffusivity, buoyancy, bottom, top in scalars:   # the term buoyancy (C - reference) e_z
    sim.add_scalar(diffusivity, buoyancy=(0.0, 0.0, buoyancy), reference=0.5 * (bottom + top),
                   name=name)
sim.set_boundary("z-", "wall", scalar={s[0]: s[3] for s in scalars})
sim.set_boundary("z+", "wall", scalar={s[0]: s[4] for s in scalars})
print(sim, title)
x, y, z = np.meshgrid(*sim.coordinates(), indexing="ij")   # z: 0 at the bottom wall, 1 at the top
# the random numbers of the grid with its two layers of wall cells, as before Simulation was used
noise = np.random.default_rng(1).standard_normal((2 * H, 2 * H, H + 2))[:, :, 1:-1] * np.sin(np.pi * z)
for name, diffusivity, buoyancy, bottom, top in scalars:
    sim.set_scalar(bottom + (top - bottom) * z + 1e-2 * noise, name)  # conduction profile + noise


def save_frame(run):
    """Temperature (rbc) or salinity (fingers) on the fluid cells, saved as uint8 and rendered."""
    k = (run.step - warmup) // every - 1
    c = to_uint8(sim[scalars[-1][0]])
    np.save(out / f"field_{k:03d}.npy", c)
    render_volume(out / f"frame_{k:03d}.png", c, args.case)
    print(f"frame {k + 1}/{args.frames}, step {run.step}", end="\r")


t0 = time.time()
run = runner.Runner(sim, stop_step=warmup + args.frames * every)   # prints the progress lines
run.add_callback(save_frame, runner.AtSteps([warmup + (k + 1) * every for k in range(args.frames)]))
run.run()

solver, steps = sim.solver, sim.steps
cells = int(np.prod(solver.shape))                         # with the two layers of wall cells
meta = dict(case=title, preset=args.case, lattice="D3Q19", grid=list(solver.shape), cells=cells, steps=steps,
            precision=args.precision, device=solver.device, scalars=len(scalars),
            solver_seconds=round(run.solver_seconds, 1), total_seconds=round(time.time() - t0, 1),
            mlups=round(cells * steps / run.solver_seconds / 1e6))
(out / "meta.json").write_text(json.dumps(meta, indent=2))
print("\n", meta)
