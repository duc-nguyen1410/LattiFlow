"""Cylinder at Re = 100 as an immersed (IBM) body on a refined grid.

    python examples/cylinder_refined_ibm.py [--steps 20000] [--moving]

The channel is a coarse level-0 grid; a level-1 box covers the cylinder and
its near wake, and the cylinder's markers live on level 1 (D = 20 fine
cells). Prints the drag coefficient, lift amplitude and Strouhal number.
With --moving the cylinder instead crosses fluid at rest at speed U (towed
cylinder), covered by a refinement box along its whole path.
Guide: docs/refined-ibm-guide.md.
"""
import argparse

import numpy as np

import lattiflow as lf
from progress import Progress

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--steps", type=int, default=20_000, help="level-0 time steps")
p.add_argument("--moving", action="store_true", help="towed cylinder in fluid at rest")
args = p.parse_args()

D0, U, RE = 10.0, 0.06, 100.0         # diameter (level-0 cells), speed, Reynolds number
NX, NY = 384, 64                      # level-0 grid
nu_fine = U * 2 * D0 / RE             # viscosity in level-1 units (D = 20 fine cells)
tau0 = 1.5 * nu_fine + 0.5            # level 0: nu_0 = nu_fine / 2
CX, CY = (60.0 if not args.moving else 40.0), NY / 2 + 0.5

sim = lf.RefinedSolver((NX, NY), tau=tau0, device=args.device)
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0 if args.moving else U, 0))
outlet = sim.add_boundary("pressure_extrapolated")
cyl = sim.add_geometry(lf.circle((CX, CY), D0 / 2), method="ibm",
                       velocity=(U, 0) if args.moving else None)


def geometry(x, y):
    ids = np.zeros(x.shape, np.uint8)
    ids[(y < 1) | (y > NY - 1)] = wall
    ids[x < 1] = inlet
    ids[x > NX - 1] = outlet
    return ids


if args.moving:  # stop 6 diameters before the outlet
    args.steps = min(args.steps, int((NX - CX - 6 * D0) / U))
path = U * args.steps if args.moving else 0.0
box = ((CX - 2 * D0, CY - 2 * D0), (CX + path + 8 * D0, CY + 2 * D0), 1)
sim.build(geometry=geometry, refine=[box], refine_near={cyl: 1})
if not args.moving:
    sim.set_uniform(1.0, (U, 0))
print(f"{sim.num_levels} levels, {len(sim.blocks)} blocks, body on level {sim.body_level(cyl)}, "
      f"tau_0 = {tau0:.4f}, tau_1 = {sim.tau(1):.4f}")

every, t, cd, cl = 10, [], [], []
progress = Progress(args.steps // every * every)
for k in range(args.steps // every):
    sim.run(every)
    progress.update(sim, every)
    (fx, fy), _ = sim.boundary_force(cyl)          # level-0 units, last level-0 step
    t.append((k + 1) * every)
    cd.append(-2 * fx / (U * U * D0) if args.moving else 2 * fx / (U * U * D0))
    cl.append(2 * fy / (U * U * D0))
t, cd, cl = map(np.array, (t, cd, cl))
half = t > t[-1] / 2
print(f"mean C_D (second half) = {cd[half].mean():.4f}, C_L amplitude = "
      f"{0.5 * np.ptp(cl[half]):.4f}")
v = cl[half] - cl[half].mean()
up = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
if not args.moving and len(up) > 2:  # needs a developed wake (default 20 000 steps)
    print(f"St = {D0 / (np.diff(t[half][up]).mean() * U):.4f}")
if args.moving:
    print(f"body moved {sim.body_displacement(cyl)[0]:.1f} level-0 cells")
