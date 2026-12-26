"""The drag of a sphere at Re = 100 on refined grids and with levels that follow the flow, in 3D: the second table of "Adaptive
refinement" in the grid refinement guide. One line per call: cells (mean over the run), cell updates, drag coefficient
(mean over the last period of the sound between inlet and outlet) and time.

    python docs/user-guide/sphere_follow.py GRID [--device gpu] [--time 30]

Lengths in diameters D, speeds in U: a box of 16 x 8 x 8 D with 12 cells per diameter on level 0 and 48 on level 2.
GRID  boxes    level 1 in the near wake, level 2 around the sphere
      wake     level 2 in the whole near wake
      0.1 ...  set_adaptive_refinement(vorticity=0.1, max_level=2)
Made for a GPU: 0.1 needs 5 GB of its memory, 0.02 needs 10 GB.
"""
import argparse
import math

import lattiflow as lf

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("grid", metavar="GRID")
p.add_argument("--device", default="auto")
p.add_argument("--time", type=float, default=30.0, help="length of the run, D / U")
a = p.parse_args()

h, speed, length = 1 / 12, 0.06, 16.0               # cell size of level 0, U in lattice units; boxes end one cell inside blocks
boxes = {"boxes": [((-1 + h, -1 + h, -1 + h), (3 - h, 1 - h, 1 - h), 1),
                   ((-0.75 + h, -0.75 + h, -0.75 + h), (1 - h, 0.75 - h, 0.75 - h), 2)],
         "wake": [((-1.5 + h, -1.25 + h, -1.25 + h), (6 - h, 1.25 - h, 1.25 - h), 2)]}
follow = a.grid not in boxes
sim = lf.Simulation(
    x=(-4 + h, length - 4 - h), y=(-4 + h, 4 - h), z=(-4 + h, 4 - h), ref_length=1.0, cells=12, ref_velocity=1.0,
    viscosity=0.01, density=1.0, lattice_velocity=speed, periodic=(False, False, False), device=a.device,
    refine=boxes.get(a.grid, []))
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0, 0.0))
sim.set_boundary("x+", "pressure_extrapolated")
for side in ("y-", "y+", "z-", "z+"):
    sim.set_boundary(side, "free_slip")
sphere = sim.add_geometry(lf.sphere(centre=(0.0, 0.0, 0.0), radius=0.5, subdivisions=5))
sim.set_velocity((1.0, 0.0, 0.0))
if follow:
    sim.set_adaptive_refinement(vorticity=float(a.grid), max_level=2)

PIECE, PERIOD = 0.25, 4 * length * speed * math.sqrt(3)  # D / U: time between two samples, period of the sound
drag, cells, updates, seconds = [], [], 0.0, 0.0
for _ in range(round(a.time / PIECE)):
    sim.run(time=PIECE)
    seconds += sim.solver.run_seconds
    updates += sim.solver.run_seconds * sim.solver.mlups * 1e6
    drag.append(sim.force(sphere)[0] * 8 / math.pi)     # F / (rho U^2 / 2 * pi D^2 / 4)
    cells.append(sim.solver.num_cells)

late = drag[-math.floor(PERIOD / PIECE):]
row = [f"{a.grid:6s} time {a.time:g} cells {sum(cells) / len(cells):9.0f} updates {updates:.4e} Cd {sum(late) / len(late):.5f} "
       f"solver_s {seconds:7.2f} {sim.solver.device}"]
if follow:
    r = sim.solver._c.adaptive_report()                   # its parts: looking at the flow, new blocks
    spent = sum(r[k] for k in ("find", "leaves", "tables", "arrays", "transfer"))
    row.append(f"looks {r['checks']} changes {r['changes']} in {spent:.2f} s ({spent / seconds:.1%})")
print(" ".join(row), flush=True)
