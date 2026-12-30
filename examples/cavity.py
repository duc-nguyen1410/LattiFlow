"""Lid-driven cavity at Re = 100, compared with Ghia, Ghia & Shin (1982).

    python examples/cavity.py [--device gpu|cpu] [--reynolds 100|400|1000] [--cells 64]
                              [--time 40]

A square box of side L filled with fluid. Three walls are at rest and the
lid (the top wall) slides to the right at the speed U. The one input is the
Reynolds number Re = U L / nu. With lengths in L, velocities in U and times
in L / U the equations are

    du/dt + u.grad u = -grad p + (1 / Re) lap u,    div u = 0
    u = (1, 0) on the lid y = 1, u = 0 on the other three walls

so the script gives 1 / Re to lattiflow.Simulation as the viscosity.

The run stops when the flow is steady (the velocity on the vertical centre
line changes by less than 1e-6 U in one time unit L / U) or after --time.
The horizontal velocity on the vertical centre line x = 1/2 is then compared
with the table of Ghia, Ghia & Shin (1982) for Re = 100, 400 and 1000. The
values are read from examples/cavity.cpp, the C++ version of this example,
which holds the table.

Prints the largest deviation from the table and saves cavity.png (speed and
streamlines, and the centre-line profile). The default prints a largest
deviation of 0.0054 U with 64 x 64 cells and takes about 5 s on 8 CPU
threads.
"""
import argparse
import pathlib
import re

import numpy as np

import lattiflow as lf
from lattiflow import runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--reynolds", type=int, default=100, choices=(100, 400, 1000))
p.add_argument("--cells", type=int, default=64, help="cells along a side of the cavity")
p.add_argument("--time", type=float, default=40.0, help="longest run in L / U")
args = p.parse_args()

Re = args.reynolds
nu = 1.0 / Re                    # viscosity: the coefficient in front of lap u

# ref_length, ref_velocity, density: the reference length (the side of the cavity), the largest
# speed expected (the lid speed; it fixes the time step) and the density, in the units chosen.
sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=args.cells, ref_velocity=1.0,
                    viscosity=nu, density=1.0,
                    periodic=(False, False),                # four walls
                    device=args.device, precision=args.precision)
sim.set_boundary("y+", "wall", velocity=(1.0, 0.0))         # the lid; the other faces rest
print(sim)

x, y = sim.coordinates()
middle = len(x) // 2


def centre_line():
    """u on the line x = 1/2: the mean of the two columns of cells next to it. With an odd number
    of cells the line goes through a column: this one and half of its two neighbours."""
    u = sim.velocity()[0]
    if len(x) % 2:
        return 0.25 * (u[middle - 1] + 2 * u[middle] + u[middle + 1])
    return 0.5 * (u[middle - 1] + u[middle])


profile = [centre_line()]


def steady(run):
    profile.append(centre_line())
    if np.abs(profile[-1] - profile[-2]).max() < 1e-6:
        run.stop("steady")


run = runner.Runner(sim, stop_time=args.time)               # prints the progress lines
run.add_callback(steady, runner.EveryTime(1.0))
run.run()
if len(profile) < 2:                     # a run shorter than one time unit
    profile.append(centre_line())
change = np.abs(profile[-1] - profile[-2]).max()
print(f"stopped at t = {sim.time:.1f} L / U ({run.stop_reason}): the centre-line velocity "
      f"changed by {change:.1e} U in the last time unit")

# The table: (y, u / U) for each Reynolds number, from the C++ example.
source = (pathlib.Path(__file__).parent / "cavity.cpp").read_text()
block = re.search(r"\{%d,\s*\{(.*?)\}\}\}" % Re, source, re.S).group(1)
ghia = np.array(re.findall(r"\{\s*([-\d.]+),\s*([-\d.]+)", block), dtype=float)[::-1]

# LattiFlow at the heights of the table: linear interpolation between the cell centres,
# with the wall values at y = 0 and y = 1.
u = np.interp(ghia[:, 0], np.r_[0.0, y, 1.0], np.r_[0.0, centre_line(), 1.0])
print("     y      Ghia  LattiFlow")
for (yy, ug), ul in zip(ghia, u):
    print(f"{yy:6.4f}  {ug:8.5f}  {ul:9.5f}")
print(f"largest deviation from Ghia, Ghia & Shin (1982) at Re = {Re}: "
      f"max |u - u_Ghia| / U = {np.abs(u - ghia[:, 1]).max():.4f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.2), constrained_layout=True)
    velocity = sim.velocity()
    viz.plot_speed(velocity, sim.units.dx, ax=a, x=x, y=y)
    viz.plot_streamlines(velocity, sim.units.dx, ax=a, x=x, y=y, color="white")
    a.set_title(f"Re = {Re}: speed / U and streamlines")
    a.set_xlabel("x / L"), a.set_ylabel("y / L")
    b.plot(centre_line(), y, label=f"LattiFlow, {args.cells} x {args.cells} cells")
    b.plot(ghia[:, 1], ghia[:, 0], "o", mfc="none", label="Ghia, Ghia & Shin (1982)")
    b.set_xlabel("u / U on the line x = L / 2"), b.set_ylabel("y / L")
    b.legend(frameon=False)
    fig.savefig("cavity.png", dpi=110)
    print("saved cavity.png")
