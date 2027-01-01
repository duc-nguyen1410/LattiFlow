"""Warm cylinder in a cool stream: how much heat the flow carries away.

    python examples/heated_cylinder.py [--device gpu|cpu] [--re 100] [--prandtl 0.7]
                                       [--cells 32] [--time 60] [--gif PATH]

Lengths are in cylinder diameters D, velocities in the speed U of the stream,
so times are in D / U. The temperature is 0 in the stream and 1 on the
cylinder. It does not act on the flow:

    du/dt + u.grad u = -grad p + 1 / Re lap u
    dT/dt + u.grad T = 1 / (Re Pr) lap T
    u = 0 and T = 1 on the cylinder, u = (1, 0) and T = 0 in the stream

The Nusselt number is the heat q that leaves the cylinder, per time and per
length of the cylinder, over the heat that conduction with the slope 1 / D
would carry:

    Nu = q / (pi kappa (T_cylinder - T_stream)),   kappa = 1 / (Re Pr)

`sim.scalar_flux` gives q. At Re = 100 the flow sheds vortices, and Nu is the
mean over whole shedding periods in the second half of the run.

Published values for an unbounded stream and Pr = 0.7: Nu = 2.46 and 3.28 at
Re = 20 and 40, 5.02 at Re = 100 (Deka and Sen 2024, arXiv 2403.02293, tables 8
and 9), 5.09 at Re = 100 (Golani and Dhiman 2014, table 3). This script gives
5.26 with 32 cells across the cylinder and 5.15 with 48. For the temperature the
surface follows the cell faces, so the error falls slowly and not evenly with
the cell size.

Saves heated_cylinder.png (the temperature); with --gif PATH also an animation
of the last 12 D / U (48 frames; needs Pillow). The default takes a few
minutes on the CPU. Finer:

    python examples/heated_cylinder.py --device gpu --cells 48 --gif heated_cylinder.gif
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--re", type=float, default=100.0, help="Reynolds number U D / viscosity")
p.add_argument("--prandtl", type=float, default=0.7, help="viscosity / thermal diffusivity; 0.7: air")
p.add_argument("--cells", type=int, default=32, help="cells across the cylinder diameter")
p.add_argument("--time", type=float, default=60.0, help="length of the run in D / U")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the temperature")
args = p.parse_args()

nu = 1 / args.re                 # viscosity: the coefficient in front of lap u
kappa = nu / args.prandtl        # diffusivity: the coefficient in front of lap T

# A wide box, so that its sides do not matter: 44 D high. The cells are eight times larger far
# away than at the cylinder. Each entry: lower corner, upper corner, level (each halves the cells).
boxes = [((-7.9, -5.9), (27.9, 5.9), 1), ((-3.9, -3.9), (11.9, 3.9), 2), ((-1.9, -1.9), (3.9, 1.9), 3)]
sim = lf.Simulation(x=(-20, 40), y=(-22, 22), ref_length=1.0, cells=args.cells / 8,   # cells of level 0
                    ref_velocity=1.0, viscosity=nu, density=1.0, periodic=(False, False),
                    refine=boxes, device=args.device, precision=args.precision)
sim.add_scalar(kappa, name="T")
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0), scalar={"T": 0.0})   # the cool stream
sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)
sim.set_boundary("y-", "free_slip")
sim.set_boundary("y+", "free_slip")
sim.set_velocity((1.0, 0.05))                               # the small cross-flow starts the shedding
cylinder = sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5), scalar={"T": 1.0})
print(sim)

nusselt, lift = [], []


def record(run):
    nusselt.append(sim.scalar_flux(cylinder, "T") / (np.pi * kappa))   # T_cylinder - T_stream = 1
    lift.append(2 * sim.force(cylinder)[1])


run = runner.Runner(sim, stop_time=args.time)
run.add_callback(record, runner.EveryTime(0.1))
frames = []                                                 # the temperature for --gif
if args.gif:
    run.add_callback(lambda run: sim.time > args.time - 12 and frames.append(sim.scalar("T", level=2)),
                     runner.EveryTime(0.25))
run.run()

# Whole shedding periods in the second half of the run: the lift passes its mean once per period. It is
# smoothed over 2 D / U first, because the sudden start also sends sound waves through the box.
late = len(lift) // 2
side = np.convolve(lift, np.ones(20) / 20, "valid")[late:]
side -= side.mean()
up = late + np.flatnonzero((side[:-1] < 0) & (side[1:] >= 0))
if np.ptp(side) > 0.4 and len(up) > 1:             # 0.73 at Re = 100; 0.17 is left of the start at Re = 20 and 40
    mean, over = np.mean(nusselt[up[0]:up[-1]]), f"mean over {len(up) - 1} periods of the lift"
else:
    mean, over = nusselt[-1], "at the end of the run"
print(f"Re = {args.re:g}, Pr = {args.prandtl:g}: Nusselt number {mean:.3f} ({over})")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    def draw(ax, T):
        """The temperature near the cylinder; the cylinder itself in grey."""
        ax.add_patch(plt.Circle((0, 0), 0.5, color="0.5", zorder=2))
        ax.set_xlim(-3, 15), ax.set_ylim(-3.5, 3.5)
        return ax.imshow(T.T, origin="lower", cmap="inferno", vmin=0, vmax=0.6, interpolation="bilinear",
                         extent=(-20, 40, -22, 22), aspect="equal")

    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    fig.colorbar(draw(ax, sim["T"]), ax=ax, label="temperature", extend="max")
    ax.set_title(f"Re = {args.re:g}, Pr = {args.prandtl:g}: Nu = {mean:.2f}")
    ax.set_xlabel("x / D"), ax.set_ylabel("y / D")
    fig.savefig("heated_cylinder.png", dpi=130)
    print("saved heated_cylinder.png")

    if args.gif:
        from matplotlib import animation
        fig = plt.figure(figsize=(5.4, 2.1), dpi=100)       # 540 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        image = draw(ax, frames[0])
        image.set_cmap(plt.get_cmap("inferno", 40))         # few colours: a small file
        movie = animation.FuncAnimation(fig, lambda k: image.set_data(frames[k].T), frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=12))
        print(f"saved {args.gif} ({len(frames)} frames)")
