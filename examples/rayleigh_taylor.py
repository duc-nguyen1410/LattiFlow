"""Rayleigh-Taylor instability: heavy fluid on top of light fluid (two-phase flow).

    python examples/rayleigh_taylor.py [--device gpu|cpu] [--width 64] [--re 256] [--time 3]
                                       [--gif PATH]

Two fluids that do not mix, the heavy one above the light one, in a box of
width L and height 4 L with walls at the bottom and the top and periodic
sides. Gravity g pulls the heavy fluid down through the light one: a spike of
heavy fluid falls in the middle and bubbles of light fluid rise at the sides.
The numbers of the case, as in He, Chen & Zhang (1999):

    At = (rho_heavy - rho_light) / (rho_heavy + rho_light) = 0.5    Atwood number (density ratio 3)
    Re = sqrt(g L) L / nu = 256                                     Reynolds number, same nu in both fluids
    interface at the start: y = 0.1 L cos(2 pi x / L) above mid-height

Times are in sqrt(L / g). The surface tension is small (it only keeps the
interface smooth), and the Peclet number of the interface, sqrt(g L) L /
mobility, is 1000.

What is solved: the incompressible Navier-Stokes equations with the density
rho(phi) and the force rho(phi) g, and the conservative Allen-Cahn equation
for the phase field phi (0 in the light fluid, 1 in the heavy one), which
keeps the interface 4 cells wide (Solver.add_phase_field).

This example uses lattiflow.Solver in lattice units (lengths in cells, times
in steps): two-phase flow is not wrapped by lattiflow.Simulation yet. The
script chooses sqrt(g L) = 0.04 cells per step and derives g, the viscosity
and the mobility from the numbers above.

Prints the height of the bubble and of the spike above mid-height at each
time unit, and saves rayleigh_taylor.png (the phase field at each time unit);
with --gif PATH also an animation of the phase field (12 frames per time
unit; needs Pillow). The animation shows four periods side by side (the
sides are periodic), which makes a square picture of the 1 : 4 domain.
The default (64 x 256 cells, 3 time units) takes about 5 s on 8 CPU
threads. The finer and longer case (128 x 512 cells, 4 time units) is

    python examples/rayleigh_taylor.py --width 128 --time 4 --device gpu --gif rayleigh_taylor.gif
"""
import argparse
import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--width", type=int, default=64, help="domain width L in cells (height 4 L)")
p.add_argument("--re", type=float, default=256.0, help="sqrt(g L) L / nu")
p.add_argument("--time", type=int, default=3, help="length of the run in sqrt(L / g)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the phase field")
args = p.parse_args()

L, At = args.width, 0.5
U = 0.04                       # sqrt(g L) in lattice units
g = U * U / L
nu = U * L / args.re
rho_l, rho_h = 1.0, (1 + At) / (1 - At)
sim = lattiflow.Solver((L, 4 * L + 2), device=args.device, precision="double")
wall = sim.add_boundary("wall")
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0] = ids[:, -1] = wall                       # walls at the bottom and the top
sim.geometry = ids
sim.add_phase_field(rho_l, rho_h, nu, nu, sigma=5e-5 * L / 256, width=4.0,
                    mobility=U * L / 1000)          # Peclet number 1000
x, j = np.indices(sim.shape)
y = j - 0.5 - 2 * L            # height above mid-depth (walls at y = -2L, 2L)
y0 = 0.1 * L * np.cos(2 * np.pi * x / L)          # interface, heavy fluid above
phi = 0.5 + 0.5 * np.tanh(2 * (y - y0) / 4.0)
rho = rho_l + phi * (rho_h - rho_l)
sim.set_phase(phi, pressure=-g * np.cumsum(rho, axis=1))  # start from hydrostatic pressure
sim.gravity = (0.0, -g)
print(sim, f"At = {At:g}, Re = {args.re:g}, L = {L} cells")

T = int(round(np.sqrt(L / g)))                    # time unit sqrt(L / g) in steps
frames, movie = [], []


def tip(c):
    """Height of the first phi = 0.5 crossing from the bottom in column c."""
    f = sim.phase()[c]
    k = np.argmax(f >= 0.5)
    return (y[c, k - 1] + (0.5 - f[k - 1]) / (f[k] - f[k - 1])) / L


def report(run):
    # bubble (light fluid rising) at x = 0, spike (heavy fluid falling) at x = L/2
    print(f"t* = {sim.time_step // T}: bubble {tip(0):+.3f} L, spike {tip(L // 2):+.3f} L")
    frames.append(sim.phase().T.copy())


run = runner.Runner(sim, stop_step=args.time * T)           # prints the progress lines
run.add_callback(report, runner.EverySteps(T))
if args.gif:
    movie.append(sim.phase().T.copy())                      # the start
    run.add_callback(lambda run: movie.append(sim.phase().T.copy()), runner.EverySteps(T // 12))
run.run()
print(f"{sim.time_step} steps: {sim.num_fluid_cells * sim.time_step / run.solver_seconds / 1e6:.0f} "
      f"MLUPS in the solver, {run.wall_seconds:.1f} s total")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(1, len(frames), figsize=(2 * len(frames), 8), sharey=True,
                           squeeze=False)
    for k, f in enumerate(frames):
        ax[0, k].imshow(f, origin="lower", cmap="RdBu_r", vmin=0, vmax=1)
        ax[0, k].set_title(f"t* = {k + 1}")
        ax[0, k].set_xticks([])
    fig.savefig("rayleigh_taylor.png", dpi=100, bbox_inches="tight")
    print("saved rayleigh_taylor.png")

    if args.gif:                                            # the same colours in every frame
        from matplotlib import animation
        movie = [np.tile(f, (1, 4)) for f in movie]         # four periods: 4 L x 4 L, a square
        fig = plt.figure(figsize=(3.6, 3.6), dpi=100)       # 360 x 360 pixels
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(movie[0], origin="lower", cmap=plt.get_cmap("RdBu_r", 16), vmin=0, vmax=1)
        film = animation.FuncAnimation(fig, lambda k: im.set_data(movie[k]), frames=len(movie))
        film.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(movie)} frames)")
