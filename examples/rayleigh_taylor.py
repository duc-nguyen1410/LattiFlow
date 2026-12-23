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
interface smooth): the Bond number (rho_heavy - rho_light) g L^2 / sigma is
16384. The Peclet number of the interface, sqrt(g L) L / mobility, is 1000.

What is solved: the incompressible Navier-Stokes equations with the density
rho(phi) and the force rho(phi) g, and the conservative Allen-Cahn equation
for the phase field phi (0 in the light fluid, 1 in the heavy one), which
keeps the interface 4 cells wide (Solver.add_phase_field).

The box, the walls and gravity are set up with lattiflow.Simulation, with L,
sqrt(g L) and rho_light as the units of length, velocity and density; the
viscosity, the surface tension and the mobility follow from the numbers
above, and sqrt(g L) is 0.04 cells per step. Two-phase flow is not wrapped by
Simulation yet: the script calls add_phase_field, set_phase and phase on
sim.solver in lattice units, with the values converted by sim.units.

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

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--width", type=int, default=64, help="domain width L in cells (height 4 L)")
p.add_argument("--re", type=float, default=256.0, help="sqrt(g L) L / nu")
p.add_argument("--time", type=int, default=3, help="length of the run in sqrt(L / g)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the phase field")
args = p.parse_args()

At, Re, Pe, Bo = 0.5, args.re, 1000.0, 16384.0     # Atwood, Reynolds, Peclet and Bond numbers
L, g, rho_l = 1.0, 1.0, 1.0    # width, gravity, density of the light fluid: the units
U = np.sqrt(g * L)             # velocity scale
rho_h = rho_l * (1 + At) / (1 - At)
nu = U * L / Re                # viscosity, the same in both fluids
mobility = U * L / Pe          # mobility of the interface
sigma = (rho_h - rho_l) * g * L**2 / Bo             # surface tension
dx = L / args.width            # cell size

# The sides are periodic, so x may start anywhere: half a cell left of 0 puts a column of cells
# on x = 0, the axis of the bubble, and one on x = L / 2, the axis of the spike.
# ref_length, ref_velocity: the reference length and velocity; lattice_velocity: U in cells per step
sim = lf.Simulation(x=(-dx / 2, L - dx / 2), y=(-2 * L, 2 * L), ref_length=L, cells=args.width,
                    ref_velocity=U, lattice_velocity=0.04, viscosity=nu, density=rho_l,
                    periodic=(True, False),         # walls at the bottom and the top
                    device=args.device, precision="double")
units, solver = sim.units, sim.solver
# The two fluids, on sim.solver in lattice units (the interface width is in cells).
solver.add_phase_field(units.to_lattice(rho_l, "density"), units.to_lattice(rho_h, "density"),
                       units.to_lattice(nu, "viscosity"), units.to_lattice(nu, "viscosity"),
                       sigma=units.to_lattice(sigma, "force_per_length"), width=4.0,
                       mobility=units.to_lattice(mobility, "viscosity"))
# Positions of all cells of the solver: it has one row of wall cells below and one above the box.
i, j = np.indices(solver.shape)
x = sim.lower[0] + (i + 0.5 - sim.origin[0]) * dx
y = sim.lower[1] + (j + 0.5 - sim.origin[1]) * dx   # height above mid-depth (walls at y = -2L, 2L)
y0 = 0.1 * L * np.cos(2 * np.pi * x / L)            # interface, heavy fluid above
phi = 0.5 + 0.5 * np.tanh(2 * (y - y0) / (4.0 * dx))
rho = rho_l + phi * (rho_h - rho_l)
# Start from the hydrostatic pressure. In lattice units (cell size 1) it is -g times the density
# summed over the cells from the bottom.
g_cells = units.to_lattice(g, "acceleration")
solver.set_phase(phi, pressure=-g_cells * np.cumsum(units.to_lattice(rho, "density"), axis=1))
sim.set_gravity((0.0, -g))                          # with a phase field: the force rho(phi) g
print(sim)
print(f"Rayleigh-Taylor, At = {At:g}, Re = {Re:g}, L = {args.width} cells")

T = units.steps(np.sqrt(L / g))                     # time unit sqrt(L / g) in steps
frames, movie = [], []


def tip(c):
    """Height of the first phi = 0.5 crossing from the bottom in column c, in L."""
    f = solver.phase()[c]
    k = np.argmax(f >= 0.5)
    return (y[c, k - 1] + dx * (0.5 - f[k - 1]) / (f[k] - f[k - 1])) / L


def report(run):
    # bubble (light fluid rising) at x = 0, spike (heavy fluid falling) at x = L/2
    print(f"t* = {solver.time_step // T}: bubble {tip(0):+.3f} L, "
          f"spike {tip(args.width // 2):+.3f} L")
    frames.append(solver.phase().T.copy())


run = runner.Runner(sim, stop_step=args.time * T)           # prints the progress lines
run.add_callback(report, runner.EverySteps(T))
if args.gif:
    movie.append(solver.phase().T.copy())                   # the start
    run.add_callback(lambda run: movie.append(solver.phase().T.copy()), runner.EverySteps(T // 12))
run.run()
steps = solver.time_step
print(f"{steps} steps: {solver.num_fluid_cells * steps / run.solver_seconds / 1e6:.0f} "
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
