"""Rayleigh-Benard convection: a layer of fluid heated from below.

    python examples/rayleigh_benard.py [--device gpu|cpu] [--rayleigh 1e5] [--prandtl 0.71]
                                       [--cells 64] [--time 60] [--gif PATH]

A layer of height H between a hot bottom wall and a cold top wall, periodic
in x with length 4 H. The inputs are the two dimensionless numbers

    Ra = g beta dT H^3 / (nu kappa)    Rayleigh number
    Pr = nu / kappa                    Prandtl number

and the equations are solved in free-fall units: lengths in H, temperatures
in the difference dT between the walls, velocities in the free-fall speed
U = sqrt(g beta dT H), times in H / U:

    du/dt + u.grad u = -grad p + sqrt(Pr / Ra) lap u + (T - 1/2) e_y
    dT/dt + u.grad T = 1 / sqrt(Ra Pr) lap T
    T = 1 on the bottom wall (y = 0), T = 0 on the top wall (y = 1), u = 0 on both

The script computes the two coefficients from Ra and Pr and gives them to
lattiflow.Simulation as the viscosity and the diffusivity; the buoyancy
coefficient is 1.

Prints the Nusselt number Nu (heat flux through the layer over the flux by
conduction alone) in two ways that agree when the flow is steady: from the
volume average, Nu = 1 + <v T> / kappa, and from the temperature gradient at
the walls. Saves rayleigh_benard.png (temperature); with --gif PATH also an
animation of the temperature over the whole run (50 frames; needs Pillow).

The default (Ra = 1e5, 256 x 64 cells, 60 free-fall times) takes about 30 s
on 8 CPU threads. At this Rayleigh number the flow in this box does not
become steady: Nu changes in time, with a mean of 5.2 over the second half
of the run (4.6 to 5.2 with other noise at the start). A finer run with an animation, for a GPU:

    python examples/rayleigh_benard.py --cells 128 --device gpu --gif rayleigh_benard.gif

A check with a known number: `--rayleigh 1e4 --cells 32
--length 2 --precision double` gives Nu = 2.6462, the value of the same case
in docs/units-guide.md.
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--rayleigh", type=float, default=1e5)
p.add_argument("--prandtl", type=float, default=0.71)
p.add_argument("--cells", type=int, default=64, help="cells across the layer height")
p.add_argument("--length", type=float, default=4.0, help="length of the layer in heights")
p.add_argument("--time", type=float, default=60.0, help="length of the run in free-fall times")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the temperature")
args = p.parse_args()

Ra, Pr = args.rayleigh, args.prandtl
nu = (Pr / Ra) ** 0.5            # viscosity: the coefficient in front of lap u
kappa = (Ra * Pr) ** -0.5        # diffusivity: the coefficient in front of lap T

# length, velocity, density: the reference length (the layer height), the largest
# speed expected (it fixes the time step) and the density, in the units chosen.
sim = lattiflow.Simulation((args.length, 1.0), length=1.0, cells=args.cells, velocity=1.0,
                           viscosity=nu, density=1.0,
                           periodic=(True, False),          # periodic in x, walls in y
                           device=args.device, precision=args.precision)
T = sim.add_scalar(kappa, buoyancy=(0.0, 1.0), reference=0.5)   # the term (T - 1/2) e_y
sim.set_boundary("y-", "wall", scalar=1.0)                  # hot bottom wall
sim.set_boundary("y+", "wall", scalar=0.0)                  # cold top wall
print(sim)
print(f"Rayleigh-Benard, Ra = {Ra:g}, Pr = {Pr:g}: viscosity {nu:.5g}, diffusivity {kappa:.5g}")

# Start: the conduction profile T = 1 - y, with small noise so that convection can begin.
x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
sim.set_scalar(1.0 - y, T)
sim.add_noise(scalars=1e-3)


def nusselt():
    """Nu = 1 + <v T> / kappa, the average over all fluid cells."""
    return 1.0 + (sim.velocity()[1] * sim.scalar(T)).mean() / kappa


t, nu_t = [], []
run = runner.Runner(sim, stop_time=args.time)               # prints the progress lines
run.add_callback(lambda run: (t.append(sim.time), nu_t.append(nusselt())),
                 runner.EveryTime(0.5))
frames = []                                                 # temperature fields for --gif
if args.gif:
    run.add_callback(lambda run: frames.append(sim.scalar(T)), runner.EveryTime(args.time / 50))
run.run()
steps = sim.solver.time_step
print(f"{steps} steps: {sim.solver.num_fluid_cells * steps / run.solver_seconds / 1e6:.0f} MLUPS "
      f"in the solver, {run.wall_seconds:.1f} s total")

late = np.array(nu_t[len(nu_t) // 2:])                      # second half of the run
wall = sim.solver.nusselt(T)["wall"]                        # from dT/dy at the two walls
print(f"Nusselt number Nu = {nusselt():.4f} (volume average), {wall:.4f} (at the walls); "
      f"second half of the run: mean {late.mean():.4f}, changes by {np.ptp(late):.1e}")
print(f"largest speed {np.abs(sim.velocity()).max():.3f} free-fall speeds")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(10, 2.9), constrained_layout=True)
    im = ax.imshow(sim.scalar(T).T, origin="lower", cmap="RdBu_r", vmin=0, vmax=1,
                   extent=(0, args.length, 0, 1))
    ax.set_title(f"Rayleigh-Bénard convection, Ra = {Ra:g}, Pr = {Pr:g}: temperature "
                 f"(Nu = {nusselt():.2f})")
    ax.set_xlabel("x / H"), ax.set_ylabel("y / H")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig("rayleigh_benard.png", dpi=110)
    print("saved rayleigh_benard.png")

    if args.gif:                                            # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(4.8, 4.8 / args.length), dpi=100)   # 480 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 32),
                       vmin=0, vmax=1)
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k].T),
                                        frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(frames)} frames)")
