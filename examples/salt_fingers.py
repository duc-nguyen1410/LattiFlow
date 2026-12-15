"""Salt fingers: warm salty water over cold fresh water (double-diffusive convection).

    python examples/salt_fingers.py [--device gpu|cpu] [--rayleigh 1e5] [--prandtl 1]
                                    [--lewis 4] [--density-ratio 2] [--cells 64] [--time 145]
                                    [--gif PATH]

A layer of height H between two walls, periodic in x with length 4 H. The top
wall is warm and salty, the bottom wall cold and fresh. Temperature makes the
layer stable and salt makes it unstable; the temperature wins (the water on
top is lighter), yet the layer convects in thin fingers, because heat
diffuses faster than salt: a parcel that sinks loses its heat to the
neighbours but keeps its salt, and goes on sinking. The inputs are

    Ra = g beta_T dT H^3 / (nu kappa_T)      Rayleigh number of the temperature
    Pr = nu / kappa_T                        Prandtl number
    Le = kappa_T / kappa_S                   Lewis number
    R  = beta_T dT / (beta_S dS)             density ratio (above 1: light on top)

(the Rayleigh number of the salt, g beta_S dS H^3 / (nu kappa_S), is
Ra Le / R: 2e5 for the default). The equations are solved in free-fall units
of the temperature: lengths in H, velocities in U = sqrt(g beta_T dT H),
times in H / U, T in dT and S in dS:

    du/dt + u.grad u = -grad p + sqrt(Pr / Ra) lap u + [(T - 1/2) - (S - 1/2) / R] e_y
    dT/dt + u.grad T = 1 / sqrt(Ra Pr) lap T
    dS/dt + u.grad S = 1 / (Le sqrt(Ra Pr)) lap S
    T = S = 0 on the bottom wall (y = 0), T = S = 1 on the top wall (y = 1), u = 0 on both

The script computes the viscosity, the two diffusivities and the two buoyancy
coefficients (1 and -1 / R) from the four numbers and gives them to
lattiflow.Simulation. The fingers move much slower than the free-fall speed
(0.03 U in the default run), so the largest speed expected is set to 0.4 U:
this makes the time step 2.5 times longer than with 1 U.

Prints the Nusselt number Nu of the heat and the Sherwood number Sh of the
salt (flux through the layer over the flux by diffusion alone), and the flux
ratio

    gamma = R <v T> / <v S> = R Le (Nu - 1) / (Sh - 1),

the potential energy that the heat carried by the fingers takes up over the
potential energy that their salt releases. Fingers can only last with
gamma < 1: the difference is what drives the flow against friction. The
repository holds no reference value for these numbers; they are measured
values. (The onset of the fingers is checked against linear theory in
tests/test_convection.cpp.)

Saves salt_fingers.png (salinity); with --gif PATH also an animation of the
salinity over the whole run (50 frames; needs Pillow). The default (256 x 64 cells, 145
free-fall times) takes about 40 s on 8 CPU threads and prints Nu = 1.08,
Sh = 1.84 and gamma = 0.71 (averages over the second half; the fluxes still
change in time at the end). A finer run is `--cells 128` (512 x 128 cells, about 6 minutes on a CPU);
with an animation, for a GPU:

    python examples/salt_fingers.py --cells 128 --device gpu --gif salt_fingers.gif
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--rayleigh", type=float, default=1e5, help="Rayleigh number of the temperature")
p.add_argument("--prandtl", type=float, default=1.0)
p.add_argument("--lewis", type=float, default=4.0)
p.add_argument("--density-ratio", type=float, default=2.0)
p.add_argument("--cells", type=int, default=64, help="cells across the layer height")
p.add_argument("--length", type=float, default=4.0, help="length of the layer in heights")
p.add_argument("--time", type=float, default=145.0, help="length of the run in free-fall times")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the salinity")
args = p.parse_args()

Ra, Pr, Le, R = args.rayleigh, args.prandtl, args.lewis, args.density_ratio
nu = (Pr / Ra) ** 0.5            # viscosity: the coefficient in front of lap u
kappa_T = (Ra * Pr) ** -0.5      # diffusivity of the temperature: in front of lap T
kappa_S = kappa_T / Le           # diffusivity of the salt: in front of lap S
buoyancy_T = 1.0                 # in front of (T - 1/2) e_y: warm water rises
buoyancy_S = -1.0 / R            # in front of (S - 1/2) e_y: salty water sinks

# length, velocity, density: the reference length (the layer height), the largest
# speed expected (it fixes the time step; see above) and the density, in the units chosen.
sim = lattiflow.Simulation((args.length, 1.0), length=1.0, cells=args.cells, velocity=0.4,
                           viscosity=nu, density=1.0,
                           periodic=(True, False),          # periodic in x, walls in y
                           device=args.device, precision=args.precision)
T = sim.add_scalar(kappa_T, buoyancy=(0.0, buoyancy_T), reference=0.5)
S = sim.add_scalar(kappa_S, buoyancy=(0.0, buoyancy_S), reference=0.5)
sim.set_boundary("y-", "wall", scalar=[0.0, 0.0])           # cold and fresh: [T, S]
sim.set_boundary("y+", "wall", scalar=[1.0, 1.0])           # warm and salty
print(sim)
print(f"Salt fingers, Ra = {Ra:g}, Pr = {Pr:g}, Le = {Le:g}, density ratio {R:g} "
      f"(Rayleigh number of the salt {Ra * Le / R:g}): viscosity {nu:.5g}, "
      f"diffusivities {kappa_T:.5g} and {kappa_S:.5g}")

# Start: the diffusion profiles T = S = y, with small noise so that the fingers can begin.
x, y = sim.coordinates()
noise = np.random.default_rng(1).standard_normal(sim.shape) * np.sin(np.pi * y)
sim.set_scalar(y + 1e-3 * noise, T)
sim.set_scalar(y + 1e-3 * noise, S)

t, nusselt, sherwood = [], [], []


def record(run):
    """Nu and Sh from the averages over all fluid cells. Both fluxes point down."""
    v = sim.velocity()[1]
    t.append(sim.time)
    nusselt.append(1.0 - (v * sim.scalar(T)).mean() / kappa_T)
    sherwood.append(1.0 - (v * sim.scalar(S)).mean() / kappa_S)


run = runner.Runner(sim, stop_time=args.time)               # prints the progress lines
run.add_callback(record, runner.EveryTime(1.0))
frames = []                                                 # salinity fields for --gif
if args.gif:
    run.add_callback(lambda run: frames.append(sim.scalar(S)), runner.EveryTime(args.time / 50))
run.run()
steps = sim.solver.time_step
print(f"{steps} steps: {sim.solver.num_fluid_cells * steps / run.solver_seconds / 1e6:.0f} MLUPS "
      f"in the solver, {run.wall_seconds:.1f} s total")

late = slice(len(t) // 2, None)                             # second half of the run
Nu, Sh = np.mean(nusselt[late]), np.mean(sherwood[late])
print(f"second half of the run: Nusselt number Nu = {Nu:.3f}, Sherwood number Sh = {Sh:.3f} "
      f"(at the end {nusselt[-1]:.3f} and {sherwood[-1]:.3f})")
if Sh - 1.0 > 1e-3:
    print(f"flux ratio gamma = R Le (Nu - 1) / (Sh - 1) = {R * Le * (Nu - 1) / (Sh - 1):.3f}  "
          f"(fingers need gamma < 1)")
else:
    print("no fingers yet (run longer?)")
print(f"largest speed {np.abs(sim.velocity()).max():.3f} free-fall speeds")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(10, 2.9), constrained_layout=True)
    im = ax.imshow(sim.scalar(S).T, origin="lower", cmap="viridis", vmin=0, vmax=1,
                   extent=(0, args.length, 0, 1))
    ax.set_title(f"Salt fingers: salinity (warm salty water over cold fresh water, "
                 f"density ratio {R:g}, Le = {Le:g})")
    ax.set_xlabel("x / H"), ax.set_ylabel("y / H")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig("salt_fingers.png", dpi=110)
    print("saved salt_fingers.png")

    if args.gif:                                            # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(4.8, 4.8 / args.length), dpi=100)   # 480 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("viridis", 32),
                       vmin=0, vmax=1)
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k].T),
                                        frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(frames)} frames)")
