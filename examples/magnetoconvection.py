"""Magnetoconvection: a layer heated from below in a strong vertical magnetic field.

    python examples/magnetoconvection.py [--device gpu|cpu] [--rayleigh 1.5e7]
        [--chandrasekhar 1e6] [--prandtl 1] [--rolls 18] [--length 3.5] [--cells 64]
        [--time 600] [--gif PATH]

A layer of an electrically conducting fluid (a liquid metal, say) of height H
between a hot bottom and a cold top, periodic in x. The numbers are

    Ra = g beta dT H^3 / (nu kappa)    Rayleigh number
    Q  = sigma B^2 H^2 / (rho nu)      Chandrasekhar number (strength of the field)
    Pr = nu / kappa                    Prandtl number

When the flow does not change the imposed field B (the quasi-static limit),
the magnetic force in 2D is a drag on the velocity across the field. In
free-fall units (lengths in H, speeds in U = sqrt(g beta dT H)):

    du/dt + u.grad u = -grad p + sqrt(Pr / Ra) (lap u - Q u_x e_x) + T' e_y
    dT'/dt + u.grad T' = 1 / sqrt(Ra Pr) lap T' + u_y
    T' = 0 at y = 0 and y = 1, no flow through and no friction on both

T' is the departure from the temperature without flow: T = 1 - y + T'. The term
u_y is what the flow does to the profile 1 - y; the buoyancy of that profile is
balanced by the pressure. The profile is background_gradient=(0, -1) in
add_scalar; the drag is one call, sim.set_drag((Q * nu, 0)).

The field delays convection: it starts at the smallest value of

    Ra(k) = (pi^2 + k^2) / k^2 [(pi^2 + k^2)^2 + pi^2 Q]

over the wavenumber k, 1.028e7 for Q = 1e6 (657.5 without a field), and the
rolls are narrow. The run starts with --rolls pairs of rolls of small
amplitude and prints

- their growth rate while they are small, next to the exact one,
- the Nusselt number Nu and the Reynolds number Re (rms velocity), averaged
  over the last quarter of the run: the rolls settle in a slow oscillation.

Saves magnetoconvection.png (T' and T); with --gif PATH also an animation
(50 frames; needs Pillow).
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--rayleigh", type=float, default=1.5e7)
p.add_argument("--chandrasekhar", type=float, default=1e6, help="0: no magnetic field")
p.add_argument("--prandtl", type=float, default=1.0)
p.add_argument("--rolls", type=int, default=18, help="pairs of rolls at the start")
p.add_argument("--length", type=float, default=3.5, help="length of the layer in heights")
p.add_argument("--cells", type=int, default=64, help="cells across the layer height")
p.add_argument("--velocity", type=float, default=0.2,
               help="speed that fixes the time step (free-fall speeds); the drag rate times "
                    "the time step must stay below 2")
p.add_argument("--time", type=float, default=600.0, help="length of the run in free-fall times")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the temperature")
args = p.parse_args()

Ra, Q, Pr = args.rayleigh, args.chandrasekhar, args.prandtl
nu = (Pr / Ra) ** 0.5            # viscosity: the coefficient in front of lap u
kappa = (Ra * Pr) ** -0.5        # diffusivity: the coefficient in front of lap T
drag = Q * nu                    # the coefficient in front of -u_x e_x

sim = lattiflow.Simulation((args.length, 1.0), length=1.0, cells=args.cells,
                           velocity=args.velocity, viscosity=nu, density=1.0,
                           periodic=(True, False),          # periodic in x, walls in y
                           device=args.device, precision=args.precision)
# T = 1 - y + T': the solver carries T', with the buoyancy T' e_y.
T = sim.add_scalar(kappa, buoyancy=(0.0, 1.0), background_gradient=(0.0, -1.0))
sim.set_boundary("y-", "free_slip", scalar=0.0)             # T' = 0: T = 1, hot bottom
sim.set_boundary("y+", "free_slip", scalar=0.0)             # T' = 0: T = 0, cold top
if Q > 0:
    sim.set_drag((drag, 0))                                 # the magnetic force
print(sim)

k = 2 * np.pi * args.rolls / args.length                    # wavenumber of the rolls


def onset(k):
    """Rayleigh number at which rolls of wavenumber k begin to grow."""
    return (np.pi**2 + k**2) / k**2 * ((np.pi**2 + k**2)**2 + np.pi**2 * Q)


def growth_rate(k):
    """Exact growth rate of small rolls of wavenumber k, per free-fall time."""
    K2 = np.pi**2 + k**2
    a, b = nu * K2 + drag * np.pi**2 / K2, kappa * K2
    return -(a + b) / 2 + (((a - b) / 2) ** 2 + k**2 / K2) ** 0.5


critical = onset(np.linspace(0.5, 100.0, 100000)).min()
print(f"Magnetoconvection, Ra = {Ra:g}, Q = {Q:g}, Pr = {Pr:g}: Ra / Ra_c = {Ra / critical:.3f} "
      f"(Ra_c = {critical:.4g}), drag rate {drag:.4g} per free-fall time")

# Start: weak rolls.
x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
sim.set_scalar(1e-5 * np.sin(np.pi * y) * np.cos(k * x), T)


def temperature():
    return 1.0 + sim.scalar(T, total=True)                  # total=True adds the background -y


t, speed, nu_t, re_t = [], [], [], []


def record(run):
    v = sim.velocity()
    t.append(sim.time)
    speed.append(np.sqrt((v[1] ** 2).mean()))
    nu_t.append(1.0 + (v[1] * sim.scalar(T)).mean() / kappa)
    re_t.append(np.sqrt((v ** 2).sum(axis=0).mean()) / nu)


run = runner.Runner(sim, stop_time=args.time)               # prints the progress lines
run.add_callback(record, runner.EveryTime(args.time / 300))
frames = []                                                 # temperature fields for --gif
if args.gif:
    run.add_callback(lambda run: frames.append(temperature()), runner.EveryTime(args.time / 50))
run.run()
steps = sim.solver.time_step
print(f"{steps} steps: {sim.solver.num_fluid_cells * steps / run.solver_seconds / 1e6:.0f} MLUPS "
      f"in the solver, {run.wall_seconds:.1f} s total")

t, speed = np.array(t), np.array(speed)
exact = growth_rate(k)
small = (t > 3.0 / abs(exact)) & (speed < 0.02 * speed.max()) if exact > 0 else t > args.time / 2
if small.sum() > 3:                                         # the rolls grow (or decay) like exp(s t)
    s = np.polyfit(t[small], np.log(speed[small]), 1)[0]
    print(f"growth rate of the rolls {s:+.5f} per free-fall time, exact {exact:+.5f}")
late = t > 0.75 * args.time
nusselt, reynolds = np.array(nu_t)[late], np.array(re_t)[late]
print(f"last quarter of the run: Nusselt number Nu = {nusselt.mean():.4f} "
      f"(between {nusselt.min():.2f} and {nusselt.max():.2f}), "
      f"Reynolds number Re = {reynolds.mean():.2f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True, constrained_layout=True)
    top = abs(sim.scalar(T)).max()
    for ax, field, low, high, label in [(axes[0], sim.scalar(T), -top, top, "perturbation T'"),
                                        (axes[1], temperature(), 0, 1, "temperature T")]:
        im = ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=low, vmax=high,
                       extent=(0, args.length, 0, 1))
        ax.set_ylabel("y / H")
        fig.colorbar(im, ax=ax, shrink=0.8, label=label)
    axes[0].set_title(f"Magnetoconvection, Ra = {Ra:g}, Q = {Q:g} (Nu = {nu_t[-1]:.2f})")
    axes[1].set_xlabel("x / H")
    fig.savefig("magnetoconvection.png", dpi=110)
    print("saved magnetoconvection.png")

    if args.gif:                                            # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(5.6, 5.6 / args.length), dpi=100)   # 560 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 32),
                       vmin=0, vmax=1)
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k].T),
                                        frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(frames)} frames)")
