"""Wake of a cylinder in a double-diffusive background, on a refined grid.

    python examples/double_diffusive_wake.py [--device gpu|cpu] [--richardson 0.1]
                                             [--density-ratio 2] [--tau 1] [--scheme lattice|weno5|fv]
                                             [--cells 8] [--levels 1] [--time 60] [--gif PATH]

A stream of speed U passes a cylinder of diameter D in water that is cold and
fresh above, warm and salty below. Salt makes the water stable, heat makes it
unstable; the density is stable as a whole. The inputs are

    Re    = U D / nu                    Reynolds number (100)
    Pr    = nu / kappa_T                Prandtl number (7)
    tau   = kappa_S / kappa_T           diffusivity ratio
    R_rho = beta S_y / (alpha T_y)      density ratio, as used here: salt over heat
    Ri    = g (beta S_y - alpha T_y) D^2 / U^2     Richardson number

with T_y and S_y the sizes of the two background gradients (T and S decrease
with height). Only the perturbations T' and S' about the
background are computed. With lengths in D, velocities in U, times in D / U
and T', S' measured by the buoyancy they cause (U^2 / D), the equations are

    du/dt + u.grad u = -grad p + (1 / Re) lap u + (T' - S') e_y
    dT'/dt + u.grad T' = 1 / (Re Pr) lap T' + G_T v
    dS'/dt + u.grad S' = tau / (Re Pr) lap S' + G_S v

with G_T = Ri / (R_rho - 1) and G_S = R_rho G_T. The last terms come from the
background: add_scalar puts them there when it is given background_gradient.

The domain is 60 D long and 40 D high, with --cells cells across D. Each of
the --levels boxes around the cylinder and the wake halves the cell size.

Three choices keep sound waves, which the method carries and an
incompressible flow does not have, out of the drag and the lift:
  - the flow starts from rest; a uniform force and the inlet bring it
    smoothly to the speed U in 8 D / U (a sudden start sends out a pulse that
    comes back from the inlet and shakes the cylinder);
  - the outlet is "outflow" (convective);
  - a warm patch in front of the cylinder, 0.3 D below the axis, starts the
    vortex shedding, instead of a cross-flow.

Saves double_diffusive_wake.png (vorticity, T' and S') and prints the mean
drag coefficient, the rms lift coefficient and the Strouhal number over the
second half of the run. The default (16 cells across D) prints 1.117, 0.150
and 0.1502 and takes about 2 minutes on 8 CPU threads. With --gif PATH it
also saves an animation of S' over the last 28 D / U (needs Pillow). The
resolved case, 64 cells across D at the cylinder, prints 1.063, 0.157 and
0.1456; it is made for a GPU:

    python examples/double_diffusive_wake.py --levels 3 --time 250 --device gpu
"""
import argparse
import math

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--reynolds", type=float, default=100.0, help="U D / nu")
p.add_argument("--prandtl", type=float, default=7.0, help="nu / kappa_T")
p.add_argument("--tau", type=float, default=1.0, help="kappa_S / kappa_T")
p.add_argument("--scheme", choices=("lattice", "weno5", "fv"),
               help="how the salt is carried; default: weno5 if tau < 0.1, else lattice")
p.add_argument("--richardson", type=float, default=0.1, help="stratification, see above")
p.add_argument("--density-ratio", type=float, default=2.0, help="R_rho > 1, see above")
p.add_argument("--cells", type=int, default=8, help="cells across the diameter on the coarsest level")
p.add_argument("--levels", type=int, default=1, choices=(1, 2, 3), help="number of refinement boxes")
p.add_argument("--time", type=float, default=60.0, help="length of the run in D / U")
p.add_argument("--gif", metavar="PATH", help="also save an animation of S'")
args = p.parse_args()
if args.time <= 8.0:
    p.error("--time must be more than 8, the length of the smooth start")

nu = 1.0 / args.reynolds                 # viscosity: the coefficient in front of lap u
kappa_T = nu / args.prandtl              # diffusivity of heat
kappa_S = args.tau * kappa_T             # diffusivity of salt
G_T = args.richardson / (args.density_ratio - 1.0)
G_S = args.density_ratio * G_T
scheme = args.scheme or ("weno5" if args.tau < 0.1 else "lattice")     # of the salt, see above

boxes = [((-5.0, -5.0), (30.0, 5.0), 1),     # wake and waves: half the cell size
         ((-3.0, -3.0), (14.0, 3.0), 2),     # a quarter
         ((-1.5, -2.0), (8.0, 2.0), 3)]      # cylinder and near wake: an eighth
sim = lf.Simulation(x=(-20, 40), y=(-20, 20), ref_length=1.0, cells=args.cells, ref_velocity=1.0,
                    viscosity=nu, density=1.0, periodic=(False, False),
                    refine=boxes[:args.levels], device=args.device, precision=args.precision)
sim.add_scalar(kappa_T, buoyancy=(0.0, 1.0), background_gradient=(0.0, -G_T), name="T")
sim.add_scalar(kappa_S, buoyancy=(0.0, -1.0), background_gradient=(0.0, -G_S), name="S", scheme=scheme)
inlet = sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0), scalar={"T": 0.0, "S": 0.0})
sim.set_boundary("x+", "outflow")
sim.set_boundary("y-", "free_slip")
sim.set_boundary("y+", "free_slip")
cylinder = sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5))
x, y = sim.coordinates(level=0)
sim.set_scalar(0.1 * np.exp(-((x[:, None] + 3.0)**2 + (y[None, :] + 0.3)**2) / 0.5), "T")
print(sim)
print(f"Double-diffusive wake, Re = {args.reynolds:g}, Pr = {args.prandtl:g}, tau = {args.tau:g}, "
      f"Ri = {args.richardson:g}, R_rho = {args.density_ratio:g}: {args.cells * 2**args.levels} cells "
      f"across the cylinder, salt by scheme {scheme}")

# The smooth start: the stream A(t) U rises from 0 to U, driven by the force dA/dt.
RAMP = 8.0
dt = sim.units.dt


def stream(t):
    return 0.5 * (1.0 - math.cos(math.pi * min(t, RAMP) / RAMP))


for n in range(round(RAMP / dt)):
    sim.set_body_force(acceleration=((stream((n + 1) * dt) - stream(n * dt)) / dt, 0.0))
    sim.solver.update_boundary(inlet, kind="velocity", velocity=sim.units.to_lattice((1.0, 0.0), "velocity"),
                               scalar=[0.0, 0.0], amplitude=stream((n + 1) * dt))
    sim.run(steps=1)
sim.set_body_force(acceleration=(0.0, 0.0))
# Sponges at the outlet, the bottom and the top: they pull the flow to (U, 0) and T', S' to 0.
rate = sim.sponge_ramp({"x+": 8.0, "y-": 5.0, "y+": 5.0}, rate=1.0)
sim.set_sponge(rate, velocity=(1.0, 0.0), scalars={"T": 0.0, "S": 0.0})

history, frames = [], []
run = runner.Runner(sim, stop_time=args.time)               # prints the progress lines
run.add_callback(lambda run: history.append((sim.time, *(2.0 * sim.force(cylinder)[:2]))),
                 runner.EveryTime(0.1))
if args.gif:
    film = min(28.0, args.time - RAMP)                       # the last 28 D / U: about four periods
    run.add_callback(lambda run: sim.time > args.time - film and frames.append(sim.scalar("S", level=1)),
                     runner.EveryTime(film / 40))
run.run()

# Drag, lift and Strouhal number over the second half of the run.
t, drag, lift = np.array(history).T
half = t >= args.time / 2
t, drag, lift = t[half], drag[half], lift[half] - lift[half].mean()
up = np.nonzero((lift[:-1] < 0) & (lift[1:] >= 0))[0]
crossings = t[up] - lift[up] * (t[up + 1] - t[up]) / (lift[up + 1] - lift[up])
strouhal = (len(crossings) - 1) / (crossings[-1] - crossings[0]) if len(crossings) > 1 else math.nan
print(f"t = {args.time / 2:g} to {args.time:g}: drag coefficient {drag.mean():.3f}, "
      f"rms lift coefficient {lift.std():.3f}, Strouhal number {strouhal:.4f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    x, y = sim.coordinates(level=1)
    u, v = sim.velocity(level=1)
    vorticity = np.gradient(v, x, axis=0) - np.gradient(u, y, axis=1)
    near = np.hypot(x[:, None], y[None, :]) < 0.5 + 2 * (x[1] - x[0])
    vorticity[near] = np.nan                                 # the gradient crosses the wall there
    ext = (x[0], x[-1], y[0], y[-1])
    top = 1.5 * G_S                                          # colour range of S'
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.6), sharex=True)
    for ax, field, limit, title in ((axes[0], vorticity, 2.0, "vorticity D / U"),
                                    (axes[1], sim.scalar("T", level=1), top / args.density_ratio,
                                     "T' (as buoyancy, U^2 / D)"),
                                    (axes[2], sim.scalar("S", level=1), top, "S' (as buoyancy, U^2 / D)")):
        im = ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, extent=ext)
        ax.add_patch(plt.Circle((0, 0), 0.5, color="0.3"))
        ax.set(xlim=(-3, 27), ylim=(-5, 5), ylabel="y / D")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    axes[2].set_xlabel("x / D")
    fig.tight_layout()
    fig.savefig("double_diffusive_wake.png", dpi=110)
    print("saved double_diffusive_wake.png")

    if args.gif:                                             # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(6.0, 2.07), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 32),
                       vmin=-top, vmax=top, extent=ext)
        ax.add_patch(plt.Circle((0, 0), 0.5, color="0.3"))
        ax.set(xlim=(-3, 26), ylim=(-5, 5))
        ax.set_axis_off()
        animation.FuncAnimation(fig, lambda k: [im.set_data(frames[k].T)], len(frames)).save(
            args.gif, writer=animation.PillowWriter(fps=12))
        print(f"saved {args.gif}")
