"""Salt fingers in uniform gradients of temperature and salt, without walls.

    python examples/salt_fingers_gradient.py [--device gpu|cpu] [--rayleigh 1e5] [--prandtl 1]
                                             [--lewis 4] [--density-ratio 2] [--cells 64]
                                             [--time 150] [--gif PATH]

Temperature and salinity both rise linearly with height (warm and salty on
top), with the gradients Gamma_T and Gamma_S. Only the perturbations T' and
S' about these backgrounds are computed, in a box of 2 H x 2 H that is
periodic in both directions: there are no walls and no boundary layers, the
setting of the linear theory of salt fingers. The inputs are

    Ra = g beta_T Gamma_T H^4 / (nu kappa_T)   Rayleigh number of the temperature gradient
    Pr = nu / kappa_T                          Prandtl number
    Le = kappa_T / kappa_S                     Lewis number
    R  = beta_T Gamma_T / (beta_S Gamma_S)     density ratio (fingers for 1 < R < Le)

With lengths in H, velocities in U = sqrt(g beta_T Gamma_T H^2), times in
H / U, T' in Gamma_T H and S' in Gamma_S H the equations are

    du/dt + u.grad u = -grad p + sqrt(Pr / Ra) lap u + (T' - S' / R) e_y
    dT'/dt + u.grad T' = 1 / sqrt(Ra Pr) lap T' - v
    dS'/dt + u.grad S' = 1 / (Le sqrt(Ra Pr)) lap S' - v

The terms -v are what the background gradients leave in the equations of
the perturbations. They are not written in the script: each scalar is added
with background_gradient=(0, 1), and scalar(i, total=True) gives the whole
field, background plus perturbation. The walled layer with the whole fields
is examples/salt_fingers.py.

Prints the growth rate of the fingers (from the vertical velocity while it
is small) and the flux ratio gamma = R <v T'> / <v S'> of the growing
fingers: the potential energy that the heat carried by the fingers takes up
over the potential energy that their salt releases, below 1 for fingers.
The default prints 0.0871 U / H and 0.823 and takes about 45 s on 8 CPU
threads. Linear theory
gives 0.0947 for the fastest fingers (four pairs across the box), with gamma
= 0.739; three pairs grow almost as fast (0.0942, gamma = 0.877), and the run
starts with a mixture. Saves salt_fingers_gradient.png (S' and the whole salinity); with
--gif PATH also an animation of S' over the whole run (50 frames; needs
Pillow).
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--rayleigh", type=float, default=1e5, help="Rayleigh number of the temperature")
p.add_argument("--prandtl", type=float, default=1.0)
p.add_argument("--lewis", type=float, default=4.0)
p.add_argument("--density-ratio", type=float, default=2.0)
p.add_argument("--cells", type=int, default=64, help="cells per length H")
p.add_argument("--time", type=float, default=150.0, help="length of the run in H / U")
p.add_argument("--gif", metavar="PATH", help="also save an animation of S'")
args = p.parse_args()

Ra, Pr, Le, R = args.rayleigh, args.prandtl, args.lewis, args.density_ratio
nu = (Pr / Ra) ** 0.5            # viscosity: the coefficient in front of lap u
kappa_T = (Ra * Pr) ** -0.5      # diffusivity of the temperature: in front of lap T'
kappa_S = kappa_T / Le           # diffusivity of the salt: in front of lap S'
buoyancy_T = 1.0                 # in front of T' e_y: warm water rises
buoyancy_S = -1.0 / R            # in front of S' e_y: salty water sinks

# length, velocity, density: the reference length, the largest speed expected (it
# fixes the time step; the fingers stay well below the free-fall speed) and the density.
sim = lattiflow.Simulation((2.0, 2.0), length=1.0, cells=args.cells, velocity=0.4,
                           viscosity=nu, density=1.0,
                           periodic=(True, True),           # no walls
                           device=args.device, precision=args.precision)
# The perturbations about the backgrounds T = y and S = y (gradient 1 along y).
T = sim.add_scalar(kappa_T, buoyancy=(0.0, buoyancy_T), background_gradient=(0.0, 1.0))
S = sim.add_scalar(kappa_S, buoyancy=(0.0, buoyancy_S), background_gradient=(0.0, 1.0))
print(sim)
print(f"Salt fingers in uniform gradients, Ra = {Ra:g}, Pr = {Pr:g}, Le = {Le:g}, density "
      f"ratio {R:g}: viscosity {nu:.5g}, diffusivities {kappa_T:.5g} and {kappa_S:.5g}")

# Start: no perturbation except small noise in both fields.
sim.add_noise(scalars=1e-3)

t, rms, gamma = [], [], []


def record(run):
    v, Tp, Sp = sim.velocity()[1], sim.scalar(T), sim.scalar(S)
    t.append(sim.time)
    rms.append(np.sqrt((v * v).mean()))
    gamma.append(R * (v * Tp).mean() / (v * Sp).mean())     # flux ratio


run = runner.Runner(sim, stop_time=args.time)               # prints the progress lines
run.add_callback(record, runner.EveryTime(5.0))
frames = []                                                 # fields of S' for --gif
if args.gif:
    run.add_callback(lambda run: frames.append(sim.scalar(S)), runner.EveryTime(args.time / 50))
run.run()
steps = sim.solver.time_step
print(f"{steps} steps: {sim.solver.num_fluid_cells * steps / run.solver_seconds / 1e6:.0f} MLUPS "
      f"in the solver, {run.wall_seconds:.1f} s total")

t, rms, gamma = map(np.array, (t, rms, gamma))
grow = (rms > 1e-4) & (rms < 1e-2)                          # the fingers grow exponentially here
if grow.sum() > 2:
    rate = np.polyfit(t[grow], np.log(rms[grow]), 1)[0]
    print(f"growth rate of the fingers {rate:.4f} U / H, flux ratio gamma = "
          f"{gamma[grow].mean():.3f} while they grow (fingers need gamma < 1), "
          f"rms v = {rms[-1]:.3e} U at the end")
else:
    print("the fingers have not grown yet (run longer?)")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, field, name in ((axes[0], sim.scalar(S), "S' (perturbation)"),
                            (axes[1], sim.scalar(S, total=True), "S (background + perturbation)")):
        im = ax.imshow(field.T, origin="lower", extent=(0, 2, 0, 2), cmap="RdBu_r")
        ax.set_title(name), ax.set_xlabel("x / H")
        fig.colorbar(im, ax=ax, shrink=0.8)
    axes[0].set_ylabel("y / H")
    fig.tight_layout()
    fig.savefig("salt_fingers_gradient.png", dpi=110)
    print("saved salt_fingers_gradient.png")

    if args.gif:                                            # the same colours in every frame
        from matplotlib import animation
        limit = np.abs(frames[-1]).max()
        fig = plt.figure(figsize=(4.8, 4.8), dpi=100)       # 480 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 32),
                       vmin=-limit, vmax=limit)
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k].T),
                                        frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(frames)} frames)")
