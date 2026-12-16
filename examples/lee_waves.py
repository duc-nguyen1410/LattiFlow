"""Lee waves: stratified flow past a cylinder, with a scalar source term and sponge layers.

    python examples/lee_waves.py [--device gpu|cpu] [--froude 0.4] [--reynolds 100]
                                 [--cells 16] [--time 30] [--gif PATH]

A stream of speed U passes a cylinder of diameter D in a fluid whose
temperature rises linearly with height, T = Gamma y + T'. The cylinder lifts
the fluid, which then oscillates at the buoyancy frequency
N = sqrt(g alpha Gamma) while it is carried downstream: a train of lee waves
of wavelength 2 pi U / N behind and above the cylinder. The inputs are

    Re = U D / nu        Reynolds number
    Fr = U / (N D)       Froude number
    Pr = nu / kappa      Prandtl number (1 here)

Only the perturbation T' is computed. With lengths in D, velocities in U,
times in D / U and T' in Gamma D (so T' is the height by which the fluid has
been lifted, in diameters) the equations are

    du/dt + u.grad u = -grad p + (1 / Re) lap u + (1 / Fr^2) T' e_y
    dT'/dt + u.grad T' = 1 / (Re Pr) lap T' - v

The last term, minus the vertical velocity, is what the background gradient
leaves in the equation of T': add_scalar puts it there when it is given the
gradient, background_gradient=(0, 1) in these units. The wavelength is
2 pi Fr in these units.

Sponge layers (set_sponge) at the top, at the bottom and in front of the
outlet pull the flow back to (U, 0) and T' to 0, so that the waves leave
without reflection; the top and bottom faces themselves are periodic. The
domain is 24 D long and 12 D high, the cylinder centre is the origin.

With --gif PATH the script also saves an animation of T' over the whole run
(40 frames; needs Pillow).

Saves lee_waves.png (T' and the vertical velocity) and prints the wavelength
of the vertical velocity behind the cylinder, measured along the line
y = 1 D, next to 2 pi Fr. The wake is not a linear wave, so the two agree
only roughly: the default prints 2.91 D against 2.51 D. It takes about 20 s
on 8 CPU threads. A finer run with an animation, for a GPU:

    python examples/lee_waves.py --cells 32 --device gpu --gif lee_waves.gif
"""
import argparse

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--reynolds", type=float, default=100.0, help="U D / nu")
p.add_argument("--froude", type=float, default=0.4, help="U / (N D)")
p.add_argument("--cells", type=int, default=16, help="cells across the cylinder diameter")
p.add_argument("--time", type=float, default=30.0, help="length of the run in D / U")
p.add_argument("--gif", metavar="PATH", help="also save an animation of T'")
args = p.parse_args()

Re, Fr, Pr = args.reynolds, args.froude, 1.0
nu = 1.0 / Re                    # viscosity: the coefficient in front of lap u
kappa = 1.0 / (Re * Pr)          # diffusivity: the coefficient in front of lap T'
buoyancy = 1.0 / Fr**2           # the coefficient in front of T' e_y

# length, velocity, density: the reference length (the diameter), the largest speed
# expected (it fixes the time step) and the density, in the units chosen.
sim = lattiflow.Simulation(x=(-6, 18), y=(-6, 6), length=1.0, cells=args.cells, velocity=1.0,
                           viscosity=nu, density=1.0,
                           periodic=(False, True),          # periodic in y
                           device=args.device, precision=args.precision)
# T' about the background T = y: the gradient (0, 1) gives the term -v
sim.add_scalar(kappa, buoyancy=(0.0, buoyancy), background_gradient=(0.0, 1.0), name="T")
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0), scalar={"T": 0.0})    # inlet
sim.set_boundary("x+", "pressure", pressure=0.0)                       # outlet
sim.add_geometry(lattiflow.circle(centre=(0.0, 0.0), radius=0.5))

# Sponges: zero at their inner edge, quadratic rise to the peak rate at the face.
rate = sim.sponge_ramp({"x+": 4.0, "y-": 2.0, "y+": 2.0}, rate=6.4)   # thickness in D, rate in U / D
sim.set_sponge(rate, velocity=(1.0, 0.0), scalars={"T": 0.0})
sim.set_velocity((1.0, 0.0))
print(sim)
print(f"Lee waves, Re = {Re:g}, Fr = {Fr:g}: viscosity {nu:g}, diffusivity {kappa:g}, "
      f"buoyancy coefficient {buoyancy:g}, wavelength 2 pi Fr = {2 * np.pi * Fr:.3f} D")

run = runner.Runner(sim, stop_time=args.time)               # prints the progress lines
frames = []                                                 # fields of T' for --gif
if args.gif:
    run.add_callback(lambda run: frames.append(sim["T"]), runner.EveryTime(args.time / 40))
run.run()
steps = sim.solver.time_step
print(f"{steps} steps: {sim.solver.num_fluid_cells * steps / run.solver_seconds / 1e6:.0f} MLUPS "
      f"in the solver, {run.wall_seconds:.1f} s total")

x, y = sim.coordinates()
lifted, v = sim["T"], sim["u"][1]
# Wavelength from the zero crossings of v along x, from 2 D behind the cylinder to the
# outlet sponge, on the line y = 1 D (on the centre line itself v is zero, because the
# flow is symmetric about it).
j = np.argmin(np.abs(y - 1.0))
behind = (x > 2.0) & (x < 13.0)
line, xl = v[behind, j], x[behind]
cross = np.nonzero(line[:-1] * line[1:] < 0)[0]
if len(cross) > 2:
    zeros = xl[cross] + (xl[1] - xl[0]) * line[cross] / (line[cross] - line[cross + 1])
    wavelength = 2 * np.mean(np.diff(zeros))
    print(f"wavelength behind the cylinder at y = 1 D: {wavelength:.3f} D  (2 pi Fr = {2 * np.pi * Fr:.3f} D, "
          f"ratio {wavelength / (2 * np.pi * Fr):.3f})")
else:
    print("no wave train found behind the cylinder (run longer?)")
print(f"largest |v| / U in the last cells before the top and the outlet: "
      f"{np.abs(v[:, -2:]).max():.1e}, {np.abs(v[-2:, :]).max():.1e}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(2, 1, figsize=(9, 8.6), sharex=True)
    ext = (-6, 18, -6, 6)
    for ax, field, title in ((axes[0], lifted, "T' / (Gamma D)"),
                             (axes[1], v, "vertical velocity v / U")):
        im = ax.imshow(field.T, origin="lower", cmap="RdBu_r", vmin=-0.5, vmax=0.5, extent=ext)
        ax.contour(rate.T, levels=[1e-9], colors="0.4", linewidths=0.8, linestyles="--",
                   extent=ext)
        ax.add_patch(plt.Circle((0, 0), 0.5, color="0.3"))
        ax.set_title(title + "   (dashed: inner edge of the sponge layers)", fontsize=10)
        ax.set_ylabel("y / D")
        fig.colorbar(im, ax=ax, shrink=0.8)
    axes[1].set_xlabel("x / D")
    fig.tight_layout()
    fig.savefig("lee_waves.png", dpi=110)
    print("saved lee_waves.png")

    if args.gif:                                            # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(6.4, 3.2), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = ax.imshow(frames[0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 32),
                       vmin=-0.5, vmax=0.5, extent=ext)
        ax.add_patch(plt.Circle((0, 0), 0.5, color="0.3"))
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(frames[k].T),
                                        frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(frames)} frames)")
