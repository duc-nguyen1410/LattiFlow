"""Cylinder that oscillates in fluid at rest: force in time, against Stokes' solution.

    python examples/oscillating_cylinder.py [--device gpu|cpu] [--kc 0.5] [--beta 20]
                                            [--cells 24] [--time 4] [--gif PATH]

A cylinder of diameter D moves back and forth in fluid at rest, with the given
velocity U sin(2 pi f t). The inputs are

    KC = U / (f D)          Keulegan-Carpenter number (0.5): the path from end
                            to end is KC / pi diameters long
    beta = f D^2 / nu       frequency number (20); Re = U D / nu = KC beta

With lengths in D, velocities in U and times in D / U the period is KC and
the fluid follows

    du/dt + u.grad u = -grad p + 1 / (KC beta) lap u,    div u = 0,
    u = (sin(2 pi t / KC), 0) on the cylinder, u = 0 on the walls of the box.

The force of the fluid on the cylinder has a part against the acceleration of
the cylinder (the fluid that must be moved along: added mass) and a part
against its velocity (friction),

    F = - (rho pi D^2 / 4) (C_a dV/dt + C_v 2 pi f V),     V the velocity of the cylinder.

For a small path (KC << 1) the equations are linear and Stokes solved them in
1851: C_a - i C_v = 1 + 4 K1(s) / (s K0(s)) with s = (D / 2) sqrt(2 pi i f / nu)
and K0, K1 the modified Bessel functions. With a longer path vortices form at
the cylinder and the force differs from it.

The script gives these numbers to lattiflow.Simulation: the viscosity
1 / (KC beta), and the velocity of the cylinder as a function of time in
add_geometry(velocity=...). The cylinder is an immersed body: points on its
surface push the fluid to the velocity of the surface, and the body crosses
the cells freely. The domain is a closed box, 10 D wide with its walls, which
are one cell thick. --cells is the diameter in cells and --time the length of
the run in periods 1 / f.

Saves build/oscillating_cylinder.png (force and velocity in time, vorticity at
the end) and prints C_a and C_v of the last two periods next to Stokes' values.
The surface of an immersed body is about two cells thick, so the difference
falls with the cell size: C_a is 1.58 with 24 cells and 1.55 with 48 (Stokes
1.51). With a long path, and an animation:

    python examples/oscillating_cylinder.py --kc 5 --cells 48 --device gpu --gif oscillating_cylinder.gif
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--kc", type=float, default=0.5, help="Keulegan-Carpenter number U / (f D)")
p.add_argument("--beta", type=float, default=20.0, help="f D^2 / nu")
p.add_argument("--cells", type=int, default=24, help="cells across the diameter D")
p.add_argument("--time", type=float, default=4.0, help="length of the run in periods")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
args = p.parse_args()

KC, beta = args.kc, args.beta
nu = 1 / (KC * beta)                       # viscosity = 1 / Re, in front of the Laplacian of u
period = KC                                # 1 / f in D / U
omega = 2 * np.pi / period
# the time step: U is min(0.05, 0.01 KC) cells per step (slow against sound), changed a
# little where needed so that a period is a whole number of steps
per_period = round(KC * args.cells / min(0.05, 0.01 * KC))
steps = round(args.time * per_period)

h = 1 / args.cells                         # cell size
sim = lf.Simulation(
    x=(-5 + h, 5 - h), y=(-5 + h, 5 - h),  # the box without its walls; the centre is the origin
    ref_length=1.0, cells=args.cells,      # reference length: the diameter
    ref_velocity=1.0,                      # reference velocity: the largest speed of the cylinder
    viscosity=nu, density=1.0, lattice_velocity=KC * args.cells / per_period,
    periodic=(False, False),               # the four faces are walls
    device=args.device)
cylinder = sim.add_geometry(
    lf.circle((-1 / omega, 0.0), 0.5), method="ibm",       # at the left end of its path
    velocity=lambda t: (np.sin(omega * t), 0.0))           # taken in the middle of every time step
print(sim)
print(f"KC = {KC:g}, beta = {beta:g}, Re = {KC * beta:g}: {per_period} steps per period")

force, every = [], per_period // 100                       # 100 samples per period
run = runner.Runner(sim, stop_step=steps)                  # prints the progress lines
run.add_callback(lambda run: force.append(sim.force(cylinder)[0]), runner.EverySteps(every))
x, y = sim.coordinates()
view = np.ix_(np.abs(x) < 2, np.abs(y) < 1.5)              # the part of the domain shown


def picture():
    """Vorticity in U / D around the cylinder and the position of the cylinder in D."""
    return viz.vorticity(sim.velocity(), sim.cell_size())[view], sim.body_position(cylinder)[0]


frames = []
if args.gif:                                               # the last period, 40 frames
    run.add_callback(lambda run: run.step > steps - per_period and frames.append(picture()),
                     runner.EverySteps(per_period // 40))
run.run()

# Split the force of the last two periods into the two parts.
t = (every * np.arange(1, len(force) + 1) - 0.5) * sim.units.dt    # the middle of each step sampled
last = slice(-2 * per_period // every, None)
mass = np.pi / 4                                           # of the fluid displaced, per length
parts = -mass * omega * np.stack([np.cos(omega * t), np.sin(omega * t)], axis=1)
(added_mass, friction), *_ = np.linalg.lstsq(parts[last], np.array(force)[last], rcond=None)


def bessel_k(n, s):
    """K_n(s) = integral of exp(-s cosh q) cosh(n q) over q > 0."""
    trapezoid = getattr(np, "trapezoid", None) or np.trapz    # its name before NumPy 2
    q = np.linspace(0, 12, 20001)
    return trapezoid(np.exp(-s * np.cosh(q)) * np.cosh(n * q), q)


s = 0.5 * np.sqrt(1j * omega / nu)
stokes = 1 + 4 * bessel_k(1, s) / (s * bessel_k(0, s))
print(f"added mass C_a = {added_mass:.3f} (Stokes {stokes.real:.3f}), "
      f"friction C_v = {friction:.3f} (Stokes {-stokes.imag:.3f})")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    pathlib.Path("build").mkdir(exist_ok=True)

    def draw_flow(ax):
        field, x = picture()
        image = ax.imshow(field.T, origin="lower", extent=(-2, 2, -1.5, 1.5),
                          cmap=plt.get_cmap("RdBu_r", 33), vmin=-10, vmax=10)
        return image, ax.add_patch(plt.Circle((x, 0), 0.5, color="0.35"))

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    unit = mass * omega
    left.plot(t / period, np.array(force) / unit, color="#0072B2", label="force, LattiFlow")
    left.plot(t / period, parts @ [stokes.real, -stokes.imag] / unit, "--", color="#D55E00",
              label="force, Stokes (periodic state)")
    left.plot(t / period, np.sin(omega * t), color="0.6", lw=1, label="velocity / U")
    left.set(xlabel="time in periods", ylabel=r"$F\,/\,(\rho\,\pi D^2/4\;2\pi f U)$",
             xlim=(0, args.time), ylim=(-3.2, 4.8))
    left.legend(frameon=False, ncols=2, fontsize=8)
    image, _ = draw_flow(right)
    right.set(xlabel="x / D", ylabel="y / D", title=f"vorticity D / U, KC = {args.kc:g}")
    fig.colorbar(image, ax=right, shrink=0.8)
    fig.savefig("build/oscillating_cylinder.png", dpi=110)
    print("saved build/oscillating_cylinder.png")

    if args.gif:                                           # the same colours in every frame
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig = plt.figure(figsize=(4.8, 3.6), dpi=100)      # 480 x 360 pixels
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        image, disc = draw_flow(ax)

        def draw(frame):
            image.set_data(frame[0].T)
            disc.set_center((frame[1], 0))

        FuncAnimation(fig, draw, frames).save(args.gif, writer=PillowWriter(fps=12))
        print(f"saved {args.gif} ({len(frames)} frames)")
