"""Cylinder that oscillates in fluid at rest: force in time, against Stokes' solution.

    python examples/oscillating_cylinder.py [--device gpu|cpu] [--kc 0.5] [--beta 20]
                                            [--cells 24] [--time 4] [--gif PATH]

A cylinder of diameter D moves back and forth in fluid at rest, with the given
velocity U sin(2 pi f t). The inputs are

    KC = U / (f D)          Keulegan-Carpenter number (0.5): the path from end
                            to end is KC / pi diameters long
    beta = f D^2 / nu       frequency number (20); Re = U D / nu = KC beta

With lengths in D, velocities in U and times in D / U the fluid follows the
Navier-Stokes equations with the viscosity 1 / Re. The force of the fluid on
the cylinder has a part against the acceleration of the cylinder (the fluid
that must be moved along: added mass) and a part against its velocity
(friction),

    F = - (rho pi D^2 / 4) (C_a dV/dt + C_v 2 pi f V),     V the velocity of the cylinder.

For a small path (KC << 1) the equations are linear and Stokes solved them in
1851: C_a - i C_v = 1 + 4 K1(s) / (s K0(s)) with s = (D / 2) sqrt(2 pi i f / nu)
and K0, K1 the modified Bessel functions. With a longer path vortices form at
the cylinder and the force differs from it.

This example uses lattiflow.Solver in lattice units (lengths in cells, times
in steps); Simulation.add_geometry(velocity=...) does the same in physical
units. The cylinder is an immersed body: points on its surface push the fluid to the
velocity of the surface, and the body crosses the cells freely. The domain is
a closed box, 10 D wide. --cells is the diameter in cells and --time the
length of the run in periods 1 / f.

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
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--kc", type=float, default=0.5, help="Keulegan-Carpenter number U / (f D)")
p.add_argument("--beta", type=float, default=20.0, help="f D^2 / nu")
p.add_argument("--cells", type=int, default=24, help="cells across the diameter D")
p.add_argument("--time", type=float, default=4.0, help="length of the run in periods")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
args = p.parse_args()

D = args.cells
U = min(0.05, 0.01 * args.kc)              # largest speed, cells per step: slow against sound
period = round(args.kc * D / U)            # steps
omega = 2 * np.pi / period
nu = D**2 / (args.beta * period)           # viscosity
steps = round(args.time * period)

sim = lf.Solver((10 * D, 10 * D), tau=3 * nu + 0.5, device=args.device)
ids = np.zeros(sim.shape, np.uint8)
ids[[0, -1], :] = ids[:, [0, -1]] = sim.add_boundary("wall")
sim.geometry = ids
left_end = 5 * D - U / omega               # so that the path is centred in the box
cylinder = sim.add_geometry(lf.circle((left_end, 5 * D), D / 2), method="ibm")
print(sim)
print(f"KC = {args.kc:g}, beta = {args.beta:g}, Re = {args.kc * args.beta:g}: {period} steps per period")


def velocity(step):
    """Velocity of the cylinder in the middle of a time step."""
    return U * np.sin(omega * (step + 0.5))


force = []


def move(run):
    """After every step: read the force of that step, set the velocity for the next."""
    force.append(sim.boundary_force(cylinder)[0][0])
    sim.set_body_motion(cylinder, velocity=(velocity(run.step), 0.0))


run = runner.Runner(sim, stop_step=steps)                  # prints the progress lines
sim.set_body_motion(cylinder, velocity=(velocity(0), 0.0))
run.add_callback(move, runner.EverySteps(1))
view = (slice(3 * D, 7 * D), slice(7 * D // 2, 13 * D // 2))   # the part of the domain shown


def picture():
    """Vorticity in U / D around the cylinder and the position of the cylinder in D."""
    return sim.vorticity()[view] * D / U, sim.body_position(cylinder)[0] / D - 5


frames = []
if args.gif:                                               # the last period, 40 frames
    run.add_callback(lambda run: run.step > steps - period and frames.append(picture()),
                     runner.EverySteps(period // 40))
run.run()

# Split the force of the last two periods into the two parts.
t = np.arange(steps) + 0.5
last = slice(-2 * period, None)
mass = np.pi * D**2 / 4                                    # of the fluid displaced, per length
parts = -mass * omega * U * np.stack([np.cos(omega * t), np.sin(omega * t)], axis=1)
(added_mass, friction), *_ = np.linalg.lstsq(parts[last], np.array(force)[last], rcond=None)


def bessel_k(n, s):
    """K_n(s) = integral of exp(-s cosh q) cosh(n q) over q > 0."""
    trapezoid = getattr(np, "trapezoid", None) or np.trapz    # its name before NumPy 2
    q = np.linspace(0, 12, 20001)
    return trapezoid(np.exp(-s * np.cosh(q)) * np.cosh(n * q), q)


s = D / 2 * np.sqrt(1j * omega / nu)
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
    unit = mass * omega * U
    left.plot(t / period, np.array(force) / unit, color="#0072B2", label="force, Lattiflow")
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
