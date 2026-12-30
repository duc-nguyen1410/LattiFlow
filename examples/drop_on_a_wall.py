"""A drop on three plates: the contact angle of two fluids at a wall.

    python examples/drop_on_a_wall.py [--device gpu|cpu] [--cells 24] [--angles 60 90 120]
                                      [--time 0.006] [--gif PATH]

A drop of water in oil starts as a half disc of radius R = 0.1 mm on a plate
at rest, in 2D and without gravity (a drop this small does not feel it). How
the water meets the plate depends on the material of the plate: the contact
angle, measured in the water, is 60 degrees on the first plate (the water
spreads), 90 degrees on the second (the half disc stays) and 120 degrees on
the third (the water draws together).

What is solved: the incompressible Navier-Stokes equations with the surface
tension of the interface, and the conservative Allen-Cahn equation for the
phase field phi (0 in the oil, 1 in the water), which keeps the interface 4
cells wide (Simulation.add_phase_field). At the plate phi has the slope that
belongs to the angle (contact_angle= of Simulation.set_boundary).

At rest the drop is a part of a circle. Its height and its area then give the
angle, which is printed next to the given one. Saves drop_on_a_wall.png; with
--gif PATH also an animation (needs Pillow).
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=24, help="cells per radius R of the half disc")
p.add_argument("--angles", type=float, nargs="+", default=[60.0, 90.0, 120.0], help="contact angles in degrees")
p.add_argument("--time", type=float, default=0.006, help="length of each run (s)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the drops")
args = p.parse_args()

R = 1e-4                                # radius of the half disc (m)
oil, water = 900.0, 1000.0              # densities (kg/m^3)
nu_oil, nu_water = 1e-5, 1e-6           # kinematic viscosities (m^2/s)
sigma = 0.03                            # surface tension (N/m)
U = np.sqrt(sigma / (water * R))        # speed of the capillary waves, the reference velocity


def angle_of_circle(height, area):
    """The angle at which a circle of this height above a wall and this area meets the wall (degrees)."""
    a = np.radians(np.linspace(5.0, 175.0, 1701))
    return np.degrees(np.interp(-area / height**2, -(a - np.sin(a) * np.cos(a)) / (1 - np.cos(a)) ** 2, a))


def height_of(phi, y):
    """Height of the drop above the wall: where phi = 1/2 in its middle."""
    f = phi[phi.shape[0] // 2]
    k = np.nonzero(f > 0.5)[0][-1]
    return y[k] + (y[k + 1] - y[k]) * (f[k] - 0.5) / (f[k] - f[k + 1])


drops, movie = [], []
for angle in args.angles:
    sim = lf.Simulation(x=(-3 * R, 3 * R), y=(0.0, 2 * R), ref_length=R, cells=args.cells, ref_velocity=U,
                        lattice_velocity=0.04, viscosity=nu_oil, density=oil, periodic=(True, False),
                        device=args.device, precision="double")
    sim.set_boundary("y-", "wall", contact_angle=angle)         # the plate
    sim.set_boundary("y+", "wall")
    sim.add_phase_field(density=(oil, water), viscosity=(nu_oil, nu_water), surface_tension=sigma)
    sim.set_phase(distance=lambda x, y: R - np.hypot(x, y))     # positive in the water
    frames, steps = [sim.phase().T], sim.units.steps(args.time)
    run = runner.Runner(sim, stop_step=steps)                   # prints the progress lines
    run.add_callback(lambda run, sim=sim, frames=frames: frames.append(sim.phase().T),
                     runner.EverySteps(max(steps // 40, 1)))
    run.run()
    phi, (x, y) = sim.phase(), sim.coordinates()
    height = height_of(phi, y)
    found = angle_of_circle(height, phi.sum() * sim.cell_size() ** 2)
    print(f"contact angle {angle:g} degrees: the drop at rest has {found:.1f} degrees and is {height / R:.3f} R high")
    drops.append((angle, found, phi.T))
    movie.append(frames)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, len(drops), figsize=(3.6 * len(drops), 1.6), squeeze=False)
    box = dict(origin="lower", extent=(-3, 3, 0, 2), cmap="Blues", vmin=0, vmax=1.3)
    pictures = []
    for ax, (angle, found, phi) in zip(axes[0], drops):
        pictures.append(ax.imshow(phi, **box))
        ax.set_title(f"{angle:g} degrees", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines["bottom"].set_linewidth(3)
    fig.savefig("drop_on_a_wall.png", dpi=130, bbox_inches="tight")
    print("saved drop_on_a_wall.png")

    if args.gif:
        from matplotlib import animation

        def draw(k):
            for picture, frames in zip(pictures, movie):
                picture.set_data(frames[min(k, len(frames) - 1)])

        animation.FuncAnimation(fig, draw, frames=max(len(f) for f in movie)).save(
            args.gif, writer=animation.PillowWriter(fps=15))
        print(f"saved {args.gif}")
