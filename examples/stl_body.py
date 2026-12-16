"""Drag on a 3D body read from an STL file, in a stream at Re = 100.

    python examples/stl_body.py [--device gpu|cpu] [--stl FILE] [--reynolds 100]
                                [--cells 10] [--time 15]

A body sits in a stream of speed U. The input is

    Re = U D / nu        Reynolds number (100), D the thickness of the body

With lengths in D, velocities in U and times in D / U the equations are those
of Navier and Stokes with the viscosity 1 / Re. The domain is 10 D long and
4 D wide and high, with an inlet, a pressure outlet and periodic sides: the
body is one of a row of equal bodies side by side, 4 D apart. Over the last
3 D in front of the outlet a sponge layer brings the fluid back to the speed U,
which damps the sound of the sudden start.

An STL file is a list of triangles, the format that CAD programs write. This
script writes its own, build/body.stl: an ellipsoid 40 mm long and 20 mm
thick, in millimetres. With --stl FILE it takes yours instead; the file is
then scaled so that its height (z) is D and its centre is at the origin. The
wall of the body is where the triangles are, not a staircase of cells.

The drag is computed in two ways that must agree once the flow is steady:

    1. from the fluid that hits the surface (Simulation.force);
    2. from the momentum the stream has lost between a plane in front of the
       body and a plane behind it (pressure + rho u^2 - 2 / Re du/dx, integrated).

Saves build/stl_body.png (the body, the velocity in the plane z = 0 and the
drag in time) and prints both drag coefficients, 2 F / (rho U^2 A) with A the
area of the body seen from the front. A finer run:

    python examples/stl_body.py --cells 20 --time 20 --device gpu
"""
import argparse
import pathlib

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--stl", metavar="FILE", help="your own body instead of the ellipsoid")
p.add_argument("--reynolds", type=float, default=100.0, help="U D / nu")
p.add_argument("--cells", type=int, default=10, help="cells across the thickness D")
p.add_argument("--time", type=float, default=15.0, help="length of the run in D / U")
args = p.parse_args()

pathlib.Path("build").mkdir(exist_ok=True)
if args.stl is None:
    ball = lattiflow.sphere(radius=10.0)                             # a triangle mesh, in mm
    lattiflow.save_stl(lattiflow.Mesh(ball.vertices * (2, 1, 1), ball.triangles), "build/body.stl")
path = args.stl or "build/body.stl"
mesh = lattiflow.load_stl(path)
low, high = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
scale = 1.0 / (high[2] - low[2])                                     # file units -> D
offset = -scale * (low + high) / 2                                   # centre -> origin
print(f"{path}: {len(mesh.triangles)} triangles, {' x '.join(f'{s:g}' for s in high - low)} in the file")

nu = 1.0 / args.reynolds                                             # viscosity
sim = lattiflow.Simulation(x=(-3, 7), y=(-2, 2), z=(-2, 2), length=1.0, cells=args.cells,
                           velocity=1.0, viscosity=nu, density=1.0, periodic=(False, True, True),
                           device=args.device)
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0, 0.0))         # inlet
sim.set_boundary("x+", "pressure", pressure=0.0)                     # outlet
sim.set_sponge(sim.sponge_ramp({"x+": 3.0}, rate=20.0), velocity=(1.0, 0.0, 0.0))   # absorbs the sound
sim.set_velocity((1.0, 0.0, 0.0))
body = sim.add_geometry(path, scale=scale, offset=offset)
print(sim)

# Area seen from the front: half of the sum of the triangles projected along x.
x, y, z = sim.coordinates()
corners = (scale * mesh.vertices + offset)[mesh.triangles]           # (triangle, corner, axis)
normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2
area = np.abs(normals[:, 0]).sum() / 2                               # exact for a convex body

history = []
run = runner.Runner(sim, stop_time=args.time)                        # prints the progress lines
run.add_callback(lambda run: history.append((sim.time, 2 * sim.force(body)[0] / area)),
                 runner.EveryTime(0.1))
run.run()
t, drag = np.array(history).T

# The momentum lost by the stream, from the fields on two planes.
u, pressure = sim.velocity(), sim.pressure()
rho = sim.solver.density()                                           # not quite 1: without it the balance is 1 % off
width = 4.0 * 4.0                                                    # cross-section of the domain


def momentum(i):
    """Force of the stream through the plane of cells i: pressure + rho u^2 - viscous stress."""
    du_dx = (u[0, i + 1] - u[0, i - 1]) / (x[i + 1] - x[i - 1])
    return width * np.mean(pressure[i] + rho[i] * u[0, i]**2 - 2 * nu * du_dx)


front, behind = np.searchsorted(x, (-2.0, 3.0))
balance = 2 * (momentum(front) - momentum(behind)) / area
print(f"drag coefficient {drag[-1]:.4f} from the surface, {balance:.4f} from the momentum balance "
      f"(difference {100 * (balance / drag[-1] - 1):+.2f} %), "
      f"change over the last 2 D/U {100 * (drag[-1] / np.interp(t[-1] - 2, t, drag) - 1):+.2f} %")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig = plt.figure(figsize=(8.5, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.25, 1))
    ax = fig.add_subplot(grid[0, :])
    middle = len(z) // 2
    speed = np.ma.masked_equal(u[0, :, :, middle], 0.0)              # cells in the body are at rest
    image = ax.imshow(speed.T, origin="lower", extent=(-3, 7, -2, 2), cmap="viridis")
    ax.streamplot(x, y, u[0, :, :, middle].T, u[1, :, :, middle].T, color="w", linewidth=0.5,
                  density=1.1, arrowsize=0.6)
    ax.set(xlabel="x / D", ylabel="y / D", title=f"Velocity u / U in the plane z = 0, Re = {args.reynolds:g}")
    fig.colorbar(image, ax=ax, shrink=0.9)
    ax = fig.add_subplot(grid[1, 0], projection="3d")
    ax.plot_trisurf(*(scale * mesh.vertices + offset).T, triangles=mesh.triangles, color="#9ecae1",
                    edgecolor="0.4", linewidth=0.1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("The triangles of the STL file")
    ax = fig.add_subplot(grid[1, 1])
    ax.plot(t, drag, label="force on the surface")
    ax.axhline(balance, color="0.3", ls="--", lw=1, label="momentum balance at the end")
    ax.set(xlabel="t U / D", ylabel="drag coefficient", xlim=(0, args.time),
           ylim=(0.6 * drag[-1], 1.8 * drag[-1]))
    ax.legend(frameon=False)
    fig.savefig("build/stl_body.png", dpi=110)
    print("saved build/stl_body.png")
