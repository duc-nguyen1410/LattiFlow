"""Flow over and through a porous layer in a channel, against the exact Brinkman solution.

    python examples/porous_channel.py [--device gpu|cpu] [--cells 64] [--time 2]
                                      [--darcy 1e-2 1e-3 3e-4] [--porosity 0.6] [--layer 0.5]

A channel of height H has a porous layer, for example a bed of grains, on its
lower wall. A pressure gradient pushes fluid through the bed and over it. The
grains are not resolved: the bed is a zone in which the fluid feels a drag
proportional to its velocity (Darcy's law). The inputs are

    Da = K / H^2      Darcy number, K the permeability of the bed (three values)
    epsilon           porosity, the fluid fraction of the bed (0.6)
    a / H             thickness of the bed (0.5)

The flow is slow and steady. With lengths in H and velocities in G H^2 / nu, G
the pressure gradient divided by the density and nu the viscosity, the
equations for the velocity u(y) along the channel are

    above the bed     0 = u'' + 1
    in the bed        0 = u'' - (epsilon / Da) u + epsilon        (Brinkman)

with u = 0 on both walls and u and u' continuous at the top of the bed. u is
the volume of fluid that crosses a unit area per unit time, also in the bed.
Deep in the bed u = Da: Darcy's law. Near its top the fluid above drags the
fluid in the bed along, over a distance of about sqrt(Da / epsilon).

This example uses lattiflow.Solver in lattice units (lengths in cells, times
in steps): porous zones are not wrapped by lattiflow.Simulation yet. --cells
is the channel height in cells and --time the length of each run in H^2 / nu,
the time in which viscosity acts across the channel.

Saves build/porous_channel.png (the profiles) and prints for every Darcy
number the velocity deep in the bed, the flow rate and the largest error of the
profile next to the exact solution.
"""
import argparse
import pathlib

import numpy as np

import lattiflow
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=64, help="cells across the channel height H")
p.add_argument("--time", type=float, default=2.0, help="length of each run in H^2 / nu")
p.add_argument("--darcy", type=float, nargs="+", default=[1e-2, 1e-3, 3e-4], help="K / H^2")
p.add_argument("--porosity", type=float, default=0.6)
p.add_argument("--layer", type=float, default=0.5, help="thickness of the bed in H")
args = p.parse_args()

H, eps, a = args.cells, args.porosity, args.layer
tau = 0.8                                   # relaxation time; it sets the viscosity in lattice units
nu = (tau - 0.5) / 3
G = 0.1 * nu / H**2                         # force per unit mass: makes G H^2 / nu = 0.1 cells per step


def exact(y, Da):
    """Velocity in G H^2 / nu at the height y / H: two formulas joined at y = a."""
    r = (eps / Da) ** 0.5
    # bed: Da (1 - cosh r y) + B sinh r y;   above it: (1 - y^2) / 2 + C (y - 1)
    B, C = np.linalg.solve([[np.sinh(r * a), 1 - a], [r * np.cosh(r * a), -1]],
                           [(1 - a * a) / 2 - Da * (1 - np.cosh(r * a)), -a + Da * r * np.sinh(r * a)])
    return np.where(y < a, Da * (1 - np.cosh(r * y)) + B * np.sinh(r * y), (1 - y**2) / 2 + C * (y - 1))


def simulate(Da):
    """Steady velocity profile in G H^2 / nu."""
    sim = lattiflow.Solver((4, H + 2), tau=tau, collision="trt", device=args.device)
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = sim.add_boundary("wall")      # the fluid lies between y = 1 and H + 1
    sim.geometry = ids
    bed = np.array([(-1, 0), (5, 0), (5, 1 + a * H), (-1, 1 + a * H)])   # corners of the bed
    sim.add_geometry(bed, porosity=eps, permeability=Da * H**2,
                     forchheimer=0)                        # 0: no drag quadratic in u
    sim.body_force = (G, 0.0)
    runner.Runner(sim, stop_step=round(args.time * H**2 / nu)).run()   # prints the progress lines
    return sim.velocity()[0, 0, 1:-1] / (G * H**2 / nu)


y = (np.arange(H) + 0.5) / H                               # height of the cell centres
profiles = []
for Da in args.darcy:
    print(f"Da = {Da:g}")
    profiles.append(simulate(Da))

deep = np.argmin(np.abs(y - a / 2))                        # the cell halfway down the bed
for Da, u in zip(args.darcy, profiles):
    ue = exact(y, Da)
    print(f"Da = {Da:g}: in the bed u = {u[deep]:.4e} (exact {ue[deep]:.4e}, Darcy's law {Da:.4e}), "
          f"flow rate {u.mean():.5f} (exact {ue.mean():.5f}), "
          f"largest error {np.abs(u - ue).max() / ue.max():.1e} of u_max")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
    fine = np.linspace(0, 1, 800)
    for ax in axes:
        ax.axhspan(0, a, color="0.9")
        for Da, u, colour in zip(args.darcy, profiles, ("#0072B2", "#D55E00", "#009E73", "#CC79A7")):
            ax.plot(exact(fine, Da), fine, color=colour)
            ax.plot(u[::2], y[::2], "o", color=colour, mfc="none", ms=4, label=f"Da = {Da:g}")
        ax.set_xlabel(r"$u\,\nu / (G H^2)$")
    axes[0].set(ylabel="y / H", ylim=(0, 1), xlim=(0, None), title="Velocity (grey: the porous bed)")
    axes[0].legend(title="symbols: Lattiflow\nlines: exact", frameon=False)
    axes[1].set(xscale="log", title="The same, logarithmic")
    axes[1].set_xlim(left=min(args.darcy) / 4)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/porous_channel.png", dpi=110)
    print("saved build/porous_channel.png")
