"""Slow convection in the mantle, against a benchmark (lattiflow.geo).

    python examples/mantle_convection.py [--device gpu|cpu] [--cells 48] [--time 0.4] [--contrast 1]
                                         [--rayleigh 1e4] [--prandtl 20]

A square of rock, hot below and cold above, whose sides let no heat and no stress through. The viscosity
falls with the temperature, nu(T) = nu_cold contrast^(-T). Lengths in H, times in H^2 / kappa:

    du/dt + u.grad u = -grad p + div(nu (grad u + grad u^T)) + Ra Pr T e_y,   dT/dt + u.grad T = lap T

with Ra = g beta dT H^3 / (nu_cold kappa). In rock Pr = nu / kappa is so large that du/dt + u.grad u does
not matter; the script takes 20. With --contrast 1 and Ra = 1e4 this is case 1a of B. Blankenbach et al.,
Geophys. J. Int. 98, 23 (1989): Nu = 4.884. A contrast up to about 10 works with these settings. Prints
the Nusselt number and saves build/mantle_convection.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import geo, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=48, help="cells along each side")
p.add_argument("--time", type=float, default=0.4, help="length of the run in H^2 / kappa")
p.add_argument("--contrast", type=float, default=1.0, help="viscosity of cold over hot rock")
p.add_argument("--rayleigh", type=float, default=1e4)
p.add_argument("--prandtl", type=float, default=20.0)
args = p.parse_args()

Ra, Pr = args.rayleigh, args.prandtl
speed = 100.0 * (args.contrast * Ra / 1e4) ** 0.6      # above the largest speed expected, in kappa / H
sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=args.cells, ref_velocity=speed, viscosity=Pr,
                    periodic=(False, False), device=args.device)
sim.add_scalar(1.0, name="T", buoyancy=(0.0, Ra * Pr))
sim.set_boundary("x-", "free_slip")
sim.set_boundary("x+", "free_slip")
sim.set_boundary("y-", "free_slip", scalar=1.0, scalar_bc="value")
sim.set_boundary("y+", "free_slip", scalar=0.0, scalar_bc="value")
sim.set_viscosity(geo.viscosity(Pr, contrast=args.contrast, cold=0.0, hot=1.0))
sim.set_scalar(lambda x, y: 1 - y + 0.1 * np.cos(np.pi * x) * np.sin(np.pi * y), "T")
runner.Runner(sim, stop_time=args.time).run()
T, n = sim.scalar("T"), args.cells
wall = [np.mean(8 * w - 9 * a + b) * n / 3 for w, a, b in ((1.0, T[:, 0], T[:, 1]), (0.0, T[:, -1], T[:, -2]))]
volume = 1 + np.mean(sim.velocity()[1] * T)
print(f"Nu = {volume:.4f} (volume average), {wall[0]:.4f} (lower plate), {-wall[1]:.4f} (upper plate)"
      + ("; benchmark 4.884" if args.contrast == 1 and Ra == 1e4 else ""))
print(f"root mean square of the speed {np.sqrt(np.mean(np.sum(sim.velocity() ** 2, axis=0))):.2f} kappa / H"
      + ("; benchmark 42.86" if args.contrast == 1 and Ra == 1e4 else ""))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for ax, field, title, colours in ((axes[0], T, "temperature", "RdYlBu_r"),
                                      (axes[1], sim.viscosity_field() / Pr, "viscosity / cold viscosity", "viridis")):
        fig.colorbar(ax.imshow(field.T, origin="lower", extent=(0, 1, 0, 1), cmap=colours), ax=ax)
        ax.set(title=title, xlabel="x / H")
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/mantle_convection.png", dpi=110)
    print("saved build/mantle_convection.png")
