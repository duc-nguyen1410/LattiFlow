"""Channel flow of paint, polymer and mud: viscosity laws of lattiflow.rheology against their exact profiles.

    python examples/yield_stress_channel.py [--device gpu|cpu] [--cells 32] [--time 3]

A pressure gradient pushes a fluid between two plates at rest. The viscosity depends on the shear rate:

    power law          K g^(n - 1), thinner when sheared (n = 0.5)
    Cross              from a high viscosity at rest to a low one at a high shear rate
    Bingham            flows only above a yield stress: a plug moves in the middle of the channel
    Herschel-Bulkley   a yield stress, then a power law

Length, speed and density are 1. The exact profile comes from rheology.channel_flow, which solves the
steady equation for each law. --cells is the number of cells across the channel, --time the length of a
run in H^2 / nu. Prints the largest error of every profile and saves build/yield_stress_channel.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import rheology

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=32, help="cells across the channel")
p.add_argument("--time", type=float, default=3.0, help="length of each run in H^2 / nu")
args = p.parse_args()

n, nu, push = args.cells, 0.02, 0.1                # a typical viscosity; pressure gradient over density
laws = {"power law": rheology.power_law(0.02, 0.5, density=1.0, smallest_shear=0.05),
        "Cross": rheology.cross(0.05, 0.01, time=1.0, n=0.8, density=1.0),
        "Bingham": rheology.bingham(0.01, 0.01, density=1.0, smoothing=20.0),
        "Herschel-Bulkley": rheology.herschel_bulkley(0.01, 0.02, 0.7, density=1.0, smoothing=20.0)}
profiles = {}
for name, law in laws.items():
    sim = lf.Simulation((4 / n, 1.0), ref_length=1.0, cells=n, ref_velocity=1.0, viscosity=nu,
                        periodic=(True, False), device=args.device)
    sim.set_boundary("y-", "wall")
    sim.set_boundary("y+", "wall")
    sim.set_viscosity(law)
    sim.set_body_force(acceleration=(push, 0.0))
    sim.run(time=args.time / nu)
    y, u = rheology.channel_flow(law, 1.0, push, points=2 * n + 1)
    got = sim.velocity()[0].mean(axis=0)
    profiles[name] = (y, u, got)
    print(f"{name}: u_max = {got.max():.4f} (exact {u.max():.4f}), "
          f"largest error {np.abs(got - u[1::2]).max() / u.max():.1e} of u_max")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    for (name, (y, u, got)), colour in zip(profiles.items(), ("#0072B2", "#D55E00", "#009E73", "#CC79A7")):
        ax.plot(u / u.max(), y, color=colour)
        ax.plot(got / u.max(), (np.arange(n) + 0.5) / n, "o", mfc="none", ms=4, color=colour, label=name)
    ax.set(xlabel="u / u_max", ylabel="y / H", title="symbols: LattiFlow, lines: exact")
    ax.legend(frameon=False, loc="center left")
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/yield_stress_channel.png", dpi=110)
    print("saved build/yield_stress_channel.png")
