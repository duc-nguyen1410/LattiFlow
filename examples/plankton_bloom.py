"""Plankton that grows near the surface, in still and in stirred water (lattiflow.ecology).

    python examples/plankton_bloom.py [--device gpu|cpu] [--cells 48] [--time 40]

Plankton P eats a nutrient N where there is light, which fades with the depth; dead plankton becomes
nutrient again (y up, surface at y = 1):

    uptake = g N / (h + N) exp(-a (1 - y)) P
    dN/dt + u.grad N = D lap N + m P - uptake,   dP/dt + u.grad P = D lap P + uptake - m P

with g = 1, h = 0.5, m = 0.05, a = 5 and D = 1e-3. In still water a thin layer grows until its nutrient
is used up. Slow rolls, kept up by a force, bring new nutrient into the light. Depth of the water and
1 / g are the units of length and time. Prints the plankton of both runs and the change of the total
N + P, which must be zero, and saves build/plankton_bloom.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import ecology, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=48, help="cells over the depth")
p.add_argument("--time", type=float, default=40.0, help="length of each run in 1 / g")
args = p.parse_args()

nu, k, total, fields = 0.01, np.pi, {}, {}
rates = ecology.plankton(growth=1.0, half_saturation=0.5, loss=0.05, attenuation=5.0, surface=1.0, axis="y")
for name, speed in (("still", 0.0), ("stirred", 0.1)):
    sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=args.cells, ref_velocity=0.2, viscosity=nu,
                        periodic=(True, False), device=args.device)
    sim.set_boundary("y-", "free_slip")
    sim.set_boundary("y+", "free_slip")
    sim.add_scalar(1e-3, name="nutrient", initial=1.0)
    sim.add_scalar(1e-3, name="plankton", initial=0.05)
    for scalar, rate in rates.items():
        sim.set_reaction(scalar, rate)
    rolls = lambda x, y, s=speed: (s * np.sin(k * x) * np.cos(k * y), -s * np.cos(k * x) * np.sin(k * y))
    sim.set_body_force_field(acceleration=lambda x, y: tuple(2 * nu * k**2 * c for c in rolls(x, y)))
    sim.set_velocity(rolls)                            # the force holds these rolls against friction
    runner.Runner(sim, stop_time=args.time).run()
    N, P = sim.scalar("nutrient"), sim.scalar("plankton")
    total[name], fields[name] = float(P.mean()), P
    print(f"{name}: mean plankton {P.mean():.4f}, largest {P.max():.4f}, "
          f"change of the total {abs(N.mean() + P.mean() - 1.05) / 1.05:.1e}")
print(f"stirred water has {total['stirred'] / total['still']:.2f} times as much plankton")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True, layout="constrained")
    for ax, (name, P) in zip(axes, fields.items()):
        image = ax.imshow(P.T, origin="lower", extent=(0, 2, 0, 1), cmap="YlGn", vmin=0,
                          vmax=max(f.max() for f in fields.values()))
        ax.set(title=f"{name} water", xlabel="x")
    axes[0].set_ylabel("y (surface at 1)")
    fig.colorbar(image, ax=axes, label="plankton")
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/plankton_bloom.png", dpi=110)
    print("saved build/plankton_bloom.png")
