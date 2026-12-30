"""Two chemicals that react where the flow brings them together: a + b -> product (lattiflow.chemistry).

    python examples/stirred_reaction.py [--device gpu|cpu] [--cells 128] [--time 3] [--rate 20]

The middle half of a periodic box (0.25 < x < 0.75) holds a, the rest b. They react with the rate k a b. In water at
rest they meet only by diffusion; vortices stretch the border between them and make much more product:

    da/dt + u.grad a = D lap a - k a b,   db/dt + u.grad b = D lap b - k a b,
    dc/dt + u.grad c = D lap c + k a b

Length and speed are those of the vortices, D = 1/1000, viscosity 1/1000. Prints the product with and
without vortices, and the change of the total of a and product, which must be zero, and saves
build/stirred_reaction.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import chemistry, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=128, help="cells along each side of the box")
p.add_argument("--time", type=float, default=3.0, help="length of each run in L / U")
p.add_argument("--rate", type=float, default=20.0, help="rate constant k")
args = p.parse_args()

made, sims = {}, {}
for name, speed in (("at rest", 0.0), ("stirred", 1.0)):
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=args.cells, ref_velocity=1.0, viscosity=1e-3,
                        periodic=(True, True), device=args.device)
    for scalar in ("a", "b", "product"):
        sim.add_scalar(1e-3, name=scalar)
    sim.set_scalar(lambda x, y: 0.5 * (1 + np.tanh((0.25 - np.abs(x - 0.5)) / 0.02)), "a")
    sim.set_scalar(lambda x, y: 0.5 * (1 - np.tanh((0.25 - np.abs(x - 0.5)) / 0.02)), "b")
    for scalar, rate in chemistry.combine(args.rate).items():
        sim.set_reaction(scalar, rate)
    sim.set_velocity(lambda x, y: (speed * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y),
                                   -speed * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)))
    start = sim.scalar("a").mean()
    runner.Runner(sim, stop_time=args.time).run()
    made[name], sims[name] = float(sim.scalar("product").mean()), sim
    change = abs(sim.scalar("a").mean() + made[name] - start) / start
    print(f"{name}: product {made[name]:.5f}, change of a + product {change:.1e}")
print(f"stirring makes {made['stirred'] / made['at rest']:.2f} times as much product")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for ax, (title, field) in zip(axes, (("a, stirred", sims["stirred"].scalar("a")),
                                         ("product, stirred", sims["stirred"].scalar("product")),
                                         ("product, at rest", sims["at rest"].scalar("product")))):
        fig.colorbar(ax.imshow(field.T, origin="lower", extent=(0, 1, 0, 1), cmap="viridis"), ax=ax, shrink=0.8)
        ax.set(title=title, xlabel="x")
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/stirred_reaction.png", dpi=110)
    print("saved build/stirred_reaction.png")
