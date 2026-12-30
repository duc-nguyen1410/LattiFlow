"""Waste water in a river with an island (environment).

    python examples/river_outfall.py [--device gpu|cpu] [--cells 48] [--speed 0.5] [--decay 1e-3]
                                     [--release 10] [--time 3]

A pipe at the bank releases a substance, 10 g/s, into a river that is 24 m wide and 2 m deep. The river is seen from above, with
one velocity for the whole depth; the turbulence of the river mixes momentum and the substance with
0.05 m^2/s, an assumption to change for a real river. Bacteria remove the substance with the rate k c. In a
steady state

    released = removed in the river + carried out at the end

--cells is the number of cells over the width, --time the length of the run in the time that the mean flow
needs for the 240 m. Prints this balance and the largest value at the other bank, and saves build/river_outfall.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import chemistry, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=48, help="cells over the width of the river")
p.add_argument("--speed", type=float, default=0.5, help="mean speed (m/s)")
p.add_argument("--decay", type=float, default=1e-3, help="rate k (1/s)")
p.add_argument("--release", type=float, default=10.0, help="what the pipe releases (g/s)")
p.add_argument("--time", type=float, default=3.0)
args = p.parse_args()

length, width, depth, mixing, U = 240.0, 24.0, 2.0, 0.05, args.speed
pipe, size = (20.0, 2.0), 1.0                                    # position and radius of the cloud at the pipe (m)
sim = lf.Simulation((length, width), ref_length=width, cells=args.cells, ref_velocity=1.5 * U, viscosity=mixing,
                    density=1000.0, periodic=(False, False), device=args.device)


def released(x, y):
    """g/m^3 per second."""
    return args.release / depth * np.exp(-((x - pipe[0]) ** 2 + (y - pipe[1]) ** 2) / size**2) / (np.pi * size**2)


sim.add_scalar(mixing, name="c", source=released)
sim.set_reaction("c", chemistry.decay(args.decay))
sim.set_boundary("x-", "velocity", velocity=lambda x, y: (6 * U * y / width * (1 - y / width), 0.0), scalar=0.0)
sim.set_boundary("x+", "pressure_extrapolated")
angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
island = np.column_stack([70 + 12 * np.cos(angle), 10 + 3 * np.sin(angle)])
sim.add_geometry(island)
sim.set_velocity(lambda x, y: (6 * U * y / width * (1 - y / width), 0 * y))
runner.Runner(sim, stop_time=args.time * length / U).run()

x, y = sim.coordinates()
c, u, h = sim.scalar("c"), sim.velocity()[0], sim.cell_size()
inside = released(*np.meshgrid(x, y, indexing="ij")).sum() * h * h * depth
removed = args.decay * c.sum() * h * h * depth
carried = (c[-3] * u[-3]).sum() * h * depth
print(f"released {inside:.3f} g/s = removed {removed:.3f} + carried out {carried:.3f} g/s, "
      f"difference {100 * (removed + carried) / inside - 100:.2f} %")
print(f"largest value at the other bank {c[:, -1].max():.4f} g/m3, all mixed it would be "
      f"{args.release / (U * width * depth):.4f} g/m3 without the bacteria")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(9, 2.2), layout="constrained")
    image = ax.pcolormesh(x, y, np.maximum(c, 1e-4).T, cmap="YlGnBu", norm=matplotlib.colors.LogNorm(0.01, 10), shading="nearest")
    ax.fill(*island.T, color="#8c6d31")
    ax.plot(*pipe, "v", color="#D55E00")
    ax.annotate("pipe", pipe, (26, 4), color="#D55E00")
    ax.set(xlabel="along the river (m)", ylabel="width (m)", aspect="equal")
    fig.colorbar(image, ax=ax, label="substance (g/m3)")
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/river_outfall.png", dpi=110)
    print("saved build/river_outfall.png")
