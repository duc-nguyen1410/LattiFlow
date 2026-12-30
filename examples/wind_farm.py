"""Wind turbines in a row: the power that the wakes cost (wind energy).

    python examples/wind_farm.py [--device gpu|cpu] [--cells 16] [--distance 5] [--turbines 3]
                                 [--thrust 1.3333] [--upstream 10] [--time 2]

Each turbine is a disc that brakes the wind, not resolved blades: a force -C/2 |u| u per area of the disc, in a formula
that the solver evaluates in every cell. For one disc in a wide and frictionless flow the momentum theory gives

    speed at the disc / wind speed = 1 / (1 + C / 4),   power / power in the wind = C / (1 + C / 4)^3

(C = 2 is the limit of Betz, 16/27). The case is in 2D, a cut at the height of the hub: the wakes recover more slowly than in 3D.
The turbulence mixes with 2.5 m^2/s, an assumption to change for a real site. --cells is the number of cells per diameter (100 m), --distance
that between the turbines in diameters, --upstream the distance from the inlet to the first one (the box is twice as
wide): in 2D a disc slows the wind far ahead of it, so a small box gives a speed above the theory. --time the length of the run in the time that the wind needs for the
box. Prints the speed at each disc and its power, and saves build/wind_farm.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=16, help="cells per diameter")
p.add_argument("--distance", type=float, default=5.0, help="between the turbines, in diameters")
p.add_argument("--turbines", type=int, default=3)
p.add_argument("--thrust", type=float, default=4 / 3, help="C, with the speed at the disc")
p.add_argument("--upstream", type=float, default=10.0, help="diameters from the inlet to the first turbine")
p.add_argument("--time", type=float, default=2.0)
args = p.parse_args()

D, wind, mixing, C = 100.0, 10.0, 2.5, args.thrust
h = D / args.cells
places = [args.upstream * D + i * args.distance * D for i in range(args.turbines)]
length, width = places[-1] + 8 * D, 2 * args.upstream * D
sim = lf.Simulation(x=(0.0, length), y=(-width / 2, width / 2), ref_length=D, cells=args.cells, ref_velocity=wind,
                    viscosity=mixing, density=1.2, lattice_velocity=0.1, periodic=(False, True), device=args.device)
sim.set_boundary("x-", "velocity", velocity=(wind, 0.0))
sim.set_boundary("x+", "pressure_extrapolated")


def disc(distance):
    """The disc spread over a few cells along the wind (1/m)."""
    return np.exp(-(distance / (1.5 * h)) ** 2) / (np.pi**0.5 * 1.5 * h)


def brake(x, y, u):
    nearest = abs(x - places[0])
    for x0 in places[1:]:
        nearest = np.minimum(nearest, abs(x - x0))
    return np.where(abs(y) < D / 2, -0.5 * C * u * abs(u) * disc(nearest), 0.0), 0.0


sim.set_body_force_field(acceleration=lf.formula(brake))
sim.set_velocity((wind, 0.0))
runner.Runner(sim, stop_time=args.time * length / wind).run()

x, y = sim.coordinates()
u = sim.velocity()[0]
behind = u[:, np.abs(y) < D / 2]
for i, x0 in enumerate(places):
    weight = disc(x - x0)[:, None] / disc(x - x0).sum()
    speed = (weight * behind).sum(axis=0) / wind
    power = C * (speed**3).mean()
    theory = f" (theory {1 / (1 + C / 4):.3f} and {C / (1 + C / 4) ** 3:.3f})" if i == 0 else ""
    print(f"turbine {i + 1}: speed at the disc {speed.mean():.3f} of the wind, power {power:.3f} of that in the wind{theory}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(9, 2.6), layout="constrained")
    image = ax.pcolormesh(x / D, y / D, u.T, cmap="viridis", vmin=0, vmax=1.1 * wind, shading="nearest")
    for x0 in places:
        ax.plot((x0 / D, x0 / D), (-0.5, 0.5), color="white", lw=2)
    ax.set(xlabel="along the wind (diameters)", ylabel="across", xlim=(places[0] / D - 3, length / D), ylim=(-2.5, 2.5), aspect="equal")
    fig.colorbar(image, ax=ax, label="wind speed (m/s)")
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/wind_farm.png", dpi=110)
    print("saved build/wind_farm.png")
