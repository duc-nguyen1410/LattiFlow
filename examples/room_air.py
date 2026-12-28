"""Air in a room with two people: how much CO2 stays (buildings).

    python examples/room_air.py [--device gpu|cpu] [--cells 64] [--speed 0.05] [--outlet low|high] [--time 12]

Fresh air enters through a slot under the ceiling and leaves through a slot in the other wall, near the
floor or (--outlet high) under the ceiling. Two people breathe out CO2, 5e-6 m^3/s each (0.3 litres per
minute, a person at rest); the room is 2 m deep. The mixing by turbulence is not resolved: viscosity and
diffusivity have the value 1e-3 m^2/s, some fifty times that of air, an assumption to change for a real room.
In a steady state the air that leaves carries away what the people breathe out:

    CO2 in the outlet = source / flow rate

for every position of the slots, while the air that the people breathe depends on it. --cells is the number of cells over
the height (2.5 m), a multiple of 16, --time the length of the run in the time that the fresh air needs to fill the room.
Prints the CO2 above that of the fresh air and saves build/room_air.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=64, help="cells over the height of the room")
p.add_argument("--speed", type=float, default=0.05, help="speed in the slot (m/s)")
p.add_argument("--outlet", choices=("low", "high"), default="low")
p.add_argument("--time", type=float, default=12.0)
args = p.parse_args()

length, height, depth = 5.0, 2.5, 2.0
slot, gap, wall = height / 8, height / 16, height / 16              # whole cells if --cells is a multiple of 16
mixing, breath, U = 1e-3, 5e-6, args.speed
people = (1.7, 3.5)                                    # x of the two people (m), the mouth 1.2 m above the floor
flow = U * slot                                        # per metre of depth (m^2/s)
sim = lf.Simulation(x=(-wall, length + wall), y=(0.0, height), ref_length=height, cells=args.cells, ref_velocity=U,
                    viscosity=mixing, density=1.2, lattice_velocity=0.1, periodic=(False, False),
                    device=args.device)


def mouths(x, y):
    """CO2 released per volume of air (1/s, as a fraction): round spots with a radius of about 0.15 m."""
    spot = sum(np.exp(-((x - x0) ** 2 + (y - 1.2) ** 2) / 0.1**2) for x0 in people)
    return breath / depth * spot / (np.pi * 0.1**2)


sim.add_scalar(mixing, name="CO2", source=mouths)
sim.set_boundary("x-", "velocity", velocity=(U, 0.0), scalar=0.0)
sim.set_boundary("x+", "pressure_extrapolated")


def block(x0, x1, y0, y1):
    if y1 - y0 > 1e-9:
        sim.add_geometry(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))


out = gap if args.outlet == "low" else height - gap - slot       # lower edge of the outlet
for x0, x1, y in ((-2 * wall, 0.0, height - gap - slot), (length, length + 2 * wall, out)):
    block(x0, x1, -wall, y)
    block(x0, x1, y + slot, height + wall)
fill = length * height / flow
print(f"fresh air for each person {1000 * flow * depth / len(people):.0f} litres per second, "
      f"the room is filled once in {fill / 60:.0f} minutes")
runner.Runner(sim, stop_time=args.time * fill).run()

x, y = sim.coordinates()
c, u = 1e6 * sim.scalar("CO2"), sim.velocity()[0]
room = (x > 0) & (x < length)
i = np.searchsorted(x, length + 0.5 * wall)                      # inside the slot of the outlet
passes = u[i].sum() * sim.cell_size()                            # the flow rate
leaves = (c[i] * u[i]).sum() / u[i].sum()
breathe = c[room][:, (y > 1.0) & (y < 1.8)].mean()
print(f"CO2 above the fresh air: in the outlet {leaves:.1f} ppm (exact {1e6 * len(people) * breath / depth / passes:.1f}), "
      f"mean between 1.0 and 1.8 m {breathe:.0f} ppm")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(7.4, 3.4), layout="constrained")
    image = ax.pcolormesh(x, y, c.T, cmap="YlOrRd", vmin=0, vmax=3 * breathe, shading="nearest")
    speed = np.ma.masked_equal(np.hypot(*sim.velocity()), 0.0)
    ax.streamplot(x, y, *(np.ma.array(v, mask=speed.mask).T for v in sim.velocity()), color="0.35", density=1.1, linewidth=0.6, arrowsize=0.7)
    ax.plot(people, (1.2, 1.2), "o", color="#0072B2", label="people")
    for x0, x1 in ((-wall, 0.0), (length, length + wall)):
        ax.fill_between(x[(x > x0) & (x < x1)], 0, height, color="0.6", zorder=0)
    ax.set(xlabel="x (m)", ylabel="height (m)", xlim=(-wall, length + wall), ylim=(0, height), aspect="equal")
    ax.legend(loc="lower left")
    fig.colorbar(image, ax=ax, label="CO2 above the fresh air (ppm)")
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/room_air.png", dpi=110)
    print("saved build/room_air.png")
