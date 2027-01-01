"""Cold water: convection beside a calm layer, as in a lake under ice (lattiflow.ocean).

    python examples/cold_water.py [--device gpu|cpu] [--cells 64] [--rayleigh 1e7] [--bottom 8] [--time 1600] [--gif PATH]

Fresh water is heaviest at 4 degrees. In a closed box with a top at 0 and a bottom at 8 degrees, the water between
4 and 8 degrees is lighter than what lies above it and convects; the colder water above it is lighter still and
stays calm, and the plumes run into it from below. With the density of the water itself (lattiflow.ocean.buoyancy)

    Du/Dt = -grad p + nu lap u + g (rho(T) - rho(4)) / rho(4),   DT/Dt = kappa lap T

with Pr = nu / kappa = 11.57. The size H of the box follows from Ra = g a dT^q H^3 / (nu kappa), where
rho = rho(4) (1 - a |T - 4|^q); Ra = 1e7 is a box of 8 cm. The side walls let no heat through. This is the case of
Q. Wang et al., J. Fluid Mech. (2019), doi 10.1017/jfm.2019.286: at Ra = 1e7 with 8 degrees below they give Nu = 7.05 and
the temperature 0.649 dT in the middle; their theta_m is 4 / bottom, so --bottom 10 is Nu = 9.21. --time is in
free-fall times (g a dT^q / H)^(-1/2), about 4 seconds each: heat needs many of them to cross the calm layer.
Saves build/cold_water.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import ocean, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=64, help="cells along each side")
p.add_argument("--rayleigh", type=float, default=1e7)
p.add_argument("--bottom", type=float, default=8.0, help="temperature of the bottom in degrees; the top has 0")
p.add_argument("--time", type=float, default=1600.0, help="in free-fall times; the mean is over the second half")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the temperature")
args = p.parse_args()

Ra, dT, g, nu = args.rayleigh, args.bottom, 9.81, 1.57e-6       # water at 4 degrees, SI units
kappa = nu / 11.57
light = 1 - ocean.freshwater_density(4 + dT) / ocean.freshwater_density(4.0)     # a dT^q
H = (Ra * nu * kappa / (g * light)) ** (1 / 3)
speed = (g * light * H) ** 0.5
sim = lf.Simulation((H, H), ref_length=H, cells=args.cells, ref_velocity=0.1 * speed, viscosity=nu,
                    periodic=(False, False), device=args.device)
sim.add_scalar(kappa, name="T", reference=4.0, scheme="weno5")
# The weight is counted from the water at 4 + dT / 4 degrees, not at 4: that changes only the pressure and keeps its
# mean small. A large mean would change the density on the lattice, and the run would warn.
sim.set_body_force_field(acceleration=ocean.buoyancy((0.0, -g), temperature=4.0 + dT / 4))
sim.set_boundary("y-", "wall", scalar=dT)
sim.set_boundary("y+", "wall", scalar=0.0)
sim.set_scalar(lambda x, y: dT * (1 - y / H + 0.05 * np.cos(np.pi * x / H) * np.sin(np.pi * y / H)), "T")

n, seconds, values, frames = args.cells, H / speed, [], []


def record(run):
    if sim.time > args.time * seconds / 2:
        T, v = sim.scalar("T"), sim.velocity()
        wall = [np.mean(8 * w - 9 * a + b) * n / 3 / dT for w, a, b in ((dT, T[:, 0], T[:, 1]), (0, T[:, -1], T[:, -2]))]
        middle = T[n // 2 - 1:n // 2 + 1, n // 2 - 1:n // 2 + 1].mean() / dT
        values.append([wall[0], -wall[1], 1 + np.mean(v[1] * T) * H / (kappa * dT), middle, np.mean(v**2 * 2) * (H / nu)**2])


run = runner.Runner(sim, stop_time=args.time * seconds)
run.add_callback(record, runner.EveryTime(seconds / 2))
if args.gif:
    run.add_callback(lambda run: frames.append((sim.time, sim.scalar("T").astype("f4"))),
                     runner.EveryTime(args.time * seconds / 60))
run.run()
low, high, volume, middle, re2 = np.mean(values, axis=0)
print(f"box of {100 * H:.1f} cm, {dT:g} degrees below and 0 above, largest density at {4 / dT:.3f} dT")
print(f"Nu = {low:.2f} (bottom), {high:.2f} (top), {volume:.2f} (volume average), Re = {re2**0.5:.1f}, middle at {middle:.3f} dT"
      + ("; published: Nu = 7.05, Re = 27.1, 0.649 dT" if Ra == 1e7 and dT == 8 else ""))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    size = 100 * H
    x = (np.arange(n) + 0.5) * size / n
    fig, ax = plt.subplots(figsize=(4.8, 4), layout="constrained")
    image = ax.imshow(sim.scalar("T").T, origin="lower", extent=(0, size, 0, size), cmap="RdYlBu_r", vmin=0, vmax=dT)
    line = [ax.contour(x, x, sim.scalar("T").T, [4.0], colors="k", linewidths=1.2)]
    ax.set(title=f"t = {sim.time:.0f} s; black: 4 °C, the heaviest water", xlabel="x (cm)", ylabel="y (cm)")
    fig.colorbar(image, ax=ax, label="temperature (°C)")
    if frames:
        from matplotlib.animation import FuncAnimation, PillowWriter

        def draw(i):
            time, T = frames[i]
            image.set_data(T.T)
            line[0].remove()
            line[0] = ax.contour(x, x, T.T, [4.0], colors="k", linewidths=1.2)
            ax.set_title(f"t = {time:.0f} s; black: 4 °C, the heaviest water")
        pathlib.Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        FuncAnimation(fig, draw, len(frames)).save(args.gif, PillowWriter(fps=12), dpi=80)
        print("saved", args.gif)
        draw(len(frames) - 1)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/cold_water.png", dpi=110)
    print("saved build/cold_water.png")
