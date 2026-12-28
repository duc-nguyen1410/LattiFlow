"""Smoke from a chimney in the wind behind a building (lattiflow.atmosphere).

    python examples/smoke_plume.py [--device gpu|cpu] [--cells 48] [--time 40] [--gif PATH]

The wind near the ground follows the logarithmic profile, 5 m/s at 10 m over grass. It meets a building
8 m high, and a source above the roof releases smoke. The run is 2D and uses the viscosity 0.1 m^2/s in
place of that of air, plus a Smagorinsky model: it shows the wake, it is not a forecast. --cells is the
number of cells over the height of the box (40 m), --time the length of the run in seconds. Prints how
much of the released smoke is in the box, 100 % until the first smoke leaves it (after about 15 s), and
saves build/smoke_plume.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import atmosphere, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=48, help="cells over the height of the box")
p.add_argument("--time", type=float, default=40.0, help="length of the run (s)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the smoke")
args = p.parse_args()

H, L, nu = 40.0, 120.0, 0.1
wind = atmosphere.log_wind(5.0, height=10.0, roughness=0.03, dim=2)
sim = lf.Simulation((L, H), ref_length=H, cells=args.cells, ref_velocity=10.0, viscosity=nu,
                    periodic=(False, False), smagorinsky=0.16, device=args.device)
sim.add_scalar(nu, name="smoke")
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "free_slip")
sim.set_boundary("x-", "velocity", velocity=wind)
sim.set_boundary("x+", "pressure_extrapolated")
sim.add_geometry(np.array([(30.0, -2.0), (40.0, -2.0), (40.0, 8.0), (30.0, 8.0)]))
sim.set_scalar_source("smoke", field=atmosphere.smoke_source(1.0, centre=(35.0, 13.0), radius=1.5))
sim.set_velocity(wind)
frames, amount = [], []
cell = (H / args.cells) ** 2
run = runner.Runner(sim, stop_time=args.time)
run.add_callback(lambda run: amount.append((sim.time, float(np.nansum(sim.scalar("smoke"))) * cell)),
                 runner.EveryTime(args.time / 40))
if args.gif:
    run.add_callback(lambda run: frames.append((sim.time, sim.scalar("smoke").astype("f4"))),
                     runner.EveryTime(args.time / 50))
run.run()
early = [(t, m) for t, m in amount if 0 < t <= 10.0]
if early:
    print(f"t = {early[-1][0]:.1f} s: {100 * early[-1][1] / early[-1][0]:.2f} % of the released smoke is in the box")
print(f"t = {sim.time:.1f} s: {100 * amount[-1][1] / amount[-1][0]:.2f} %")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    image = ax.imshow(sim.scalar("smoke").T, origin="lower", extent=(0, L, 0, H), cmap="gray_r", vmin=0, vmax=0.06)
    ax.add_patch(plt.Rectangle((30, 0), 10, 8, color="#D55E00"))
    ax.set(xlabel="x (m)", ylabel="y (m)", title=f"smoke at t = {sim.time:.0f} s")
    if frames:
        from matplotlib.animation import FuncAnimation, PillowWriter

        def draw(i):
            image.set_data(frames[i][1].T)
            ax.set_title(f"smoke at t = {frames[i][0]:.0f} s")
        pathlib.Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        FuncAnimation(fig, draw, len(frames)).save(args.gif, PillowWriter(fps=12), dpi=70)
        print("saved", args.gif)
        draw(len(frames) - 1)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/smoke_plume.png", dpi=110)
    print("saved build/smoke_plume.png")
