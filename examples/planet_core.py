"""Convection inside a planet: gravity towards the centre (planets and stars, lattiflow.geo).

    python examples/planet_core.py [--device gpu|cpu] [--cells 32] [--rayleigh 1e5] [--time 60] [--gif PATH]

A liquid layer between a hot inner core and a cold shell, as in the outer core of the Earth, seen in the plane
of the equator (2D, without rotation and magnetic field). Radius of the core 0.35 times that of the
shell. In units of the gap d and the free-fall speed

    Du/Dt = -grad p + sqrt(Pr / Ra) lap u + r / r_o T e_r,   DT/Dt = 1 / sqrt(Ra Pr) lap T

with Pr = 1; gravity grows with the radius r as inside a uniform ball. Nu is the heat through the layer over
that of conduction, T = ln(r_o / r) / ln(r_o / r_i). The script first runs Ra = 100, where nothing moves
and Nu = 1; in a steady state, or in the mean over a long time, as much heat passes the inner half of the
layer as the outer half. The walls follow the cells. --cells is the number of cells over the gap. Saves
build/planet_core.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import geo, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=32, help="cells over the gap")
p.add_argument("--rayleigh", type=float, default=1e5)
p.add_argument("--time", type=float, default=60.0, help="in free-fall times")
p.add_argument("--gif", metavar="PATH", help="also save an animation of T")
args = p.parse_args()

Pr, ri, ro = 1.0, 0.35 / 0.65, 1 / 0.65
half = np.ceil((ro + 0.05) * args.cells) / args.cells


def layer(Ra):
    """The simulation, and a function for Nu in the inner and in the outer half of the layer."""
    nu, kappa = (Pr / Ra) ** 0.5, (Ra * Pr) ** -0.5
    sim = lf.Simulation(x=(-half, half), y=(-half, half), ref_length=1.0, cells=args.cells,
                        ref_velocity=max(1.0, 4 * nu), viscosity=nu, device=args.device)
    sim.add_scalar(kappa, name="T", buoyancy=geo.radial_buoyancy(1.0, (0.0, 0.0), power=1, radius=ro))
    hot, cold = sim.add_boundary("wall", scalar=1.0), sim.add_boundary("wall", scalar=0.0)
    X, Y = np.meshgrid(*sim.coordinates(), indexing="ij")
    r = np.hypot(X, Y)
    sim.set_geometry(np.where(r < ri, hot, np.where(r > ro, cold, 0)))
    rest = np.log(ro / np.clip(r, ri, ro)) / np.log(ro / ri)
    wave = np.sin(np.pi * np.clip(r - ri, 0, 1)) * np.cos(5 * np.arctan2(Y, X))
    sim.set_scalar(rest + (0.05 * wave if Ra > 1000 else 0.0), "T")

    def heat():
        T, u, h = sim.scalar("T"), sim.velocity(), sim.cell_size()
        q = [u[i] * T - kappa * np.gradient(T, h, axis=i) for i in (0, 1)]
        out = (q[0] * X + q[1] * Y) / r                          # heat flux away from the centre
        halves = []
        for r0, r1 in ((ri + 0.1, ri + 0.5), (ri + 0.5, ro - 0.1)):
            ring = (r > r0) & (r < r1)
            area = np.pi * (r1**2 - r0**2)
            halves.append(out[ring].mean() * area / (r1 - r0) / (2 * np.pi * kappa / np.log(ro / ri)))
        return halves
    return sim, heat, r


sim, heat, r = layer(100.0)
sim.run(time=3.0)
print("Ra = 100: Nu = {:.4f} in the inner half, {:.4f} in the outer half (exact 1)".format(*heat()))

sim, heat, r = layer(args.rayleigh)
frames, values = [], []
run = runner.Runner(sim, stop_time=args.time)
run.add_callback(lambda run: values.append(heat()) if sim.time > args.time / 2 else None, runner.EveryTime(0.25))
if args.gif:
    run.add_callback(lambda run: frames.append((sim.time, sim.scalar("T").astype("f4"))),
                     runner.EveryTime(args.time / 60))
run.run()
print("Ra = {:g}: Nu = {:.3f} in the inner half, {:.3f} in the outer half (mean of the second half of the run)".format(
    args.rayleigh, *np.mean(values, axis=0)))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(4.6, 4), layout="constrained")
    show = lambda T: np.ma.masked_where((r < ri) | (r > ro), T).T
    image = ax.imshow(show(sim.scalar("T")), origin="lower", extent=(-half, half, -half, half), cmap="inferno", vmin=0, vmax=1)
    ax.set(title=f"temperature at t = {sim.time:.0f}", xticks=[], yticks=[])
    ax.set_frame_on(False)
    fig.colorbar(image, ax=ax)
    if frames:
        from matplotlib.animation import FuncAnimation, PillowWriter

        def draw(i):
            image.set_data(show(frames[i][1]))
            ax.set_title(f"temperature at t = {frames[i][0]:.0f}")
        pathlib.Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        FuncAnimation(fig, draw, len(frames)).save(args.gif, PillowWriter(fps=12), dpi=80)
        print("saved", args.gif)
        draw(len(frames) - 1)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/planet_core.png", dpi=110)
    print("saved build/planet_core.png")
