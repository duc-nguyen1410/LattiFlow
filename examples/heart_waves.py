"""Electric waves in heart tissue: a spiral wave (medicine).

    python examples/heart_waves.py [--device gpu|cpu] [--cells 160] [--size 20] [--time 12] [--gif PATH]

A simple model of tissue that can be excited (D. Barkley, Physica D 49, 61, 1991): E is the
excitation, R the recovery that follows it,

    dE/dt = lap E + 1/e E (1 - E) (E - (R + b) / a),   dR/dt = E - R

with a = 0.75, b = 0.06, e = 0.02, without units. A wave cannot pass where the tissue still recovers, so a wave that is cut
rolls up into a spiral, as in some disorders of the rhythm of the heart. The tissue is at rest: no flow. First the script checks a
flat front without recovery, whose speed is known exactly: (1 - 2 b / a) / sqrt(2 e). The front is only about 0.4
wide: keep at least 8 cells per unit of length (--cells / --size). Saves build/heart_waves.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=160, help="cells along each side")
p.add_argument("--size", type=float, default=20.0, help="side of the tissue")
p.add_argument("--time", type=float, default=12.0)
p.add_argument("--gif", metavar="PATH", help="also save an animation of E")
args = p.parse_args()

a, b, e = 0.75, 0.06, 0.02
h = args.size / args.cells
dt = min(0.1 * h**2, 0.05 * e)                                   # small for the diffusion and for the reaction


def tissue(nx, ny, recovery=True):
    sim = lf.Simulation((nx * h, ny * h), ref_length=nx * h, cells=nx, ref_velocity=0.05 * h / dt, viscosity=1.0,
                        periodic=(False, ny < nx), device=args.device)     # ref_velocity: 0.05 cells per step
    sim.add_scalar(1.0, name="E")
    sim.add_scalar(1e-3, name="R")                               # R does not spread in the model: a very small value
    sim.set_reaction("E", lambda E, R: E * (1 - E) * (E - (R + b) / a) / e)
    if recovery:
        sim.set_reaction("R", lambda E, R: E - R)
    return sim


sim = tissue(args.cells, 16, recovery=False)
sim.set_scalar(lambda x, y: 1.0 * (x < 0.1 * args.size), "E")
place = []
exact = (1 - 2 * b / a) / (2 * e) ** 0.5
for _ in range(2):
    sim.run(time=0.3 * args.size / exact)
    place.append((sim.time, sim.scalar("E").mean(axis=1).sum() * h))
speed = (place[1][1] - place[0][1]) / (place[1][0] - place[0][0])
print(f"flat front: speed {speed:.3f} (exact {exact:.3f})")

sim = tissue(args.cells, args.cells)
sim.set_scalar(lambda x, y: 1.0 * (y > 0.5 * args.size), "E")     # a cut wave: excited above,
sim.set_scalar(lambda x, y: 0.5 * a * (x > 0.5 * args.size), "R")  # not ready on the right
frames, run = [], runner.Runner(sim, stop_time=args.time)
if args.gif:
    run.add_callback(lambda run: frames.append((sim.time, sim.scalar("E").astype("f4"))),
                     runner.EveryTime(args.time / 50))
run.run()
E = sim.scalar("E")
print(f"t = {sim.time:.0f}: {100 * np.mean(E > 0.5):.1f} % of the tissue is excited")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(4.7, 4), layout="constrained")
    image = ax.imshow(E.T, origin="lower", extent=(0, args.size, 0, args.size), cmap="inferno", vmin=0, vmax=1)
    ax.set(title=f"excitation E at t = {sim.time:.0f}", xlabel="x", ylabel="y")
    fig.colorbar(image, ax=ax)
    if frames:
        from matplotlib.animation import FuncAnimation, PillowWriter

        def draw(i):
            image.set_data(frames[i][1].T)
            ax.set_title(f"excitation E at t = {frames[i][0]:.0f}")
        pathlib.Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        FuncAnimation(fig, draw, len(frames)).save(args.gif, PillowWriter(fps=12), dpi=80)
        print("saved", args.gif)
        draw(len(frames) - 1)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/heart_waves.png", dpi=110)
    print("saved build/heart_waves.png")
