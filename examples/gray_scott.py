"""Spots that divide: the Gray-Scott reaction (lattiflow.patterns).

    python examples/gray_scott.py [--device gpu|cpu] [--cells 144] [--size 0.75] [--time 3000]
                                  [--feed 0.02] [--kill 0.059] [--check] [--gif PATH]

U is fed into the box, V eats it and is removed:

    dU/dt = Du lap U - U V^2 + F (1 - U),   dV/dt = Dv lap V + U V^2 - (F + k) V

with Du = 2e-5 and Dv = 1e-5 in a periodic box, started from U = 1, V = 0 with a square of U = 1/2,
V = 1/4 and 1 % noise, as J. E. Pearson, Science 261, 189 (1993), who takes a box of 2.5 and 256 cells.
The fluid is at rest. The edge of a spot is only 0.01 wide: with fewer than two cells across it the spots
grow at a wrong rate or die. --check also solves the first 200 time units with simple finite differences and
prints the difference. Saves build/gray_scott.png.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import patterns, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=144, help="cells along each side")
p.add_argument("--size", type=float, default=0.75, help="side of the box")
p.add_argument("--time", type=float, default=3000.0)
p.add_argument("--feed", type=float, default=0.02)
p.add_argument("--kill", type=float, default=0.059)
p.add_argument("--check", action="store_true", help="compare with finite differences at t = 200")
p.add_argument("--gif", metavar="PATH", help="also save an animation of V")
args = p.parse_args()

Du, Dv, n, L = 2e-5, 1e-5, args.cells, args.size
h = L / n
dt = 0.1 * h**2 / Du                                   # time step for an accurate diffusion
sim = lf.Simulation((L, L), ref_length=L, cells=n, ref_velocity=0.05 * h / dt, viscosity=Du,
                    periodic=(True, True), device=args.device)      # ref_velocity: 0.05 cells per step
noise = 1 + 0.01 * np.random.default_rng(1).uniform(-1, 1, (n, n))
x = (np.arange(n) + 0.5) * h - L / 2
inside = np.maximum(*np.abs(np.meshgrid(x, x, indexing="ij"))) < 0.1
start = {"U": np.where(inside, 0.5, 1.0) * noise, "V": np.where(inside, 0.25, 0.0) * noise}
for name, D in (("U", Du), ("V", Dv)):
    sim.add_scalar(D, name=name)
    sim.set_scalar(start[name], name)
rates = patterns.gray_scott(args.feed, args.kill)
for name, rate in rates.items():
    sim.set_reaction(name, rate)

if args.check:
    sim.run(time=200.0)
    U, V = start["U"], start["V"]
    lap = lambda c: sum(np.roll(c, s, a) for a in (0, 1) for s in (1, -1)) - 4 * c
    steps = int(np.ceil(sim.time / min(0.2, 0.2 * h**2 / Du)))      # explicit Euler: stable below h^2 / (4 Du)
    for _ in range(steps):
        s = sim.time / steps
        U, V = U + s * (Du / h**2 * lap(U) + rates["U"](U, V)), V + s * (Dv / h**2 * lap(V) + rates["V"](U, V))
    print(f"t = {sim.time:.0f}: largest difference to finite differences {np.abs(sim.scalar('V') - V).max():.4f} "
          f"(largest V {V.max():.3f})")
frames, run = [], runner.Runner(sim, stop_time=args.time)
if args.gif:
    run.add_callback(lambda run: frames.append((sim.time, sim.scalar("V").astype("f4"))),
                     runner.EveryTime(args.time / 50))
run.run()
V = sim.scalar("V")
print(f"t = {sim.time:.0f}: the pattern covers {100 * np.mean(V > 0.1):.1f} % of the box, largest V {V.max():.3f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig, ax = plt.subplots(figsize=(4.6, 4), layout="constrained")
    image = ax.imshow(V.T, origin="lower", extent=(0, L, 0, L), cmap="magma", vmin=0, vmax=0.35)
    ax.set(title=f"V at t = {sim.time:.0f}", xlabel="x", ylabel="y")
    fig.colorbar(image, ax=ax)
    if frames:
        from matplotlib.animation import FuncAnimation, PillowWriter

        def draw(i):
            image.set_data(frames[i][1].T)
            ax.set_title(f"V at t = {frames[i][0]:.0f}")
        pathlib.Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        FuncAnimation(fig, draw, len(frames)).save(args.gif, PillowWriter(fps=12), dpi=80)
        print("saved", args.gif)
        draw(len(frames) - 1)
    pathlib.Path("build").mkdir(exist_ok=True)
    fig.savefig("build/gray_scott.png", dpi=110)
    print("saved build/gray_scott.png")
