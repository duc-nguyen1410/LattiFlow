"""Dye stirred by convection rolls: particles that follow the flow.

    python examples/dye_in_convection.py [--device gpu|cpu] [--rayleigh 1e4] [--prandtl 0.71]
                                         [--cells 64] [--time 40] [--particles 20000] [--gif PATH]

A layer of height H between a hot bottom wall and a cold top wall, periodic
in x with length 2 H, as in rayleigh_benard.py. In units of H, of the
temperature difference between the walls and of the free-fall speed U:

    du/dt + u.grad u = -grad p + sqrt(Pr / Ra) lap u + (T - 1/2) e_y
    dT/dt + u.grad T = 1 / sqrt(Ra Pr) lap T
    T = 1 on the bottom wall (y = 0), T = 0 on the top wall (y = 1), u = 0 on both

At Ra = 1e4 two rolls form and become steady. Then two drops of dye are put
into the flow, thousands of particles each. They have no weight and do not act
on the flow:

    dx/dt = u(x, t)

The rolls draw the drops out into thin spirals. The dye never crosses from one
roll into the other: in a steady flow each particle stays on its streamline.
The script prints how far the particles have left theirs, as the change of the
stream function psi (u = dpsi/dy, v = -dpsi/dx) over its largest value.
Saves dye_in_convection.png (the dye at three times, over the temperature);
with --gif PATH also an animation (60 frames; needs Pillow).

The default takes about 1 min on 8 CPU threads. The mean distance from the
streamlines is 7.7e-4, 2.0e-4 and 1.4e-4 with 32, 64 and 128 cells.
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--rayleigh", type=float, default=1e4)
p.add_argument("--prandtl", type=float, default=0.71)
p.add_argument("--cells", type=int, default=64, help="cells across the layer height")
p.add_argument("--spin-up", type=float, default=80.0, help="time before the dye, in free-fall times")
p.add_argument("--time", type=float, default=40.0, help="time with the dye, in free-fall times")
p.add_argument("--particles", type=int, default=20000, help="particles in each drop of dye")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the dye")
args = p.parse_args()

Ra, Pr = args.rayleigh, args.prandtl
nu = (Pr / Ra) ** 0.5            # viscosity: the coefficient in front of lap u
kappa = (Ra * Pr) ** -0.5        # diffusivity: the coefficient in front of lap T
length = 2.0                     # of the layer, in heights

sim = lf.Simulation((length, 1.0), ref_length=1.0, cells=args.cells, ref_velocity=1.0,
                    viscosity=nu, density=1.0,
                    periodic=(True, False),                 # periodic in x, walls in y
                    device=args.device, precision=args.precision)
sim.add_scalar(kappa, buoyancy=(0.0, 1.0), reference=0.5, name="T")   # the term (T - 1/2) e_y
sim.set_boundary("y-", "wall", scalar=1.0)                  # hot bottom wall
sim.set_boundary("y+", "wall", scalar=0.0)                  # cold top wall
sim.set_scalar(lambda x, y: 1 - y - 0.1 * np.cos(np.pi * x) * np.sin(np.pi * y), "T")   # warm in the middle
print(sim)

runner.Runner(sim, stop_time=args.spin_up).run()            # until the rolls are steady
before = sim["u"]

# The dye: two drops of radius 0.12, one in each roll, filled evenly.
rng = np.random.default_rng(0)
r, angle = 0.12 * rng.random(args.particles) ** 0.5, 2 * np.pi * rng.random(args.particles)
drop = np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)
drops = [sim.add_particles(drop + centre) for centre in ((0.5, 0.25), (1.5, 0.25))]


def inside():
    """The positions of both drops, brought back into the box through the periodic sides."""
    return [d.positions() % (length, np.inf) for d in drops]


def stream_function(u, points):
    """psi at the points: the sum of u over y, linear between the grid points."""
    psi = np.concatenate([np.zeros((len(u), 1)), np.cumsum(u, axis=1)], axis=1) / args.cells   # at the cell faces in y
    i, j = points[:, 0] * args.cells - 0.5, points[:, 1] * args.cells
    i0, j0 = np.floor(i).astype(int), np.minimum(j.astype(int), args.cells - 1)
    a, b = i - i0, j - j0
    i0, i1 = i0 % len(u), (i0 + 1) % len(u)
    value = (1 - a) * ((1 - b) * psi[i0, j0] + b * psi[i0, j0 + 1]) + a * ((1 - b) * psi[i1, j0] + b * psi[i1, j0 + 1])
    return value / np.abs(psi).max()


start = np.concatenate(inside())
run = runner.Runner(sim, stop_time=args.spin_up + args.time)
snaps = [(0.0, inside())]                                   # the dye for the picture and the animation
run.add_callback(lambda run: snaps.append((sim.time - args.spin_up, inside())),
                 runner.EveryTime(args.time / 60))
run.run()

after = sim["u"]
end = np.concatenate(inside())
change = np.abs(after - before).max() / np.abs(after).max()
drift = np.abs(stream_function(after[0], end) - stream_function(before[0], start))
crossed = sum(((x[:, 0] < 1) != (k == 0)).sum() for k, x in enumerate(inside()))
print(f"change of the flow while the dye is in it: {change:.1e} of the largest speed {np.abs(after).max():.3f}")
print(f"particles off their streamline: mean {drift.mean():.2e}, largest {drift.max():.2e} of the largest psi")
print(f"particles that crossed into the other roll: {crossed} of {2 * args.particles}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    def draw(ax, dye):
        """The temperature in pale colours and both drops of dye; returns the points."""
        ax.imshow(sim["T"].T, origin="lower", cmap="RdBu_r", vmin=0, vmax=1, alpha=0.35, extent=(0, length, 0, 1))
        return [ax.plot(*x.T, ",", color=c)[0] for x, c in zip(dye, ("#0b3c5d", "#7a1f5c"))]

    shown = [0, len(snaps) // 6, len(snaps) - 1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.7), constrained_layout=True, sharey=True)
    for ax, k in zip(axes, shown):
        draw(ax, snaps[k][1])
        ax.set_title(f"after {snaps[k][0]:.0f} H / U"), ax.set_xlabel("x / H")
    axes[0].set_ylabel("y / H")
    fig.savefig("dye_in_convection.png", dpi=130)
    print("saved dye_in_convection.png")

    if args.gif:
        from matplotlib import animation
        fig = plt.figure(figsize=(4.8, 2.4), dpi=100)       # 480 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        points = draw(ax, snaps[0][1])

        def frame(k):
            for line, x in zip(points, snaps[k][1]):
                line.set_data(*x.T)

        movie = animation.FuncAnimation(fig, frame, frames=len(snaps))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(snaps)} frames)")
