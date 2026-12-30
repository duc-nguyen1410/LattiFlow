"""Dam break: a column of water falls and runs along the floor, against the measurements of Martin & Moyce (1952).

    python examples/dam_break.py [--device gpu|cpu] [--reynolds 500] [--cells 32] [--time 4]
                                 [--width 1] [--adaptive] [--max-level 2] [--gif PATH]

A column of water, width a = 0.05715 m (2.25 inches) and height 2 a, stands in
the left corner of a tank with air above it. At time 0 it is let go: it falls,
and a thin tongue of water runs along the floor. The surface is that of two
fluids with the density ratio of water and air (Simulation.add_phase_field):
the air is computed too. Two dimensions, no-slip walls on all sides. With
--width W the run is in 3D: a channel W a wide, with a no-slip wall on each side.

    Z = z / a            distance of the front from the left wall
    T = t sqrt(2 g / a)  time
    Re = U a / nu        Reynolds number, U = sqrt(2 g a)

What is solved: the incompressible Navier-Stokes equations with the density
and the viscosity of the fluid at each point, the surface tension of water and
the weight of both fluids, and the conservative Allen-Cahn equation for the
share of water.

Not real water: its Re is 61000, and there the run breaks up. The viscosity
follows from --reynolds instead. Stable were Re 1500 with 32 cells across a, 2000 with
64 and 4000 with 128. The kinematic viscosity of the air is 100 times that of
the water, which keeps the surface smooth; for the real fluids it is about 15.

The measurements could not see the start of the motion. Martin & Moyce set
T = 1.19 where Z = 1.44, and the script shifts its own times in the same way.
It prints the front beside the measured one, the speed of the front and the
change of the amount of water, and saves build/dam_break.png; with --gif PATH also
an animation (needs Pillow). With --adaptive only the blocks around the surface
have --cells cells across a, and the cells far away are up to 4 times larger.
Results: with the defaults the front is 4.9 % behind the measurements on average and 7.9 % at most, up
to Z = 5 (20 s on 8 CPU threads). A finer run, 3.5 % and 5.9 % (32 s on a workstation GPU):

    python examples/dam_break.py --reynolds 4000 --cells 128 --adaptive --device gpu --gif dam_break.gif

In 3D the side walls hold the water back: with --width 1 --device gpu the front in the middle of the
channel is 6.8 % behind on average and 10.9 % at most (0.8 million cells). The width is a choice,
not the width of the channel of the measurements.
"""
import argparse
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--reynolds", type=float, default=500.0, help="sqrt(2 g a) a / viscosity of the water")
p.add_argument("--cells", type=int, default=32, help="cells across the width a of the column")
p.add_argument("--time", type=float, default=4.0, help="length of the run, in T = t sqrt(2 g / a)")
p.add_argument("--width", type=float, help="run in 3D, in a channel this wide between two side walls, in units of a")
p.add_argument("--adaptive", action="store_true", help="fine cells only around the surface, in blocks that follow it")
p.add_argument("--max-level", type=int, default=2, help="with --adaptive: how often the cells are halved")
p.add_argument("--gif", metavar="PATH", help="also save an animation")
args = p.parse_args()

# Martin & Moyce (1952), table 2, a = 2 1/4 in.: time T and front Z, from the point where they set the time
measured = np.array([[1.19, 1.44], [1.43, 1.67], [1.63, 1.89], [1.83, 2.11], [1.98, 2.33], [2.20, 2.56], [2.32, 2.78],
                     [2.51, 3.00], [2.65, 3.22], [2.83, 3.44], [2.97, 3.67], [3.11, 3.89], [3.33, 4.11], [4.02, 5.00],
                     [4.44, 5.89], [5.09, 7.00]])

Re, a, g = args.reynolds, 0.05715, 9.81
U, t_unit = np.sqrt(2 * g * a), np.sqrt(a / (2 * g))
water = U * a / Re                                      # kinematic viscosity
level = args.max_level if args.adaptive else 0
side = (args.width * a,) if args.width else ()          # the third direction, in 3D only

sim = lf.Simulation((8 * a, 3 * a, *side), ref_length=a, cells=args.cells // 2**level, ref_velocity=U, lattice_velocity=0.02,
                    viscosity=water, density=1.2, periodic=(False,) * (2 + len(side)), collision="trt",
                    refine=[] if args.adaptive else None, device=args.device, precision="double")
# air first, then water; surface tension in N/m
sim.add_phase_field(density=(1.2, 1000.0), viscosity=(100 * water, water), surface_tension=0.072, scheme="weno5")
sim.set_gravity((0.0, -g, 0.0)[:2 + len(side)])
if args.adaptive:
    sim.set_adaptive_refinement(max_level=level)        # the finest level lies around the surface
sim.set_phase(distance=lambda x, y, *z: np.minimum(a - x, 2 * a - y))   # positive in the water
print(sim)

x, y = (np.ravel(c) / a for c in sim.coordinates()[:2])
start = sim.phase().sum()


def middle(f):
    """In 3D the plane in the middle of the channel, in 2D all of f."""
    return f[:, :, f.shape[2] // 2].copy() if side else f


rows, shapes = [], [(0.0, middle(sim.phase()))]


def front(f):
    """Largest x with water in the lowest 0.4 a, between two cells."""
    low = f[:, y < 0.4].max(1)
    i = np.flatnonzero(low > 0.5)[-1]
    return x[i] + (x[i + 1] - x[i]) * (low[i] - 0.5) / (low[i] - low[i + 1]) if i + 1 < len(x) else x[i]


def sample(run):
    f = sim.phase()
    if not np.isfinite(f).all():
        raise SystemExit(f"the run broke up before T = {sim.time / t_unit:.1f}: take more --cells or a smaller --reynolds")
    shapes.append((sim.time / t_unit, middle(f)))
    rows.append((shapes[-1][0], front(shapes[-1][1]), f.sum() / start - 1))


every = sim.units.steps(0.1 * t_unit)
run = runner.Runner(sim, stop_step=int(round(args.time * 10)) * every)
run.add_callback(sample, runner.EverySteps(every))
run.run()

T, Z, change = np.array(rows).T
print(f"front at T = {T[-1]:.2f}: Z = {Z[-1]:.3f}; the amount of water changed by {100 * change[-1]:+.1e} %")
T_shift = T
if Z[-1] > 1.44:
    T_shift = T + 1.19 - np.interp(1.44, Z, T)
    seen = measured[(measured[:, 0] <= T_shift[-1]) & (measured[:, 1] < 7)]
    d = np.interp(seen[:, 0], T_shift, Z) / seen[:, 1] - 1
    print(f"front against Martin & Moyce, up to Z = {seen[-1, 1]:.2f}: {100 * d.mean():+.1f} % on average, "
          f"{100 * d[np.abs(d).argmax()]:+.1f} % at most")

pathlib.Path("build").mkdir(exist_ok=True)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    fig = plt.figure(figsize=(11, 5.6), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=(1.5, 1))
    for k, n in enumerate((len(shapes) // 3, 2 * len(shapes) // 3, len(shapes) - 1)):
        ax = fig.add_subplot(grid[k, 0])
        ax.pcolormesh(x, y, shapes[n][1].T, cmap="Blues", vmin=0, vmax=1.2, rasterized=True)
        ax.set(aspect="equal", xlim=(0, 8), ylim=(0, 2.4), ylabel="y / a")
        ax.set_title(f"T = {shapes[n][0]:.1f}", loc="left", fontsize=10)
    ax.set_xlabel("x / a")
    ax = fig.add_subplot(grid[:, 1])
    ax.plot(T_shift, Z, color="#0072B2", label=f"LattiFlow, Re = {Re:g}, {args.cells} cells")
    ax.plot(*measured.T, "ko", mfc="w", label="Martin & Moyce (1952)")
    ax.set(xlabel="T", ylabel="front Z = z / a", xlim=(0, 5), ylim=(1, 7))
    ax.legend(frameon=False)
    fig.savefig("build/dam_break.png", dpi=150)
    print("saved build/dam_break.png")

if args.gif:
    from PIL import Image

    # blue where there is water, two pixels per cell on the default grid
    step = max(1, len(x) // 512)
    zoom = max(1, 512 // len(x))
    frames = []
    for _, f in shapes:
        share = np.clip(f[::step, ::step].T[::-1], 0, 1).repeat(zoom, 0).repeat(zoom, 1)[..., None]
        frames.append(Image.fromarray(np.uint8(255 * (1 - share) + np.array([0, 114, 178]) * share)))
    frames[0].save(args.gif, save_all=True, append_images=frames[1:], duration=80, loop=0)
    print(f"saved {args.gif}")
