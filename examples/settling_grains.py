"""Sand and silt in convection rolls: which grains sink and which stay up.

    python examples/settling_grains.py [--device gpu|cpu] [--cells 48] [--time 400]
                                       [--grains 32] [--gif PATH]

A layer of water, 1 cm high, 0.7 K warmer at the bottom than at the top,
periodic in x with length 2 cm. In SI units, with T the temperature above that
of the top:

    du/dt + u.grad u = -grad p / rho + nu lap u - g beta (T - 0.35 K)
    dT/dt + u.grad T = kappa lap T
    g = (0, -9.81) m/s2,  nu = 1e-6 m2/s,  kappa = 1.43e-7 m2/s,  beta = 2.1e-4 1/K

The Rayleigh number is 1e4: two rolls form and become steady. Then quartz
grains (2650 kg/m3) of three sizes are spread evenly over the water. Each moves
by its weight, the drag of the water and its inertia, and the water does not
feel it:

    fine silt  0.006 mm    sinks at 0.03 mm/s in still water
    silt       0.012 mm             0.13 mm/s
    sand       0.06 mm              3.2 mm/s

The water rises by up to 0.5 mm/s. The sand is on the floor within seconds. A
part of the silt stays up for good: Stommel (1949, J. Mar. Res. 8, 24-29) found
that grains with the end speed W follow the lines of psi + W x (psi the stream
function, u = dpsi/dy, v = -dpsi/dx), and that some of these lines are closed.
The script prints the share of the grains that is still up at the end, and next
to it the share of the water inside the closed lines.
Saves settling_grains.png (the grains at three times, over the temperature);
with --gif PATH also an animation (60 frames; needs Pillow).

The default takes about 15 s on 8 CPU threads. Of the silt 43.8 % stays up with
24, 48 and 96 cells, and the closed lines hold 41.9, 42.9 and 43.3 % of the
water; of the fine silt 73.2 %, against 70.7, 71.9 and 72.5 %.
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--cells", type=int, default=48, help="cells across the layer height")
p.add_argument("--spin-up", type=float, default=400.0, help="time before the grains (s)")
p.add_argument("--time", type=float, default=400.0, help="time with the grains (s)")
p.add_argument("--grains", type=int, default=32, help="grains of each size over the height, twice as many along x")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the grains")
args = p.parse_args()

H, length = 0.01, 0.02                       # height and length of the layer (m)
nu, kappa, beta, g = 1e-6, 1.43e-7, 2.1e-4, 9.81      # water at 20 degrees
warmer = 0.7                                 # of the bottom (K)
quartz, water = 2650.0, 1000.0               # densities (kg/m3)
diameters = {"fine silt": 6e-6, "silt": 1.2e-5, "sand": 6e-5}

sim = lf.Simulation((length, H), ref_length=H, cells=args.cells, ref_velocity=1e-3,
                    viscosity=nu, density=water,
                    periodic=(True, False),                 # periodic in x, walls in y
                    device=args.device, precision=args.precision)
sim.set_gravity((0.0, -g))                                  # the weight of the grains, and the buoyancy
sim.add_scalar(kappa, expansion=beta, reference=warmer / 2, name="T")
sim.set_boundary("y-", "wall", scalar=warmer)               # warm floor
sim.set_boundary("y+", "wall", scalar=0.0)
sim.set_scalar(lambda x, y: warmer * (1 - y / H - 0.1 * np.cos(np.pi * x / H) * np.sin(np.pi * y / H)), "T")
print(sim)

runner.Runner(sim, stop_time=args.spin_up).run()            # until the rolls are steady

n = args.grains
start = (np.indices((2 * n, n)).reshape(2, -1).T + 0.5) * H / n
grains = {name: sim.add_particles(start, diameter=d, density=quartz) for name, d in diameters.items()}


def places():
    """The positions of all sizes, brought back into the water through the periodic sides."""
    return [x.positions() % (length, np.inf) for x in grains.values()]


def up(x):
    """The share of the grains that is not on the floor."""
    return (x[:, 1] > 0).mean()


run = runner.Runner(sim, stop_time=args.spin_up + args.time)
snaps = [(0.0, places())]                                   # the grains for the picture and the animation
run.add_callback(lambda run: snaps.append((sim.time - args.spin_up, places())), runner.EveryTime(args.time / 60))
run.run()


def closed_share(W):
    """The share of the water inside closed lines of psi + W x: in each roll, those around its centre that do not
    touch the floor or the top."""
    psi = np.pad(np.cumsum(sim["u"][0], axis=1), ((0, 1), (1, 0)), mode="wrap") * H / args.cells     # on the faces in y,
    psi[:, 0] = 0.0                                         # from wall to wall, and over one period in x
    for axis in (0, 1):                                     # with one more point between any two
        psi = np.moveaxis(psi, axis, 0)
        fine = np.repeat(psi, 2, axis=0)[:-1]
        fine[1::2] = (psi[1:] + psi[:-1]) / 2
        psi = np.moveaxis(fine, 0, axis)
    psi = psi[:-1]
    x = np.arange(len(psi)) * length / len(psi)
    inside = 0
    for turn in (1, -1):                                    # the roll with psi > 0, then the other
        middle = np.argmax((turn * psi).max(axis=1))
        roll = np.roll(turn * psi, len(x) // 2 - middle, axis=0)      # its centre in the middle
        line = roll + turn * W * x[:, None]
        half = slice(len(x) // 4, 3 * len(x) // 4)          # the roll itself
        centre = np.unravel_index(np.argmax(np.where(roll > 0.5 * roll.max(), line, -np.inf)), line.shape)

        def around(level):
            """The cells with a larger value that hang together with the centre; None if they reach a wall or the side."""
            above, part = line[half] > level, np.zeros_like(line[half], dtype=bool)
            part[centre[0] - half.start, centre[1]] = True
            while True:
                more = part.copy()
                more[1:] |= part[:-1]
                more[:-1] |= part[1:]
                more[:, 1:] |= part[:, :-1]
                more[:, :-1] |= part[:, 1:]
                more &= above
                if more[0].any() or more[-1].any() or more[:, 0].any() or more[:, -1].any():
                    return None
                if (more == part).all():
                    return part
                part = more

        low, high = line.min(), line[centre]
        for _ in range(30):                                 # the lowest level that is still closed
            middle = (low + high) / 2
            low, high = (low, middle) if around(middle) is not None else (middle, high)
        inside += around(high).sum()
    return inside / psi.size


v = sim["u"][1]
print(f"the water rises by up to {1e3 * v.max():.3f} mm/s")
for (name, d), x in zip(diameters.items(), snaps[-1][1]):
    W = d**2 * (quartz / water - 1) * g / (18 * nu)         # end speed by Stokes; for the sand it is 5 % less
    share = closed_share(W) if W < v.max() else 0.0
    print(f"{name}, {1e3 * d:g} mm, sinks at {1e3 * W:.3f} mm/s: {100 * up(x):.1f} % still up after {args.time:g} s, "
          f"closed lines hold {100 * share:.1f} %")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    colors = ("#0b3c5d", "#7a1f5c", "#8a5a00")

    def draw(ax, sizes):
        """The temperature in pale colours and the grains; returns the points."""
        ax.imshow(sim["T"].T, origin="lower", cmap="RdBu_r", vmin=0, vmax=warmer, alpha=0.35,
                  extent=(0, 1e3 * length, 0, 1e3 * H))
        ax.set_ylim(-0.3, 1e3 * H)                          # so that the grains on the floor can be seen
        return [ax.plot(*(1e3 * x.T), ".", ms=1.5 + k, mew=0, color=c)[0] for k, (x, c) in enumerate(zip(sizes, colors))]

    shown = [1, len(snaps) // 6, len(snaps) - 1]
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.9), constrained_layout=True, sharey=True)
    for ax, k in zip(axes, shown):
        lines = draw(ax, snaps[k][1])
        ax.set_title(f"after {snaps[k][0]:.0f} s"), ax.set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    fig.legend(lines, [f"{n}, {1e3 * d:g} mm" for n, d in diameters.items()], loc="outside right center", markerscale=5)
    fig.savefig("settling_grains.png", dpi=130)
    print("saved settling_grains.png")

    if args.gif:
        from matplotlib import animation
        fig = plt.figure(figsize=(4.8, 2.4), dpi=100)       # 480 pixels wide
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        dots = draw(ax, snaps[0][1])

        def frame(k):
            for line, x in zip(dots, snaps[k][1]):
                line.set_data(*(1e3 * x.T))

        movie = animation.FuncAnimation(fig, frame, frames=len(snaps))
        movie.save(args.gif, writer=animation.PillowWriter(fps=10))
        print(f"saved {args.gif} ({len(snaps)} frames)")
