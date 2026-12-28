"""Rising bubble: the two-dimensional benchmark of Hysing et al. (2009), test cases 1 and 2.

    python examples/rising_bubble.py [--device gpu|cpu] [--case 1|2] [--cells 64] [--time 3]
                                     [--adaptive] [--max-level 2] [--scheme weno5] [--gif PATH]

A round bubble of light fluid, diameter D = 0.5, starts at rest at (0.5, 0.5)
in a box of width 1 and height 2 filled with a heavy fluid. Gravity pulls
the heavy fluid down and the bubble rises and flattens. In case 1 it takes the
shape of an ellipse with a flat lower side and the surface tension keeps it
in one piece. In case 2 the bubble is 1000 times lighter than the fluid around
it and the surface tension is weak: long thin tails grow at its lower edge.
The top and the bottom are no-slip walls. The sides of the benchmark are
free-slip walls, which the phase field does not have yet; the sides are
periodic here. For a flow that stays the same on the left and on the right
of the middle line x = 0.5, as this one does, that is the same condition:
no flow through the sides and no shear on them. The script prints the
largest difference of phi between the two halves as a check.
The numbers of the two cases, with U = sqrt(g D):

                                          case 1   case 2
    Re = rho_heavy U D / mu_heavy             35       35    Reynolds number
    Eo = rho_heavy U^2 D / sigma              10      125    Eotvos number
    rho_heavy / rho_light                     10     1000    density ratio
    mu_heavy / mu_light                       10      100    ratio of the dynamic viscosities

The values are those of the benchmark (rho_heavy = 1000, g = 0.98), so that
lengths and times compare directly with it: U = 0.7, and the run is 3 time
units long.

What is solved: the incompressible Navier-Stokes equations with the density
rho(phi), the dynamic viscosity mu(phi), the surface tension sigma and the
force rho(phi) g, and the conservative Allen-Cahn equation for the phase
field phi (0 in the bubble, 1 in the heavy fluid), which keeps the interface
4 cells wide (Simulation.add_phase_field). The interface width (4 cells) and
its mobility (0.02 in lattice units) are numerical parameters. D and U are the
units of length and velocity, and U is 0.02 cells per step.

With --adaptive the grid is refined: blocks with --cells cells across D lie around
the interface and move with it (adaptive refinement,
Simulation.set_adaptive_refinement), and the cells away from it are up to 4
times larger (--max-level 2; 16 times with --max-level 4). The result is that of the uniform grid with --cells cells across
D, with fewer cell updates.

Measured 140 times per time unit, on the line phi = 1/2 as the surface of
the bubble (the three quantities of the benchmark):

    y_c   height of the centre of mass of the bubble
    V_c   rise velocity: the mean vertical velocity in the bubble
    c     circularity: the perimeter of the circle of the same area over
          the perimeter of the bubble (1 for a circle)

Prints them at each half time unit and, at the end, the largest V_c and the
smallest c with their times, y_c at the end, the change of the area of the
bubble and of the amount of light fluid, next to the reference values of
the benchmark (section 4.4 and Table XVI of the authors' report of the
paper). In case 2 the rise velocity has a second peak, which it prints too;
the tails break in some of the reference codes and not in others, so there
is no reference for the smallest c. Saves
build/rising_bubble.png (the shape at each time unit and the three curves)
and build/rising_bubble.csv (the curves); with --gif PATH also an animation
of the phase field next to the curves (20 frames per time unit; needs
Pillow). The default (D = 64 cells, 128 x 256 cells) took 38 s on 8 CPU
threads of a workstation that ran other jobs. The finer runs of the two
cases (D = 128 cells, 256 x 512 cells) are

    python examples/rising_bubble.py --cells 128 --device gpu --gif rising_bubble.gif
    python examples/rising_bubble.py --case 2 --cells 128 --device gpu --gif rising_bubble_case2.gif

With --adaptive the animation also shows the blocks of the grid, which follow the bubble. Here the
cells at the interface are 16 times smaller than those far away from it (add --case 2 for case 2):

    python examples/rising_bubble.py --cells 256 --adaptive --max-level 4 --device gpu --gif rising_bubble_adaptive.gif
"""
import argparse
import pathlib
import numpy as np

import lattiflow as lf
from lattiflow import runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--case", type=int, choices=(1, 2), default=1, help="test case of the benchmark")
p.add_argument("--cells", type=int, default=64, help="cells across the bubble diameter D (even)")
p.add_argument("--time", type=float, default=3.0, help="length of the run in time units")
p.add_argument("--adaptive", action="store_true",
               help="adaptive refinement: fine cells only around the interface, in blocks that "
                    "follow it (--cells: a multiple of 32)")
p.add_argument("--max-level", type=int, default=2,
               help="with --adaptive: how often the cells are halved up to the interface "
                    "(--cells: a multiple of 8 * 2^max_level)")
p.add_argument("--scheme", choices=("lattice", "weno5"), default="lattice",
               help="the interface moves by lattice Boltzmann populations or by finite volumes")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the phase field")
args = p.parse_args()

# the numbers of the two test cases
Re, Eo, rho_ratio, mu_ratio = {1: (35.0, 10.0, 10.0, 10.0), 2: (35.0, 125.0, 1000.0, 100.0)}[args.case]
D, g, rho_h = 0.5, 0.98, 1000.0     # diameter, gravity, density of the heavy fluid (benchmark)
U = np.sqrt(g * D)                  # velocity scale, 0.7
rho_l = rho_h / rho_ratio
mu_h = rho_h * U * D / Re           # dynamic viscosity of the heavy fluid, 10
mu_l = mu_h / mu_ratio
sigma = rho_h * U**2 * D / Eo       # surface tension, 24.5 in case 1, 1.96 in case 2
dx = D / args.cells                 # cell size (with --adaptive: at the interface)
level = args.max_level if args.adaptive else 0  # the finest level; each one halves the cell size

# ref_length, ref_velocity: the reference length and velocity; lattice_velocity: U in cells per step
sim = lf.Simulation(x=(0.0, 1.0), y=(0.0, 2.0), ref_length=D, cells=args.cells // 2**level,
                    ref_velocity=U, lattice_velocity=0.02, viscosity=mu_h / rho_h, density=rho_l,
                    periodic=(True, False),             # walls at the bottom and the top
                    collision="trt",                    # stable at a density ratio of 1000
                    refine=[] if args.adaptive else None, device=args.device, precision="double")
# The two fluids, the light one first (interface 4 cells wide, mobility 0.02 cells^2 per step).
sim.add_phase_field(density=(rho_l, rho_h), viscosity=(mu_l / rho_l, mu_h / rho_h),
                    surface_tension=sigma, scheme=args.scheme)
sim.set_gravity((0.0, -g))                              # the force rho(phi) g
if args.adaptive:
    sim.set_adaptive_refinement(max_level=level)        # the finest level lies around the interface
# distance to the surface of the bubble, negative inside, where the light fluid is
sim.set_phase(distance=lambda x, y: np.hypot(x - 0.5, y - 0.5) - D / 2)
print(sim)
print(f"rising bubble, case {args.case}: Re = {Re:g}, Eo = {Eo:g}, density ratio {rho_ratio:g}, "
      f"viscosity ratio {mu_ratio:g}, D = {args.cells} cells")

x, y = sim.coordinates()


def surface(f):
    """The line phi = 1/2 as straight pieces: end points a, b (n, 2) and the sign that turns
    each piece so that the bubble lies on its left."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    lo, hi = slice(None, -1), slice(1, None)
    corner = [(lo, lo), (lo, hi), (hi, lo), (hi, hi)]
    P = [np.stack([X[c], Y[c]], axis=-1) for c in corner]               # 00, 01, 10, 11
    G = [f[c] - 0.5 for c in corner]
    a, b, sign = [], [], []
    for tri in ((0, 2, 3), (0, 3, 1)):                  # a square of four cell centres: 2 triangles
        for k in range(3):                              # the corner on its own side of the line
            k0, k1, k2 = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            m = ((G[k0] < 0) != (G[k1] < 0)) & ((G[k0] < 0) != (G[k2] < 0))
            g0, g1, g2 = G[k0][m], G[k1][m], G[k2][m]
            p0, p1, p2 = P[k0][m], P[k1][m], P[k2][m]
            a.append(p0 + (p1 - p0) * (g0 / (g0 - g1))[:, None])
            b.append(p0 + (p2 - p0) * (g0 / (g0 - g2))[:, None])
            sign.append(np.where(g0 < 0, 1.0, -1.0))    # the triangles turn anticlockwise
    return np.concatenate(a), np.concatenate(b), np.concatenate(sign)


def measure():
    """Time, centre of mass, rise velocity, circularity and area of the bubble."""
    f = sim.phase()
    a, b, sign = surface(f)
    cross = sign * (a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1])
    area = 0.5 * cross.sum()
    y_c = ((a[:, 1] + b[:, 1]) * cross).sum() / (6 * area)
    perimeter = np.hypot(*(b - a).T).sum()
    v_c = sim.velocity()[1][f < 0.5].mean()
    return sim.time, y_c, v_c, 2 * np.sqrt(np.pi * area) / perimeter, area


every = sim.units.steps(1.0) // 140                         # steps between two measurements
light = (1 - sim.phase()).sum()                         # amount of light fluid at the start
rows, shapes, movie = [measure()], [surface(sim.phase())[:2]], []
share = []                                              # cell updates, over those of the uniform grid
if args.gif:
    movie.append((sim.phase().T, sim.blocks))               # the start


def sample(run):
    rows.append(measure())
    share.append(np.mean(8.0 ** (sim.level_map() - level)))  # next coarser level: 1/4 of the cells, 1/2 of the steps
    n = len(rows) - 1
    if n % 70 == 0:
        t, y_c, v_c, c, area = rows[-1]
        print(f"t = {t:.1f}: y_c = {y_c:.4f}, V_c = {v_c:.4f}, circularity {c:.4f}")
    if n % 140 == 0:
        shapes.append(surface(sim.phase())[:2])
    if args.gif and n % 7 == 0:
        movie.append((sim.phase().T, sim.blocks))


run = runner.Runner(sim, stop_step=int(round(args.time * 140)) * every)  # prints progress lines
run.add_callback(sample, runner.EverySteps(every))
run.run()
steps = sim.steps
updates = np.mean(share) * np.prod(sim.shape) * 8**level * steps
print(f"{steps} steps: {updates / run.solver_seconds / 1e6:.0f} MLUPS in the solver, "
      f"{run.wall_seconds:.1f} s total")
if args.adaptive:
    print(f"cell updates: {100 * np.mean(share):.0f} % of the uniform grid, {run.solver_seconds:.1f} s in the "
          f"solver, {len(sim.blocks)} blocks at the end")

t, y_c, v_c, c, area = np.array(rows).T
k, m = np.argmax(v_c), np.argmin(c)
print(f"result: V_c,max = {v_c[k]:.4f} at t = {t[k]:.3f}, c_min = {c[m]:.4f} at t = {t[m]:.3f}, "
      f"y_c({t[-1]:.3g}) = {y_c[-1]:.4f}, area change {100 * (area[-1] / area[0] - 1):+.3f} %, "
      f"c(0) = {c[0]:.4f}")
if args.case == 2 and t[-1] >= 2.5:
    k = np.argmax(np.where(t > 1.5, v_c, 0))
    print(f"second peak: V_c = {v_c[k]:.4f} at t = {t[k]:.3f}")
f = sim.phase()
print(f"sum of 1 - phi (the light fluid) changed by {100 * ((1 - f).sum() / light - 1):+.1e} %; "
      f"left and right halves: phi differs by at most {np.abs(f - f[::-1]).max():.1e}")
print("reference (Hysing et al. 2009): " + (
    "V_c,max = 0.2419 +- 0.0002 at t = 0.921 to 0.932, c_min = 0.9012 +- 0.0001 at t = 1.9, "
    "y_c(3) = 1.081 +- 0.001" if args.case == 1 else
    "V_c,max = 0.2502 to 0.2524 at t = 0.728 to 0.733, second peak 0.2393 to 0.2440 at "
    "t = 1.98 to 2.07, y_c(3) = 1.125 to 1.138"))
pathlib.Path("build").mkdir(exist_ok=True)
np.savetxt("build/rising_bubble.csv", np.array(rows), delimiter=",", fmt="%.6f",
           header="t,y_c,V_c,circularity,area", comments="")
print("saved build/rising_bubble.csv")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    colours = ["#999999", "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00"]
    ref = dict(color="k", fmt="o", ms=4, capsize=3, label="Hysing et al. (2009)")
    panels = [(y_c, "$y_c$", ([3.0], [1.081], [0.001], None)),
              (v_c, "$V_c$", ([0.9265], [0.2419], [0.0002], [0.0055])),
              (c, "circularity", ([1.9], [0.9012], [0.0001], None))]
    if args.case == 2:
        panels = [(y_c, "$y_c$", ([3.0], [1.1315], [0.0066], None)),
                  (v_c, "$V_c$", ([0.7306, 2.0275], [0.2513, 0.24165], [0.0011, 0.00235],
                                  [0.0026, 0.0431])), (c, "circularity", None)]

    def draw(size, right=1.5):
        """The box on the left, the three curves with the reference ranges on the right (its width)."""
        fig = plt.figure(figsize=size, layout="constrained")
        grid = fig.add_gridspec(3, 2, width_ratios=(1, right))
        left, lines = fig.add_subplot(grid[:, 0]), []
        left.set(xlim=(0, 1), ylim=(0, 2), aspect="equal", xlabel="x", ylabel="y")
        for n, (curve, name, known) in enumerate(panels):
            ax = fig.add_subplot(grid[n, 1])
            lines += ax.plot(t, curve, color="#0072B2", label=f"LattiFlow, D = {args.cells} cells")
            if known is not None:
                tr, vr, ev, et = known
                ax.errorbar(tr, vr, yerr=ev, xerr=et, **ref)
            ax.set(ylabel=name, xlim=(0, 3.05))
            ax.tick_params(labelbottom=n == 2)
        ax.set_xlabel("time")
        fig.axes[1].legend(frameon=False, fontsize=8)
        return fig, left, lines

    def outline(ax, blocks, ec=None, lw=0.5, aa=True):
        """The blocks of 16 x 16 cells (darker: finer level); none on a uniform grid."""
        for old in list(ax.patches):
            old.remove()
        for lv, corner, size in blocks:
            ax.add_patch(Rectangle(corner, size, size, fill=False, lw=lw, aa=aa,
                                   ec=ec or f"{0.8 - 0.4 * lv / level:.2f}"))

    fig, left, _ = draw((10, 5.6))
    outline(left, sim.blocks)
    for n, (a, b) in enumerate(shapes):
        left.add_collection(LineCollection(np.stack([a, b], axis=1), colors=colours[n % 6]))
        left.plot([], [], color=colours[n % 6], label=f"t = {n}")
    left.set_title("surface of the bubble")
    left.legend(frameon=False, loc="upper right", fontsize=8)
    fig.savefig("build/rising_bubble.png", dpi=110)
    print("saved build/rising_bubble.png")

    if args.gif:                                            # the same colours in every frame
        from matplotlib import animation
        fig, left, lines = draw((6.4, 7.0), 0.8) if args.adaptive else draw((6.4, 4.8))     # x 100 pixels
        im = left.imshow(movie[0][0], origin="lower", extent=(0, 1, 0, 2),
                         cmap=plt.get_cmap("RdBu_r", 16), vmin=0, vmax=1)

        def frame(k):
            im.set_data(movie[k][0])
            blocks = movie[k][1]
            outline(left, blocks, "w", 0.72, aa=False)          # white lines of one pixel
            left.set_title(f"t = {t[7 * k]:.2f}" + args.adaptive * f", {len(blocks)} blocks", fontsize=10)
            for line, (curve, _, _) in zip(lines, panels):
                line.set_data(t[:7 * k + 1], curve[:7 * k + 1])

        fig.canvas.draw()                                   # lay the panels out once
        fig.set_layout_engine("none")
        film = animation.FuncAnimation(fig, frame, frames=len(movie))
        film.save(args.gif, writer=animation.PillowWriter(fps=10), dpi=100)
        print(f"saved {args.gif} ({len(movie)} frames)")
