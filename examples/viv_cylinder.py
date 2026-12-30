"""Vortex-induced vibration of a spring-mounted cylinder (immersed boundary method).

    python examples/viv_cylinder.py [--device gpu|cpu] [--ustar 5] [--mstar 10] [--re 100]
                                    [--cells 12] [--time 60] [--out viv.npz]
                                    [--refine] [--gif PATH]

A cylinder of diameter D and mass m per unit length sits in a stream of speed
U. It is held by a spring of stiffness k and can move across the stream only.
The vortices it sheds push it up and down, and it answers like a mass on a
spring driven by the lift force F_y of the fluid:

    m y'' + c y' + k y = F_y        (c = 0 unless --damping is given)

The numbers of the case:

    Re = U D / nu                     Reynolds number (100)
    m* = m / (rho pi D^2 / 4)         mass ratio: cylinder mass over displaced fluid mass (10)
    U* = U / (f_n D)                  reduced velocity, f_n = sqrt(k / m) / (2 pi) the natural
                                      frequency of the spring without fluid (5)

When the shedding frequency comes close to f_n the motion locks on to it and
the amplitude is large; a sweep over U* is in docs/viv/README.md.

The domain is 30 D long and 20 D wide with the cylinder 10 D from the inlet;
the inlet, the top and the bottom move at the free-stream velocity and the
outlet holds the pressure (with --refine it is a convective outflow). The
cylinder starts with a transverse velocity of 0.1 U, which starts the shedding
sooner.

Lengths are in D, velocities in U and times in D / U (D = U = rho = 1), so the
coefficients are those of the equations above: viscosity = 1 / Re,
m = m* pi / 4, k = m (2 pi / U*)^2 and c = 2 zeta sqrt(k m). They are passed to
lattiflow.Simulation as plain numbers; the same script works in SI units, with
m in kg, k in N/m and c in kg/s, each per metre of depth. --cells is the number
of cells across the diameter and --U the time step: the free stream moves U
cells per step. --refine keeps these cells around the cylinder and in its near
wake only and makes the rest of the domain twice as coarse, with the same calls.

Prints the amplitude A / D (half the peak-to-peak displacement over the last
third of the run, and its largest value there) and the frequency ratio
f / f_n of the motion; --out saves the time history, and --gif PATH an
animation of the vorticity and the cylinder during the last 15 D / U of the
run (50 frames; needs matplotlib and Pillow). The default (12 cells per diameter, 60 D / U) takes about 30 s on 8 CPU
threads and prints A/D = 0.38 and f/f_n = 0.93; the motion still grows then. The finer and longer case is

    python examples/viv_cylinder.py --cells 24 --time 150 --device gpu --gif viv_cylinder.gif
"""
import argparse

import numpy as np

import lattiflow as lf
from lattiflow import runner, viz

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--ustar", type=float, default=5.0, help="reduced velocity U / (f_n D)")
p.add_argument("--mstar", type=float, default=10.0, help="mass ratio m / (rho pi D^2 / 4)")
p.add_argument("--damping", type=float, default=0.0, help="damping ratio zeta")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--cells", "--D", dest="D", type=int, default=12,
               help="cells across the cylinder diameter")
p.add_argument("--U", type=float, default=0.05, help="free stream in cells per time step")
p.add_argument("--time", "--periods", dest="periods", type=float, default=60.0,
               help="length of the run in D / U")
p.add_argument("--refine", action="store_true",
               help="cells twice as large outside a box around the cylinder")
p.add_argument("--out", default=None, help="save the time history (.npz)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
args = p.parse_args()

cells, boxes = args.D, None
if args.refine:                                             # cells across the diameter on level 0
    cells = args.D // 2
    args.D = 2 * cells
    boxes = [((-3.0, -4.0), (8.0, 4.0), 1)]                 # (lower corner, upper corner, level)
sim = lf.Simulation(
    x=(-10, 20), y=(-10, 10),       # the cylinder rests at the origin
    ref_length=1.0, cells=cells,    # reference length: the diameter
    ref_velocity=1.0,               # reference velocity: the free stream
    viscosity=1.0 / args.re, density=1.0, lattice_velocity=args.U,
    periodic=(False, False), refine=boxes, device=args.device)
for face in ("x-", "y-", "y+"):                             # top and bottom move with the free stream
    sim.set_boundary(face, "velocity", velocity=(1.0, 0.0))
# the pressure outlet is unstable in the larger cells (docs/known-issues.md, 23)
sim.set_boundary("x+", "outflow" if args.refine else "pressure_extrapolated")
sim.set_velocity((1.0, 0.0))

m = args.mstar * np.pi / 4                                  # mass per unit length
fn = 1.0 / args.ustar                                       # natural frequency
k = m * (2 * np.pi * fn) ** 2                               # stiffness
c = 2 * args.damping * np.sqrt(k * m)                       # damping coefficient
cyl = sim.add_geometry(
    lf.circle((0.0, 0.0), 0.5), method="ibm",
    velocity=(0.0, 0.1),  # initial velocity: starts the shedding
    spring=dict(mass=m, stiffness=k, damping_coefficient=c, dof="y"))
print(sim)
print(f"Re = {args.re:g}, m* = {args.mstar:g}, U* = {args.ustar:g}, D = {args.D} cells")

steps = int(args.periods * cells / args.U)
run = runner.Runner(sim, stop_step=steps)                   # prints the progress lines
frames = []                                                 # (vorticity, cylinder position) for --gif
n = args.D                                                  # in cells of the finest grid
view = (slice(5 * n, 25 * n), slice(6 * n, 14 * n))         # the part of the domain shown
if args.gif:
    def frame(run):
        if sim.time > args.periods - 15:
            frames.append((viz.vorticity(sim.velocity(), sim.cell_size())[view],
                           sim.body_history(cyl)["displacement"][-1, 1]))
    run.add_callback(frame, runner.EveryTime(0.3))
run.run()
h = sim.body_history(cyl)
t, y, fy = h["time"], h["displacement"][:, 1], h["force"][:, 1]

last = slice(2 * len(y) // 3, None)  # last third: saturated motion
yc = y[last] - y[last].mean()
up = np.flatnonzero((yc[:-1] < 0) & (yc[1:] >= 0))  # zero up-crossings
f = (len(up) - 1) / (t[up[-1]] - t[up[0]]) if len(up) > 1 else 0.0
peaks = [yc[a:b].max() - yc[a:b].min() for a, b in zip(up[:-1], up[1:])]
A = 0.5 * np.mean(peaks) if peaks else 0.0
print(f"{steps} steps on {sim.num_fluid_cells} cells: {sim.mlups:.0f} MLUPS "
      f"in the solver, {run.wall_seconds:.1f} s total")
print(f"A/D = {A:.3f} (largest {0.5 * max(peaks, default=0):.3f}), "
      f"f/f_n = {f / fn:.3f}, f D/U = {f:.4f}, "
      f"C_L rms = {2 * np.std(fy[last]):.3f}")
if args.out:
    np.savez(args.out, t=t, y=y, v=h["velocity"][:, 1], fy=2 * fy, fx=2 * h["force"][:, 0],
             D=args.D, U=args.U, re=args.re, mstar=args.mstar, ustar=args.ustar,
             damping=args.damping)

if args.gif:                                                # the same colours in every frame
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the animation")
        raise SystemExit
    from matplotlib import animation
    fig = plt.figure(figsize=(4.8, 1.92), dpi=100)             # 480 x 192 pixels
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    im = ax.imshow(frames[0][0].T, origin="lower", cmap=plt.get_cmap("RdBu_r", 32),
                   vmin=-3, vmax=3, extent=(-5, 15, -4, 4))   # in diameters from the rest position
    disc = ax.add_patch(plt.Circle((0, frames[0][1]), 0.5, color="0.35"))

    def draw(k):
        im.set_data(frames[k][0].T)
        disc.set_center((0, frames[k][1]))

    movie = animation.FuncAnimation(fig, draw, frames=len(frames))
    movie.save(args.gif, writer=animation.PillowWriter(fps=12))
    print(f"saved {args.gif} ({len(frames)} frames)")
