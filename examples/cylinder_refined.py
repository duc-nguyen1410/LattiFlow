"""Flow past a cylinder at Re = 100 with static grid refinement.

    python examples/cylinder_refined.py [--device gpu|cpu] [--precision single|double]
                                        [--levels 2|3|4] [--steps 4000] [--gif PATH]

A cylinder of diameter D in a channel 24 D long and 6 D high, Reynolds number
Re = U D / nu = 100. The top and bottom of the channel are free-slip
(symmetry) planes, so no boundary layers grow along them. The script runs
the same flow twice and compares the two:

  uniform : lattiflow.Solver on a uniform grid with 32 cells per diameter
  refined : lattiflow.RefinedSolver on a coarse grid (16 cells per diameter)
            with a level-1 box (32 cells per diameter) around the cylinder
            and the whole wake; with --levels 3 or 4 a level-2 box (64 cells
            per diameter) around the cylinder, and with --levels 4 a level-3
            box (128 cells per diameter) on the cylinder

--levels is the resolution option: the coarse grid itself is fixed, because
the refinement boxes are placed on its blocks of 16 x 16 cells.

Each finer level halves the cell size and the time step. With the default two
levels the cells at the cylinder have the size of the uniform grid, with about
two thirds of its cells; more levels resolve the cylinder better.

This example uses lattiflow.Solver and lattiflow.RefinedSolver in lattice
units (lengths in level-0 cells, times in level-0 steps, inflow 0.06 cells
per step). The same kind of run with the inputs of lattiflow.Simulation and
one extra argument, refine=, is examples/cylinder_refined_si.py.

Both runs sample the velocity at a probe 2 D behind the cylinder during the
second half of the run. The script prints, for each run, the mean streamwise
velocity there (negative inside the recirculation zone), the amplitude of
the cross-stream velocity, the Strouhal number St = f D / U of the vortex
shedding once the wake sheds, the number of cells and the solver time. It
saves cylinder_refined.png (vorticity with the block outlines).

With --gif PATH the script also saves an animation of the vorticity on the
refined grid during the second half of the run (needs Pillow).

The default (2 levels, 4000 coarse steps = 15 D / U) takes about 50 s on 8
CPU threads; the wake is still symmetric then and has not started to shed.
Longer runs:

    python examples/cylinder_refined.py --steps 16000                # 60 D / U, about 3 min on a CPU
    python examples/cylinder_refined.py --levels 4 --steps 30000 --device gpu    # 112 D / U

The first one sheds vortices and prints St = 0.184 for both grids. The second
has 128 cells per diameter on the cylinder; on a CPU its refined part alone
takes about 12 minutes.
"""
import argparse
import time

import numpy as np

import lattiflow as lf
from progress import Progress

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--steps", type=int, default=4_000, help="level-0 (coarse) time steps")
p.add_argument("--levels", type=int, default=2, choices=(2, 3, 4))
p.add_argument("--gif", metavar="PATH", help="also save an animation of the vorticity")
p.add_argument("--vtk", metavar="PREFIX",
               help="write a ParaView time series of the refined run: PREFIX.pvd + "
                    "PREFIX_*.vtm (one ImageData file per level), 30 snapshots")
args = p.parse_args()

D0, U = 16, 0.06                 # diameter in level-0 cells, inflow velocity
NX, NY = 24 * D0, 6 * D0         # level-0 channel 384 x 96 (blockage 1/6)
CX, CY = 5 * D0, NY / 2 + 0.5    # slightly off-centre to trigger shedding
nu0 = U * D0 / args.re           # level-0 viscosity
tau0 = 3 * nu0 + 0.5


def geometry(wall, inlet, outlet, cyl):
    """Cell ids at cell centres (x, y) in level-0 units (`wall`: the free-slip
    top and bottom)."""
    def f(x, y):
        ids = np.zeros(x.shape, np.uint8)
        ids[(y < 1) | (y > NY - 1)] = wall
        ids[x < 1] = inlet
        ids[x > NX - 1] = outlet
        ids[(x - CX) ** 2 + (y - CY) ** 2 <= (D0 / 2) ** 2] = cyl
        return ids
    return f


def strouhal(t, v, dt, D):
    """Shedding frequency from upward zero crossings of the probe signal
    (nan while the wake does not shed: fewer than three crossings)."""
    v = v - v.mean()
    up = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    if len(up) < 3 or np.ptp(v) < 1e-3 * U:
        return np.nan
    tc = t[up] - v[up] * (t[up + 1] - t[up]) / (v[up + 1] - v[up])
    return D / (np.mean(np.diff(tc)) * dt) / U


probe = (CX + 2 * D0, CY)   # level-0 units, two diameters behind the cylinder
results = {}

# ---- uniform fine grid (regular solver) -------------------------------------
s = 2  # fine / coarse
sim = lf.Solver((NX * s, NY * s), tau=3 * nu0 * s + 0.5, device=args.device,
                precision=args.precision)
wall, cyl = sim.add_boundary("free_slip"), sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(U, 0))
outlet = sim.add_boundary("pressure_extrapolated")
x, y = (np.indices(sim.shape) + 0.5) / s
sim.geometry = geometry(wall, inlet, outlet, cyl)(x, y)
sim.set_uniform(1.0, (U, 0))
px, py = int(probe[0] * s), int(probe[1] * s)
t, u, v, run_time = [], [], [], 0.0
progress = Progress(args.steps // 50 * 50 * s, "uniform grid: ")
for k in range(args.steps // 50):
    sim.run(50 * s)
    run_time += sim.run_seconds
    progress.update(sim, 50 * s)
    if k * 50 >= args.steps // 2:
        t.append(sim.time_step / s)
        ux, uy = sim.velocity()[:, px, py]
        u.append(ux), v.append(uy)
results["uniform"] = dict(St=strouhal(np.array(t), np.array(v), 1.0, D0), u=np.mean(u) / U,
                          amp=np.ptp(v) / U, cells=sim.num_cells, seconds=run_time)

# ---- refined grid ------------------------------------------------------------
ref = lf.RefinedSolver((NX, NY), tau=tau0, device=args.device, precision=args.precision)
wall, cyl = ref.add_boundary("free_slip"), ref.add_boundary("wall")
inlet = ref.add_boundary("velocity", velocity=(U, 0))
outlet = ref.add_boundary("pressure_extrapolated")
# level 1 over the cylinder and the whole wake, up to 2 D before the outlet.
# Every block the box touches is refined, so its edges sit inside block rows
# around the channel centre line (not CY, which is shifted by half a cell):
# rows 1-4 of 6, symmetric about the cylinder.
boxes = [((CX - 2 * D0, NY / 2 - 2 * D0 + 1), (NX - 2 * D0, NY / 2 + 2 * D0 - 1), 1)]
# Nested boxes around the cylinder (x 72-88, y 40.5-56.5), edges inside block
# rows so the blocks are symmetric. The finest level covers the cylinder with
# half a diameter to spare, so its wall never crosses a level interface.
if args.levels >= 3:   # level 2: x 56-120, y 24-72 (level-1 blocks are 8 wide)
    boxes.append(((CX - 1.5 * D0 + 1, NY / 2 - 1.5 * D0 + 1),
                  (CX + 2.5 * D0 - 1, NY / 2 + 1.5 * D0 - 1), 2))
if args.levels >= 4:   # level 3: x 64-96, y 32-64
    boxes.append(((CX - D0 + 1, NY / 2 - D0 + 1), (CX + D0 - 1, NY / 2 + D0 - 1), 3))
ref.build(geometry=geometry(wall, inlet, outlet, cyl), refine=boxes)
ref.set_uniform(1.0, (U, 0))
M = 1  # sample the probe on the level-1 grid
qx, qy = int(probe[0] * 2), int(probe[1] * 2)
series = lf.VtkSeries(args.vtk) if args.vtk else None
t, u, v, run_time = [], [], [], 0.0
frames = []                                    # level-1 velocity fields for --gif
progress = Progress(args.steps // 50 * 50, "refined: ")
for k in range(args.steps // 50):
    ref.run(50)
    run_time += ref.run_seconds
    progress.update(ref, 50)
    if series is not None and k % max(1, args.steps // 50 // 30) == 0:
        series.write(ref)
    if k * 50 >= args.steps // 2:
        t.append(ref.time_step)
        ux, uy = ref.velocity(M)[:, qx, qy]
        u.append(ux), v.append(uy)
        if args.gif and k % max(1, args.steps // 50 // 100) == 0:   # about 50 frames
            frames.append(ref.velocity(M))
results["refined"] = dict(St=strouhal(np.array(t), np.array(v), 1.0, D0), u=np.mean(u) / U,
                          amp=np.ptp(v) / U, cells=ref.num_cells, seconds=run_time)

print(f"Re = {args.re:g}, {args.steps} level-0 steps, {args.precision} on {sim.device}")
print(f"{'':10s} {'wake u/U':>9s} {'wake v amp/U':>13s} {'St':>7s} {'cells':>9s} {'solver s':>9s}")
for name, r in results.items():
    print(f"{name:10s} {r['u']:9.4f} {r['amp']:13.4f} {r['St']:7.4f} {r['cells']:9d} "
          f"{r['seconds']:9.2f}")
if np.isnan(results["refined"]["St"]):
    print("the wake does not shed yet (St nan): run longer, e.g. --steps 30000")
print(f"refined grid: {ref.num_levels} levels, {len(ref.blocks)} blocks, "
      f"{ref.num_cells / results['uniform']['cells']:.0%} of the uniform grid's cells")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    def vorticity(u):
        """Vorticity of a level-M velocity field, in level-M lattice units."""
        m = 1 << M  # level-M cells per level-0 cell: the free-slip rows and the
        # outlet column are m cells thick; give them their fluid neighbour's
        # velocity (du/dn = 0) so the differences show no false edge vorticity
        u[:, :, :m], u[:, :, -m:] = u[:, :, m:m + 1], u[:, :, -m - 1:-m]
        u[:, -m:] = u[:, -m - 1:-m]
        return np.gradient(u[1], axis=0) - np.gradient(u[0], axis=1)

    def draw(ax, w, cmap):
        """The vorticity with the outlines of the blocks (darker: finer level)."""
        im = ax.imshow(w.T, origin="lower", cmap=cmap, vmin=-0.02, vmax=0.02,
                       extent=(0, NX, 0, NY))
        for lv, lo, size in ref.blocks:
            ax.add_patch(Rectangle(lo, size, size, fill=False, lw=0.4,
                                   ec=("0.6", "0.4", "0.2", "0.0")[lv]))
        return im

    fig, ax = plt.subplots(figsize=(12, 3.4))
    draw(ax, vorticity(ref.velocity(M)), "RdBu_r")
    ax.set_title(f"Re = {args.re:g}: vorticity on the refined grid ({ref.num_levels} levels, "
                 f"16 x 16 blocks)")
    ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig("cylinder_refined.png", dpi=120)
    print("saved cylinder_refined.png")

    if args.gif:                                # the same colours in every frame
        from matplotlib import animation
        fig = plt.figure(figsize=(6.4, 6.4 * NY / NX), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        im = draw(ax, vorticity(frames[0]), plt.get_cmap("RdBu_r", 32))
        movie = animation.FuncAnimation(fig, lambda k: im.set_data(vorticity(frames[k]).T),
                                        frames=len(frames))
        movie.save(args.gif, writer=animation.PillowWriter(fps=12))
        print(f"saved {args.gif} ({len(frames)} frames)")
