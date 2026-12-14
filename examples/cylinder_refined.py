"""Flow past a cylinder at Re = 100 with static grid refinement.

    python examples/cylinder_refined.py [--device gpu|cpu] [--precision single|double]

Runs the same channel twice and compares them:
  uniform : the regular solver on a uniform fine grid (32 cells per diameter)
  refined : the refined solver, coarse grid (16 cells per diameter) with a
            level-1 box (32 cells per diameter) around the cylinder and the
            whole wake; level 2 (64 cells per diameter) around the cylinder
            with --levels 3 or 4, and level 3 (128 cells per diameter) on
            the cylinder with --levels 4 (default)
The top and bottom of the channel are free-slip (symmetry) planes, so no
boundary layers grow along them. Prints the Strouhal number, the wake velocity amplitude, cell counts and
speed, and saves cylinder_refined.png (vorticity with the block outlines).
"""
import argparse
import time

import numpy as np

import lattiflow
from progress import Progress

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="single")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--steps", type=int, default=30_000, help="level-0 (coarse) time steps")
p.add_argument("--levels", type=int, default=4, choices=(2, 3, 4))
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
    """Shedding frequency from upward zero crossings of the probe signal."""
    v = v - v.mean()
    up = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    tc = t[up] - v[up] * (t[up + 1] - t[up]) / (v[up + 1] - v[up])
    return D / (np.mean(np.diff(tc)) * dt) / U


probe = (CX + 2 * D0, CY)   # level-0 units, two diameters behind the cylinder
results = {}

# ---- uniform fine grid (regular solver) -------------------------------------
s = 2  # fine / coarse
sim = lattiflow.Solver((NX * s, NY * s), tau=3 * nu0 * s + 0.5, device=args.device,
                       precision=args.precision)
wall, cyl = sim.add_boundary("free_slip"), sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(U, 0))
outlet = sim.add_boundary("pressure")
x, y = (np.indices(sim.shape) + 0.5) / s
sim.geometry = geometry(wall, inlet, outlet, cyl)(x, y)
sim.set_uniform(1.0, (U, 0))
px, py = int(probe[0] * s), int(probe[1] * s)
t, v, run_time = [], [], 0.0
progress = Progress(args.steps // 50 * 50 * s, "uniform grid: ")
for k in range(args.steps // 50):
    sim.run(50 * s)
    run_time += sim.run_seconds
    progress.update(sim, 50 * s)
    if k * 50 >= args.steps // 2:
        t.append(sim.time_step / s)
        v.append(sim.velocity()[1, px, py])
results["uniform"] = dict(St=strouhal(np.array(t), np.array(v), 1.0, D0),
                          amp=np.ptp(v) / U, cells=sim.num_cells, seconds=run_time)

# ---- refined grid ------------------------------------------------------------
ref = lattiflow.RefinedSolver((NX, NY), tau=tau0, device=args.device, precision=args.precision)
wall, cyl = ref.add_boundary("free_slip"), ref.add_boundary("wall")
inlet = ref.add_boundary("velocity", velocity=(U, 0))
outlet = ref.add_boundary("pressure")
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
series = lattiflow.VtkSeries(args.vtk) if args.vtk else None
t, v, run_time = [], [], 0.0
progress = Progress(args.steps // 50 * 50, "refined: ")
for k in range(args.steps // 50):
    ref.run(50)
    run_time += ref.run_seconds
    progress.update(ref, 50)
    if series is not None and k % max(1, args.steps // 50 // 30) == 0:
        series.write(ref)
    if k * 50 >= args.steps // 2:
        t.append(ref.time_step)
        v.append(ref.velocity(M)[1, qx, qy])
results["refined"] = dict(St=strouhal(np.array(t), np.array(v), 1.0, D0),
                          amp=np.ptp(v) / U, cells=ref.num_cells, seconds=run_time)

print(f"Re = {args.re:g}, {args.steps} level-0 steps, {args.precision} on {sim.device}")
print(f"{'':10s} {'St':>7s} {'wake v amp/U':>13s} {'cells':>9s} {'solver s':>9s}")
for name, r in results.items():
    print(f"{name:10s} {r['St']:7.4f} {r['amp']:13.4f} {r['cells']:9d} {r['seconds']:9.2f}")
print(f"refined grid: {ref.num_levels} levels, {len(ref.blocks)} blocks, "
      f"{ref.num_cells / results['uniform']['cells']:.0%} of the uniform grid's cells")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    u = ref.velocity(M)
    m = 1 << M  # level-M cells per level-0 cell: the free-slip rows and the
    # outlet column are m cells thick; give them their fluid neighbour's
    # velocity (du/dn = 0) so the differences show no false edge vorticity
    u[:, :, :m], u[:, :, -m:] = u[:, :, m:m + 1], u[:, :, -m - 1:-m]
    u[:, -m:] = u[:, -m - 1:-m]
    w = np.gradient(u[1], axis=0) - np.gradient(u[0], axis=1)
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-0.02, vmax=0.02,
              extent=(0, NX, 0, NY))
    for lv, lo, size in ref.blocks:
        ax.add_patch(Rectangle(lo, size, size, fill=False, lw=0.4,
                               ec=("0.6", "0.4", "0.2", "0.0")[lv]))
    ax.set_title(f"Re = {args.re:g}: vorticity on the refined grid ({ref.num_levels} levels, "
                 f"16 x 16 blocks)")
    ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig("cylinder_refined.png", dpi=120)
    print("saved cylinder_refined.png")
except ImportError:
    pass
