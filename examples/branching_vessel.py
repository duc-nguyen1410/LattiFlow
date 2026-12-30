"""Blood that beats through a branching artery which the script draws itself.

    python examples/branching_vessel.py [--device gpu|cpu] [--cells 12] [--beats 1.25] [--speed 0.1] [--gif PATH]

An artery of the diameter 3 mm branches twice. Blood enters on the left with the mean speed
U(t) = speed (1 + 0.6 sin(2 pi t / 0.8 s)) and leaves through four ends at the same pressure. Each
branch follows Murray's law (r^3 = r1^3 + r2^3). The equations are (SI units)

    div u = 0
    du/dt + (u . grad) u = -grad(p) / rho + div(2 nu(g) S)

with the strain rate S, the shear rate g = sqrt(2 S:S), and the viscosity of blood nu(g) by Carreau
(lattiflow.bio.carreau). The walls are rigid: u = 0.

The vessel is a closed surface of triangles, as from a scan (an STL file works the same way):
fluid="inside" fills it, and each end is cut flat by an opening. Only the blocks of cells that hold
blood are stored.

--cells is the number of cells across the first vessel, --beats the length of the run in periods.
Prints the part of the blood that leaves through each end and the shear stress on the wall, and saves
build/branching_vessel.png. The picture and the film of the documentation:

    python examples/branching_vessel.py --device gpu --cells 16 --gif branching_vessel.gif
"""
import argparse
import itertools
import pathlib

import numpy as np

import lattiflow as lf
from lattiflow import bio, runner

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", type=int, default=12, help="cells across the first vessel")
p.add_argument("--beats", type=float, default=1.25, help="length of the run in periods")
p.add_argument("--speed", type=float, default=0.1, help="mean speed at the inlet (m/s)")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the last beat")
args = p.parse_args()

mm = 1e-3
D, period, rho, nu = 3 * mm, 0.8, 1060.0, 0.00345 / 1060


# 1. The vessel: centre lines with a radius, and the surface around them.
def branches():
    """Curved centre lines: (points, radius), each with its two children behind it."""
    out = []

    def grow(start, angle, bend, length, r, children):
        a = np.radians(angle + bend * np.linspace(0, 1, 13))                       # the direction along the way
        steps = length / 12 * np.column_stack([np.cos(a), np.sin(a), 0 * a])[:-1]
        line = start + np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
        out.append((line, r, not children))
        for share, turn, b, l, more in children:                                  # share of r^3: Murray's law
            grow(line[-1], angle + bend + turn, b, l, r * share ** (1 / 3), more)

    grow(np.zeros(3), 0, 0, 13 * mm, D / 2,
         [(0.55, 38, -22, 14 * mm, [(0.6, 28, -20, 14 * mm, []), (0.4, -36, 14, 13 * mm, [])]),
          (0.45, -42, 20, 13 * mm, [(0.5, 32, -14, 14 * mm, []), (0.5, -34, 22, 13 * mm, [])])])
    return out


def distance(x, lines):
    """Distance to the wall, below 0 inside; the branches join smoothly."""
    d = np.full(x.shape[:-1], np.inf)
    for line, r, _ in lines:
        one = np.full(d.shape, np.inf)
        for a, b in zip(line, line[1:]):
            t = np.clip((x - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            one = np.minimum(one, np.linalg.norm(x - a - t[..., None] * (b - a), axis=-1))
        one, k = one - r, 0.25 * D
        h = np.clip(k - np.abs(d - one), 0, None) / k if np.isfinite(d).any() else 0.0
        d = np.minimum(d, one) - h * h * k / 4
    return d


def surface(f, x, y, z):
    """Triangles of the surface f = 0 (f given at the points of a grid): each cube is cut into 6 tetrahedra."""
    n = f.shape
    v, at = f.ravel(), np.stack(np.meshgrid(x, y, z, indexing="ij"), -1).reshape(-1, 3)
    low = np.arange(f.size).reshape(n)[:-1, :-1, :-1].ravel()
    step = np.array([n[1] * n[2], n[2], 1])
    tets = np.concatenate([low[:, None] + np.cumsum([0, *step[list(o)]]) for o in itertools.permutations(range(3))])
    tets = tets[(v[tets].min(axis=1) < 0) & (v[tets].max(axis=1) >= 0)]
    tets = np.take_along_axis(tets, np.argsort(v[tets], axis=1), axis=1)          # inside points first
    inside = (v[tets] < 0).sum(axis=1)
    edges, out = [], []
    for k, faces in ((1, [(0, 1, 0, 2, 0, 3)]), (3, [(0, 3, 1, 3, 2, 3)]),
                     (2, [(0, 2, 0, 3, 1, 3), (0, 2, 1, 3, 1, 2)])):
        for face in faces:
            t = tets[inside == k]
            edges.append(t[:, face].reshape(-1, 2))
            out.append(at[t[:, -1]] - at[t[:, 0]])                                 # points outwards
    edges, index = np.unique(np.concatenate(edges), axis=0, return_inverse=True)
    a, b = edges.T
    w = np.clip(v[a] / (v[a] - v[b]), 1e-3, 1 - 1e-3)[:, None]
    points, tri = at[a] + w * (at[b] - at[a]), index.reshape(-1, 3)
    normal = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
    turn = (normal * np.concatenate(out)).sum(axis=1) < 0
    tri[turn] = tri[turn, ::-1]
    return points, tri


lines = branches()
every = np.concatenate([line for line, _, _ in lines])
lo, block = every.min(axis=0) - 0.75 * D, 16 * D / args.cells
hi = lo + np.ceil((every.max(axis=0) + 0.75 * D - lo) / block - 1e-9) * block      # a whole number of blocks
axes = [np.arange(a, b + D / 14, D / 14) for a, b in zip(lo, hi)]
vessel = surface(distance(np.stack(np.meshgrid(*axes, indexing="ij"), -1), lines), *axes)

# 2. The flow.
pulse = bio.pulse(args.speed, period, amplitude=0.6)


def beat(t):
    """The speed at the inlet: starts from rest within a tenth of a beat."""
    return pulse(t) * np.sin(0.5 * np.pi * min(t / (0.1 * period), 1.0))**2


sim = lf.Simulation(x=(lo[0], hi[0]), y=(lo[1], hi[1]), z=(lo[2], hi[2]), periodic=(False, False, False),
                    ref_length=D, cells=args.cells, ref_velocity=2 * 1.6 * args.speed, viscosity=nu, density=rho,
                    refine=[], device=args.device)
wall = sim.add_geometry(vessel, fluid="inside")
inlet = sim.add_opening((0.5 * mm, 0, 0), (1, 0, 0), D / 2, velocity=beat, profile="parabolic")
ends, outlets = [], []
for line, r, is_end in lines:
    if is_end:                                       # cut 1 mm before the end, across the centre line
        inwards = line[-2] - line[-1]
        inwards /= np.linalg.norm(inwards)
        ends.append((line[-1] + 1 * mm * inwards, inwards, r))
        outlets.append(sim.add_opening(ends[-1][0], inwards, 1.4 * r, pressure=0.0))
sim.set_viscosity(bio.carreau())

print(f"{len(vessel[1])} triangles, {len(sim.blocks)} blocks of 16 x 16 x 16 cells")
run = runner.Runner(sim, stop_time=args.beats * period)
plane, frames, times = int(-lo[2] / D * args.cells), [], []                       # the cells at z = 0
if args.gif:
    def record(run):
        frames.append(np.linalg.norm(sim.velocity()[..., plane], axis=0))
        times.append(sim.time)

    run.add_callback(record, runner.EverySteps(sim.units.steps(period / 40)))
run.run()

# 3. Results at the end of the run, by default the largest inflow of the second beat.
enters, flow = sim.flow_rate(inlet), [-sim.flow_rate(id) for id in outlets]
print(f"enters {enters * 1e6:.4f} ml/s; leaves through the four ends: "
      + ", ".join(f"{100 * q / enters:.1f} %" for q in flow) + f", in all {100 * sum(flow) / enters:.1f} %")
s = sim.surface_shear_stress(wall)
stress = np.linalg.norm(s["stress"], axis=1)
between = np.all([(s["position"] - c) @ n > 1.5 * mm for c, n, _ in ends] + [s["position"][:, 0] > 2 * mm], axis=0)
between &= np.isfinite(stress)                       # not where two branches meet at a sharp edge
u = sim.velocity()
print(f"largest speed {np.linalg.norm(u, axis=0).max():.3f} m/s, stress on the wall: middle value "
      f"{np.median(stress[between]):.2f} Pa, 99 % below {np.percentile(stress[between], 99):.2f} Pa")

# 4. Picture.
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

fig = plt.figure(figsize=(12, 4.6), dpi=130)
ax = fig.add_subplot(1, 2, 1)
speed = np.ma.masked_less(np.linalg.norm(u[..., plane], axis=0), 1e-9)            # walls, and the ends behind a cut
box = dict(origin="lower", extent=[v / mm for v in (lo[0], hi[0], lo[1], hi[1])], cmap="viridis", vmin=0)
im = ax.imshow(speed.T, **box)
fig.colorbar(im, ax=ax, label="speed (m/s)", shrink=0.8)
ax.set(xlabel="x (mm)", ylabel="y (mm)", title="Speed in the plane of the centre lines")
for (c, n, r), q in zip(ends, flow):
    at = (c - 2.4 * mm * n) / mm
    ax.text(at[0], at[1], f"{100 * q / enters:.0f} %", ha="center", va="center", fontsize=9)
ax3 = fig.add_subplot(1, 2, 2, projection="3d")
top = np.percentile(stress[between], 99)
light = np.cross(vessel[0][vessel[1][:, 1]] - vessel[0][vessel[1][:, 0]], vessel[0][vessel[1][:, 2]] - vessel[0][vessel[1][:, 0]])
light = 0.62 + 0.38 * np.clip(light @ np.array([-0.3, -0.35, 0.89]) / np.linalg.norm(light, axis=1), 0, 1)
colour = plt.cm.inferno(np.clip(stress / top, 0, 1))
colour[:, :3] *= light[:, None]
ax3.add_collection3d(Poly3DCollection(vessel[0][vessel[1][between]] / mm, facecolors=colour[between], linewidths=0.2, edgecolors=colour[between]))
ax3.set(xlim=(lo[0] / mm, hi[0] / mm), ylim=(lo[1] / mm, hi[1] / mm), zlim=(lo[2] / mm, hi[2] / mm), title="Shear stress on the wall")
ax3.set_box_aspect(hi - lo, zoom=1.55)
ax3.view_init(elev=58, azim=-90)
ax3.set_axis_off()
fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, top), "inferno"), ax=ax3, label="stress (Pa)", shrink=0.7)
fig.tight_layout()
pathlib.Path("build").mkdir(exist_ok=True)
fig.savefig("build/branching_vessel.png")
print("saved build/branching_vessel.png")

if args.gif:
    from matplotlib import animation

    fig, (ax, below) = plt.subplots(2, 1, figsize=(6, 6.4), dpi=90, height_ratios=(4, 1), layout="constrained")
    last = range(max(len(frames) - 40, 0), len(frames))
    im = ax.imshow(np.ma.masked_less(frames[-1], 1e-9).T, vmax=max(frames[k].max() for k in last), **box)
    fig.colorbar(im, ax=ax, label="speed (m/s)", shrink=0.85)
    ax.set(xlabel="x (mm)", ylabel="y (mm)", title="Blood flow in a branching artery")
    below.plot([times[k] for k in last], [beat(times[k]) for k in last], color="0.35")
    now, = below.plot([], [], "o", color="crimson")
    below.set(xlabel="time (s)", ylabel="inflow (m/s)", ylim=(0, 1.8 * args.speed))

    def draw(k):
        im.set_data(np.ma.masked_less(frames[k], 1e-9).T)
        now.set_data([times[k]], [beat(times[k])])

    animation.FuncAnimation(fig, draw, frames=last).save(args.gif, writer=animation.PillowWriter(fps=12))
    print(f"saved {args.gif}")
