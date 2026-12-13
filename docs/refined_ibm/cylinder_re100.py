"""IBM cylinder at Re 100 in a channel: refined grid vs uniform grid.

    PYTHONPATH=build/release/python python docs/refined_ibm/cylinder_re100.py \
        --D 40 --steps 40000 --out docs/refined_ibm/re100_D40

D: cylinder diameter in fine cells. uniform: regular Solver at the fine
resolution everywhere. refined: RefinedSolver, level-0 cells twice as large,
a level-1 box around the cylinder and its near wake; the IBM body runs on
level 1 (same fine resolution near the body). Prints mean C_D, C_L amplitude
and St for both; writes <out>.csv (time in level-0 steps, C_D, C_L of both).
"""
import argparse
import time

import numpy as np

import lattiflow

p = argparse.ArgumentParser()
p.add_argument("--D", type=int, default=40, help="diameter, fine cells")
p.add_argument("--U", type=float, default=0.06)
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--steps", type=int, default=40000, help="level-0 steps")
p.add_argument("--device", default="gpu")
p.add_argument("--out", default="re100")
p.add_argument("--only", default="", help="uniform or refined (default both)")
p.add_argument("--box", type=float, nargs=4, default=(3, 2.5, 12, 2.5),
               help="level-1 box: upstream, below, downstream, above (diameters)")
args = p.parse_args()

D0 = args.D / 2                       # level-0 cells
NX, NY = int(24 * D0) // 16 * 16, int(6.4 * D0) // 16 * 16
CX, CY = 6 * D0, NY / 2 + 0.5
U = args.U
nu_f = U * args.D / args.re
tau_f = 3 * nu_f + 0.5
tau0 = (tau_f - 0.5) / 2 + 0.5


def polygon(c, r, n=512):
    t = 2 * np.pi * np.arange(n) / n
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], axis=1)


def channel(wall, inlet, outlet):
    def f(x, y):
        ids = np.zeros(x.shape, np.uint8)
        ids[(y < 1) | (y > NY - 1)] = wall
        ids[x < 1] = inlet
        ids[x > NX - 1] = outlet
        return ids
    return f


def stats(t, cd, cl):
    """Mean C_D, C_L amplitude and St over whole shedding periods of the second half."""
    k = len(t) // 2
    t, cd, cl = t[k:], cd[k:], cl[k:]
    v = cl - cl.mean()
    up = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    tc = t[up] - v[up] * (t[up + 1] - t[up]) / (v[up + 1] - v[up])
    sel = (t >= tc[0]) & (t < tc[-1])
    return dict(cd=cd[sel].mean(), cl=0.5 * np.ptp(cl[sel]),
                st=D0 / (np.diff(tc).mean() * U), periods=len(tc) - 1)


every = 10
res = {}
print(f"level-0 grid {NX} x {NY}, D = {args.D} fine cells, tau_f = {tau_f:.4f}, "
      f"tau_0 = {tau0:.4f}, {args.steps} level-0 steps", flush=True)

if args.only in ("", "uniform"):
    sim = lattiflow.Solver((2 * NX, 2 * NY), tau=tau_f, device=args.device)
    wall, inlet = sim.add_boundary("wall"), sim.add_boundary("velocity", velocity=(U, 0))
    outlet = sim.add_boundary("pressure")
    x, y = (np.indices(sim.shape) + 0.5) / 2
    sim.geometry = channel(wall, inlet, outlet)(x, y)
    cyl = sim.add_geometry(polygon((CX, CY), D0 / 2), scale=2.0, method="ibm")
    sim.set_uniform(1.0, (U, 0))
    t0 = time.time()
    T, CD, CL = [], [], []
    for k in range(args.steps // every):
        sim.run(2 * every - 2)
        f = np.zeros(2)
        for j in range(2):  # the two fine steps of the last level-0 step
            sim.run(1)
            f += sim.boundary_force(cyl)[0] / 2
        T.append((k + 1) * every)
        CD.append(2 * f[0] / (U * U * args.D))
        CL.append(2 * f[1] / (U * U * args.D))
    res["uniform"] = (np.array(T), np.array(CD), np.array(CL), time.time() - t0, sim.num_cells)

if args.only in ("", "refined"):
    ref = lattiflow.RefinedSolver((NX, NY), tau=tau0, device=args.device)
    wall, inlet = ref.add_boundary("wall"), ref.add_boundary("velocity", velocity=(U, 0))
    outlet = ref.add_boundary("pressure")
    cyl = ref.add_geometry(polygon((CX, CY), D0 / 2), method="ibm")
    up, lo, down, hi = args.box
    box = ((CX - up * D0, CY - lo * D0), (CX + down * D0, CY + hi * D0), 1)
    ref.build(geometry=channel(wall, inlet, outlet), refine=[box], refine_near={cyl: 1})
    ref.set_uniform(1.0, (U, 0))
    print(f"refined: {ref.num_levels} levels, {len(ref.blocks)} blocks, body on level "
          f"{ref.body_level(cyl)}, {ref.num_cells} cells", flush=True)
    t0 = time.time()
    T, CD, CL = [], [], []
    for k in range(args.steps // every):
        ref.run(every)
        f = ref.boundary_force(cyl)[0]
        T.append((k + 1) * every)
        CD.append(2 * f[0] / (U * U * D0))
        CL.append(2 * f[1] / (U * U * D0))
    res["refined"] = (np.array(T), np.array(CD), np.array(CL), time.time() - t0, ref.num_cells)

out = {}
for name, (T, CD, CL, sec, cells) in res.items():
    s = stats(T, CD, CL)
    out[name] = s
    print(f"{name:8s} C_D = {s['cd']:.4f}  C_L' = {s['cl']:.4f}  St = {s['st']:.4f}  "
          f"({s['periods']} periods, {cells} cells, {sec:.0f} s)", flush=True)
if len(out) == 2:
    for k in ("cd", "cl", "st"):
        print(f"refined / uniform - 1, {k}: {out['refined'][k] / out['uniform'][k] - 1:+.4%}")
cols, names = [], []
for name, (T, CD, CL, _, _) in res.items():
    if not cols:
        cols.append(T)
        names.append("t")
    cols += [CD, CL]
    names += [f"cd_{name}", f"cl_{name}"]
np.savetxt(args.out + ".csv", np.stack(cols, axis=1), delimiter=",", header=",".join(names),
           comments="")
