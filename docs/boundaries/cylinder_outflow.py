"""Cylinder wake at Re = 100 with a short downstream domain: convective outflow vs pressure outlet.

    python docs/boundaries/cylinder_outflow.py [--device gpu|cpu] [--steps N]

A cylinder (diameter D = 30 cells, interpolated bounce-back) sits 5 D behind a
velocity inlet in a channel 8 D high (walls top and bottom). The outlet is
L D behind the cylinder centre. For each outlet type ("pressure": the
anti-bounce-back outlet, "outflow": the convective outflow) and each L the
script measures the Strouhal number St = f D / U (from the lift) and the mean
drag coefficient Cd = 2 F_x / (rho U^2 D), and compares them with the long
domain (L = 30, pressure outlet). Writes docs/boundaries/cylinder_outflow.csv.
"""
import argparse
import csv
import pathlib
import time

import numpy as np

import lattiflow

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--precision", default="double")
p.add_argument("--steps", type=int, default=150_000, help="time steps per run")
p.add_argument("--lengths", default="30,10,6,4,3", help="outlet distances behind the cylinder, in D")
args = p.parse_args()

D, U, Re = 30, 0.06, 100.0
nu = U * D / Re
H = 8 * D                        # channel height (fluid rows 1 .. H)
X0 = 5 * D                       # cylinder centre behind the inlet
YC = H / 2 + 1 + 0.3             # slightly off-centre: sheds sooner


def run(outlet_kind, L):
    nx = int(X0 + L * D) + 1
    sim = lattiflow.Solver((nx, H + 2), tau=3 * nu + 0.5, device=args.device,
                           precision=args.precision)
    wall = sim.add_boundary("wall")
    inlet = sim.add_boundary("velocity", velocity=(U, 0))
    outlet = sim.add_boundary(outlet_kind)
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0, 1:-1] = inlet
    ids[-1, 1:-1] = outlet
    sim.geometry = ids
    cyl = sim.add_geometry(lattiflow.circle((X0, YC), D / 2))
    sim.set_uniform(1.0, (U, 0))
    every, t, fx, fy = 10, [], [], []
    t0 = time.perf_counter()
    for k in range(args.steps // every):
        sim.run(every)
        if k * every >= args.steps // 2:          # second half: periodic shedding
            (f, _) = sim.boundary_force(cyl)
            t.append(sim.time_step)
            fx.append(f[0])
            fy.append(f[1])
    t, fx, fy = map(np.array, (t, fx, fy))
    q = 0.5 * U * U * D
    cl = fy / q
    up = np.where((cl[:-1] < 0) & (cl[1:] >= 0))[0]
    tc = t[up] - cl[up] * (t[up + 1] - t[up]) / (cl[up + 1] - cl[up])
    n = len(tc) - 1
    if n < 2:                                          # no shedding: steady wake
        St, sel = float("nan"), t >= t[0]
    else:
        St = D / ((tc[-1] - tc[0]) / n) / U            # whole periods only
        sel = (t >= tc[0]) & (t < tc[-1])
    Cd = fx[sel].mean() / q
    rho = sim.density()
    out_rho = rho[-2, 1:-1].mean()
    return dict(outlet=outlet_kind, L_over_D=L, nx=nx, St=St, Cd=Cd,
                Cl_amp=0.5 * np.ptp(cl[sel]), periods=n, rho_outlet=out_rho,
                seconds=time.perf_counter() - t0)


lengths = [float(v) for v in args.lengths.split(",")]
rows = []
for L in lengths:
    for kind in ("pressure", "outflow"):
        r = run(kind, L)
        rows.append(r)
        print(f"{kind:9s} L = {L:4.1f} D  nx = {r['nx']:5d}  St = {r['St']:.5f}  Cd = {r['Cd']:.5f}  "
              f"Cl amp = {r['Cl_amp']:.4f}  rho(outlet) = {r['rho_outlet']:.5f}  "
              f"({r['periods']} periods, {r['seconds']:.0f} s)", flush=True)

ref = next(r for r in rows if r["outlet"] == "pressure" and r["L_over_D"] == max(lengths))
print(f"\nreference: pressure outlet, L = {max(lengths):g} D: St = {ref['St']:.5f}, Cd = {ref['Cd']:.5f}")
print(f"{'outlet':9s} {'L/D':>5s} {'St err %':>9s} {'Cd err %':>9s}")
for r in rows:
    r["St_err_pct"] = 100 * (r["St"] / ref["St"] - 1)
    r["Cd_err_pct"] = 100 * (r["Cd"] / ref["Cd"] - 1)
    print(f"{r['outlet']:9s} {r['L_over_D']:5.1f} {r['St_err_pct']:+9.3f} {r['Cd_err_pct']:+9.3f}")

path = pathlib.Path(__file__).with_suffix(".csv")
with open(path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["outlet", "L_over_D", "nx", "St", "Cd", "Cl_amp", "periods",
                                       "rho_outlet", "St_err_pct", "Cd_err_pct", "seconds"])
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
print("wrote", path)
