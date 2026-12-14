"""Vortex-induced vibration of a spring-mounted cylinder (2D, D2Q9, IBM).

    python examples/viv_cylinder.py [--ustar 5] [--mstar 10] [--re 100] [--D 24]
                                    [--U 0.05] [--periods 150] [--device gpu|cpu] [--out viv.npz]

The cylinder is free to move across the flow (y) on a spring, m y'' + k y = F_y
(no damping). Mass ratio m* = m / (rho pi D^2 / 4), reduced velocity
U* = U / (f_n D) with f_n = sqrt(k / m) / 2 pi in vacuum. The channel is
10 D upstream, 20 D downstream and 20 D wide; inlet, top and bottom at the
free-stream velocity U (default 0.05), pressure outlet. The cylinder starts
with a transverse velocity of 0.1 U, which starts the shedding sooner.

Prints the amplitude A/D (half the peak-to-peak displacement over the last
third of the run, and its largest value there) and the frequency ratio
f / f_n of the motion; --out saves the time history.
"""
import argparse

import numpy as np

import lattiflow
from progress import run

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--ustar", type=float, default=5.0, help="reduced velocity U / (f_n D)")
p.add_argument("--mstar", type=float, default=10.0, help="mass ratio m / (rho pi D^2 / 4)")
p.add_argument("--damping", type=float, default=0.0, help="damping ratio zeta")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--D", type=int, default=24, help="cylinder diameter (cells)")
p.add_argument("--U", type=float, default=0.05, help="free-stream velocity (lattice units)")
p.add_argument("--periods", type=float, default=150.0, help="run length in D / U")
p.add_argument("--device", default="auto")
p.add_argument("--out", default=None, help="save the time history (.npz)")
args = p.parse_args()

D, U = args.D, args.U
nx, ny = 30 * D, 20 * D
nu = U * D / args.re
sim = lattiflow.Solver((nx, ny), tau=3 * nu + 0.5, device=args.device)
inflow = sim.add_boundary("velocity", velocity=(U, 0))
outlet = sim.add_boundary("pressure", density=1.0)
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0] = ids[:, -1] = inflow  # top and bottom move with the free stream
ids[0, :] = inflow
ids[-1, 1:-1] = outlet
sim.geometry = ids
sim.set_uniform(1.0, (U, 0))

cyl = sim.add_geometry(
    lattiflow.circle((10 * D, ny / 2), D / 2), method="ibm",
    velocity=(0, 0.1 * U),  # initial velocity: starts the shedding
    spring=dict(mass_ratio=args.mstar, reduced_velocity=args.ustar, U=U, D=D,
                damping=args.damping, dof="y"))
print(sim, f"Re = {args.re:g}, m* = {args.mstar:g}, U* = {args.ustar:g}, D = {D}")

steps = int(args.periods * D / U)
run(sim, steps)
h = sim.body_history(cyl)
y = h["displacement"][:, 1] / D
fy = h["force"][:, 1]

last = y[2 * len(y) // 3:]  # last third: saturated motion
yc = last - last.mean()
up = np.flatnonzero((yc[:-1] < 0) & (yc[1:] >= 0))  # zero up-crossings
f = (len(up) - 1) / (up[-1] - up[0]) if len(up) > 1 else 0.0  # cycles per step
fn = U / (args.ustar * D)
peaks = [yc[a:b].max() - yc[a:b].min() for a, b in zip(up[:-1], up[1:])]
A = 0.5 * np.mean(peaks) if peaks else 0.0
print(f"{steps} steps in {sim.run_seconds:.0f} s ({sim.mlups:.0f} MLUPS)")
print(f"A/D = {A:.3f} (largest {0.5 * max(peaks, default=0):.3f}), "
      f"f/f_n = {f / fn:.3f}, f D/U = {f * D / U:.4f}, "
      f"C_L rms = {np.std(fy[2 * len(fy) // 3:]) / (0.5 * U * U * D):.3f}")
if args.out:
    np.savez(args.out, y=y, v=h["velocity"][:, 1] / U, fy=fy / (0.5 * U * U * D),
             fx=h["force"][:, 0] / (0.5 * U * U * D), D=D, U=U, re=args.re,
             mstar=args.mstar, ustar=args.ustar, damping=args.damping)
