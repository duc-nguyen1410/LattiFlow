"""Cylinder oscillating in fluid at rest (prescribed motion): refined grid vs uniform grid.

    PYTHONPATH=build/release/python python docs/refined_ibm/oscillating_cylinder.py \
        --out docs/refined_ibm/oscillating

The case of Dütsch et al. (1998): x_c(t) = -A sin(2 pi t / T), Re = U_m D / nu = 100,
KC = U_m T / D = 5. D: diameter in fine cells. uniform: regular Solver at the fine
resolution in a periodic box of 32 D x 16 D; refined: RefinedSolver with level-0
cells twice as large and a level-1 box around the whole path of the body. Both are
given the same velocity once per level-0 step (held over its two fine steps), so the
two runs see exactly the same motion. Prints the in-line force coefficient
C_x = F_x / (U_m^2 D / 2) of both and their difference; writes <out>.csv.
"""
import argparse
import time

import numpy as np

import lattiflow

p = argparse.ArgumentParser()
p.add_argument("--D", type=int, default=20, help="diameter, fine cells")
p.add_argument("--Um", type=float, default=0.05, help="velocity amplitude")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--kc", type=float, default=5.0)
p.add_argument("--periods", type=int, default=4)
p.add_argument("--device", default="gpu")
p.add_argument("--out", default="oscillating")
p.add_argument("--margin", type=float, nargs=2, default=(2.0, 2.5),
               help="level-1 box: beyond the body path in x, half-height in y (diameters); "
                    "a negative value refines the whole domain")
args = p.parse_args()

D, Um = args.D, args.Um
D0 = D / 2                                  # level-0 cells
NX, NY = 32 * int(D0), 16 * int(D0)         # level-0 box (periodic)
CX, CY = NX / 2, NY / 2
T0 = args.kc * D / Um / 2                   # period, level-0 steps
A0 = Um * 2 * T0 / (2 * np.pi) / 2          # amplitude, level-0 cells
nu_f = Um * D / args.re
tau_f, tau0 = 3 * nu_f + 0.5, 1.5 * nu_f + 0.5   # nu_0 = nu_f / 2 (acoustic scaling)
steps = int(round(args.periods * T0))


def velocity(s):
    """Body velocity over level-0 step s (taken at its middle), same number on both grids.
    Ramped in smoothly over the first period: an impulsive start fills the periodic box
    with sound waves that dominate the instantaneous force for many periods."""
    t = (s + 0.5) / T0
    ramp = 0.5 * (1 - np.cos(np.pi * t)) if t < 1 else 1.0
    return -Um * ramp * np.cos(2 * np.pi * t)


def polygon(c, r, n=512):
    t = 2 * np.pi * np.arange(n) / n
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], axis=1)


print(f"level-0 box {NX} x {NY}, D = {D} fine cells, A/D = {A0 / D0:.3f}, T = {T0:.0f} "
      f"level-0 steps, tau_f = {tau_f:.4f}", flush=True)

uni = lattiflow.Solver((2 * NX, 2 * NY), tau=tau_f, device=args.device)
a = uni.add_geometry(polygon((CX, CY), D0 / 2), scale=2.0, method="ibm")
ref = lattiflow.RefinedSolver((NX, NY), tau=tau0, device=args.device)
b = ref.add_geometry(polygon((CX, CY), D0 / 2), method="ibm")
mx = A0 + D0 / 2 + args.margin[0] * D0      # body path plus the margin
my = args.margin[1] * D0
if args.margin[0] < 0:
    ref.build(refine=[((0, 0), (NX, NY), 1)])
else:
    ref.build(refine=[((CX - mx, CY - my), (CX + mx, CY + my), 1)])
print(f"refined: {ref.num_levels} levels, body on level {ref.body_level(b)}, "
      f"{ref.num_cells} cells (uniform {uni.num_cells})", flush=True)

t0 = time.time()
cu, cr, xc = [], [], []
for s in range(steps):
    v = velocity(s)
    uni.set_body_motion(a, (v, 0))
    ref.set_body_motion(b, (v, 0))
    f = 0.0
    for _ in range(2):
        uni.run(1)
        f += uni.boundary_force(a)[0][0] / 2
    ref.run(1)
    cu.append(f / (0.5 * Um ** 2 * D))
    cr.append(ref.boundary_force(b)[0][0] / (0.5 * Um ** 2 * D0))
    xc.append(ref.body_displacement(b)[0] / D0)
cu, cr = np.array(cu), np.array(cr)
t = (np.arange(steps) + 1) / T0
last = t > args.periods - 1
err_max = np.abs(cr - cu)[last].max() / np.abs(cu[last]).max()
err_rms = np.sqrt(np.mean((cr - cu)[last] ** 2) / np.mean(cu[last] ** 2))
dx = ref.body_displacement(b)[0] - uni.body_displacement(a)[0] / 2
print(f"last period: max |C_x| uniform {np.abs(cu[last]).max():.4f}, refined "
      f"{np.abs(cr[last]).max():.4f}", flush=True)
print(f"max |C_ref - C_uni| / max |C_uni| = {err_max:.4f},  rms relative = {err_rms:.4f}")
print(f"displacement difference (level-0 cells): {dx:.2e};  {time.time() - t0:.0f} s")
np.savetxt(args.out + ".csv", np.stack([t, xc, cu, cr], axis=1), delimiter=",",
           header="t_over_T,x_over_D,cx_uniform,cx_refined", comments="")
