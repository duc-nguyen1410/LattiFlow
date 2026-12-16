"""Validation of lattiflow.ecs against nekecs: the unstable steady wake of a
cylinder at Re = 100 and its leading eigenvalue.

nekecs (Nektar++, README / DESIGN.md): domain x in [-14.5, 44.5] D,
|y| <= 24.5 D, u = (1, 0) on the inlet and the lateral far field, p = 0 at
the outlet. Steady wake: recirculation 6.19 D; leading eigenvalue
lambda = 0.127049 +- 0.740684 i (D/U time units).

    python examples/ecs_cylinder.py                 # 20 cells across the diameter
    python examples/ecs_cylinder.py --diameter 16 --velocity 0.05
    python examples/ecs_cylinder.py --diameter 32 --refine 1     # fine cells only near the wake
Writes cyl_re100_D<D>/: log.txt, results.json, state.npy.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

import lattiflow
from progress import run
from lattiflow import ecs

p = argparse.ArgumentParser()
p.add_argument("--diameter", type=int, default=20, help="cylinder diameter D in cells (of the finest level)")
p.add_argument("--refine", type=int, default=0, choices=(0, 1, 2),
               help="finer levels around the cylinder and its wake; the far field has cells 2^N larger")
p.add_argument("--velocity", type=float, default=0.1, help="inflow speed U (lattice units)")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--warmup", type=float, default=60.0, help="time stepping before Newton, D/U units")
p.add_argument("--period", type=float, default=1.0, help="flow-map time T, D/U units")
p.add_argument("--tol", type=float, default=1e-10, help="Newton tolerance, relative to ||x||")
p.add_argument("--krylov", type=int, default=60)
p.add_argument("--newton-iter", type=int, default=8)
p.add_argument("--arnoldi", type=int, default=80, help="maximum Arnoldi steps (0: skip)")
p.add_argument("--modes", type=int, default=1, help="leading modes to save (conjugates counted once)")
p.add_argument("--device", default="gpu")
p.add_argument("--tag", default="", help="suffix of the output folder name")
args = p.parse_args()

# D: cells of level 0 across the diameter; m: cells of the finest level per level-0 cell
m = 2**args.refine
if args.diameter % m:
    p.error(f"--refine {args.refine} needs a diameter that is a multiple of {m}")
D, U = args.diameter // m, args.velocity
nu = U * D / args.re
out = Path(f"cyl_re100_D{args.diameter}{args.tag or (f'_refine{args.refine}' if m > 1 else '')}")
out.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(out / "log.txt", "w"), logging.StreamHandler()])
log = logging.getLogger("cylinder")

# ---- geometry: nekecs domain, D cells per diameter ----------------------------
x0, x1, h = -14.5, 44.5, 24.5
nx, ny = round((x1 - x0) * D), round(2 * h * D)
refined = {}
if args.refine:                              # whole blocks of 16 cells; finer boxes, sizes in D
    nx, ny = -(-nx // 16) * 16, -(-ny // 16) * 16
    boxes = [((-3, -3), (20, 3)), ((-1.5, -1.5), (8, 1.5))][:args.refine]
    refined["refine"] = [(tuple(c + s * D for c, s in zip((-x0 * D, ny / 2), lo)),
                          tuple(c + s * D for c, s in zip((-x0 * D, ny / 2), hi)), level)
                         for level, (lo, hi) in enumerate(boxes, 1)]
cx, cy = -x0 * D, ny / 2                     # cylinder centre, lattice coordinates
sim = lattiflow.Solver((nx, ny), tau=3 * nu + 0.5, device=args.device, precision="double", **refined)
far = sim.add_boundary("velocity", velocity=(U, 0))
outlet = sim.add_boundary("pressure", density=1.0)
ids = np.zeros((nx, ny), np.uint8)
ids[:, 0] = ids[:, -1] = far
ids[0, :] = far
ids[-1, 1:-1] = outlet
sim.geometry = ids
body = sim.add_geometry(lattiflow.circle((cx, cy), D / 2), method="interpolated")
sim.set_uniform(1.0, (U, 0))
steps_per_unit = D / U
tau = 3 * nu + 0.5
log.info(f"{sim}  D={args.diameter} U={U} Re={args.re} nu={nu:.5f} tau={tau:.4f} "
         f"Ma={U * np.sqrt(3):.3f}, {steps_per_unit:g} steps per D/U")

# ---- initial guess: time stepping from uniform flow ---------------------------
t = time.time()
run(sim, round(args.warmup * steps_per_unit), "warm-up: ")
t_warmup = time.time() - t
log.info(f"warm-up {args.warmup:g} D/U: {t_warmup:.1f} s, {sim.num_cells} cells")

fmap = ecs.FlowMap(sim)
log.info(f"Krylov vectors on {fmap.xp.__name__}")
steps = round(args.period * steps_per_unit)
steps += 1 - steps % 2                       # odd: excludes period-2 solutions
T = steps / steps_per_unit                   # flow-map time, D/U units
x = fmap.state()
tol = args.tol * np.linalg.norm(x)
log.info(f"state size {fmap.size()}, flow map {steps} steps = {T:.4f} D/U, "
         f"tol {tol:.3e} (relative {args.tol:g})")

# ---- Newton ------------------------------------------------------------------
t = time.time()
r = ecs.newton(fmap, x, steps, tol=tol, max_iter=args.newton_iter, krylov_dim=args.krylov,
               krylov_dim_min=args.krylov)
t_newton = time.time() - t
rel = [h_ / np.linalg.norm(r.x) for h_ in r.history]
log.info(f"Newton {'converged' if r.success else 'FAILED'} in {len(rel) - 1} steps, "
         f"{t_newton:.0f} s; relative residuals {', '.join(f'{v:.2e}' for v in rel)}")
np.save(out / "state.npy", r.x)

# ---- checks that do not use Newton ---------------------------------------------
invariance = {k: float(np.linalg.norm(fmap(r.x, k * steps) - r.x) / np.linalg.norm(r.x))
              for k in (1, 2, 4, 8)}
invariance["single step"] = float(np.linalg.norm(fmap(r.x, 1) - r.x) / np.linalg.norm(r.x))
fmap.set_state(r.x)
u = sim.velocity()
drag = 2 * sim.boundary_force(body)[0][0] / (U**2 * D)
iy = int(cy * m)                             # cells iy-1, iy straddle the centreline
uc = 0.5 * (u[0, :, iy - 1] + u[0, :, iy])
vc = np.abs(u[1, :, iy - 1] + u[1, :, iy]).max() / U   # antisymmetric part of v: 0 if symmetric
xs = (np.arange(nx * m) + 0.5) / m           # cell centres, level-0 cells
behind = xs > cx + D / 2
neg = np.where(behind & (uc < 0))[0]
if neg.size:
    i = neg[-1]                              # last cell of reverse flow, then interpolate
    x_end = xs[i] + (xs[i + 1] - xs[i]) * uc[i] / (uc[i] - uc[i + 1])
    bubble = (x_end - (cx + D / 2)) / D
else:
    bubble = 0.0
log.info(f"invariance ||F^kT(x) - x|| / ||x||: {invariance}")
log.info(f"symmetry: max |v(y) + v(-y)| / U on the centreline {vc:.2e}; "
         f"recirculation length {bubble:.3f} D (nekecs 6.19 D), drag coefficient {drag:.4f}")

results = dict(D=args.diameter, U=U, Re=args.re, nx=nx, ny=ny, refine=args.refine,
               cells=sim.num_cells, state_size=fmap.size(), tau=tau, steps=steps, T=T,
               warmup_seconds=t_warmup, drag=float(drag),
               newton_success=bool(r.success), newton_relative_residuals=rel,
               newton_seconds=t_newton, invariance=invariance, symmetry=vc,
               recirculation_D=bubble)

# ---- stability: Arnoldi on DF^T ----------------------------------------------
if args.arnoldi:
    t = time.time()
    st = ecs.stability(fmap, r.x, steps, n=args.arnoldi, tol=1e-6, nconv=4,
                       nmodes=max(2, 2 * args.modes))
    lam = st.growth_rate * steps_per_unit    # per D/U
    log.info(f"Arnoldi {time.time() - t:.0f} s; leading eigenvalues (D/U units):")
    for i in range(min(len(lam), max(6, 2 * args.modes))):
        log.info(f"  {lam[i].real:+.6f} {lam[i].imag:+.6f}i   |mu| {abs(st.multiplier[i]):.6f}"
                 f"   residual {st.residual[i]:.1e}")
    log.info("nekecs: +0.127049 +- 0.740684i")
    np.save(out / "leading_mode.npy", st.modes[:, 0])
    # velocity of each mode from the solver output: (u(x + a m) - u(x)) / a;
    # one mode per conjugate pair (Im >= 0)
    keep = [i for i in range(st.modes.shape[1]) if lam[i].imag >= -1e-12][:args.modes]
    fmap.set_state(r.x)
    u0 = sim.velocity()
    fields = []
    for i in keep:
        mode = st.modes[:, i] / np.linalg.norm(st.modes[:, i])
        parts = []
        for part in (mode.real, mode.imag):
            fmap.set_state(r.x + 1e-6 * fmap.project(part))
            parts.append((sim.velocity() - u0) / 1e-6)
        fields.append(parts)
    fields = np.array(fields, dtype=np.float32)          # (mode, re/im, component, x, y)
    np.savez_compressed(out / "fields.npz", base=u0, mode_re=fields[0, 0], mode_im=fields[0, 1],
                        modes=fields, eigenvalues=lam[keep], residuals=st.residual[keep],
                        geometry=fmap._geometry, D=args.diameter, U=U, cx=cx * m, cy=cy * m,
                        eigenvalue=lam[0])
    results.update(eigenvalues=[[float(l.real), float(l.imag)] for l in lam[:20]],
                   ritz_residuals=[float(v) for v in st.residual[:20]],
                   odd_even_dropped=st.odd_even, closed_domain=fmap.closed,
                   arnoldi_seconds=time.time() - t)

(out / "results.json").write_text(json.dumps(results, indent=1))
log.info(f"wrote {out}")
