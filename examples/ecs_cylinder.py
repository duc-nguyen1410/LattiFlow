"""Validation of lattiflow.ecs against nekecs: the unstable steady wake of a
cylinder at Re = 100 and its leading eigenvalue.

nekecs (Nektar++, README / DESIGN.md): domain x in [-14.5, 44.5] D,
|y| <= 24.5 D, u = (1, 0) on the inlet and the lateral far field, p = 0 at
the outlet. Steady wake: recirculation 6.19 D; leading eigenvalue
lambda = 0.127049 +- 0.740684 i (D/U time units).

The flow is set up with lattiflow.Simulation: lengths in D, velocities in the
inflow speed U and times in D / U, so the viscosity is 1 / Re. lattiflow.ecs
takes the simulation and counts in time steps.

    python examples/ecs_cylinder.py                 # 20 cells across the diameter
    python examples/ecs_cylinder.py --diameter 16 --velocity 0.05
    python examples/ecs_cylinder.py --diameter 32 --refine 1     # fine cells only near the wake
Writes cyl_re<Re>_D<D>/ (cyl_re100_D20/): log.txt, results.json, state.npy, fields.npz.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

import lattiflow as lf
from lattiflow import ecs, runner

p = argparse.ArgumentParser()
p.add_argument("--diameter", type=int, default=20, help="cylinder diameter D in cells (of the finest level)")
p.add_argument("--refine", type=int, default=0, choices=(0, 1, 2),
               help="finer levels around the cylinder and its wake; the far field has cells 2^N larger")
p.add_argument("--velocity", type=float, default=0.1,
               help="inflow speed U in cells per time step (sets the time step)")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--warmup", type=float, default=60.0, help="time stepping before Newton, D/U units")
p.add_argument("--period", type=float, default=1.0, help="flow-map time T, D/U units")
p.add_argument("--tol", type=float, default=1e-10, help="Newton tolerance, relative to ||x||")
p.add_argument("--krylov", type=int, default=60)
p.add_argument("--newton-iter", type=int, default=8)
p.add_argument("--arnoldi", type=int, default=80, help="maximum Arnoldi steps (0: skip)")
p.add_argument("--modes", type=int, default=1, help="leading modes to save (conjugates counted once)")
p.add_argument("--device", default="auto")
p.add_argument("--tag", default="", help="suffix of the output folder name")
args = p.parse_args()

# cells: of level 0 across the diameter; m: cells of the finest level per level-0 cell
m = 2**args.refine
if args.diameter % m:
    p.error(f"--refine {args.refine} needs a diameter that is a multiple of {m}")
cells, U = args.diameter // m, args.velocity
out = Path(f"cyl_re{args.re:g}_D{args.diameter}{args.tag or (f'_refine{args.refine}' if m > 1 else '')}")
out.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(out / "log.txt", "w"), logging.StreamHandler()])
log = logging.getLogger("cylinder")

# ---- geometry: nekecs domain, lengths in D, velocities in U --------------------
h = 1 / cells                                # cell size (of level 0)
nx, ny = 59 * cells, 49 * cells              # the outermost cells hold the boundaries
refined = {}
if args.refine:                              # whole blocks of 16 cells; finer boxes
    nx, ny = -(-nx // 16) * 16, -(-ny // 16) * 16
    refined["refine"] = [((-3, -3), (20, 3), 1), ((-1.5, -1.5), (8, 1.5), 2)][:args.refine]
sim = lf.Simulation(
    x=(-14.5 + h, -14.5 + (nx - 1) * h),     # the fluid, without the boundary cells;
    y=((1 - ny / 2) * h, (ny / 2 - 1) * h),  # the cylinder centre is the origin
    ref_length=1.0, cells=cells,             # reference length: the diameter
    ref_velocity=1.0, lattice_velocity=U,    # reference velocity: the inflow speed
    viscosity=1 / args.re, density=1.0,
    periodic=(False, False), device=args.device, **refined)
for face in ("x-", "y-", "y+"):              # inlet and far field
    sim.set_boundary(face, "velocity", velocity=(1.0, 0.0))
sim.set_boundary("x+", "pressure", pressure=0.0)              # outlet
body = sim.add_geometry(lf.circle((0.0, 0.0), 0.5), method="interpolated")
sim.set_velocity((1.0, 0.0))
steps_per_unit = 1 / sim.units.dt
log.info(f"{sim}\n  D={args.diameter} U={U} Re={args.re}, {steps_per_unit:g} steps per D/U")

# ---- initial guess: time stepping from uniform flow ---------------------------
t = time.time()
runner.Runner(sim, stop_time=args.warmup).run()               # prints the progress lines
t_warmup = time.time() - t
log.info(f"warm-up {args.warmup:g} D/U: {t_warmup:.1f} s, {sim.num_cells} cells")

fmap = ecs.FlowMap(sim)
log.info(f"Krylov vectors on {fmap.xp.__name__}")
steps = sim.units.steps(args.period)
steps += 1 - steps % 2                       # odd: excludes period-2 solutions
T = steps * sim.units.dt                     # flow-map time, D/U units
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
drag = 2 * sim.force(body)[0]                # force / (rho U^2 D / 2)
xs, ys = sim.coordinates()                   # cell centres (of the finest level)
iy = len(ys) // 2                            # cells iy-1, iy straddle the centreline
uc = 0.5 * (u[0, :, iy - 1] + u[0, :, iy])
vc = np.abs(u[1, :, iy - 1] + u[1, :, iy]).max()       # antisymmetric part of v: 0 if symmetric
neg = np.where((xs > 0.5) & (uc < 0))[0]
if neg.size:
    i = neg[-1]                              # last cell of reverse flow, then interpolate
    x_end = xs[i] + (xs[i + 1] - xs[i]) * uc[i] / (uc[i] - uc[i + 1])
    bubble = x_end - 0.5
else:
    bubble = 0.0
nekecs = args.re == 100                      # its values are for this Reynolds number
log.info(f"invariance ||F^kT(x) - x|| / ||x||: {invariance}")
log.info(f"symmetry: max |v(y) + v(-y)| / U on the centreline {vc:.2e}; "
         f"recirculation length {bubble:.3f} D{' (nekecs 6.19 D)' if nekecs else ''}, drag coefficient {drag:.4f}")

results = dict(D=args.diameter, U=U, Re=args.re, nx=nx, ny=ny, refine=args.refine,
               cells=sim.num_cells, state_size=fmap.size(), tau=sim.units.tau, steps=steps, T=T,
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
    if nekecs:
        log.info("nekecs: +0.127049 +- 0.740684i")
    np.save(out / "leading_mode.npy", st.modes[:, 0])
    # velocity of each mode from the solver output: (u(x + a m) - u(x)) / a;
    # one mode per conjugate pair (Im >= 0). In lattice units on the whole grid, as
    # ecs_cylinder_mode.py and ecs_cylinder_modes.py read it.
    solver = sim.solver
    keep = [i for i in range(st.modes.shape[1]) if lam[i].imag >= -1e-12][:args.modes]
    fmap.set_state(r.x)
    u0 = solver.velocity()
    fields = []
    for i in keep:
        mode = st.modes[:, i] / np.linalg.norm(st.modes[:, i])
        parts = []
        for part in (mode.real, mode.imag):
            fmap.set_state(r.x + 1e-6 * fmap.project(part))
            parts.append((solver.velocity() - u0) / 1e-6)
        fields.append(parts)
    fields = np.array(fields, dtype=np.float32)          # (mode, re/im, component, x, y)
    np.savez_compressed(out / "fields.npz", base=u0, mode_re=fields[0, 0], mode_im=fields[0, 1],
                        modes=fields, eigenvalues=lam[keep], residuals=st.residual[keep],
                        geometry=fmap._geometry, D=args.diameter, U=U,
                        cx=14.5 * args.diameter - 0.5, cy=ny / 2 * m - 0.5,   # the origin, counted from the centre of cell 0
                        eigenvalue=lam[0])
    results.update(eigenvalues=[[float(l.real), float(l.imag)] for l in lam[:20]],
                   ritz_residuals=[float(v) for v in st.residual[:20]],
                   odd_even_dropped=st.odd_even, closed_domain=fmap.closed,
                   arnoldi_seconds=time.time() - t)

(out / "results.json").write_text(json.dumps(results, indent=1))
log.info(f"wrote {out}")
