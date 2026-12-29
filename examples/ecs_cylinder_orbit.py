"""Validation of periodic orbits in lattiflow.ecs against nekecs: the vortex
shedding behind a cylinder at Re = 100 (same domain as ecs_cylinder.py).

nekecs (Nektar++, README): period T = 5.98417083 D/U (St = 0.167108), Floquet
multipliers 1 (shift along the orbit), 0.649, 0.579 +- 0.146i.

1. Time stepping from uniform flow with a small asymmetric kick until the
   shedding saturates; period estimated from the upward zero crossings of v
   at a probe 3 D behind the cylinder.
2. Newton for the orbit and its period (ecs.newton, search_period=True).
3. Floquet multipliers by Arnoldi on DF^T.

The flow is set up with lattiflow.Simulation in the units of ecs_cylinder.py:
lengths in D, velocities in the inflow speed U, times in D / U, viscosity 1 / Re.

Run (GPU, CuPy recommended; about 30 min for D = 20):
    python examples/ecs_cylinder_orbit.py --diameter 20 --velocity 0.1
    python examples/ecs_cylinder_orbit.py --diameter 20 --refine 1 --outlet pressure_extrapolated
                                              # fine cells only near the wake; level 0 then has tau = 0.53,
                                              # too close to 1/2 for the plain pressure outlet
Writes cyl_orbit_D<D>/ (with --refine: cyl_orbit_D<D>_refine<levels>/): log.txt, results.json, state.npy.
Floquet multipliers again from a saved orbit (more Arnoldi steps):
    python examples/ecs_cylinder_orbit.py --state cyl_orbit_D20 --arnoldi 120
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
               help="levels of refinement around the cylinder and the wake (boxes of ecs_cylinder.py)")
p.add_argument("--velocity", type=float, default=0.1,
               help="inflow speed U in cells per time step (level 0; sets the time step)")
p.add_argument("--outlet", default="pressure", choices=("pressure", "pressure_extrapolated"),
               help="kind of the outlet; pressure_extrapolated stays stable when tau is close to 1/2")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--warmup", type=float, default=150.0, help="time stepping before the probe, D/U")
p.add_argument("--probe-periods", type=int, default=6, help="shedding periods for the estimate")
p.add_argument("--tol", type=float, default=1e-9, help="Newton tolerance, relative to ||x||")
p.add_argument("--krylov", type=int, default=60)
p.add_argument("--newton-iter", type=int, default=8)
p.add_argument("--arnoldi", type=int, default=40, help="maximum Arnoldi steps (0: skip)")
p.add_argument("--device", default="auto")
p.add_argument("--state", help="results folder of an earlier run: skip steps 1-2, Floquet only")
args = p.parse_args()

# cells: of level 0 across the diameter; m: cells of the finest level per level-0 cell
m = 2**args.refine
if args.diameter % m:
    p.error(f"--refine {args.refine} needs a diameter that is a multiple of {m}")
cells, U = args.diameter // m, args.velocity
out = Path(f"cyl_orbit_D{args.diameter}{f'_refine{args.refine}' if m > 1 else ''}")
out.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(out / "log.txt", "a"), logging.StreamHandler()])
log = logging.getLogger("orbit")

# ---- geometry: nekecs domain, lengths in D, velocities in U (as ecs_cylinder.py)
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
sim.set_boundary("x+", args.outlet, pressure=0.0)
sim.add_geometry(lf.circle((0.0, 0.0), 0.5), method="interpolated")
kick = lambda x, y: 0.05 * np.exp(-((x - 2) ** 2 + (y - 0.5) ** 2))      # starts the shedding
sim.set_velocity(lambda x, y: (np.ones_like(x), kick(x, y)))
steps_per_unit = 1 / sim.units.dt
log.info(f"{sim}\n  D={args.diameter} U={U} Re={args.re}, {steps_per_unit:g} steps per D/U")

if args.state:  # Floquet multipliers of an orbit found earlier
    prev = json.loads((Path(args.state) / "results.json").read_text())
    # the orbit must be one of this simulation; tau holds --re. No outlet: a file from before 0.4.0
    outlet = prev.get("outlet", "pressure")
    if (prev["U"], outlet) != (U, args.outlet) or abs(prev["tau"] - sim.units.tau) > 1e-9:
        raise SystemExit(f"{args.state} is an orbit of another simulation: velocity {prev['U']:g}, outlet {outlet}, "
                         f"tau {prev['tau']:.6g} there; {U:g}, {args.outlet}, {sim.units.tau:.6g} here. Give the "
                         "--velocity, --outlet, --re, --diameter and --refine of that run")
    fmap = ecs.FlowMap(sim)
    x, period = np.load(Path(args.state) / "state.npy"), prev["period_steps"]
    log.info(f"orbit from {args.state}: T = {period:.6f} steps")
    st = ecs.stability(fmap, x, period, n=args.arnoldi, tol=1e-6, nconv=4, nmodes=8)
    frac = ecs.density_fraction(fmap, x, st.modes)  # ~0.5: acoustic LB mode, ~0: vortical
    for mu, res, fr in zip(st.multiplier[:8], st.residual[:8], frac):
        log.info(f"  {mu.real:+.6f} {mu.imag:+.6f}i   |mu| {abs(mu):.6f}   residual {res:.1e}   "
                 f"density share {fr:.3f}")
    prev.update(multipliers=[[float(m.real), float(m.imag)] for m in st.multiplier[:8]],
                residuals=[float(v) for v in st.residual[:8]], arnoldi_steps=args.arnoldi,
                density_share=[float(v) for v in frac])
    (out / "results.json").write_text(json.dumps(prev, indent=1))
    raise SystemExit

# ---- 1. shedding by time stepping, period from a probe ------------------------
t = time.time()
runner.Runner(sim, stop_time=args.warmup).run()               # prints the progress lines
xs, ys = sim.coordinates()                   # cell centres (of the finest level)
px, py = np.searchsorted(xs, 3.0), len(ys) // 2               # the probe
every = 4
samples = round(args.probe_periods * 6.0 * steps_per_unit / every)
signal = sim.run_probes(samples * every * sim.units.dt, [(xs[px], ys[py])],
                        every=every * sim.units.dt)["velocity"][:, 1, 0]
up = np.nonzero((signal[:-1] < 0) & (signal[1:] >= 0))[0]
crossings = (up + signal[up] / (signal[up] - signal[up + 1])) * every   # in steps
if not np.isfinite(signal).all() or len(crossings) < 3:
    raise SystemExit("no periodic shedding at the probe (time stepping unstable if tau is close "
                     "to 1/2: use a larger --diameter or a lower --re)")
period0 = float(np.mean(np.diff(crossings)))
log.info(f"time stepping {time.time() - t:.0f} s; probe v amplitude {np.ptp(signal) / 2:.3f} U, "
         f"{len(crossings) - 1} periods, T = {period0:.3f} steps = {period0 / steps_per_unit:.5f} D/U "
         f"(spread {np.ptp(np.diff(crossings)):.2f} steps)")

# ---- 2. Newton for the orbit and its period -----------------------------------
fmap = ecs.FlowMap(sim)
x = fmap.state()
tol = args.tol * np.linalg.norm(x)
t = time.time()
r = ecs.newton(fmap, x, period0, tol=tol, max_iter=args.newton_iter, krylov_dim=args.krylov,
               krylov_dim_min=args.krylov, search_period=True)
rel = [v / np.linalg.norm(r.x) for v in r.history]
T = r.period / steps_per_unit
log.info(f"Newton {'converged' if r.success else 'FAILED'} in {len(rel) - 1} steps, "
         f"{time.time() - t:.0f} s; relative residuals {', '.join(f'{v:.2e}' for v in rel)}")
log.info(f"period {r.period:.6f} steps = {T:.8f} D/U, St = {1 / T:.6f} "
         f"(nekecs 5.98417083, 0.167108)")
np.save(out / "state.npy", r.x)
closure = float(np.linalg.norm(fmap(r.x, 2 * r.period) - r.x) / np.linalg.norm(r.x))
log.info(f"closure after 2 periods ||F^2T(x) - x|| / ||x|| = {closure:.2e}")
results = {"D": args.diameter, "refine": args.refine, "outlet": args.outlet, "U": U, "tau": sim.units.tau,
           "period_guess_steps": period0,
           "newton_relative_residuals": rel, "period_steps": r.period, "period_DU": T,
           "strouhal": 1 / T, "closure_2T": closure,
           "nekecs": {"period_DU": 5.98417083, "strouhal": 0.167108,
                      "multipliers": [1.0, 0.649, "0.579 +- 0.146i"]}}

# ---- 3. Floquet multipliers ---------------------------------------------------
if args.arnoldi:
    t = time.time()
    st = ecs.stability(fmap, r.x, r.period, n=args.arnoldi, tol=1e-6, nconv=4, nmodes=8)
    log.info(f"Arnoldi {time.time() - t:.0f} s; leading Floquet multipliers:")
    frac = ecs.density_fraction(fmap, r.x, st.modes)  # ~0.5: acoustic LB mode, ~0: vortical
    for mu, res, fr in zip(st.multiplier[:8], st.residual[:8], frac):
        log.info(f"  {mu.real:+.6f} {mu.imag:+.6f}i   |mu| {abs(mu):.6f}   residual {res:.1e}   "
                 f"density share {fr:.3f}")
    results.update(multipliers=[[float(m.real), float(m.imag)] for m in st.multiplier[:8]],
                   residuals=[float(v) for v in st.residual[:8]], odd_even_dropped=st.odd_even,
                   density_share=[float(v) for v in frac])
(out / "results.json").write_text(json.dumps(results, indent=1))
