"""Validation of periodic orbits in lattiflow.ecs against nekecs: the vortex
shedding behind a cylinder at Re = 100 (same domain as ecs_cylinder.py).

nekecs (Nektar++, README): period T = 5.98417083 D/U (St = 0.167108), Floquet
multipliers 1 (shift along the orbit), 0.649, 0.579 +- 0.146i.

1. Time stepping from uniform flow with a small asymmetric kick until the
   shedding saturates; period estimated from the upward zero crossings of v
   at a probe 3 D behind the cylinder.
2. Newton for the orbit and its period (ecs.newton, search_period=True).
3. Floquet multipliers by Arnoldi on DF^T.

Run (GPU, CuPy recommended; about 30 min for D = 20):
    python examples/ecs_cylinder_orbit.py --diameter 20 --velocity 0.1
Writes cyl_orbit_D<D>/: log.txt, results.json, state.npy.
Floquet multipliers again from a saved orbit (more Arnoldi steps):
    python examples/ecs_cylinder_orbit.py --state cyl_orbit_D20 --arnoldi 120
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
p.add_argument("--diameter", type=int, default=20, help="cylinder diameter D in cells")
p.add_argument("--velocity", type=float, default=0.1, help="inflow speed U (lattice units)")
p.add_argument("--re", type=float, default=100.0)
p.add_argument("--warmup", type=float, default=150.0, help="time stepping before the probe, D/U")
p.add_argument("--probe-periods", type=int, default=6, help="shedding periods for the estimate")
p.add_argument("--tol", type=float, default=1e-9, help="Newton tolerance, relative to ||x||")
p.add_argument("--krylov", type=int, default=60)
p.add_argument("--newton-iter", type=int, default=8)
p.add_argument("--arnoldi", type=int, default=40, help="maximum Arnoldi steps (0: skip)")
p.add_argument("--device", default="gpu")
p.add_argument("--state", help="results folder of an earlier run: skip steps 1-2, Floquet only")
args = p.parse_args()

D, U = args.diameter, args.velocity
nu = U * D / args.re
out = Path(f"cyl_orbit_D{D}")
out.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(out / "log.txt", "w"), logging.StreamHandler()])
log = logging.getLogger("orbit")

# ---- geometry: nekecs domain, D cells per diameter (as ecs_cylinder.py) -------
x0, x1, h = -14.5, 44.5, 24.5
nx, ny = round((x1 - x0) * D), round(2 * h * D)
cx, cy = -x0 * D, h * D
sim = lattiflow.Solver((nx, ny), tau=3 * nu + 0.5, device=args.device, precision="double")
far = sim.add_boundary("velocity", velocity=(U, 0))
outlet = sim.add_boundary("pressure", density=1.0)
ids = np.zeros((nx, ny), np.uint8)
ids[:, 0] = ids[:, -1] = far
ids[0, :] = far
ids[-1, 1:-1] = outlet
sim.geometry = ids
sim.add_geometry(lattiflow.circle((cx, cy), D / 2), method="interpolated")
u = np.zeros((2, nx, ny))
u[0] = U
xs, ys = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")
u[1] = 0.05 * U * np.exp(-((xs - cx - 2 * D) ** 2 + (ys - cy - 0.5 * D) ** 2) / D ** 2)  # kick
sim.set_fields(1.0, u)
steps_per_unit = D / U
log.info(f"{sim}  D={D} U={U} Re={args.re} tau={sim.tau:.4f}, {steps_per_unit:g} steps per D/U")

if args.state:  # Floquet multipliers of an orbit found earlier
    prev = json.loads((Path(args.state) / "results.json").read_text())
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
run(sim, round(args.warmup * steps_per_unit), "warm-up: ")
px, py = int(cx + 3 * D), int(cy)
every = 4
signal = []
for _ in range(round(args.probe_periods * 6.0 * steps_per_unit / every)):
    sim.run(every)
    signal.append(sim.velocity()[1, px, py])
signal = np.array(signal)
up = np.nonzero((signal[:-1] < 0) & (signal[1:] >= 0))[0]
crossings = (up + signal[up] / (signal[up] - signal[up + 1])) * every   # in steps
if not np.isfinite(signal).all() or len(crossings) < 3:
    raise SystemExit("no periodic shedding at the probe (time stepping unstable if tau is close "
                     "to 1/2: use a larger --diameter or a lower --re)")
period0 = float(np.mean(np.diff(crossings)))
log.info(f"time stepping {time.time() - t:.0f} s; probe v amplitude {np.ptp(signal) / 2 / U:.3f} U, "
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
results = {"D": D, "U": U, "tau": sim.tau, "period_guess_steps": period0,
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
