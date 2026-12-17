"""Check of the ECS layer (lattiflow.ecs) on 2D Rayleigh-Benard convection,
Pr = 1, walls at y = 0, H (fixed T 1 and 0), periodic in x with length
L = 2H (wavenumber pi, close to k_c = 3.117; Ra_c(pi) ~ 1708).

1. Onset: Newton converges the conduction state, Arnoldi gives the leading
   growth rate at several Ra; its zero is Ra_c (expect ~1708, and growth
   rates in pairs: cos/sin modes, x-wavenumber 1).
2. Roll at Ra = 2500: Newton from an early DNS snapshot vs a long DNS of the
   same box (state difference, Nu), and Arnoldi on the roll (leading growth
   rate ~0: the neutral translation mode).

Run: python examples/ecs_rbc_validation.py [--H 16]
Writes rbc_onset_H{H}/log.txt and results.json.
"""
import argparse
import json
import logging
import pathlib
import time

import numpy as np

import lattiflow as lf
from progress import run
from lattiflow import ecs

p = argparse.ArgumentParser()
p.add_argument("--H", type=int, default=16)
p.add_argument("--tau", type=float, default=0.8)
p.add_argument("--ras", type=float, nargs="+", default=[1500, 1650, 1750, 1900])
p.add_argument("--ra-roll", type=float, default=2500)
p.add_argument("--device", default="auto")
args = p.parse_args()

H, nx, ny = args.H, 2 * args.H, args.H + 2
out = pathlib.Path(f"rbc_onset_H{H}")
out.mkdir(exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(message)s",
                    handlers=[logging.FileHandler(out / "log.txt", "w"), logging.StreamHandler()])
log = logging.getLogger("rbc")
logging.getLogger("lattiflow.ecs").setLevel(logging.WARNING)


def box(ra, seed=3):
    s = lf.Solver((nx, ny), tau=args.tau, device=args.device, precision="double")
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((nx, ny), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)  # Pr = 1
    s.gravity = (0.0, -ra * s.viscosity ** 2 / H ** 3)
    rng = np.random.default_rng(seed)
    s.set_scalar(np.linspace(1, 0, ny)[None, :] + 0.02 * rng.standard_normal((nx, ny)))
    return s


def nusselt(s):
    v, T = s.velocity()[1][:, 1:-1], s.scalar()[:, 1:-1]
    return 1 + np.mean(v * T) * H / s.viscosity  # kappa = nu, Delta T = 1


s = box(args.ras[0])
kappa = s.viscosity
t_diff = H * H / kappa                     # diffusive time in steps
steps = int(0.2 * t_diff) | 1              # odd (odd-even LB modes)
log.info(f"H = {H}, box {nx} x {ny}, tau {args.tau}, kappa = nu = {kappa:.4f}, "
         f"diffusive time {t_diff:.0f} steps, flow map {steps} steps")
res = {"H": H, "tau": args.tau, "steps": steps, "onset": []}

# 1. onset
x = None
for ra in args.ras:
    s = box(ra)
    run(s, steps, f"Ra {ra:g}: ")
    fmap = ecs.FlowMap(s)
    x0 = fmap.state() if x is None else x
    t = time.time()
    r = ecs.newton(fmap, x0, steps, tol=1e-11 * np.linalg.norm(x0), krylov_dim=40)
    x = r.x
    fmap.set_state(x)
    u_max = np.abs(s.velocity()).max()
    st = ecs.stability(fmap, x, steps, n=60, tol=1e-6, nconv=6, nmodes=6)
    n_odd = st.odd_even  # lattice odd-even modes, dropped by ecs.stability
    g, rp = st.growth_rate[:4] * t_diff, st.residual
    C = st.modes[fmap.n_flow:, 0].reshape(-1, 5).sum(1).reshape(nx, H)
    k = int(np.argmax(np.abs(np.fft.rfft(C.real, axis=0)).sum(1)[1:]) + 1)
    log.info(f"Ra {ra:6.0f}: Newton {len(r.history) - 1} its, residual {r.residual:.1e}, "
             f"max|u| {u_max:.1e}; growth rates (kappa/H^2) {np.round(g, 4)}, "
             f"Ritz residual {rp[0]:.1e}, odd-even modes dropped {n_odd}, mode x-wavenumber index {k}  "
             f"({time.time() - t:.1f} s)")
    res["onset"].append({"ra": ra, "newton_its": len(r.history) - 1, "residual": r.residual,
                         "max_u": float(u_max), "growth": [complex(v).real for v in g],
                         "growth_imag": [complex(v).imag for v in g], "k_index": k,
                         "neutral_odd_even": n_odd})

ra_, g0 = np.array([o["ra"] for o in res["onset"]]), np.array([o["growth"][0] for o in res["onset"]])
i = int(np.argmax(g0 > 0))
ra_c = ra_[i - 1] - g0[i - 1] * (ra_[i] - ra_[i - 1]) / (g0[i] - g0[i - 1]) if i > 0 else float("nan")
res["ra_c"] = float(ra_c)
log.info(f"Ra_c (linear interpolation of the leading growth rate) = {ra_c:.1f}  "
         f"(exact for k = pi: ~1708, unverified literature value from memory)")

# 2. roll
ra = args.ra_roll
s = box(ra)
run(s, int(30 * t_diff), "time stepping: ")
fmap = ecs.FlowMap(s)
x_a, nu_a, T_a = fmap.state(), nusselt(s), s.scalar()
s.run(1)
x_dns = 0.5 * (x_a + fmap.state())  # 2-step mean removes the odd-even part
nu_dns, T_dns = 0.5 * (nu_a + nusselt(s)), 0.5 * (T_a + s.scalar())
dns_res = np.linalg.norm(fmap(x_dns, steps) - x_dns) / np.linalg.norm(x_dns)
s2 = box(ra)
run(s2, int(1.5 * t_diff), "time stepping: ")
fmap2 = ecs.FlowMap(s2)
x0 = fmap2.state()
t = time.time()
r = ecs.newton(fmap2, x0, steps, tol=1e-11 * np.linalg.norm(x0), krylov_dim=40, max_iter=20)
fmap2.set_state(r.x)
nu_n = nusselt(s2)
# the roll can sit at any x-phase: compare after the best periodic shift
best = min(range(nx), key=lambda sh: np.linalg.norm(np.roll(s2.scalar(), sh, 0) - T_dns))
dT = np.abs(np.roll(s2.scalar(), best, 0) - T_dns).max()
st = ecs.stability(fmap2, r.x, steps, n=60, tol=1e-6, nconv=6, nmodes=1)
g, rp = st.growth_rate[:4] * t_diff, st.residual
log.info(f"Roll Ra {ra:.0f}: Newton from DNS at 1.5 diffusive times: {r.success}, "
         f"{len(r.history) - 1} its, relative residuals {[f'{h:.1e}' for h in r.history]} "
         f"({time.time() - t:.1f} s)")
log.info(f"  Nu Newton {nu_n:.6f}, Nu DNS (30 diffusive times, 2-step mean) {nu_dns:.6f}; its relative "
         f"||F(x) - x|| {dns_res:.1e}; max |T_newton - T_dns| after shift {best}: {dT:.1e}")
log.info(f"  roll growth rates (kappa/H^2) {np.round(g, 5)}, Ritz residual {rp[:2]}")
res["roll"] = {"ra": ra, "success": bool(r.success), "history": list(map(float, r.history)),
               "nu_newton": float(nu_n), "nu_dns": float(nu_dns), "dns_residual": float(dns_res),
               "max_dT": float(dT), "growth": [complex(v).real for v in g]}
(out / "results.json").write_text(json.dumps(res, indent=1))
