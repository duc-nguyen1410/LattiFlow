"""How large a density ratio runs stably? (guide §6.6)

    python ratio_limit.py [device]          (about 4 min on a laptop GPU)

A drop of radius R = 20 (W = 4, sigma = 1e-3, M = 0.02) in a periodic 128^2
box, density ratio rho_H / rho_L = 1 ... 1e5, nu = 0.1, 0.03 and 0.01 in both
fluids (BGK; and MRT at nu = 0.01), two tests:
  static     the drop at rest, 20 000 steps (Laplace law, spurious currents);
  moving     the whole box moves at U = 0.02 along the diagonal (g set to the
             equilibrium with that velocity through set_populations), so the
             drop crosses the box once in 128 / 0.02 = 6400 steps; after
             exactly one crossing it should be back where it started.
Reported: stable or not (no NaN, and |u - U| below 0.01 everywhere at the
end), the Laplace error, max |u - U|, and the L1 change of phi after one
crossing (shape error). Writes ratio_limit.csv.
"""
import sys

import numpy as np

import lattiflow as lf

dev = sys.argv[1] if len(sys.argv) > 1 else "auto"
n, R, W, sigma, M = 128, 20.0, 4.0, 1e-3, 0.02
x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
r = np.hypot(x - n / 2, y - n / 2)
phi0 = 0.5 - 0.5 * np.tanh(2 * (r - R) / W)
c = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)], float)
w = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
rows = []
for nu, coll in ((0.1, "bgk"), (0.03, "bgk"), (0.01, "bgk"), (0.01, "mrt")):
    for ratio in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5):
        # static
        sim = lf.Solver((n, n), device=dev, precision="double", collision=coll)
        sim.add_phase_field(1.0, ratio, nu, nu, sigma, W, M)
        sim.set_phase(phi0)
        sim.run(20000)
        p, u = sim.pressure(), sim.velocity()
        ok_s = bool(np.isfinite(p).all() and np.hypot(*u).max() < 0.01)
        err = (p[r < R - 2 * W].mean() - p[r > R + 2 * W].mean()) * R / sigma - 1 if ok_s else np.nan
        us = np.hypot(*u).max() if ok_s else np.nan
        # moving: g_i = w_i [p* + 3 c.U + 4.5 (c.U)^2 - 1.5 U^2], p* = 0
        U = np.array([0.02, 0.02])
        sim.set_phase(phi0)
        cu = c @ U
        g = np.broadcast_to(w * (3 * cu + 4.5 * cu ** 2 - 1.5 * U @ U), (n, n, 9))
        sim.set_populations(np.ascontiguousarray(g))
        sim.run(int(round(n / U[0])))
        phi, u = sim.phase(), sim.velocity()
        ok_m = bool(np.isfinite(phi).all() and np.hypot(u[0] - U[0], u[1] - U[1]).max() < 0.01)
        shape_err = np.abs(phi - phi0).sum() / phi0.sum() if ok_m else np.nan
        um = np.hypot(u[0] - U[0], u[1] - U[1]).max() if ok_m else np.nan
        rows.append((nu, coll == "mrt", ratio, ok_s, err, us, ok_m, shape_err, um))
        print(f"nu {nu:<5g} {coll} ratio {ratio:8g}: static {'ok' if ok_s else 'UNSTABLE'} "
              f"(Laplace {100 * err:+.1f} %, |u|max {us:.1e});  moving {'ok' if ok_m else 'UNSTABLE'} "
              f"(shape change {shape_err:.3f}, max|u - U| {um:.1e})")
np.savetxt("ratio_limit.csv", np.array(rows, float), delimiter=",", fmt="%.6g",
           header="nu,mrt,ratio,static_stable,laplace_rel_err,static_umax,moving_stable,shape_change_L1,moving_max_du",
           comments="")
