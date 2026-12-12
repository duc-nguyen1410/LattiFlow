"""Laplace law for a static 2D droplet: dp = sigma / R.
Usage: python laplace.py [rho_heavy] [device] [steps]
Writes laplace_<ratio>.csv: R, dp, sigma/R, rel. error, max |u| (spurious current)."""
import sys
import time
import numpy as np
import lattiflow as lf

rho_h = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
dev = sys.argv[2] if len(sys.argv) > 2 else "auto"
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
coll = sys.argv[4] if len(sys.argv) > 4 else "bgk"
n, W, sigma, M, nu = 128, 4.0, 1e-3, 0.02, 0.1
rows = []
for R in (12, 16, 20, 24, 32):
    sim = lf.Solver((n, n), device=dev, collision=coll, precision="double")
    sim.add_phase_field(1.0, rho_h, nu, nu, sigma, W, M)
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    r = np.hypot(x - n / 2, y - n / 2)
    sim.set_phase(0.5 - 0.5 * np.tanh(2 * (r - R) / W))  # heavy droplet
    phi0 = sim.phase().sum()
    t = time.time()
    sim.run(steps)
    p, u, phi = sim.pressure(), sim.velocity(), sim.phase()
    if not np.isfinite(p).all():
        print(f"R={R}: unstable"); rows.append((R, np.nan, sigma / R, np.nan, np.nan)); continue
    dp = p[r < R - 2 * W].mean() - p[r > R + 2 * W].mean()
    umax = np.hypot(u[0], u[1]).max()
    err = (dp - sigma / R) / (sigma / R)
    rows.append((R, dp, sigma / R, err, umax))
    print(f"R={R:3d} dp={dp:.4e} sigma/R={sigma/R:.4e} err={100*err:+.2f}% "
          f"|u|max={umax:.2e} phi-mass drift={phi.sum()/phi0-1:.1e} ({time.time()-t:.1f}s)")
np.savetxt(f"laplace_{int(rho_h)}_{coll}.csv", rows, delimiter=",",
           header="R,dp,sigma_over_R,rel_error,umax", comments="")
