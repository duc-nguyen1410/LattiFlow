"""Laplace law and spurious currents of a static drop (guide §6.2).

    python laplace_law.py [device]          (about 10 min on a laptop GPU; the 3D cases take most of it)

A heavy drop (phi = 1) of radius R at rest in the light fluid, periodic box,
no gravity, sigma = 1e-3, M = 0.02, nu = 0.1 in both fluids. After the run
the pressure jump is
    dp = mean p (r < R - 2W) - mean p (r > R + 2W),
compared with sigma / R (2D) and 2 sigma / R (3D). R_eff is the radius of
the drop's phase volume: sum phi = pi R^2 (2D), (4/3) pi R^3 (3D).
Cases: 2D (128^2, 20 000 steps) at W = 4, density ratio 1 and 1000;
2D at W = 8 (256^2, 40 000 steps, ratio 1); 3D D3Q19 (64^3, 10 000 steps), W = 4,
ratio 1 and 1000. The pressure starts at (d - 1) sigma / R * phi, close to
the answer: a start from p = 0 launches sound waves that the viscosity
damps only on a time of order (n / 2 pi)^2 / nu (guide §6.2). "change" is
how much dp moved over the last quarter of the run (a convergence check).
Writes laplace_law.csv and laplace_law.png.
"""
import sys
import time

import numpy as np

import lattiflow as lf

dev = sys.argv[1] if len(sys.argv) > 1 else "auto"
sigma, M, nu = 1e-3, 0.02, 0.1
cases = [(2, 128, 4.0, 1.0, (12, 16, 20, 24, 32), 20000),
         (2, 128, 4.0, 1000.0, (12, 16, 20, 24, 32), 20000),
         (2, 256, 8.0, 1.0, (32, 48, 64), 40000),
         (3, 64, 4.0, 1.0, (10, 14, 18), 10000),
         (3, 64, 4.0, 1000.0, (10, 14, 18), 10000)]
rows = []
for D, n, W, ratio, radii, steps in cases:
    for R in radii:
        shape = (n,) * D
        sim = lf.Solver(shape, device=dev, precision="double")
        sim.add_phase_field(1.0, ratio, nu, nu, sigma, W, M)
        X = np.meshgrid(*[np.arange(n) + 0.5] * D, indexing="ij")
        r = np.sqrt(sum((x - n / 2) ** 2 for x in X))
        phi0 = 0.5 - 0.5 * np.tanh(2 * (r - R) / W)
        sim.set_phase(phi0, (D - 1) * sigma / R * phi0)   # start near the Laplace pressure
        m0, t0 = sim.phase().sum(), time.time()
        sim.run(3 * steps // 4)
        p = sim.pressure()
        dp34 = p[r < R - 2 * W].mean() - p[r > R + 2 * W].mean()
        sim.run(steps - 3 * steps // 4)
        p, u, phi = sim.pressure(), sim.velocity(), sim.phase()
        if not np.isfinite(p).all():
            print(f"{D}D ratio {ratio:g} W {W:g} R {R}: unstable")
            continue
        dp = p[r < R - 2 * W].mean() - p[r > R + 2 * W].mean()
        theory = (D - 1) * sigma / R
        R_eff = np.sqrt(phi.sum() / np.pi) if D == 2 else (phi.sum() * 3 / (4 * np.pi)) ** (1 / 3)
        umax = np.sqrt((u ** 2).sum(axis=0)).max()
        drift = phi.sum() / m0 - 1
        change = abs(dp / dp34 - 1)
        rows.append((D, ratio, W, R, R_eff, dp, theory, dp / theory - 1,
                     dp / ((D - 1) * sigma / R_eff) - 1, umax, drift, phi.min(), phi.max(), change))
        print(f"{D}D ratio {ratio:5g} W {W:g} R {R:3d}: dp = {dp:.4e}, (D-1) sigma/R = {theory:.4e}, "
              f"err {100 * (dp / theory - 1):+.2f} % (with R_eff = {R_eff:.2f}: "
              f"{100 * rows[-1][8]:+.2f} %), change {change:.0e}, |u|max {umax:.1e}, mass drift {drift:.0e}, "
              f"phi in [{phi.min():+.1e}, {phi.max():.4f}]  ({time.time() - t0:.0f} s)")

header = "dim,ratio,W,R,R_eff,dp,theory,rel_err,rel_err_Reff,umax,mass_drift,phi_min,phi_max,change_last_quarter"
np.savetxt("laplace_law.csv", np.array(rows), delimiter=",", header=header, comments="", fmt="%.6g")

import matplotlib.pyplot as plt  # noqa: E402

OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
a = np.array(rows)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
styles = [((2, 1.0, 4.0), OI[5], "o-", "2D, W = 4, ratio 1"),
          ((2, 1000.0, 4.0), OI[6], "^-", "2D, W = 4, ratio 1000"),
          ((2, 1.0, 8.0), OI[3], "s-", "2D, W = 8, ratio 1"),
          ((3, 1.0, 4.0), OI[1], "D--", "3D, W = 4, ratio 1"),
          ((3, 1000.0, 4.0), OI[7], "v--", "3D, W = 4, ratio 1000")]
for (D, ratio, W), col, st, lab in styles:
    s = (a[:, 0] == D) & (a[:, 1] == ratio) & (a[:, 2] == W)
    if s.any():
        ax[0].plot(a[s, 3] / W, a[s, 5] / a[s, 6], st, color=col, mfc="none", label=lab)
        ax[1].semilogy(a[s, 3], a[s, 9], st, color=col, mfc="none", label=lab)
ax[0].axhline(1, color=OI[0], lw=1)
ax[0].set_xlabel("R / W")
ax[0].set_ylabel(r"$\Delta p\,/\,[(d-1)\sigma/R]$")
ax[0].set_title("(a) Laplace law", fontsize=10)
ax[0].legend(fontsize=7, frameon=False)
ax[1].set_xlabel("R (cells)")
ax[1].set_ylabel(r"max $|\mathbf{u}|$ (spurious current)")
ax[1].set_title(r"(b) spurious currents, $\sigma = 10^{-3}$", fontsize=10)
fig.tight_layout()
fig.savefig("laplace_law.png", dpi=150)
print("wrote laplace_law.csv, laplace_law.png")
