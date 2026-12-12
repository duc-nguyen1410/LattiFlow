"""Oscillating 2D drop: the capillary frequency vs Lamb's theory (guide §6.3).

    python oscillation.py [device]          (about 3 min on a laptop GPU)

A drop of radius R = 32 (W = 4) in a periodic (6R)^2 box (D2Q9), deformed
into r = R0 (1 + eps cos 2 theta), eps = 0.05, released at rest. Inviscid
linear theory for mode n of a 2D drop (guide §6.3):
    omega_n^2 = n (n^2 - 1) sigma / ((rho_in + rho_out) R^3).
The deformation a(t) = (r_x - r_y) / 2 (interface radius along x and y) is
recorded; the period comes from its zero crossings and the decay rate from
its successive extrema. sigma = 0.04, M = 0.02, the same nu in both fluids.
  (a) density 1/1 at nu = 0.04, 0.02, 0.01, 0.005: viscosity lengthens the
      period by an amount proportional to x = sqrt(nu / (omega R^2)) (a
      boundary layer of thickness sqrt(nu / omega) at the interface);
      and, at nu = 0.01, R = 48 and 64 (W / R from 1/8 to 1/16);
  (b) drop/fluid density 10/1, 100/1 and a bubble 1/1000, nu = 0.02
      (the bubble with BGK and with MRT).
Writes oscillation.csv (summary), oscillation_series.csv and oscillation.png.
"""
import sys
import time

import numpy as np

import lattiflow as lf

dev = sys.argv[1] if len(sys.argv) > 1 else "auto"
W, M, sigma, eps, mode = 4.0, 0.02, 0.04, 0.05, 2


def radius_along(phi_line, coord, inside_is_one):
    """Where phi = 1/2 on the positive half of a line through the centre."""
    s = coord > 0
    v = phi_line[s] if inside_is_one else 1 - phi_line[s]
    c = coord[s]
    k = np.flatnonzero(v < 0.5)[0]       # first cell outside
    return c[k - 1] + (v[k - 1] - 0.5) / (v[k - 1] - v[k]) * (c[k] - c[k - 1])


def deformation(phi, inside_is_one):
    n = phi.shape[0]
    m = n // 2
    line_x = 0.5 * (phi[:, m - 1] + phi[:, m])   # y = 0 lies between two rows
    line_y = 0.5 * (phi[m - 1, :] + phi[m, :])
    c = np.arange(n) + 0.5 - n / 2
    return 0.5 * (radius_along(line_x, c, inside_is_one) - radius_along(line_y, c, inside_is_one))


cases = [(1.0, 1.0, nu, 32.0, "bgk") for nu in (0.04, 0.02, 0.01, 0.005)] + \
        [(1.0, 1.0, 0.01, 48.0, "bgk"), (1.0, 1.0, 0.01, 64.0, "bgk")] + \
        [(10.0, 1.0, 0.02, 32.0, "bgk"), (100.0, 1.0, 0.02, 32.0, "bgk"),
         (1.0, 1000.0, 0.02, 32.0, "bgk"), (1.0, 1000.0, 0.02, 32.0, "mrt")]
summary, series = [], {}
for rho_in, rho_out, nu, R, coll in cases:
    n = int(6 * R)
    x, y = np.meshgrid(np.arange(n) + 0.5 - n / 2, np.arange(n) + 0.5 - n / 2, indexing="ij")
    r, th = np.hypot(x, y), np.arctan2(y, x)
    R0 = R / np.sqrt(1 + eps ** 2 / 2)          # same area as the circle of radius R
    omega_th = np.sqrt(mode * (mode ** 2 - 1) * sigma / ((rho_in + rho_out) * R ** 3))
    T_th = 2 * np.pi / omega_th
    sim = lf.Solver((n, n), device=dev, precision="double", collision=coll)
    heavy_inside = rho_in >= rho_out
    rho_l, rho_h = (rho_out, rho_in) if heavy_inside else (rho_in, rho_out)
    sim.add_phase_field(rho_l, rho_h, nu, nu, sigma, W, M)
    inside = 0.5 - 0.5 * np.tanh(2 * (r - R0 * (1 + eps * np.cos(mode * th))) / W)
    sim.set_phase(inside if heavy_inside else 1 - inside)
    m0, t0 = sim.phase().sum(), time.time()
    every = max(1, int(T_th / 100))
    t, a, umax, stable = [], [], 0.0, True
    for k in range(int(2.6 * T_th / every) + 1):
        if k:
            sim.run(every)
        phi = sim.phase()
        if not np.isfinite(phi).all():
            stable = False
            break
        t.append(k * every)
        a.append(deformation(phi, heavy_inside))
        if k % 10 == 0:
            umax = max(umax, np.abs(sim.velocity()).max())
    label = f"{rho_in:g}/{rho_out:g}, nu {nu:g}, R {R:g}, {coll}"
    if not stable:
        print(f"{label}: UNSTABLE at step {k * every}")
        summary.append((rho_in, rho_out, nu, R, coll == "mrt", T_th, np.nan, np.nan, np.nan, np.nan, np.nan))
        continue
    t, a = np.array(t, float), np.array(a)
    drift = sim.phase().sum() / m0 - 1
    # zero crossings -> period; extrema -> decay rate
    zc = [t[i] - a[i] * (t[i + 1] - t[i]) / (a[i + 1] - a[i]) for i in range(len(a) - 1) if a[i] * a[i + 1] < 0]
    T_meas = 2 * np.mean(np.diff(zc))
    ext_t, ext_a = [0.0], [abs(a[0])]
    for z0, z1 in zip(zc[:-1], zc[1:]):
        s = (t > z0) & (t < z1)
        i = np.argmax(np.abs(a[s]))
        ext_t.append(t[s][i])
        ext_a.append(abs(a[s][i]))
    gamma = -np.polyfit(ext_t, np.log(ext_a), 1)[0]
    summary.append((rho_in, rho_out, nu, R, coll == "mrt", T_th, T_meas, T_meas / T_th - 1, gamma, umax, drift))
    key = f"{rho_in:g}_{rho_out:g}_nu{nu:g}_R{R:g}_{coll}"
    series["t_" + key] = t / T_th
    series["a_" + key] = a / (eps * R0)
    print(f"{label}: period {T_meas:.0f} steps, theory {T_th:.0f} ({100 * (T_meas / T_th - 1):+.2f} %), "
          f"decay rate {gamma:.2e}/step (gamma/omega {gamma / omega_th:.3f}), "
          f"sqrt(nu/(omega R^2)) {np.sqrt(nu / (omega_th * R * R)):.3f}, |u|max {umax:.1e}, "
          f"mass drift {drift:.0e}  ({time.time() - t0:.0f} s)")

# the viscous shift of the 1/1 period is linear in the boundary-layer parameter
# x = sqrt(nu / (omega R^2)); fit it on the R = 32 runs, then remove it from every 1/1 run
a1 = np.array([row for row in summary if row[0] == 1 and row[1] == 1 and np.isfinite(row[7])], float)
x1 = np.sqrt(a1[:, 2] / (2 * np.pi / a1[:, 5] * a1[:, 3] ** 2))
r32 = a1[:, 3] == 32
fit = np.polyfit(x1[r32], a1[r32, 7], 1)
print(f"1/1, R = 32: period error = {fit[0]:.3f} x {fit[1]:+.4f}, x = sqrt(nu/(omega R^2))")
for R in (32.0, 48.0, 64.0):
    s = a1[:, 3] == R
    print(f"1/1, R = {R:g}: period error with the viscous part removed {100 * np.mean(a1[s, 7] - fit[0] * x1[s]):+.2f} %")

np.savetxt("oscillation.csv", np.array(summary), delimiter=",", fmt="%.6g",
           header="rho_in,rho_out,nu,R,mrt,T_theory,T_measured,rel_err,decay_rate,umax,mass_drift", comments="")
L = max(len(v) for v in series.values())
cols = [np.pad(v, (0, L - len(v)), constant_values=np.nan) for v in series.values()]
np.savetxt("oscillation_series.csv", np.column_stack(cols), delimiter=",", fmt="%.6g",
           header=",".join(series.keys()), comments="")

import matplotlib.pyplot as plt  # noqa: E402

OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2))
tt = np.linspace(0, 2.6, 400)
ax[0].plot(tt, np.cos(2 * np.pi * tt), color=OI[0], lw=1, label="inviscid theory")
for key, col, mk, lab in (("1_1_nu0.04_R32_bgk", OI[1], "o", r"1/1, $\nu$ = 0.04"),
                          ("1_1_nu0.005_R32_bgk", OI[5], "s", r"1/1, $\nu$ = 0.005"),
                          ("100_1_nu0.02_R32_bgk", OI[3], "^", r"100/1, $\nu$ = 0.02"),
                          ("1_1000_nu0.02_R32_mrt", OI[7], "v", r"1/1000, $\nu$ = 0.02, MRT")):
    if "t_" + key in series:
        ax[0].plot(series["t_" + key], series["a_" + key], mk, color=col, ms=3, mfc="none",
                   markevery=3, label=lab)
ax[0].set_xlabel(r"$t / T_{theory}$")
ax[0].set_ylabel(r"$a(t) / (\varepsilon R_0)$")
ax[0].set_title(r"(a) deformation, $\rho_{in}/\rho_{out}$", fontsize=10)
ax[0].legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
xx = np.linspace(0, x1.max() * 1.05, 10)
ax[1].plot(xx, 100 * np.polyval(fit, xx), ":", color=OI[0], label="linear fit, R = 32")
for R, col, mk in ((32.0, OI[5], "o"), (48.0, OI[1], "<"), (64.0, OI[2], ">")):
    s = a1[:, 3] == R
    ax[1].plot(x1[s], 100 * a1[s, 7], mk, color=col, mfc="none", label=f"1/1, R = {R:g}")
for row, col, mk in zip([rw for rw in summary if not (rw[0] == 1 and rw[1] == 1)], (OI[6], OI[3], OI[7], OI[7]), "D^vv"):
    if np.isfinite(row[7]) and row[7] < 1:      # the 1/1000 bubble is off the scale (guide §6.3)
        xr = np.sqrt(row[2] / (2 * np.pi / row[5] * row[3] ** 2))
        ax[1].plot(xr, 100 * row[7], mk, color=col, mfc="none",
                   label=f"{row[0]:g}/{row[1]:g}" + (", MRT" if row[4] else ""))
ax[1].axhline(0, color=OI[0], lw=0.8)
ax[1].set_xlabel(r"$\sqrt{\nu/(\omega R^2)}$")
ax[1].set_ylabel("period error (%)")
ax[1].set_title("(b) period vs theory", fontsize=10)
ax[1].set_xlim(0, 0.3)
ax[1].set_ylim(0, 22)
ax[1].legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout()
fig.savefig("oscillation.png", dpi=150)
print("wrote oscillation.csv, oscillation_series.csv, oscillation.png")
