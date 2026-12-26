"""Oscillating 2D drop against the linear theory of two viscous fluids (guide §6.3).

    python oscillation.py [device]          (about 3 min on a laptop GPU)

A drop of radius R = 32 (W = 4) in a periodic (6R)^2 box (D2Q9), deformed
into r = R0 (1 + eps cos 2 theta), eps = 0.05, released at rest. The
deformation a(t) = (r_x - r_y) / 2 (interface radius along x and y) is
recorded and compared with linear theory (function theory). The period of
both curves comes from their zero crossings and the decay rate from their
successive extrema. sigma = 0.04, M = 0.02, the same nu in both fluids.
  (a) density 1/1 at nu = 0.04, 0.02, 0.01, 0.005, and, at nu = 0.01,
      R = 48 and 64 (W / R from 1/8 to 1/16);
  (b) drop/fluid density 10/1, 100/1 and a bubble 1/1000, nu = 0.02
      (the bubble with BGK and with MRT; it hardly oscillates).
Writes oscillation.csv (summary), oscillation_series.csv and oscillation.png.
"""
import sys
import time

import numpy as np
from scipy.special import ive, kve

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


def theory(t, rho_in, rho_out, nu, R, n=mode, N=48):
    """a(t) / a(0) of mode n of a drop that starts at rest between two viscous fluids, linear theory (guide §6.3).

    Laplace transform in time. Stream function A r^n + B I_n(q r) inside, C r^-n + D K_n(q r)
    outside, q = sqrt(s / nu), all four parts scaled to 1 at r = R, with A + B = C + D = 1.
    B and D from the tangential velocity and stress; then the normal stress jumps by -Z(s) u_r,
    and the transform is 1 / (s + K / Z), K = sigma (n^2 - 1) / R^2. Back in time with
    Talbot's contour of N points.
    """
    th = np.arange(1, N) * np.pi / N
    cot = 1 / np.tan(th)
    s = 0.4 * N / t[:, None] * np.append(1, th * (cot + 1j))
    weight = np.append(0.5, 1 + 1j * (th + (th * cot - 1) * cot))
    q = np.sqrt(s / nu)
    d1, d3 = n / R, -n / R                                          # first derivatives at r = R
    d2 = q * ive(n - 1, q * R) / ive(n, q * R) - n / R
    d4 = -q * kve(n - 1, q * R) / kve(n, q * R) - n / R
    T1, T3 = 2 * n * (1 - n) / R ** 2, -2 * n * (n + 1) / R ** 2    # tangential stresses over the viscosity
    T2, T4 = (2 * d / R - q ** 2 - 2 * n ** 2 / R ** 2 for d in (d2, d4))
    det = (d2 - d1) * rho_out * (T3 - T4) - (d3 - d4) * rho_in * (T2 - T1)
    jump = rho_out * T3 - rho_in * T1
    B = ((d3 - d1) * rho_out * (T3 - T4) - (d3 - d4) * jump) / det
    D = ((d2 - d1) * jump - (d3 - d1) * rho_in * (T2 - T1)) / det
    Z = R * s * (rho_in * (1 - B) + rho_out * (1 - D)) / n + 2 * nu * (rho_in - rho_out) * (d1 + B * (d2 - d1) - 1 / R)
    transform = 1 / (s + sigma * (n ** 2 - 1) / R ** 2 / Z)
    return 0.4 / t * (np.exp(s * t[:, None]) * transform * weight).real.sum(axis=1)


def period_and_decay(t, a):
    """Period from the zero crossings, decay rate from the extrema; nan if a(t) crosses zero less than three times."""
    zc = [t[i] - a[i] * (t[i + 1] - t[i]) / (a[i + 1] - a[i]) for i in range(len(a) - 1) if a[i] * a[i + 1] < 0]
    if len(zc) < 3:
        return np.nan, np.nan
    ext_t, ext_a = [0.0], [abs(a[0])]
    for z0, z1 in zip(zc[:-1], zc[1:]):
        s = (t > z0) & (t < z1)
        i = np.argmax(np.abs(a[s]))
        ext_t.append(t[s][i])
        ext_a.append(abs(a[s][i]))
    return 2 * np.mean(np.diff(zc)), -np.polyfit(ext_t, np.log(ext_a), 1)[0]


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
        summary.append((rho_in, rho_out, nu, R, coll == "mrt", T_th) + (np.nan,) * 8)
        continue
    t, a = np.array(t, float), np.array(a) / (eps * R0)
    drift = sim.phase().sum() / m0 - 1
    a_v = np.append(1, theory(t[1:], rho_in, rho_out, nu, R))
    (T_meas, gamma), (T_v, gamma_v), diff = period_and_decay(t, a), period_and_decay(t, a_v), np.abs(a - a_v).max()
    summary.append((rho_in, rho_out, nu, R, coll == "mrt", T_th, T_v, T_meas, T_meas / T_v - 1, gamma_v, gamma, diff, umax, drift))
    key = f"{rho_in:g}_{rho_out:g}_nu{nu:g}_R{R:g}_{coll}"
    series["t_" + key], series["a_" + key], series["theory_" + key] = t / T_th, a, a_v
    print(f"{label}: period {T_meas:.0f} steps, theory {T_v:.0f} ({100 * (T_meas / T_v - 1):+.2f} %), without viscosity {T_th:.0f}; "
          f"gamma/omega {gamma / omega_th:.3f}, theory {gamma_v / omega_th:.3f}; a(t) within {diff:.3f} a(0) of the theory; "
          f"sqrt(nu/(omega R^2)) {np.sqrt(nu / (omega_th * R * R)):.3f}, |u|max {umax:.1e}, "
          f"mass drift {drift:.0e}  ({time.time() - t0:.0f} s)")

np.savetxt("oscillation.csv", np.array(summary), delimiter=",", fmt="%.6g",
           header="rho_in,rho_out,nu,R,mrt,T_inviscid,T_theory,T_measured,rel_err,decay_theory,decay_rate,max_diff,umax,mass_drift", comments="")
L = max(len(v) for v in series.values())
cols = [np.pad(v, (0, L - len(v)), constant_values=np.nan) for v in series.values()]
np.savetxt("oscillation_series.csv", np.column_stack(cols), delimiter=",", fmt="%.6g",
           header=",".join(series.keys()), comments="")

import matplotlib.pyplot as plt  # noqa: E402

OI = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2))
for key, col, mk, lab in (("1_1_nu0.04_R32_bgk", OI[1], "o", r"1/1, $\nu$ = 0.04"),
                          ("1_1_nu0.005_R32_bgk", OI[5], "s", r"1/1, $\nu$ = 0.005"),
                          ("100_1_nu0.02_R32_bgk", OI[3], "^", r"100/1, $\nu$ = 0.02"),
                          ("1_1000_nu0.02_R32_mrt", OI[7], "v", r"1/1000, $\nu$ = 0.02, MRT")):
    if "t_" + key in series:
        ax[0].plot(series["t_" + key], series["theory_" + key], color=col, lw=1)
        ax[0].plot(series["t_" + key], series["a_" + key], mk, color=col, ms=3, mfc="none",
                   markevery=3, label=lab)
ax[0].set_xlabel(r"$t\,\omega_n / 2\pi$")
ax[0].set_ylabel(r"$a(t) / (\varepsilon R_0)$")
ax[0].set_title(r"(a) deformation, $\rho_{in}/\rho_{out}$ (lines: theory)", fontsize=10)
ax[0].legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
# with the same nu in both fluids the theory depends on the densities and on x = sqrt(nu / (omega R^2)) only
colour = {(1.0, 1.0): OI[5], (10.0, 1.0): OI[6], (100.0, 1.0): OI[3]}
R, xx = 32.0, np.linspace(0.02, 0.28, 27)
for (rho_in, rho_out), col in colour.items():
    w = np.sqrt(mode * (mode ** 2 - 1) * sigma / ((rho_in + rho_out) * R ** 3))
    t = np.arange(1, 261) * 2 * np.pi / w / 100
    T = [period_and_decay(t, theory(t, rho_in, rho_out, x ** 2 * w * R ** 2, R))[0] for x in xx]
    ax[1].plot(xx, 100 * (np.array(T) * w / (2 * np.pi) - 1), color=col, lw=1)
labels = ("1/1, R = 32", None, None, None, "1/1, R = 48", "1/1, R = 64", "10/1, R = 32", "100/1, R = 32")
for row, mk, lab in zip(summary, "oooo<>D^", labels):          # without the 1/1000 bubble, which has no period
    ax[1].plot(np.sqrt(row[2] * row[5] / (2 * np.pi * row[3] ** 2)), 100 * (row[7] / row[5] - 1), mk, color=colour[row[:2]],
               mfc="none", label=lab)
ax[1].set_xlabel(r"$x = \sqrt{\nu/(\omega_n R^2)}$")
ax[1].set_ylabel("period, % longer than without viscosity")
ax[1].set_title("(b) period (lines: theory)", fontsize=10)
ax[1].set_xlim(0, 0.29)
ax[1].set_ylim(0, 22)
ax[1].legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout()
fig.savefig("oscillation.png", dpi=150)
print("wrote oscillation.csv, oscillation_series.csv, oscillation.png")
