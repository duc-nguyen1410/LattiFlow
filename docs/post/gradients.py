"""Velocity gradients: the stencils of the code, their order, and the strain
rate from the populations (docs/post-guide.md section 2, Figure 1).

    python docs/post/gradients.py          # run (about 20 s), write gradients.csv + .png
    python docs/post/gradients.py --plot   # redraw the figure from the CSV

(a) Code = formulas. An independent NumPy version of the stencils of
    include/lattiflow/detail/derivatives.hpp (d1, d2: central, one-sided,
    first-order fallbacks, periodic wrap, zero in solid cells) against
    Solver.grad / laplacian / div / curl on random fields with random walls,
    in 2D and 3D. Expected: equal to round-off.
(b) Order of accuracy on analytic fields: a periodic field (central
    stencils only), a channel with walls half a cell outside the first and
    last fluid cells (one-sided stencils at the walls), and a two-cell gap
    (first-order fallback). Expected orders 2, 2, 1.
(c) Stream function of an analytic divergence-free field: order 2.
(d) Steady Poiseuille flow run by the solver: the wall shear stress and
    the strain rate (finite differences and moments, BGK / TRT / MRT)
    against the exact force balance tau_w = rho g H / 2.
(e) Decaying Taylor-Green vortex run by the solver: finite-difference and
    moment strain rates against the exact pattern scaled by the measured
    amplitude, at N = 16, 32, 64. The moments belong to the next time step:
    compared with the current step they are off by Delta t dS/dt.
"""
import argparse
import csv

import numpy as np

from common import HERE, OI, check, device, done, order, style

CSV = HERE / "gradients.csv"
PNG = HERE / "gradients.png"


# ---------------------------------------------------------------------------
# NumPy version of the stencils (derivatives.hpp: d1, d2)
# ---------------------------------------------------------------------------
def at(a, s, axis):
    """a at index + s along axis, periodic (np.roll(a, -s)[i] = a[i + s])."""
    return np.roll(a, -s, axis=axis)


def np_d1(f, fluid, axis, dx=1.0):
    out = np.zeros_like(f)
    if f.shape[axis] < 3:
        return out
    p1, m1, p2, m2 = (at(fluid, s, axis) for s in (1, -1, 2, -2))
    fp1, fm1, fp2, fm2 = (at(f, s, axis) for s in (1, -1, 2, -2))
    central = p1 & m1
    plus = ~central & p1             # the code tries the + side first
    minus = ~central & ~p1 & m1
    out = np.where(central, 0.5 * (fp1 - fm1), out)
    out = np.where(plus & p2, 0.5 * (-3 * f + 4 * fp1 - fp2), out)
    out = np.where(plus & ~p2, fp1 - f, out)
    out = np.where(minus & m2, -0.5 * (-3 * f + 4 * fm1 - fm2), out)
    out = np.where(minus & ~m2, -(fm1 - f), out)
    return np.where(fluid, out, 0.0) / dx


def np_d2(f, fluid, axis, dx=1.0):
    out = np.zeros_like(f)
    n = f.shape[axis]
    if n < 3:
        return out
    p = {s: at(fluid, s, axis) for s in (1, 2, 3, -1, -2, -3)}
    v = {s: at(f, s, axis) for s in (1, 2, 3, -1, -2, -3)}
    central = p[1] & p[-1]
    out = np.where(central, v[1] - 2 * f + v[-1], out)
    for s, side in ((1, ~central & p[1]), (-1, ~central & ~p[1] & p[-1])):
        three = side & p[2 * s] & p[3 * s] & (n >= 4)
        two = side & p[2 * s] & ~three
        out = np.where(three, 2 * f - 5 * v[s] + 4 * v[2 * s] - v[3 * s], out)
        out = np.where(two, f - 2 * v[s] + v[2 * s], out)
    return np.where(fluid, out, 0.0) / dx**2


def part_a(dev):
    import lattiflow
    rng = np.random.default_rng(3)
    worst = 0.0
    for shape in ((24, 20), (12, 10, 9)):
        sim = lattiflow.Solver(shape, tau=0.8, device=dev)
        w = sim.add_boundary("wall")
        ids = np.where(rng.random(shape) < 0.25, w, 0).astype(np.uint8)
        sim.geometry = ids
        fluid = ids == 0
        d = len(shape)
        dx = 0.37
        f = rng.standard_normal(shape)
        u = rng.standard_normal((d,) + shape)
        g_ref = np.stack([np_d1(f, fluid, a, dx) for a in range(d)])
        G_ref = np.stack([np.stack([np_d1(u[i], fluid, j, dx) for j in range(d)]) for i in range(d)])
        lap_ref = sum(np_d2(f, fluid, a, dx) for a in range(d))
        div_ref = sum(G_ref[i, i] for i in range(d))
        if d == 2:
            curl_ref = G_ref[1, 0] - G_ref[0, 1]
        else:
            curl_ref = np.stack([G_ref[2, 1] - G_ref[1, 2], G_ref[0, 2] - G_ref[2, 0],
                                 G_ref[1, 0] - G_ref[0, 1]])
        errs = {
            "grad scalar": np.abs(sim.grad(f, dx=dx) - g_ref).max() / np.abs(g_ref).max(),
            "grad vector": np.abs(sim.grad(u, dx=dx) - G_ref).max() / np.abs(G_ref).max(),
            "laplacian": np.abs(sim.laplacian(f, dx=dx) - lap_ref).max() / np.abs(lap_ref).max(),
            "div": np.abs(sim.div(u, dx=dx) - div_ref).max() / np.abs(div_ref).max(),
            "curl": np.abs(sim.curl(u, dx=dx) - curl_ref).max() / np.abs(curl_ref).max(),
        }
        for k, e in errs.items():
            print(f"    {d}D {k:12s} max rel. difference {e:.1e}")
        worst = max(worst, max(errs.values()))
    check(worst < 1e-13, f"(a) code = NumPy stencils (2D, 3D, random walls): max rel. diff {worst:.1e}")
    return worst


# ---------------------------------------------------------------------------
# (b) order of accuracy
# ---------------------------------------------------------------------------
def part_b(dev, Ns=(16, 32, 64, 128)):
    import lattiflow
    rows = []
    for N in Ns:
        h = 1.0 / N
        # periodic: f = sin(2 pi x + 0.3) cos(4 pi y), cells at x = i h
        sim = lattiflow.Solver((N, N), tau=0.8, device=dev)
        x, y = np.indices((N, N)) * h
        f = np.sin(2 * np.pi * x + 0.3) * np.cos(4 * np.pi * y)
        fy = -4 * np.pi * np.sin(2 * np.pi * x + 0.3) * np.sin(4 * np.pi * y)
        lap = -(4 + 16) * np.pi**2 * f
        e_per = np.abs(sim.grad(f, dx=h)[1] - fy).max()
        e_per2 = np.abs(sim.laplacian(f, dx=h) - lap).max()
        # channel: fluid rows j = 1..N, walls at j = 0 and N + 1, wall surfaces at
        # y = 0 and 1 (half a cell outside); f = sin(2 pi x) exp(y)
        sim = lattiflow.Solver((8, N + 2), tau=0.8, device=dev)
        wall = sim.add_boundary("wall")
        ids = np.zeros(sim.shape, np.uint8)
        ids[:, 0] = ids[:, -1] = wall
        sim.geometry = ids
        x = np.indices(sim.shape)[0] / 8
        y = (np.indices(sim.shape)[1] - 0.5) * h
        f = np.sin(2 * np.pi * x) * np.exp(y)
        fy, lap = f, (1 - 4 * np.pi**2) * f
        gy = sim.grad(f, dx=h)[1]            # only the y derivative is used (dx = h)
        # second derivative: a field of y alone, d2 f/dy2 = f (one dx for all axes)
        f_y_only = np.exp(y) * np.ones_like(x)
        lp = sim.laplacian(f_y_only, dx=h)
        rows_w = [1, N]                      # cells next to a wall
        rows_i = slice(3, N - 1)             # interior (central stencils)
        e_wall = np.abs(gy[:, rows_w] - fy[:, rows_w]).max()
        e_int = np.abs(gy[:, rows_i] - fy[:, rows_i]).max()
        e_wall2 = np.abs(lp[:, rows_w] - f_y_only[:, rows_w]).max()
        # two-cell gap: fluid rows 1, 2 only; f = exp(y) with y = (j - 0.5) h
        sim = lattiflow.Solver((8, 4), tau=0.8, device=dev)
        wall = sim.add_boundary("wall")
        ids = np.zeros(sim.shape, np.uint8)
        ids[:, 0] = ids[:, -1] = wall
        sim.geometry = ids
        yy = (np.indices(sim.shape)[1] - 0.5) * h
        g = sim.grad(np.exp(yy), dx=h)[1]
        e_gap = np.abs(g[:, 1:3] - np.exp(yy[:, 1:3])).max()
        rows.append(dict(N=N, h=h, periodic_d1=e_per, periodic_d2=e_per2, interior_d1=e_int,
                         wall_d1=e_wall, wall_d2=e_wall2, gap_d1=e_gap))
        print(f"    N = {N:4d}: periodic d1 {e_per:.2e} d2 {e_per2:.2e} | channel interior d1 "
              f"{e_int:.2e}, wall d1 {e_wall:.2e}, wall d2 {e_wall2:.2e} | 2-cell gap d1 {e_gap:.2e}")
    h = [r["h"] for r in rows]
    for key, want in (("periodic_d1", 2), ("periodic_d2", 2), ("interior_d1", 2), ("wall_d1", 2),
                      ("wall_d2", 2), ("gap_d1", 1)):
        p = order(h, [r[key] for r in rows])
        check(abs(p[-1] - want) < 0.1, f"(b) {key:12s} orders {np.round(p, 3)} (expected {want})")
    return rows


# ---------------------------------------------------------------------------
# (c) stream function
# ---------------------------------------------------------------------------
def part_c(dev):
    import lattiflow
    errs = []
    for N in (16, 32, 64, 128):
        h = 2 * np.pi / N
        sim = lattiflow.Solver((N, N), tau=0.8, device=dev)
        x, y = np.indices((N, N)) * h
        u = np.stack([np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y)])   # psi = sin x sin y
        psi = sim.derived("stream_function", u, dx=h)
        errs.append(np.abs(psi - np.sin(x) * np.sin(y)).max())
    p = order([16, 32, 64, 128][::-1], errs[::-1])
    print("    stream function errors", " ".join(f"{e:.2e}" for e in errs))
    check(abs(p[0] + 2) < 0.1, f"(c) stream function: orders {np.round(-p[::-1], 3)} (expected 2)")


# ---------------------------------------------------------------------------
# (d) Poiseuille: wall shear and strain rate (fd, moments)
# ---------------------------------------------------------------------------
def part_d(dev, H=16):
    import lattiflow
    worst, diag = 0.0, {}
    for coll, tau, g in (("bgk", 0.8, 1e-6), ("bgk", 0.8, 5e-7), ("bgk", 1.0, 1e-6),
                         ("trt", 0.8, 1e-6), ("mrt", 0.8, 1e-6)):
        sim = lattiflow.Solver((4, H + 2), tau=tau, device=dev, collision=coll)
        wall = sim.add_boundary("wall")
        ids = np.zeros(sim.shape, np.uint8)
        ids[:, 0] = ids[:, -1] = wall
        sim.geometry = ids
        sim.body_force = (g, 0.0)
        nu = (tau - 0.5) / 3
        sim.run(int(40 * H * H / nu))
        rho = sim.density()
        tw = sim.wall_shear_stress()[0]
        tw_exact = g * H / 2 * rho[:, [1, H]]            # force balance
        e_tw = np.abs(tw[:, [1, H]] - tw_exact).max() / (g * H / 2)
        y = np.arange(1, H + 1) - 0.5                    # distance from the lower wall
        sxy = 0.5 * g / nu * (H / 2 - y)                 # exact S_xy = du/dy / 2
        e_fd = np.abs(sim.strain_rate()[0, 1][:, 1:-1] - sxy).max() / np.abs(sxy).max()
        Sm = sim.strain_rate(method="moments")
        e_m = np.abs(Sm[0, 1][:, 1:-1] - sxy).max() / np.abs(sxy).max()
        diag[(coll, tau, g)] = np.abs(Sm[0, 0][:, 1:-1]).max() / np.abs(sxy).max()
        print(f"    {coll} tau = {tau}, g = {g:.0e}: wall shear {e_tw:.1e}, S_xy fd {e_fd:.1e}, "
              f"moments {e_m:.1e}; |S_xx| (exact 0) moments {diag[(coll, tau, g)]:.1e}, "
              f"fd {np.abs(sim.strain_rate()[0, 0]).max():.0e}")
        worst = max(worst, e_tw, e_fd, e_m)
    check(worst < 1e-8, f"(d) Poiseuille: wall shear, S_xy fd and moments exact: max rel. error {worst:.1e}")
    r = diag[("bgk", 0.8, 1e-6)] / diag[("bgk", 0.8, 5e-7)]
    check(abs(r - 2) < 0.02, f"(d) moments S_xx / max S_xy is O(Ma): halves with the force (ratio {r:.3f})")


# ---------------------------------------------------------------------------
# (e) decaying Taylor-Green: fd vs moments
# ---------------------------------------------------------------------------
def spectral_strain(u):
    """Exact strain rate of the periodic grid field u (2, N, N): FFT derivatives."""
    N = u.shape[1]
    k = 2 * np.pi * np.fft.fftfreq(N)
    kk = (k[:, None], k[None, :])
    uh = np.fft.fft2(u)
    G = np.array([[np.real(np.fft.ifft2(1j * kk[j] * uh[i])) for j in range(2)] for i in range(2)])
    return 0.5 * (G + G.transpose(1, 0, 2, 3))


C2 = np.array([[0, 1, 0, -1, 0, 1, -1, -1, 1], [0, 0, 1, 0, -1, 1, 1, -1, -1]])   # D2Q9
W2 = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)


def np_strain_moments(f_post, tau):
    """strain_rate_moments in NumPy (periodic, no force): pull-stream the stored
    post-collision populations to the pre-collision ones of the next step, then
    S = -sum_i c_i c_i (f_i - f_i^eq) / (2 rho c_s^2 tau). Also returns that u."""
    f = np.stack([np.roll(f_post[..., i], (C2[0, i], C2[1, i]), axis=(0, 1)) for i in range(9)])
    rho = f.sum(0)
    u = np.einsum("ai,ixy->axy", C2, f) / rho
    cu = np.einsum("ai,axy->ixy", C2, u)
    feq = W2[:, None, None] * rho * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * (u**2).sum(0))
    P = np.einsum("ai,bi,ixy->abxy", C2, C2, f - feq)
    return -P / (2 * rho * tau / 3), u


def part_e_numpy(dev, N=32, tau=0.8, U=0.02):
    import lattiflow
    k = 2 * np.pi / N
    x, y = np.indices((N, N))
    sim = lattiflow.Solver((N, N), tau=tau, device=dev)
    sim.set_fields(np.ones((N, N)), U * np.stack([-np.cos(k * x) * np.sin(k * y),
                                                  np.sin(k * x) * np.cos(k * y)]))
    sim.run(50)
    S_ref, u_next = np_strain_moments(sim.populations(), tau)
    e = np.abs(sim.strain_rate(method="moments") - S_ref).max() / np.abs(S_ref).max()
    u_now = sim.velocity()
    sim.run(1)
    e_u = np.abs(sim.velocity() - u_next).max() / U
    print(f"    NumPy moments vs code: {e:.1e}; NumPy u of those populations vs velocity() one "
          f"step later: {e_u:.1e} (vs now: {np.abs(u_now - u_next).max() / U:.1e})")
    check(e < 1e-12 and e_u < 1e-12,
          f"(e) strain_rate(method='moments') = NumPy formula on the next step's populations ({e:.1e})")


def part_e(dev, Ns=(16, 32, 64, 128), tau=0.8, ma=0.05):
    import lattiflow
    rows = []
    for N in Ns:
        U = ma / np.sqrt(3) * 16 / N             # diffusive scaling: U ~ 1/N
        nu = (tau - 0.5) / 3
        k = 2 * np.pi / N
        x, y = np.indices((N, N))
        phi = np.stack([-np.cos(k * x) * np.sin(k * y), np.sin(k * x) * np.cos(k * y)])
        rho = 1 - 0.75 * U * U * (np.cos(2 * k * x) + np.cos(2 * k * y))   # TG pressure
        sim = lattiflow.Solver((N, N), tau=tau, device=dev)
        sim.set_fields(rho, U * phi)
        sim.run(int(round(0.5 / (2 * nu * k * k))))   # amplitude down to exp(-1/2)
        S0 = spectral_strain(sim.velocity())          # exact gradient of the grid field, step t
        S_fd, S_m = sim.strain_rate(), sim.strain_rate(method="moments")
        sim.run(1)
        S1 = spectral_strain(sim.velocity())          # step t + 1
        ref = np.abs(S0).max()
        e_fd = np.abs(S_fd - S0).max() / ref
        e_m = np.abs(S_m - S1).max() / ref            # moments: one step later
        rows.append(dict(N=N, tg_fd=e_fd, tg_moments=e_m))
        print(f"    TG N = {N:3d}: fd {e_fd:.2e} (1 - sin(k)/k = {1 - np.sin(k) / k:.2e}), "
              f"moments {e_m:.2e}")
    h = [1 / r["N"] for r in rows]
    p_fd = order(h, [r["tg_fd"] for r in rows])
    p_m = order(h, [r["tg_moments"] for r in rows])
    check(abs(p_fd[-1] - 2) < 0.1, f"(e) TG strain rate, fd: orders {np.round(p_fd, 3)} (expected 2)")
    check(abs(p_m[-1] - 2) < 0.2, f"(e) TG strain rate, moments: orders {np.round(p_m, 3)} (expected 2)")
    return rows


def write_csv(rows_b, rows_e):
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "periodic_d1", "periodic_d2", "interior_d1", "wall_d1", "wall_d2", "gap_d1",
                    "tg_fd", "tg_moments"])
        e = {r["N"]: r for r in rows_e}
        for r in rows_b:
            re_ = e.get(r["N"], {})
            w.writerow([r["N"]] + [f"{r[k]:.6e}" for k in ("periodic_d1", "periodic_d2", "interior_d1",
                                                          "wall_d1", "wall_d2", "gap_d1")]
                       + [f"{re_[k]:.6e}" if k in re_ else "" for k in
                          ("tg_fd", "tg_moments")])


def plot():
    plt = style()
    data = np.genfromtxt(CSV, delimiter=",", names=True)
    N = data["N"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    a = ax[0]
    for key, lab, c, m in (("periodic_d1", r"periodic, $\partial_y f$", OI["black"], "o"),
                           ("gap_d1", r"two-cell gap, $\partial_y f$", OI["red"], "v"),
                           ("wall_d2", r"wall cells, $\partial_y^2 f$", OI["sky"], "^"),
                           ("wall_d1", r"wall cells, $\partial_y f$", OI["blue"], "s")):
        a.loglog(N, data[key], marker=m, color=c, mfc="none", label=lab)
    a.loglog(N, 2e-5 * (N / N[-1]) ** -2.0, ":", color="0.4", lw=1)
    a.text(N[1] * 1.1, 2e-5 * (N[1] / N[-1]) ** -2.0 * 0.4, "slope $-2$", color="0.3")
    a.loglog(N, 1.5e-3 * (N / N[-1]) ** -1.0, "--", color="0.4", lw=1)
    a.text(N[1] * 1.1, 1.5e-3 * (N[1] / N[-1]) ** -1.0 * 0.3, "slope $-1$", color="0.3")
    a.set_ylim(5e-6, 3e2)
    a.set_ylabel("max error")
    a.set_title("(a) stencils on analytic fields")
    a.legend(loc="upper right", frameon=False)
    a = ax[1]
    ok = ~np.isnan(data["tg_fd"])
    a.loglog(N[ok], data["tg_fd"][ok], "o-", color=OI["blue"], mfc="none", label="finite differences")
    a.loglog(N[ok], data["tg_moments"][ok], "s-", color=OI["orange"], mfc="none", label="moments")
    a.loglog(N[ok], 0.5 * data["tg_moments"][ok][0] * (N[ok] / N[ok][0]) ** -2.0, ":", color="0.4", lw=1)
    a.text(N[ok][1] * 1.1, 0.5 * data["tg_moments"][ok][0] * (N[ok][1] / N[ok][0]) ** -2.0 * 0.5,
           "slope $-2$", color="0.3")
    a.set_ylabel(r"max $|S - S_{\rm exact}|\,/\,\max|S_{\rm exact}|$")
    a.set_title("(b) strain rate, decaying Taylor–Green")
    a.legend(loc="upper right", frameon=False)
    for a, lab in zip(ax, ("cells per length $N$", "cells per wavelength $N$")):
        a.set_xlabel(lab)
        a.set_xticks([16, 32, 64, 128])
        a.set_xticks([], minor=True)
        a.set_xticklabels(["16", "32", "64", "128"])
    fig.tight_layout()
    fig.savefig(PNG)
    print("wrote", PNG)


def main():
    import lattiflow
    lattiflow.initialize(num_threads=4)
    dev = device()
    print(f"device {dev}")
    print("(a) code against NumPy stencils")
    part_a(dev)
    print("(b) order of accuracy")
    rows_b = part_b(dev)
    print("(c) stream function")
    part_c(dev)
    print("(d) Poiseuille")
    part_d(dev)
    print("(e) Taylor-Green, fd vs moments")
    part_e_numpy(dev)
    rows_e = part_e(dev)
    write_csv(rows_b, rows_e)
    plot()
    done()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    if ap.parse_args().plot:
        plot()
    else:
        main()
