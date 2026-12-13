"""Vortex criteria: code against NumPy, an exact vortex, and a 3D Taylor-Green
flow (docs/post-guide.md section 3, Figure 2).

    python docs/post/vortex_criteria.py          # run (about 30 s on a GPU), write CSV + PNG
    python docs/post/vortex_criteria.py --plot   # redraw the figure from the .npz/.csv

(a) Code = formulas. From the velocity gradient G of the code (Solver.grad),
    NumPy computes Q, lambda2, the discriminant Delta, the Liutex vector (from
    numpy.linalg.eig), Omega and Omega_R with the formulas of the guide, and
    compares them with q_criterion, lambda2, delta_criterion, liutex,
    omega_criterion, liutex_omega, on a random 3D field and a 2D field.
(b) Burgers vortex (exact solution of Navier-Stokes): the criteria from the
    sampled field against their exact values from the analytic gradient, at
    N = 32, 64, 128 cells across 4 core radii: second order. Liutex
    R = 2 min(u_theta / r, du_theta/dr) where both are positive.
(c) 3D Taylor-Green vortex, Re = 400, N = 96, at t U / L = 7 (run by the
    solver): which cells each criterion marks as vortical, the exact
    inclusions Q > 0 => Delta > 0 and {R > 0} = {Delta > 0}, and a slice of
    each criterion (Figure 2).
(d) 2D: the identities Delta = (Q/3)^3 (Q = lambda_ci^2) and R = |omega| - sqrt(2)|S|
    for a divergence-free gradient, checked on an analytic 2D field.
"""
import argparse
import csv

import numpy as np

from common import HERE, OI, check, device, done, order, style

CSV = HERE / "vortex_criteria.csv"
NPZ = HERE / "vortex_criteria_slice.npz"
PNG = HERE / "vortex_criteria.png"


# ---------------------------------------------------------------------------
# NumPy formulas (guide section 3), on G[i, j] = du_i/dx_j, shape (3, 3, ...)
# ---------------------------------------------------------------------------
def parts(G):
    S = 0.5 * (G + np.swapaxes(G, 0, 1))
    W = 0.5 * (G - np.swapaxes(G, 0, 1))
    return S, W


def np_q(G):
    S, W = parts(G)
    return 0.5 * ((W**2).sum((0, 1)) - (S**2).sum((0, 1)))


def np_lambda2(G):
    S, W = parts(G)
    M = np.einsum("ik...,kj...->ij...", S, S) + np.einsum("ik...,kj...->ij...", W, W)
    M = np.moveaxis(M, (0, 1), (-2, -1))
    return np.linalg.eigvalsh(M)[..., 1]


def np_delta(G):
    """Discriminant of the depressed characteristic cubic, from numpy's eigenvalues."""
    A = np.moveaxis(G, (0, 1), (-2, -1))
    ev = np.linalg.eigvals(A)                        # independent of the code's invariants
    P = -ev.sum(-1)
    Q = (ev[..., 0] * ev[..., 1] + ev[..., 0] * ev[..., 2] + ev[..., 1] * ev[..., 2])
    R = -ev.prod(-1)
    P, Q, R = P.real, Q.real, R.real
    p = Q - P * P / 3
    q = 2 * P**3 / 27 - P * Q / 3 + R
    return q * q / 4 + p**3 / 27


def np_liutex(G):
    """Liutex vector R r (Liu et al. 2018) with numpy.linalg.eig; also w.r and lambda_ci."""
    A = np.moveaxis(G, (0, 1), (-2, -1))
    shp = A.shape[:-2]
    A = A.reshape(-1, 3, 3)
    ev, V = np.linalg.eig(A)
    w = np.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], -1)
    out, wr_all, lci_all = np.zeros((len(A), 3)), np.zeros(len(A)), np.zeros(len(A))
    cplx = np.abs(ev.imag).max(-1) > 0
    for n in np.flatnonzero(cplx):
        k = np.argmin(np.abs(ev[n].imag))            # the real eigenvalue
        r = V[n, :, k].real
        r /= np.linalg.norm(r)
        wr = w[n] @ r
        if wr < 0:
            r, wr = -r, -wr
        lci = np.abs(ev[n].imag).max()
        R = wr - np.sqrt(max(wr * wr - 4 * lci * lci, 0.0))
        out[n], wr_all[n], lci_all[n] = R * r, wr, lci
    return (np.moveaxis(out.reshape(shp + (3,)), -1, 0), wr_all.reshape(shp), lci_all.reshape(shp))


def np_omega(G, fluid):
    S, W = parts(G)
    a, b = (S**2).sum((0, 1)), (W**2).sum((0, 1))
    eps = 1e-3 * (b - a)[fluid].max()
    return b / (a + b + eps)


def np_omega_r(G, fluid):
    _, wr, lci = np_liutex(G)
    beta2 = 0.25 * wr**2
    alpha2 = 0.25 * np.maximum(wr**2 - 4 * lci**2, 0.0)
    eps = 1e-3 * (beta2 - alpha2)[fluid].max()
    return beta2 / (alpha2 + beta2 + eps)


def rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def part_a(dev):
    import lattiflow
    rng = np.random.default_rng(7)
    shape = (14, 12, 10)
    sim = lattiflow.Solver(shape, tau=0.8, device=dev)
    w = sim.add_boundary("wall")
    ids = np.where(rng.random(shape) < 0.15, w, 0).astype(np.uint8)
    sim.geometry = ids
    fluid = ids == 0
    x, y, z = np.indices(shape) * 2 * np.pi / np.array(shape)[:, None, None, None]
    # a smooth rotational field plus noise, so all eigen-structures occur
    u = np.stack([np.sin(x) * np.cos(y) * np.cos(z), -np.cos(x) * np.sin(y) * np.cos(z),
                  0.3 * np.sin(z) * np.cos(x)]) + 0.2 * rng.standard_normal((3,) + shape)
    G = sim.grad(u)                                   # tested in gradients.py
    errs = {"q_criterion": rel(sim.q_criterion(u), np_q(G)),
            "lambda2": rel(sim.lambda2(u), np_lambda2(G)),
            "delta_criterion": rel(sim.delta_criterion(u), np_delta(G)),
            "liutex": rel(sim.liutex(u), np_liutex(G)[0]),
            "omega_criterion": rel(sim.omega_criterion(u), np_omega(G, fluid)),
            "liutex_omega": rel(sim.liutex_omega(u), np_omega_r(G, fluid))}
    for k, e in errs.items():
        print(f"    3D {k:16s} max rel. difference {e:.1e}")
    D = sim.delta_criterion(u)
    print(f"    cells with complex eigenvalues: {(D[fluid] > 0).mean():.0%}")
    check(max(errs.values()) < 1e-8,
          f"(a) 3D criteria = NumPy formulas: max rel. diff {max(errs.values()):.1e} "
          "(Liutex: eigenvectors of nearly defective G lose digits)")
    # 2D
    sim2 = lattiflow.Solver((20, 18), tau=0.8, device=dev)
    u2 = rng.standard_normal((2, 20, 18))
    G2 = sim2.grad(u2)
    a, b, c, d = G2[0, 0], G2[0, 1], G2[1, 0], G2[1, 1]
    disc = (a - d) ** 2 + 4 * b * c
    lci2 = -disc / 4
    wz = c - b
    R2 = np.where(disc < 0, np.sign(wz) * (np.abs(wz) - np.sqrt(np.maximum(wz**2 - 4 * lci2, 0))), 0)
    G3 = np.zeros((3, 3) + G2.shape[2:])
    G3[:2, :2] = G2                                  # 2D: G padded with zeros
    e2 = max(rel(sim2.delta_criterion(u2), np_delta(G3)), rel(sim2.liutex(u2), R2))
    print(f"    2D delta (discriminant of the padded G) and signed Liutex: max rel. difference {e2:.1e}")
    check(e2 < 1e-13, f"(a) 2D Delta and Liutex = NumPy formulas: {e2:.1e}")
    return errs


# ---------------------------------------------------------------------------
# (b) Burgers vortex
# ---------------------------------------------------------------------------
def burgers(N, nz=12, a=0.2, gamma=6.0, delta=1.0, L=8.0):
    """Velocity and exact gradient of the Burgers vortex on an N x N x nz grid
    of spacing h = L / N (box [-L/2, L/2]^2)."""
    h = L / N
    x = (np.arange(N) - (N - 1) / 2) * h
    z = (np.arange(nz) - (nz - 1) / 2) * h
    X, Y, Z = np.meshgrid(x, x, z, indexing="ij")
    r2 = X**2 + Y**2
    e = np.exp(-r2 / delta**2)
    c = gamma / (2 * np.pi)
    f = c * (1 - e) / r2                           # u_theta / r
    # u = -a x / 2 - f y, v = -a y / 2 + f x, w = a z
    u = np.stack([-0.5 * a * X - f * Y, -0.5 * a * Y + f * X, a * Z])
    # d f / dx = f'(r2) 2 x with f'(r2) = c (e / (delta^2 r2) - (1 - e) / r2^2)
    fp = c * (e / (delta**2 * r2) - (1 - e) / r2**2)
    G = np.zeros((3, 3) + X.shape)
    G[0, 0] = -0.5 * a - fp * 2 * X * Y
    G[0, 1] = -f - fp * 2 * Y * Y
    G[1, 0] = f + fp * 2 * X * X
    G[1, 1] = -0.5 * a + fp * 2 * X * Y
    G[2, 2] = a
    ut_r = f                                       # u_theta / r
    dut = f + fp * 2 * r2                          # du_theta / dr = f + r df/dr
    R_exact = 2 * np.maximum(np.minimum(ut_r, dut), 0)
    return u, G, h, np.sqrt(r2), R_exact


def part_b(dev):
    import lattiflow
    rows = []
    for N in (32, 64, 128):
        u, G, h, r, R_exact = burgers(N)
        sim = lattiflow.Solver(u.shape[1:], tau=0.8, device=dev)
        inner = (slice(3, -3), slice(3, -3), slice(3, -3))   # away from the non-periodic edges
        core = (r < 0.8)[inner]                               # R smooth (min = u_theta / r there)
        e = {"q": rel(sim.q_criterion(u, dx=h)[inner], np_q(G)[inner]),
             "lambda2": rel(sim.lambda2(u, dx=h)[inner], np_lambda2(G)[inner]),
             "delta": rel(sim.delta_criterion(u, dx=h)[inner], np_delta(G)[inner]),
             "liutex": np.abs(sim.liutex_magnitude(u, dx=h)[inner][core] - R_exact[inner][core]).max()
             / R_exact.max()}
        Rz = sim.liutex(u, dx=h)[2][inner]
        rows.append(dict(N=N, h=h, **e))
        print(f"    N = {N:3d}: Q {e['q']:.2e}, lambda2 {e['lambda2']:.2e}, Delta {e['delta']:.2e}, "
              f"Liutex (core) {e['liutex']:.2e}; Liutex along z: min r_z R / R = "
              f"{(Rz[core] / np.maximum(sim.liutex_magnitude(u, dx=h)[inner][core], 1e-30)).min():.6f}")
    for key in ("q", "lambda2", "delta", "liutex"):
        p = order([r["h"] for r in rows], [r[key] for r in rows])
        check(abs(p[-1] - 2) < 0.15, f"(b) Burgers vortex, {key:7s}: orders {np.round(p, 3)} (expected 2)")
    return rows


# ---------------------------------------------------------------------------
# (c) 3D Taylor-Green
# ---------------------------------------------------------------------------
def part_c(dev, N=96, Re=400.0, U=0.05, t_star=7.0):
    import lattiflow
    L = N / (2 * np.pi)
    nu = U * L / Re
    sim = lattiflow.Solver((N, N, N), tau=3 * nu + 0.5, device=dev, collision="trt")
    x, y, z = np.indices((N, N, N)) / L
    u = U * np.stack([np.sin(x) * np.cos(y) * np.cos(z), -np.cos(x) * np.sin(y) * np.cos(z),
                      np.zeros_like(x)])
    rho = 1 + 3 * U * U / 16 * (np.cos(2 * x) + np.cos(2 * y)) * (np.cos(2 * z) + 2)
    sim.set_fields(rho, u)
    steps = int(round(t_star * L / U))
    sim.run(steps)
    print(f"    TG: N = {N}, Re = {Re:g}, tau = {3 * nu + 0.5:.5f}, {steps} steps (t U/L = {t_star})")
    w = sim.vorticity()
    crit = {"wmag": np.sqrt((w**2).sum(0)), "q": sim.q_criterion(), "lambda2": sim.lambda2(),
            "delta": sim.delta_criterion(), "liutex": sim.liutex_magnitude(),
            "omega": sim.omega_criterion(), "omega_r": sim.liutex_omega()}
    marks = {"Q > 0": crit["q"] > 0, "lambda2 < 0": crit["lambda2"] < 0,
             "Delta > 0": crit["delta"] > 0, "R > 0": crit["liutex"] > 0,
             "Omega > 0.52": crit["omega"] > 0.52, "Omega_R > 0.52": crit["omega_r"] > 0.52}
    frac = {k: v.mean() for k, v in marks.items()}
    for k, v in frac.items():
        print(f"    {k:15s} marks {v:6.1%} of the cells")
    q_in_d = (~marks["Q > 0"] | marks["Delta > 0"]).all()
    same = (marks["R > 0"] == marks["Delta > 0"]).mean()
    check(q_in_d, "(c) every cell with Q > 0 has Delta > 0 (exact for div u = 0: Delta = (Q/3)^3 + (R/2)^2)")
    check(same > 0.9999, f"(c) {{R > 0}} = {{Delta > 0}} on {same:.4%} of the cells")
    # does lambda2 < 0 contain Q > 0? (not exact: Jeong & Hussain 1995)
    both = (marks["Q > 0"] & ~marks["lambda2 < 0"]).mean()
    print(f"    cells with Q > 0 but lambda2 >= 0: {both:.2%}; "
          f"lambda2 < 0 but Q <= 0: {(marks['lambda2 < 0'] & ~marks['Q > 0']).mean():.2%}")
    # Liutex never exceeds the vorticity along r: R <= w.r <= |w|
    ratio = (crit["liutex"] / np.maximum(crit["wmag"], 1e-300))[marks["R > 0"]].max()
    check(ratio <= 1 + 1e-9, f"(c) R <= |omega| everywhere (max R / |omega| = {ratio:.6f})")
    # slice for the figure: the plane z = N/4 - 1 (cell-centred near z = pi/2 L)
    k = N // 4
    np.savez_compressed(NPZ, **{key: v[:, :, k] for key, v in crit.items()}, U=U, L=L)
    with open(CSV, "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["criterion", "fraction_marked"])
        for kk, v in frac.items():
            wtr.writerow([kk, f"{v:.6f}"])
    return frac


# ---------------------------------------------------------------------------
# (d) 2D identities
# ---------------------------------------------------------------------------
def part_d(dev, N=64):
    import lattiflow
    sim = lattiflow.Solver((N, N), tau=0.8, device=dev)
    k = 2 * np.pi / N
    x, y = np.indices((N, N)) * k
    # discretely divergence-free: u = D_y psi, v = -D_x psi with the code's own central
    # differences (they commute on a periodic grid, so D_x u + D_y v = 0 to round-off)
    psi = np.sin(x) * np.sin(y) + 0.4 * np.cos(2 * x) + 0.3 * np.sin(x + 2 * y)
    g = sim.grad(psi)
    u = np.stack([g[1], -g[0]])
    div = np.abs(sim.div(u)).max()
    q, d = sim.q_criterion(u), sim.delta_criterion(u)
    S = sim.strain_rate(field=u)
    w = sim.vorticity(u)
    R = sim.liutex(u)
    R_id = np.where(q > 0, np.sign(w) * (np.abs(w) - np.sqrt(2 * (S**2).sum((0, 1)))), 0.0)
    e1, e2 = rel(d, (q / 3) ** 3), rel(R, R_id)
    print(f"    2D field: max |div_h u| = {div:.1e}; Delta vs (Q/3)^3 {e1:.1e}; R vs |w| - sqrt(2)|S| {e2:.1e}")
    check(max(e1, e2) < 1e-12, "(d) 2D, div u = 0: Delta = (Q/3)^3 and R = sign(w)(|w| - sqrt(2)|S|)")


def plot():
    plt = style()
    d = np.load(NPZ)
    U, L = float(d["U"]), float(d["L"])
    tscale = L / U
    panels = (("wmag", r"(a) $|\boldsymbol{\omega}|$", "viridis", None),
              ("q", r"(b) $Q$, contour $Q = 0$", "RdBu_r", "q0"),
              ("lambda2", r"(c) $\lambda_2$, contour $\lambda_2 = 0$", "RdBu", "l0"),
              ("delta", r"(d) $\Delta^{1/3}$, contour $\Delta = 0$", "RdBu_r", "d0"),
              ("liutex", r"(e) Liutex $R$", "viridis", None),
              ("omega", r"(f) $\Omega$, contour $\Omega = 0.52$", "magma", "o52"))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for a, (key, title, cmap, cont) in zip(axs.ravel(), panels):
        v = d[key].T.copy()
        if key == "delta":
            v = np.cbrt(v)
        v = v * (tscale if key in ("wmag", "liutex") else tscale**2 if key in ("q", "lambda2") else
                 tscale**2 if key == "delta" else 1.0)
        if cmap in ("RdBu_r", "RdBu"):
            m = np.abs(v).max()
            im = a.imshow(v, origin="lower", cmap=cmap, vmin=-m, vmax=m)
        else:
            im = a.imshow(v, origin="lower", cmap=cmap)
        if cont is not None:
            lev = 0.52 if cont == "o52" else 0.0
            a.contour(d[key].T, levels=[lev], colors=OI["black"] if cmap != "magma" else OI["sky"],
                      linewidths=0.6)
        a.set_title(title)
        a.set_xticks([])
        a.set_yticks([])
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    fig.suptitle(r"3D Taylor–Green vortex, Re = 400, $tU/L = 7$, plane $z = \pi L/2$ "
                 r"(time unit $L/U$)", y=0.995)
    fig.tight_layout()
    fig.savefig(PNG)
    print("wrote", PNG)


def main():
    import lattiflow
    lattiflow.initialize(num_threads=4)
    dev = device()
    print(f"device {dev}")
    print("(a) code against NumPy formulas")
    part_a(dev)
    print("(b) Burgers vortex")
    part_b(dev)
    print("(c) 3D Taylor-Green")
    part_c(dev)
    print("(d) 2D identities")
    part_d(dev)
    plot()
    done()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    if ap.parse_args().plot:
        plot()
    else:
        main()
