"""LattiFlow vs the formulas of docs/multiphase-guide.md.

    python check_formulas.py          (from docs/multiphase; about 10 s on a CPU)

Parts 1-4 check the formulas of the guide with NumPy alone; parts 5-7 run
the solver (CPU, double precision) and compare with phase_numpy.py.

1. Free energy (§3.2): beta = 12 sigma / W and kappa = 3 sigma W / 2 give the
   profile width sqrt(8 kappa / beta) = W and the tension sqrt(2 kappa beta) / 6
   = kappa int phi'^2 dx = sigma; mu_phi of the tanh profile is zero.
2. Conservative Allen-Cahn (§2.2): the tanh profile has
   |grad phi| = 4 phi (1 - phi) / W, so the flux M (grad phi - 4 phi (1 - phi)/W n)
   vanishes; the interface width 0.12 < phi < 0.88 is W.
3. Discrete operators (§2.5): grad and lap of phase_gradients() on D2Q9 and
   D3Q19 vs the exact ones for a smooth field; their leading errors are
   (1/6) grad lap phi and (1/12) lap lap phi (isotropic); the normal of a
   circle.
4. Moments (§2.4, §3.4): sum / first / second moments of h^eq, R_i, g^eq, F_i.
5. Initial state: set_phase() stores g_i = w_i p*, h_i = w_i phi.
6. Time steps: 1 and 10 steps of LattiFlow vs step() of phase_numpy.py on
   D2Q9 (with walls), D3Q19 and D3Q27: populations g, phase, density,
   pressure, velocity; the phase mass sum(phi) is conserved. The drop touches
   the lower wall, with a contact angle of 60 degrees (§2.6); the upper has 90.
7. Surface tension force (§3.3): from rest with p = 0 the first step gives
   u = (mu_phi grad phi + F_mu) / (2 rho_m); the code's velocity() vs NumPy.
"""
import numpy as np

import lattiflow as lf
from phase_numpy import (CS2, chemical_potential, feq, gradients, initial, params,
                         pressure_eq, properties, step, velocity_set)

failed = []


def report(label, value, tol=1e-12):
    flag = "ok" if value < tol else "MISMATCH"
    if flag != "ok":
        failed.append(label)
    print(f"   {label:58s} {value:9.1e}  {flag}")


def part1():
    print("1. free energy: beta, kappa <-> sigma, W")
    for sigma, W in ((1e-3, 4.0), (5e-2, 3.0), (1e-4, 8.0)):
        beta, kappa = 12 * sigma / W, 1.5 * sigma * W
        report("width sqrt(8 kappa / beta) - W", abs(np.sqrt(8 * kappa / beta) - W))
        report("sigma: sqrt(2 kappa beta) / 6 - sigma (rel.)", abs(np.sqrt(2 * kappa * beta) / 6 / sigma - 1))
        x = np.linspace(-20 * W, 20 * W, 400001)
        phi = 0.5 + 0.5 * np.tanh(2 * x / W)
        dphi = (1 / W) / np.cosh(2 * x / W) ** 2              # exact phi'
        trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 / 1
        integral = kappa * trapezoid(dphi ** 2, x)
        report("sigma: kappa int phi'^2 dx - sigma (rel.)", abs(integral / sigma - 1), 1e-9)
        d2phi = -(4 / W ** 2) * np.tanh(2 * x / W) / np.cosh(2 * x / W) ** 2
        mu = 4 * beta * phi * (phi - 1) * (phi - 0.5) - kappa * d2phi
        report("mu_phi(tanh) / (beta) (max)", np.abs(mu).max() / beta)


def part2():
    print("2. conservative Allen-Cahn: the tanh profile is its equilibrium")
    for W in (3.0, 4.0, 5.0):
        x = np.linspace(-6 * W, 6 * W, 200001)
        phi = 0.5 + 0.5 * np.tanh(2 * x / W)
        dphi = (1 / W) / np.cosh(2 * x / W) ** 2
        report("phi' - 4 phi (1 - phi) / W (max)", np.abs(dphi - 4 * phi * (1 - phi) / W).max())
        lo, hi = 0.5 + 0.5 * np.tanh(-1.0), 0.5 + 0.5 * np.tanh(1.0)
        width = np.interp(hi, phi, x) - np.interp(lo, phi, x)
        report(f"width between phi = {lo:.3f} and {hi:.3f} minus W", abs(width - W), 1e-6)


def part3():
    print("3. discrete gradient and Laplacian (phase_gradients)")
    for name, n in (("D2Q9", 64), ("D3Q19", 32)):
        c, w = velocity_set(name)
        D = c.shape[1]
        rows = []
        for m in (1, 2, 4):
            k = 2 * np.pi * m / n
            X = np.meshgrid(*[np.arange(n)] * D, indexing="ij")
            # a field with all second derivatives: sin(k x) sin(k y) (+ z)
            phi = np.sin(k * X[0] + 0.3) * np.sin(k * X[1] + 0.7) * (np.cos(k * X[2]) if D == 3 else 1)
            wall = np.zeros(phi.shape, bool)
            grad, lap = gradients(phi, wall, c, w)
            kk = D * k * k if D == 3 else 2 * k * k
            exact_lap = -kk * phi
            # d/dx phi
            gx = k * np.cos(k * X[0] + 0.3) * np.sin(k * X[1] + 0.7) * (np.cos(k * X[2]) if D == 3 else 1)
            e_g = np.abs(grad[0] - gx).max() / np.abs(gx).max()
            e_l = np.abs(lap - exact_lap).max() / np.abs(exact_lap).max()
            # predicted leading errors: (1/6) d/dx lap = -(kk/6) gx ; (1/12) lap lap = kk^2/12 phi
            r_g = np.abs(grad[0] - gx).max() / (kk / 6 * np.abs(gx).max())
            r_l = np.abs(lap - exact_lap).max() / (kk ** 2 / 12 * np.abs(phi).max())
            rows.append((m, e_g, e_l, r_g, r_l))
        print(f"   {name}: modes m (k = 2 pi m / {n}), rel. errors and error / leading term")
        for m, e_g, e_l, r_g, r_l in rows:
            print(f"      m = {m}: grad {e_g:.3e} (ratio {r_g:.4f})   lap {e_l:.3e} (ratio {r_l:.4f})")
        report(f"{name}: (error / predicted leading term) - 1 at m = 1", max(abs(rows[0][3] - 1), abs(rows[0][4] - 1)), 2e-2)

    # the normal of a circle (D2Q9): direction error of n = grad phi / |grad phi|
    c, w = velocity_set("D2Q9")
    n_, R, W = 128, 20.0, 4.0
    x, y = np.meshgrid(np.arange(n_) + 0.5 - n_ / 2, np.arange(n_) + 0.5 - n_ / 2, indexing="ij")
    r = np.hypot(x, y)
    phi = 0.5 - 0.5 * np.tanh(2 * (r - R) / W)
    grad, _ = gradients(phi, np.zeros(phi.shape, bool), c, w)
    band = np.abs(r - R) < W
    ang = np.arccos(np.clip(-(grad[0] * x + grad[1] * y)[band] / (np.hypot(grad[0], grad[1])[band] * r[band]), -1, 1))
    print(f"   circle R = {R:g}, W = {W:g}: largest angle between n and the radius in |r - R| < W: "
          f"{np.degrees(ang.max()):.2e} degrees")
    report("normal of a circle: angle error (rad)", ang.max(), 1e-2)


def part4():
    print("4. moments of h^eq, R_i, g^eq, F_i")
    rng = np.random.default_rng(1)
    for name in ("D2Q9", "D3Q19", "D3Q27"):
        c, w = velocity_set(name)
        D = c.shape[1]
        cf = c.astype(float)
        I = np.eye(D)
        phi, ps, rho = 0.3, 0.02, 4.0
        u = 0.05 * rng.standard_normal(D)
        F = 1e-3 * rng.standard_normal(D)
        n = rng.standard_normal(D)
        n /= np.linalg.norm(n)
        theta = 4 * phi * (1 - phi) / 4.0
        heq = feq(np.array(phi), u.reshape(D), c, w)
        R = w * theta * (cf @ n)
        geq = pressure_eq(np.array(ps), u.reshape(D), c, w)
        Fi = 3 * w * (cf @ F) / rho
        m2 = lambda f: np.einsum("ia,ib,i->ab", cf, cf, f)
        report(f"{name}: sum h^eq - phi, sum c h^eq - phi u",
               max(abs(heq.sum() - phi), np.abs(cf.T @ heq - phi * u).max()))
        report(f"{name}: sum c c h^eq - phi (cs2 I + u u)", np.abs(m2(heq) - phi * (CS2 * I + np.outer(u, u))).max())
        report(f"{name}: sum R_i, sum c R_i - cs2 theta n", max(abs(R.sum()), np.abs(cf.T @ R - CS2 * theta * n).max()))
        report(f"{name}: sum g^eq - p*, sum c g^eq - u", max(abs(geq.sum() - ps), np.abs(cf.T @ geq - u).max()))
        report(f"{name}: sum c c g^eq - (p* cs2 I + u u)", np.abs(m2(geq) - (ps * CS2 * I + np.outer(u, u))).max())
        report(f"{name}: sum F_i, sum c F_i - F/rho, sum c c F_i",
               max(abs(Fi.sum()), np.abs(cf.T @ Fi - F / rho).max(), np.abs(m2(Fi)).max()))


def smooth_drop(shape, centre, R, W, rng):
    """A slightly irregular heavy drop (phi = 1 inside) and a pressure field."""
    D = len(shape)
    X = np.meshgrid(*[np.arange(s) + 0.5 for s in shape], indexing="ij")
    r = np.sqrt(sum((X[a] - centre[a]) ** 2 for a in range(D)))
    th = np.arctan2(X[1] - centre[1], X[0] - centre[0])
    phi = 0.5 - 0.5 * np.tanh(2 * (r - R * (1 + 0.1 * np.cos(3 * th))) / W)
    phi += 0.01 * rng.standard_normal(shape)  # also slightly outside [0, 1]
    p = 1e-3 * rng.standard_normal(shape)
    return phi, p


def compare(sim, g, out, wall, label, D):
    fl = ~wall
    report(f"{label}: populations() - g*", np.abs(sim.populations()[fl] - g[fl]).max())
    report(f"{label}: phase() - phi", np.abs(sim.phase()[fl] - out["phi"][fl]).max())
    report(f"{label}: density() - rho(phi) (rel.)", np.abs(sim.density()[fl] / out["rho"][fl] - 1).max())
    report(f"{label}: pressure() - p", np.abs(sim.pressure()[fl] - out["p"][fl]).max())
    v = sim.velocity()
    report(f"{label}: velocity() - u", max(np.abs(v[a][fl] - out["u"][a][fl]).max() for a in range(D)))


def part5to7():
    rng = np.random.default_rng(7)
    cases = (("D2Q9", (40, 34), True, 1000.0), ("D2Q9", (36, 36), False, 10.0),
             ("D3Q19", (18, 16, 14), False, 100.0), ("D3Q27", (16, 16, 12), True, 1000.0))
    for name, shape, walls, ratio in cases:
        c, w = velocity_set(name)
        D = c.shape[1]
        print(f"{name}  grid {shape}  density ratio {ratio:g}  walls: {'60 and 90 degrees' if walls else 'none'}")
        sim = lf.Solver(shape, lattice=name, device="cpu", precision="double")
        wall, angle = np.zeros(shape, bool), np.full(shape, 90.0)
        if walls:
            ids = np.zeros(shape, np.uint8)
            ids[:, 0], ids[:, -1] = sim.add_boundary("wall", contact_angle=60), sim.add_boundary("wall")
            sim.geometry = ids
            wall, angle[:, 0] = ids != 0, 60.0
        pp = params(1.0, ratio, 0.05, 0.01, 2e-3, 4.0, 0.03, g=[1e-6, -2e-6, 1e-6][:D], f=[0, 3e-6, 0][:D], angle=angle)
        sim.add_phase_field(pp["rho_l"], pp["rho_h"], pp["nu_l"], pp["nu_h"], 2e-3, 4.0, 0.03)
        sim.gravity = [1e-6, -2e-6, 1e-6][:D]
        sim.body_force = [0, 3e-6, 0][:D]
        centre = [s / 2 for s in shape]
        if walls:
            centre[1] = shape[1] / 4                    # so low that the drop touches the wall
        phi0, p0 = smooth_drop(shape, centre, shape[0] / 4, 4.0, rng)

        # 5. initial state
        sim.set_phase(phi0, p0)
        g, h = initial(phi0, p0, wall, pp, w)
        fl = ~wall
        report("5. set_phase(): populations() - w_i p*", np.abs(sim.populations()[fl] - g[fl]).max())

        # 6. steps, starting from non-equilibrium g so that the stress is not zero
        g = g + 1e-4 * rng.standard_normal(g.shape)
        sim.set_populations(g)
        mass0 = None
        for n_steps in (1, 9):
            for _ in range(n_steps):
                g, h, out = step(g, h, wall, pp, c, w)
            sim.run(n_steps)
            compare(sim, g, out, wall, f"6. after {1 if n_steps == 1 else 10:2d} steps", D)
            mass = sim.phase()[fl].sum()
            mass0 = mass if mass0 is None else mass0
        report("6. phase mass: |sum phi(10) / sum phi(1) - 1|", abs(mass / mass0 - 1))

        # 7. the surface tension force from one step at rest, p = 0, no gravity
        sim.gravity = [0.0] * D
        sim.body_force = [0.0] * D
        pp0 = params(1.0, ratio, 0.05, 0.01, 2e-3, 4.0, 0.03, angle=angle)
        sim.set_phase(phi0)
        g, h = initial(phi0, np.zeros(shape), wall, pp0, w)
        g, h, out = step(g, h, wall, pp0, c, w)
        sim.run(1)
        phi, v = sim.phase(), sim.velocity()
        grad, lap = gradients(phi, wall, c, w, pp0["k"])   # from the code's phi
        rho_m, _ = properties(pp0, phi + lap / 4)
        Fs = chemical_potential(pp0, phi, lap) * grad
        Fmu = out["F"] - Fs                     # the viscous part, O(u^2)
        err = max(np.abs(2 * rho_m * v[a] - Fs[a] - Fmu[a])[fl].max() for a in range(D))
        report("7. 2 rho_m u - (mu grad phi + F_mu) (code's phi, u)", err / np.abs(Fs).max())
        print(f"      |F_mu| / |mu grad phi| = {np.abs(Fmu).max() / np.abs(Fs).max():.1e}")


def main():
    part1()
    part2()
    part3()
    part4()
    part5to7()
    print("all checks passed" if not failed else f"FAILED: {sorted(set(failed))}")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
