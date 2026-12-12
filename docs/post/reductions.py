"""Reductions and diagnostics: code against NumPy, boundary cells, double
accumulation, and the energy budget of a decaying Taylor-Green vortex
(docs/post-guide.md section 4, Figure 3).

    python docs/post/reductions.py          # run (about 70 s on a GPU), write CSVs + PNG
    python docs/post/reductions.py --plot   # redraw the figure from the CSV

(a) Every Solver.reduce operation (integrate, mean, volume, norm 1/2/inf,
    rms, max, min, plane_average, surface_integral, flux_through) against
    NumPy sums over the fluid cells, with walls, a porous zone, a box region
    and a mask, and dx != 1. Expected: equal to round-off.
(b) Single precision: a float32 array of 2^20 values near 1 summed by a
    single-precision solver (accumulated in double) against the exact float64
    sum and a float32 running sum.
(c) Discrete identity on a periodic grid: with central differences,
    sum S:S = sum |omega|^2 / 2 + sum (div_h u)^2 exactly, so
    integral of the dissipation = 2 nu (enstrophy + sum (div_h u)^2 dV).
(d) Energy budget of a 3D Taylor-Green vortex (N = 64, Re = 200):
    -dE/dt (centred difference of kinetic_energy) against the integrals of
    dissipation and 2 nu enstrophy, over time (Figure 3a); then at
    t U/L = 5 for N = 64, 96, 128 with finite-difference and exact (FFT)
    gradients: the budget closes at second order (Figure 3b).
"""
import argparse
import csv

import numpy as np

from common import HERE, OI, check, device, done, style

CSV = HERE / "reductions.csv"
PNG = HERE / "reductions.png"


def part_a(dev):
    import lattiflow
    rng = np.random.default_rng(11)
    shape = (20, 16, 12)
    sim = lattiflow.Solver(shape, tau=0.8, device=dev)
    wall = sim.add_boundary("wall")
    zone = sim.add_porous(0.5, 10.0)
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall                  # walls on y
    ids[rng.random(shape) < 0.1] = wall            # scattered solid cells
    ids[5:9, 5:9, 3:7] = zone                      # porous cells count as fluid
    sim.geometry = ids
    fluid = (ids == 0) | (ids >= 128)
    dx = 0.25
    f = rng.standard_normal(shape)
    u = rng.standard_normal((3,) + shape)
    dv = dx**3
    um = np.sqrt((u**2).sum(0))
    box = ((2, 3, 1), (15, None, 10))
    inbox = np.zeros(shape, bool)
    inbox[2:15, 3:, 1:10] = True
    mask = (rng.random(shape) < 0.5).astype(float)
    res = {}
    res["integrate"] = abs(sim.integrate(f, dx=dx) - f[fluid].sum() * dv)
    res["integrate vec"] = np.abs(sim.integrate(u, dx=dx) - u[:, fluid].sum(1) * dv).max()
    res["mean"] = abs(sim.mean(f) - f[fluid].mean())
    res["norm1"] = abs(sim.norm(u, 1, dx=dx) - um[fluid].sum() * dv)
    res["norm2"] = abs(sim.norm(u, 2, dx=dx) - np.sqrt((um[fluid] ** 2).sum() * dv))
    res["norm_inf"] = abs(sim.norm(u, np.inf) - um[fluid].max())
    res["rms"] = abs(sim.rms(u) - np.sqrt((um[fluid] ** 2).mean()))
    v, cell = sim.max(f)
    fm = np.where(fluid, f, -np.inf)
    res["max"] = abs(v - fm.max()) + (cell != np.unravel_index(fm.argmax(), shape))
    v, cell = sim.min(u)                            # vector: smallest magnitude
    um_f = np.where(fluid, um, np.inf)
    res["min |u|"] = abs(v - um_f.min()) + (cell != np.unravel_index(um_f.argmin(), shape))
    pa = sim.plane_average(f, axis=1)
    pa_ref = np.array([f[:, j][fluid[:, j]].mean() if fluid[:, j].any() else np.nan
                       for j in range(shape[1])])
    res["plane_average"] = np.nanmax(np.abs(pa - pa_ref)) + (np.isnan(pa) != np.isnan(pa_ref)).sum()
    nan_planes = np.flatnonzero(np.isnan(pa)).tolist()
    si = sim.surface_integral(u, axis=0, index=7, dx=dx)
    res["surface_integral"] = np.abs(si - u[:, 7][:, fluid[7]].sum(1) * dx**2).max()
    res["flux_through"] = abs(sim.flux_through(0, 7, u, dx=dx) - u[0, 7][fluid[7]].sum() * dx**2)
    res["box region"] = abs(sim.integrate(f, dx=dx, region=box) - f[fluid & inbox].sum() * dv)
    res["mask region"] = abs(sim.mean(f, region=mask) - f[fluid & (mask != 0)].mean())
    res["volume"] = abs(sim._reduce("volume", f, dx)[0] - fluid.sum() * dv)
    for k, e in res.items():
        print(f"    {k:17s} |code - NumPy| = {float(e):.1e}")
    print(f"    planes with no fluid cell (plane_average = NaN): y = {nan_planes}")
    worst = max(float(e) for e in res.values())
    check(worst < 1e-12, f"(a) all reductions = NumPy over fluid + porous cells: max diff {worst:.1e}")
    check(nan_planes == [0, shape[1] - 1], "(a) wall planes give NaN in plane_average")


def part_b(dev):
    import lattiflow
    n = 1024
    sim = lattiflow.Solver((n, n), tau=0.8, device=dev, precision="single")
    rng = np.random.default_rng(2)
    r32 = (1 + 1e-3 * rng.standard_normal((n, n))).astype(np.float32)
    exact = r32.astype(np.float64).sum()            # float64 sum of the float32 values
    code = sim.integrate(r32)                       # a float32 array, summed by the code
    run32 = np.cumsum(r32, dtype=np.float32)[-1]    # running float32 sum, as a naive loop would
    e_code, e_32 = abs(code - exact) / exact, abs(float(run32) - exact) / exact
    print(f"    sum of 2^20 float32 values near 1: code {code:.10f}, NumPy float64 {exact:.10f}, "
          f"float32 running sum {run32:.4f}")
    print(f"    relative errors: code {e_code:.1e}, float32 running sum {e_32:.1e}")
    check(e_code < 1e-14, f"(b) single-precision solver, double accumulation: rel. error {e_code:.1e}")


def part_c(dev):
    import lattiflow
    rng = np.random.default_rng(5)
    N = 24
    sim = lattiflow.Solver((N, N, N), tau=0.7, device=dev)
    u = rng.standard_normal((3, N, N, N))
    sim.set_fields(np.ones((N, N, N)), 0.01 * u)
    nu = sim.viscosity
    diss = sim.integrate("dissipation")
    ens = sim.enstrophy()
    div2 = (sim.div("velocity") ** 2).sum()
    e = abs(diss - 2 * nu * (ens + div2)) / diss
    print(f"    random 24^3 field: int eps = {diss:.6e}, 2 nu (enstrophy + sum div^2) = "
          f"{2 * nu * (ens + div2):.6e}, 2 nu enstrophy = {2 * nu * ens:.6e}")
    check(e < 1e-13, f"(c) integral of dissipation = 2 nu (enstrophy + sum (div_h u)^2): rel. diff {e:.1e}")
    ke = sim.kinetic_energy()
    v = sim.velocity()
    e2 = abs(ke - 0.5 * (v**2).sum()) / ke
    check(e2 < 1e-13, f"(c) kinetic_energy = sum |u|^2 / 2: rel. diff {e2:.1e}")


def taylor_green(dev, N, Re, U):
    import lattiflow
    L = N / (2 * np.pi)
    nu = U * L / Re
    sim = lattiflow.Solver((N, N, N), tau=3 * nu + 0.5, device=dev)
    x, y, z = np.indices((N, N, N)) / L
    u = U * np.stack([np.sin(x) * np.cos(y) * np.cos(z), -np.cos(x) * np.sin(y) * np.cos(z),
                      np.zeros_like(x)])
    rho = 1 + 3 * U * U / 16 * (np.cos(2 * x) + np.cos(2 * y)) * (np.cos(2 * z) + 2)
    sim.set_fields(rho, u)
    return sim, L, nu


def spectral_dissipation(v, nu):
    """2 nu sum S:S with exact (FFT) derivatives of the periodic grid field v (3, N, N, N)."""
    N = v.shape[1]
    k = 2 * np.pi * np.fft.fftfreq(N)
    K = np.meshgrid(k, k, k, indexing="ij")
    vh = np.fft.fftn(v, axes=(1, 2, 3))
    G = np.array([[np.real(np.fft.ifftn(1j * K[j] * vh[i])) for j in range(3)] for i in range(3)])
    S = 0.5 * (G + G.transpose(1, 0, 2, 3, 4))
    return 2 * nu * (S**2).sum()


def part_d(dev, N=64, Re=200.0, U=0.04, t_end=6.0):
    sim, L, nu = taylor_green(dev, N, Re, U)
    T = L / U
    rows = []
    every = int(round(0.25 * T))
    while sim.time_step < t_end * T:
        sim.run(every - 1)
        e0 = sim.kinetic_energy()
        sim.run(1)
        eps, ens, e1 = sim.integrate("dissipation"), sim.enstrophy(), sim.kinetic_energy()
        sim.run(1)
        e2 = sim.kinetic_energy()
        # E per unit volume in units of U^2; rates in U^3 / L per unit volume
        V = N**3
        scale = U**3 / L * V
        rows.append(dict(t=(sim.time_step - 1) / T, E=e1 / (U * U * V), dEdt=-(e2 - e0) / 2 / scale,
                         eps=eps / scale, ens2nu=2 * nu * ens / scale))
    with open(CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.8e}" for k, v in r.items()})
    for r in rows[::4]:
        print(f"    t U/L = {r['t']:5.2f}: E = {r['E']:.5f}, -dE/dt = {r['dEdt']:.5f}, "
              f"int eps = {r['eps']:.5f}, 2 nu enstrophy = {r['ens2nu']:.5f}")
    late = [r for r in rows if r["t"] > 1.0]
    err2 = max(abs(r["ens2nu"] / r["eps"] - 1) for r in late)
    check(err2 < 0.01, f"(d) TG: 2 nu enstrophy = int eps within {err2:.2%} (periodic box, small div u)")
    # resolution study at t U/L = 5: finite-difference and exact (FFT) gradients
    print("    at t U/L = 5: -dE/dt over int eps, with finite-difference and FFT gradients")
    dev_fd, dev_sp, Ns = [], [], (64, 96, 128)
    for n in Ns:
        sim, L, nu = taylor_green(dev, n, Re, U)
        sim.run(int(round(5 * L / U)) - 1)
        e0 = sim.kinetic_energy()
        sim.run(1)
        eps_fd, eps_sp = sim.integrate("dissipation"), spectral_dissipation(sim.velocity(), nu)
        sim.run(1)
        dEdt = -(sim.kinetic_energy() - e0) / 2
        dev_fd.append(dEdt / eps_fd - 1)
        dev_sp.append(dEdt / eps_sp - 1)
        print(f"      N = {n:3d}: fd {dEdt / eps_fd:.4f}, FFT {dEdt / eps_sp:.4f}")
    p_fd = np.log(dev_fd[0] / dev_fd[-1]) / np.log(Ns[-1] / Ns[0])
    p_sp = np.log(dev_sp[0] / dev_sp[-1]) / np.log(Ns[-1] / Ns[0])
    with open(HERE / "reductions_resolution.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "dEdt_over_eps_fd", "dEdt_over_eps_fft"])
        for n, a, b in zip(Ns, dev_fd, dev_sp):
            w.writerow([n, f"{1 + a:.6f}", f"{1 + b:.6f}"])
    check(p_fd > 1.7, f"(d) fd dissipation deficit {dev_fd[0]:.1%} -> {dev_fd[-1]:.1%}: order {p_fd:.2f}")
    check(dev_sp[-1] < 0.01, f"(d) with exact gradients -dE/dt = int eps within {dev_sp[-1]:.1%} at N = 128 "
          f"(order {p_sp:.2f})")


def plot():
    plt = style()
    d = np.genfromtxt(CSV, delimiter=",", names=True)
    r = np.genfromtxt(HERE / "reductions_resolution.csv", delimiter=",", names=True)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a = ax[0]
    a.plot(d["t"], d["dEdt"], "-", color=OI["black"], label=r"$-\mathrm{d}E/\mathrm{d}t$")
    a.plot(d["t"], d["eps"], "o", color=OI["blue"], mfc="none", ms=4,
           label=r"$\int 2\nu S{:}S\,\mathrm{d}V$ (fd)")
    a.plot(d["t"], d["ens2nu"], "x", color=OI["orange"], ms=4, label=r"$2\nu\times$enstrophy (fd)")
    a.set_xlabel(r"$tU/L$")
    a.set_ylabel(r"rate $/\,(U^3 V/L)$")
    a.set_title("(a) 3D Taylor–Green, Re = 200, $N = 64$")
    a.legend(frameon=False)
    a = ax[1]
    a.loglog(r["N"], r["dEdt_over_eps_fd"] - 1, "o-", color=OI["blue"], mfc="none",
             label="finite-difference gradients")
    a.loglog(r["N"], r["dEdt_over_eps_fft"] - 1, "s-", color=OI["orange"], mfc="none",
             label="exact (FFT) gradients")
    n = r["N"]
    a.loglog(n, 0.6 * (r["dEdt_over_eps_fft"][0] - 1) * (n / n[0]) ** -2.0, ":", color="0.4")
    a.text(n[1], 0.35 * (r["dEdt_over_eps_fft"][0] - 1) * (n[1] / n[0]) ** -2.0, "slope $-2$",
           color="0.3")
    a.set_xticks(n)
    a.set_xticks([], minor=True)
    a.set_xticklabels([str(int(v)) for v in n])
    a.set_xlabel("cells per $2\\pi L$, $N$")
    a.set_ylabel(r"$(-\mathrm{d}E/\mathrm{d}t)\,/\int\varepsilon\,\mathrm{d}V - 1$")
    a.set_title(r"(b) at $tU/L = 5$")
    a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PNG)
    print("wrote", PNG)


def main():
    import lattiflow
    lattiflow.initialize(num_threads=4)
    dev = device()
    print(f"device {dev}")
    print("(a) reductions against NumPy")
    part_a(dev)
    print("(b) single precision, double accumulation")
    part_b(dev)
    print("(c) dissipation, enstrophy, divergence")
    part_c(dev)
    print("(d) Taylor-Green energy budget")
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
