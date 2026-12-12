"""Taylor-Green vortex decay (docs/lbm-guide.md §9.1, Figure 1).

    python docs/lbm/taylor_green.py            # run (GPU if available; about 1 min)
    python docs/lbm/taylor_green.py --plot     # redraw taylor_green.png from the CSV files
    python docs/lbm/taylor_green.py --device cpu

The 2D vortex on a periodic N x N grid (cell centres x = 0 .. N-1, k = 2 pi / N)

    u_x = -U cos(kx) sin(ky) e^{-2 nu k^2 t},   u_y = U sin(kx) cos(ky) e^{-2 nu k^2 t},
    p   = p0 - rho0 U^2 / 4 (cos 2kx + cos 2ky) e^{-4 nu k^2 t},   rho = 1 + (p - p0) / cs^2

is an exact solution of the incompressible Navier-Stokes equations.

Part A (taylor_green_nu.csv): the measured viscosity. For each tau the
amplitude A(t) of the vortex is fitted to exp(-2 nu k^2 t) over one e-folding
time; the fitted nu is compared with cs^2 (tau - 1/2) and with cs^2 tau.
N = 64, U = 0.01, D2Q9, plus D3Q19 and D3Q27 at tau = 0.8 (grid N x N x 1).

Part B (taylor_green_conv.csv): convergence of the velocity error at one
e-folding time, relative L2 norm, for N = 16 ... 256 in two scalings:
  diffusive : tau = 0.8 fixed, U = 0.64 / N   (Ma ~ 1/N, dt ~ dx^2)
  acoustic  : U = 0.1 fixed, Re = U N / nu = 20 fixed (tau grows with N)
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CS2 = 1 / 3
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}


def exact(N, U, nu, t, D):
    k = 2 * math.pi / N
    x = np.arange(N)
    X, Y = np.meshgrid(x, x, indexing="ij")
    decay = math.exp(-2 * nu * k * k * t)
    ux = -U * np.cos(k * X) * np.sin(k * Y) * decay
    uy = U * np.sin(k * X) * np.cos(k * Y) * decay
    rho = 1 - 0.75 * U * U * (np.cos(2 * k * X) + np.cos(2 * k * Y)) * decay ** 2
    if D == 3:
        z = np.zeros_like(ux)
        return rho[..., None], np.stack([ux, uy, z])[..., None]
    return rho, np.stack([ux, uy])


def run(N, tau, U, lattice="D2Q9", device="auto", precision="double", samples=20):
    """Times, amplitudes, final relative L2 error, solver; one e-folding time."""
    import lattiflow
    D = 2 if lattice == "D2Q9" else 3
    shape = (N, N) if D == 2 else (N, N, 1)
    sim = lattiflow.Solver(shape, lattice=lattice, tau=tau, device=device, precision=precision)
    nu = sim.viscosity
    k = 2 * math.pi / N
    t_end = max(samples, int(round(1 / (2 * nu * k * k))))
    rho0, u0 = exact(N, U, nu, 0, D)
    sim.set_fields(rho0, u0)
    pattern = u0[0] / U  # -cos(kx) sin(ky)
    times, amps = [0], [1.0]
    for s in range(1, samples + 1):
        n = round(s * t_end / samples)
        sim.run(n - sim.time_step)
        u = sim.velocity()
        times.append(n)
        amps.append(float((u[0] * pattern).sum() / (pattern * pattern).sum() / U))
    _, ue = exact(N, U, nu, t_end, D)
    err = float(np.sqrt(((u - ue) ** 2).sum() / (ue ** 2).sum()))
    return np.array(times), np.array(amps), err, sim


def fit_nu(times, amps, N):
    k = 2 * math.pi / N
    slope = np.polyfit(times[1:], np.log(amps[1:]), 1)[0]  # skip t = 0 (initial layer)
    return -slope / (2 * k * k)


def part_a(device):
    rows = []
    N, U = 64, 0.01
    cases = [("D2Q9", t) for t in (0.51, 0.55, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0, 3.0)]
    cases += [("D3Q19", 0.8), ("D3Q27", 0.8)]
    print("Part A: measured viscosity, N = 64, U = 0.01")
    print(f"{'lattice':7s} {'tau':>5s} {'steps':>7s} {'nu_meas':>10s} {'cs2(tau-1/2)':>13s} {'rel.err':>9s} {'cs2 tau':>8s}")
    for lattice, tau in cases:
        times, amps, _, sim = run(N, tau, U, lattice, device)
        nu_m = fit_nu(times, amps, N)
        nu_th = CS2 * (tau - 0.5)
        rel = nu_m / nu_th - 1
        print(f"{lattice:7s} {tau:5.2f} {times[-1]:7d} {nu_m:10.6f} {nu_th:13.6f} {rel:9.1e} {CS2 * tau:8.4f}")
        rows.append([lattice, tau, int(times[-1]), nu_m, nu_th, rel])
    with open(HERE / "taylor_green_nu.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["lattice", "tau", "steps", "nu_measured", "nu_theory", "rel_error"])
        wr.writerows(rows)
    print(f"device: {sim.device}")


def part_b(device):
    rows = []
    print("\nPart B: relative L2 error of u after one e-folding time")
    print(f"{'scaling':9s} {'N':>4s} {'tau':>7s} {'U':>8s} {'Ma':>7s} {'steps':>7s} {'error':>9s} {'order':>6s}")
    for scaling in ("diffusive", "acoustic"):
        prev = None
        for N in (16, 32, 64, 128, 256):
            if scaling == "diffusive":
                tau, U = 0.8, 0.64 / N
            else:
                U, Re = 0.1, 20.0
                tau = 0.5 + U * N / Re / CS2
            times, _, err, _ = run(N, tau, U, "D2Q9", device, samples=4)
            order = "" if prev is None else f"{math.log2(prev / err):6.2f}"
            print(f"{scaling:9s} {N:4d} {tau:7.4f} {U:8.5f} {U / math.sqrt(CS2):7.4f} {times[-1]:7d} {err:9.2e} {order:>6s}")
            rows.append([scaling, N, tau, U, int(times[-1]), err])
            prev = err
    with open(HERE / "taylor_green_conv.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scaling", "N", "tau", "U", "steps", "rel_L2_error"])
        wr.writerows(rows)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nu = list(csv.DictReader(open(HERE / "taylor_green_nu.csv")))
    conv = list(csv.DictReader(open(HERE / "taylor_green_conv.csv")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    tt = np.linspace(0.5, 3.1, 50)
    a.plot(tt, CS2 * (tt - 0.5), color=OI["black"], lw=1.2, label=r"$c_s^2(\tau - 1/2)$")
    a.plot(tt, CS2 * tt, color=OI["black"], lw=1.0, ls="--", label=r"$c_s^2\tau$ (no $-1/2$)")
    for lat, mk, col in (("D2Q9", "o", OI["blue"]), ("D3Q19", "s", OI["vermillion"]), ("D3Q27", "^", OI["green"])):
        r = [x for x in nu if x["lattice"] == lat]
        a.plot([float(x["tau"]) for x in r], [float(x["nu_measured"]) for x in r], mk, mfc="none",
               color=col, ms=7, mew=1.5, label=f"Lattiflow {lat}")
    a.set_xlabel(r"$\tau$")
    a.set_ylabel(r"measured $\nu$ (lattice units)")
    a.set_title("(a) viscosity from the decay rate")
    a.legend(frameon=False)
    for sc, mk, col in (("diffusive", "o", OI["blue"]), ("acoustic", "s", OI["orange"])):
        r = [x for x in conv if x["scaling"] == sc]
        N = np.array([float(x["N"]) for x in r])
        e = np.array([float(x["rel_L2_error"]) for x in r])
        lab = (r"diffusive: $\tau = 0.8$, $U \propto 1/N$" if sc == "diffusive"
               else r"acoustic: $U = 0.1$, Re $= 20$")
        b.loglog(N, e, mk + "-", mfc="none", color=col, ms=7, mew=1.5, label=lab)
    r = [x for x in conv if x["scaling"] == "diffusive"]
    N0, e0 = float(r[0]["N"]), float(r[0]["rel_L2_error"])
    NN = np.array([16, 256])
    b.loglog(NN, e0 * (NN / N0) ** -2, color=OI["black"], ls=":", lw=1, label=r"slope $-2$")
    b.set_xlabel("N (cells per wavelength)")
    b.set_ylabel(r"relative $L_2$ error of $\mathbf{u}$")
    b.set_title("(b) convergence")
    b.legend(frameon=False)
    for ax in (a, b):
        ax.tick_params(direction="in", which="both", top=True, right=True)
    fig.tight_layout()
    fig.savefig(HERE / "taylor_green.png", dpi=150)
    print(f"wrote {HERE / 'taylor_green.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSV files")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if not args.plot:
        part_a(args.device)
        part_b(args.device)
    plot()
