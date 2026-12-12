"""Advection-diffusion of a Gaussian pulse in a uniform flow.

    python docs/scalar_porous/advection_diffusion.py          # run (about 20 s on the CPU), write CSV + PNG
    python docs/scalar_porous/advection_diffusion.py --plot   # plot only, from advection_diffusion.csv

Periodic 256 x 256 box, uniform flow (U, 0), one D2Q5 scalar with tau_s = 0.8
(D = 0.1). The pulse C = 1 + A exp(-r^2 / (2 s0^2)), s0 = 6, starts at
x0 = 64 and is carried for T = 1000 steps (up to 200 cells at U = 0.2).
Exact solution: the same Gaussian (with its periodic images), centred at
x0 + U t, with s_x^2 = s0^2 + 2 D_x t and s_y^2 = s0^2 + 2 D_y t.

With a linear equilibrium (no u u term) the Chapman-Enskog expansion gives
an anisotropic diffusivity (guide §3.4):
    D_eff = D I - (tau_s - 1/2) u u,
so along the flow D_x = (tau_s - 1/2)(cs2 - U^2) and across it D_y = D. The
script measures D_x and D_y from the growth of the variances and compares
the field with both exact solutions (D_x = D, and D_x from the formula).
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "advection_diffusion.csv")
PNG = os.path.join(HERE, "advection_diffusion.png")
NX, NY, S0, TAU_S, T = 256, 256, 6.0, 0.8, 1000
CS2 = 1 / 3
D = CS2 * (TAU_S - 0.5)
US = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]


def gaussian(x0, y0, sx2, sy2, A=1.0):
    x, y = np.indices((NX, NY), dtype=float)
    out = np.ones((NX, NY))
    for kx in (-1, 0, 1):
        for ky in (-1, 0, 1):
            dx, dy = x - x0 + kx * NX, y - y0 + ky * NY
            out += A * S0**2 / np.sqrt(sx2 * sy2) * np.exp(-dx**2 / (2 * sx2) - dy**2 / (2 * sy2))
    return out


def variances(C, xc, yc):
    """Variances of C - 1 about (xc, yc), with minimal-image distances."""
    x, y = np.indices((NX, NY), dtype=float)
    dx = (x - xc + NX / 2) % NX - NX / 2
    dy = (y - yc + NY / 2) % NY - NY / 2
    m = C - 1
    return (m * dx**2).sum() / m.sum(), (m * dy**2).sum() / m.sum()


def run(U):
    import lattiflow
    sim = lattiflow.Solver((NX, NY), tau=0.8, device="cpu")
    sim.set_uniform(1.0, (U, 0.0))
    sim.add_scalar(D)
    x0, y0 = NX / 4, NY / 2
    sim.set_scalar(gaussian(x0, y0, S0**2, S0**2))
    T1 = T // 2
    sim.run(T1)
    vx1, vy1 = variances(sim.scalar(), x0 + U * T1, y0)
    sim.run(T - T1)
    C = sim.scalar()
    xc = x0 + U * T
    vx2, vy2 = variances(C, xc, y0)
    Dx, Dy = (vx2 - vx1) / (2 * (T - T1)), (vy2 - vy1) / (2 * (T - T1))
    Dx_pred = (TAU_S - 0.5) * (CS2 - U**2)
    e_naive = np.linalg.norm(C - gaussian(xc, y0, S0**2 + 2 * D * T, S0**2 + 2 * D * T))
    e_aniso = np.linalg.norm(C - gaussian(xc, y0, S0**2 + 2 * Dx_pred * T, S0**2 + 2 * D * T))
    norm = np.linalg.norm(gaussian(xc, y0, S0**2 + 2 * D * T, S0**2 + 2 * D * T) - 1)
    # centre of mass, minimal image, to check the advection speed
    x = np.indices((NX, NY), dtype=float)[0]
    dxm = ((x - xc + NX / 2) % NX - NX / 2)
    shift = ((C - 1) * dxm).sum() / (C - 1).sum()
    return Dx, Dy, Dx_pred, e_naive / norm, e_aniso / norm, shift, C


def compute():
    import lattiflow
    lattiflow.initialize(num_threads=8)
    rows, fields = [], {}
    for U in US:
        Dx, Dy, Dxp, en, ea, shift, C = run(U)
        rows.append((U, U / D, Dx, Dy, Dxp, en, ea, shift))
        fields[U] = C
        print(f"U = {U:.2f} (cell Peclet {U / D:.2f}): D_x = {Dx:.5f} (formula {Dxp:.5f}), "
              f"D_y = {Dy:.5f} (D = {D:.5f}); error vs exact with D: {en:.2e}, "
              f"with D_x formula: {ea:.2e}; centre offset {shift:.1e} cells")
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["U", "Pe_cell", "Dx", "Dy", "Dx_formula", "err_isotropic", "err_anisotropic",
                    "centre_offset"])
        w.writerows(rows)
    np.save(os.path.join(HERE, "advection_diffusion_field.npy"), fields[0.1])


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(CSV)))
    U = np.array([float(r["U"]) for r in rows])
    Dx, Dy = np.array([float(r["Dx"]) for r in rows]), np.array([float(r["Dy"]) for r in rows])
    en = np.array([float(r["err_isotropic"]) for r in rows])
    ea = np.array([float(r["err_anisotropic"]) for r in rows])
    uu = np.linspace(0, US[-1], 50)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    f = os.path.join(HERE, "advection_diffusion_field.npy")
    if os.path.exists(f):
        C = np.load(f)
        ax[0].imshow(C.T, origin="lower", cmap="viridis")
        ax[0].set_title(f"(a) C after {T} steps, U = 0.1")
        ax[0].set_xlabel("x")
        ax[0].set_ylabel("y")
    ax[1].plot(U, Dx / D, "o", color="#D55E00", mfc="none", label="measured D_x / D (along u)")
    ax[1].plot(U, Dy / D, "s", color="#0072B2", mfc="none", label="measured D_y / D (across)")
    ax[1].plot(uu, 1 - uu**2 / CS2, "-", color="#D55E00", label="1 − U²/c_s²")
    ax[1].axhline(1, color="#0072B2", ls="--", lw=1)
    ax[1].set_xlabel("U")
    ax[1].set_ylabel("effective diffusivity / D")
    ax[1].set_title(f"(b) D2Q5, τ_s = {TAU_S}")
    ax[1].legend(fontsize=8)
    ax[2].semilogy(U, en, "o-", color="#E69F00", mfc="none", label="vs exact with D (isotropic)")
    ax[2].semilogy(U, ea, "s-", color="#009E73", mfc="none", label="vs exact with D_x = (τ_s−½)(c_s²−U²)")
    ax[2].set_xlabel("U")
    ax[2].set_ylabel("relative L2 error")
    ax[2].set_title("(c) error of the field")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PNG, dpi=120)
    print(f"saved {PNG}")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        compute()
    plot()
