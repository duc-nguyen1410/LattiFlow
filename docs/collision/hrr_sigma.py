"""HRR: what the blend parameter sigma (hrr_sigma) changes.

    python docs/collision/hrr_sigma.py      # writes docs/collision/hrr_sigma.csv; a minute on a GPU

1. Under-resolved turbulence: 3D Taylor-Green vortex, D3Q19 32^3, U = 0.1,
   Re = U N / nu = 19 200 (tau = 0.5005), run to t* = t U k = 20 (1019
   steps). Mean kinetic energy E / E0 at t* = 5, 10, 20 (nan = blew up).
2. Accuracy on a resolved flow: 2D Taylor-Green vortex, D2Q9, N = 16, 32,
   64, U = 0.64 / N, tau = 0.8, run to t = 0.25 / (nu k^2) (a quarter of the
   viscous time). Relative L2 error of the velocity against the exact decaying
   vortex; the observed order between N = 32 and 64.
"""
import csv
import os

import numpy as np

import lattiflow

HERE = os.path.dirname(os.path.abspath(__file__))
SIGMAS = [1.0, 0.995, 0.98, 0.9, 0.5, 0.0]


def tgv3d(sigma, N=32, U=0.1, Re=19200, checks=(5, 10, 20)):
    tau = 0.5 + 3 * U * N / Re
    s = lattiflow.Solver((N, N, N), tau=tau, device="auto", collision="hrr", hrr_sigma=sigma)
    k = 2 * np.pi / N
    X, Y, Z = np.meshgrid(*(np.arange(N) * k,) * 3, indexing="ij")
    u = np.zeros((3, N, N, N))
    u[0] = U * np.sin(X) * np.cos(Y) * np.cos(Z)
    u[1] = -U * np.cos(X) * np.sin(Y) * np.cos(Z)
    s.set_fields(np.ones((N, N, N)), u)
    e0, done, out = (u * u).sum(), 0, []
    for t in checks:
        steps = int(round(t / (U * k)))
        s.run(steps - done)
        done = steps
        v = s.velocity()
        out.append(float((v * v).sum() / e0) if np.all(np.isfinite(v)) else float("nan"))
    return out


def tg2d_error(sigma, N, tau=0.8):
    U = 0.64 / N
    s = lattiflow.Solver((N, N), tau=tau, device="auto", collision="hrr", hrr_sigma=sigma)
    nu, k = s.viscosity, 2 * np.pi / N
    X, Y = np.meshgrid(np.arange(N) * k, np.arange(N) * k, indexing="ij")
    u = np.stack([-U * np.cos(X) * np.sin(Y), U * np.sin(X) * np.cos(Y)])
    p = -0.25 * U * U * (np.cos(2 * X) + np.cos(2 * Y))
    s.set_fields(1 + 3 * p, u)
    steps = int(round(0.25 / (nu * k * k)))
    s.run(steps)
    exact = u * np.exp(-2 * nu * k * k * steps)
    return float(np.sqrt(((s.velocity() - exact) ** 2).sum() / (exact ** 2).sum()))


def main():
    rows = []
    for sigma in SIGMAS:
        e = tgv3d(sigma)
        err = [tg2d_error(sigma, N) for N in (16, 32, 64)]
        order = np.log2(err[1] / err[2])
        rows.append([sigma] + [f"{x:.4f}" for x in e] + [f"{x:.3e}" for x in err] + [f"{order:.2f}"])
        print(f"sigma = {sigma:5.3f}  TGV Re 19200 32^3: E/E0 = {e[0]:.4f} {e[1]:.4f} {e[2]:.4f} "
              f"(t* = 5, 10, 20)   2D TG error N = 16/32/64: "
              f"{err[0]:.3e} {err[1]:.3e} {err[2]:.3e}  order {order:.2f}", flush=True)
    with open(os.path.join(HERE, "hrr_sigma.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sigma", "E_t5", "E_t10", "E_t20", "tg2d_err_16", "tg2d_err_32", "tg2d_err_64",
                    "order_32_64"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
