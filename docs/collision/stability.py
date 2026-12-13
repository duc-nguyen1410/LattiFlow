"""Smallest stable relaxation time tau of each collision operator.

    python docs/collision/stability.py        # writes docs/collision/stability.csv

Two periodic test flows, run on the GPU if one was compiled in:

  tgv3d : 3D Taylor-Green vortex, D3Q19 32^3,
          u = U (sin x cos y cos z, -cos x sin y cos z, 0), k = 2 pi / 32,
          run to t = 20 L / U (L = 1/k). It turns turbulent and its small
          scales are not resolved at low viscosity: the hard case.
  shear2d : double shear layer, D2Q9 128^2 (Minion & Brown 1997 set-up),
          u = U tanh(80 (y - 1/4)) (y <= 1/2), U tanh(80 (3/4 - y)) (y > 1/2),
          v = 0.05 U sin(2 pi (x + 1/4)), in units of the box, run to t = 1 (N / U steps).

"Stable" = every check (about 20 per run) finds finite velocities and a mean
kinetic energy at most 1 % above the initial one. The smallest stable
tau - 1/2 is found by bisection in log(tau - 1/2) between 1e-6 and 0.1,
assuming that stability is monotone in tau (a hypothesis: not checked
between the bisection points). It holds for this run length only.
"""
import csv
import math
import os
import sys

import numpy as np

import lattiflow

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [  # label, collision, Lambda, Cs
    ("BGK", "bgk", 3 / 16, 0.0),
    ("TRT, Lambda = 1/4", "trt", 1 / 4, 0.0),
    ("TRT, Lambda = 3/16", "trt", 3 / 16, 0.0),
    ("TRT, Lambda = 1/12", "trt", 1 / 12, 0.0),
    ("MRT, Lambda = 3/16", "mrt", 3 / 16, 0.0),
    ("MRT, Lambda = 1/4", "mrt", 1 / 4, 0.0),
    ("BGK + LES (Cs = 0.17)", "bgk", 3 / 16, 0.17),
    ("HRR, sigma = 1", "hrr=1.0", 3 / 16, 0.0),  # "hrr=sigma": hrr_sigma
    ("HRR, sigma = 0.995", "hrr=0.995", 3 / 16, 0.0),
    ("HRR, sigma = 0.98", "hrr=0.98", 3 / 16, 0.0),
    ("HRR, sigma = 0", "hrr=0.0", 3 / 16, 0.0),
]
LO, HI, ITERS = 1e-6, 0.1, 9


def tgv3d(U, N=32):
    k = 2 * np.pi / N
    x = np.arange(N) * k
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = np.zeros((3, N, N, N))
    u[0] = U * np.sin(X) * np.cos(Y) * np.cos(Z)
    u[1] = -U * np.cos(X) * np.sin(Y) * np.cos(Z)
    rho = 1 + 3 * U * U / 16 * (np.cos(2 * X) + np.cos(2 * Y)) * (np.cos(2 * Z) + 2)
    return (N, N, N), rho, u, int(round(20 / (U * k)))


def shear2d(U, N=128):
    y = (np.arange(N) + 0.5) / N
    x = (np.arange(N) + 0.5) / N
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = np.zeros((2, N, N))
    u[0] = np.where(Y <= 0.5, U * np.tanh(80 * (Y - 0.25)), U * np.tanh(80 * (0.75 - Y)))
    u[1] = 0.05 * U * np.sin(2 * np.pi * (X + 0.25))
    return (N, N), np.ones((N, N)), u, int(round(N / U))


def stable(case, U, collision, lam, cs, tau):
    shape, rho, u, steps = case(U)
    kw = {"hrr_sigma": float(collision.split("=")[1])} if "=" in collision else {}
    s = lattiflow.Solver(shape, tau=tau, device="auto", collision=collision.split("=")[0],
                         trt_lambda=lam, smagorinsky=cs, **kw)
    s.set_fields(rho, u)
    e0 = 0.5 * np.mean(np.sum(u * u, axis=0))
    chunk = max(1, steps // 20)
    done = 0
    while done < steps:
        n = min(chunk, steps - done)
        s.run(n)
        done += n
        v = s.velocity()
        if not np.all(np.isfinite(v)):
            return False
        if 0.5 * np.mean(np.sum(v * v, axis=0)) > 1.01 * e0:
            return False
    return True


def smallest_stable(case, U, collision, lam, cs):
    """Smallest stable tau - 1/2 (bisection in log space); None if > HI."""
    if not stable(case, U, collision, lam, cs, 0.5 + HI):
        return None
    if stable(case, U, collision, lam, cs, 0.5 + LO):
        return LO
    lo, hi = math.log10(LO), math.log10(HI)  # lo unstable, hi stable
    for _ in range(ITERS):
        mid = 0.5 * (lo + hi)
        if stable(case, U, collision, lam, cs, 0.5 + 10 ** mid):
            hi = mid
        else:
            lo = mid
    return 10 ** hi


def main():
    cases = [("tgv3d", tgv3d, 0.05), ("tgv3d", tgv3d, 0.1), ("shear2d", shear2d, 0.1)]
    if len(sys.argv) > 1:  # e.g. "tgv3d" to run one case only
        cases = [c for c in cases if c[0] in sys.argv[1:]]
    rows = []
    for cname, case, U in cases:
        for label, collision, lam, cs in MODELS:
            d = smallest_stable(case, U, collision, lam, cs)
            txt = "> 0.1" if d is None else ("<= 1e-6" if d == LO else f"{d:.2g}")
            rows.append([cname, U, label, txt])
            print(f"{cname:8s} U = {U:4.2f}  {label:24s} tau - 1/2 = {txt}", flush=True)
    with open(os.path.join(HERE, "stability.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "U", "collision", "smallest_stable_tau_minus_half"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
