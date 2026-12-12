"""Check that Lattiflow's collision equals the formulas of docs/collision-guide.md.

    python docs/collision/check_operator.py

A uniform periodic grid (every cell holds the same populations) makes one
step a pure collision: streaming brings back the same values. Random
populations near equilibrium and a body force go through one Lattiflow step
(CPU, double) and through an independent NumPy implementation:

  BGK : f* = f - w (f - feq) + (1 - w/2) F
  TRT : even / odd parts at w+ = 1/tau and w- from Lambda
  MRT : the full matrix form f* = f - M^-1 [S M (f - feq) - (I - S/2) M F]
  LES : tau from the closed form of smagorinsky_omega(), then as above.
Prints the largest difference per case (expected: round-off, ~1e-16).
"""
import numpy as np

import lattiflow

from mrt_matrix import BASES

TAU, LAMBDA, CS, FORCE = 0.7, 3 / 16, 0.17, (2e-4, -1e-4, 5e-5)


def lattice(name):
    b = BASES[name]
    c = np.array(b["c"], float)
    w = np.array([float(x) for x in b["w"]])
    M = np.array([[float(b["rows"](*ci)[k]) for ci in b["c"]] for k in range(len(c))])
    return c, w, M, b


def reference(name, f, collision, cs):
    c, w, M, b = lattice(name)
    D = 2 if name == "D2Q9" else 3
    Fb = np.array(FORCE[:D] + (0.0,) * (3 - D))
    rho = f.sum()
    u = (f @ c + Fb / 2) / rho
    cu, cF = c @ u, c @ Fb
    feq = w * rho * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * u @ u)
    F = w * (3 * cF + 9 * cu * cF - 3 * u @ Fb)
    wp = 1 / TAU
    if cs > 0:  # Smagorinsky: tau from |Pi|, Pi = sum c c (f - feq + F/2)
        Pi = np.einsum("ia,ib,i->ab", c, c, f - feq + F / 2)
        tau = 0.5 * (TAU + np.sqrt(TAU ** 2 + 18 * np.sqrt(2) * cs ** 2 * np.sqrt((Pi * Pi).sum()) / rho))
        wp = 1 / tau
    wm = 1 / (LAMBDA / (1 / wp - 0.5) + 0.5)
    if collision == "bgk":
        return f - wp * (f - feq) + (1 - wp / 2) * F
    opp = [int(np.flatnonzero((c == -ci).all(axis=1))[0]) for ci in c]
    if collision == "trt":
        g = lambda a, s: 0.5 * (a + s * a[opp])
        return (f - wp * (g(f, 1) - g(feq, 1)) - wm * (g(f, -1) - g(feq, -1))
                + (1 - wp / 2) * g(F, 1) + (1 - wm / 2) * g(F, -1))
    # MRT, full matrix form, rates of the guide's table
    s = np.array([{0: 1.0, 1: wp, 2: wm}.get(kind, r) for kind, r in zip(b["kind"], b["rate"])])
    Minv = np.linalg.inv(M)
    return f - Minv @ (s * (M @ (f - feq)) - (1 - s / 2) * (M @ F))


def lattiflow_step(name, f, collision, cs):
    shape = (2, 2) if name == "D2Q9" else (2, 2, 2)
    sim = lattiflow.Solver(shape, lattice=name, tau=TAU, device="cpu", collision=collision,
                           trt_lambda=LAMBDA, smagorinsky=cs)
    sim.set_populations(np.broadcast_to(f, shape + f.shape))
    sim.body_force = FORCE[:len(shape)]
    sim.run(1)
    return sim.populations()[(0,) * len(shape)]


def main():
    rng = np.random.default_rng(1)
    worst = 0.0
    for name in ("D2Q9", "D3Q19"):
        c, w, _, _ = lattice(name)
        u0 = np.array([0.05, -0.03, 0.02])[:3] * (1 if name == "D3Q19" else np.array([1, 1, 0]))
        cu = c @ u0
        f = w * (1 + 3 * cu + 4.5 * cu ** 2 - 1.5 * u0 @ u0) * (1 + 0.02 * rng.standard_normal(len(w)))
        for collision in ("bgk", "trt", "mrt"):
            for cs in (0.0, CS):
                d = np.abs(lattiflow_step(name, f, collision, cs) - reference(name, f, collision, cs)).max()
                worst = max(worst, d)
                eff = np.abs(reference(name, f, collision, cs) - reference(name, f, collision, 0.0)).max()
                print(f"{name:6s} {collision.upper()}{' + LES' if cs else '      '}  "
                      f"max |f*_lattiflow - f*_formula| = {d:.1e}" + (f"  (LES changes f* by {eff:.1e})" if cs else ""))
    print("all match to round-off" if worst < 1e-14 else f"MISMATCH (worst {worst:.1e})")


if __name__ == "__main__":
    main()
