"""Accuracy of the Jacobian-vector product against the perturbation size eps
(docs/ecs-guide.md section 3.2, Figure 1).

    python docs/ecs/check_jvp.py           # run (about 20 s), write check_jvp.csv + .png
    python docs/ecs/check_jvp.py --plot    # redraw the figure from the CSV

ecs.jacobian_vector(fmap, x, v, T, eps=eps) returns the forward difference
[F^T(x + h v) - F^T(x)] / h with h = eps / |v|, so eps is the norm of the
perturbation. Its error is the sum of a truncation part ~ eps |D^2 F| / 2 and
a round-off part ~ u |F(x)| / eps (u: unit round-off), smallest near
eps* ~ sqrt(u |x|). The reference is a central difference at eps = 1e-4
(error O(eps^2)); its own error is estimated by comparing with eps = 2e-4.

State: the Rayleigh-Benard box at Ra = 2500 (H = 16) after 0.75 diffusive
times from a noisy conduction state, so the rolls are growing and F is
nonlinear. T = 0.2 H^2/kappa = 513 steps. Direction v: random, zero total mass.
Run once in double precision and once with the solver in single precision.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import rbc_box

HERE = Path(__file__).resolve().parent
EPS = 10.0 ** np.arange(-13, 0.5, 0.5)


def setup():
    """State x (double), direction v, T and the double-precision flow map."""
    from lattiflow import ecs
    s = rbc_box.box(2500, noise=0.02)
    t_diff = rbc_box.diffusive_time(s)
    T = int(0.2 * t_diff) | 1
    s.run(int(0.75 * t_diff))
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    v = fmap.project(np.random.default_rng(1).standard_normal(x.size))
    return x, v, T, fmap


def main():
    from lattiflow import ecs
    # double-precision reference: central difference
    x, v, T, fmap = setup()
    nv = np.linalg.norm(v)
    central = lambda e: (fmap(x + e / nv * v, T) - fmap(x - e / nv * v, T)) / (2 * e / nv)
    ref = central(1e-4)
    ref_err = np.linalg.norm(central(2e-4) - ref) / np.linalg.norm(ref) / 3  # Richardson: (4-1)
    print(f"state size {x.size}, |x| = {np.linalg.norm(x):.3f}, T = {T} steps, "
          f"|DF v| / |v| = {np.linalg.norm(ref) / nv:.4f}")
    print(f"reference (central difference, eps = 1e-4): estimated relative error {ref_err:.1e}")
    rows = []
    for precision in ("double", "single"):
        # the same state x in a solver of this precision (set_state rounds it)
        fm = fmap if precision == "double" else ecs.FlowMap(rbc_box.box(2500, precision="single"))
        fx = fm(x, T)
        for e in EPS:
            jv = ecs.jacobian_vector(fm, x, v, T, fx=fx, eps=e)
            rows.append([precision, e, np.linalg.norm(jv - ref) / np.linalg.norm(ref)])
        err = np.array([r[2] for r in rows if r[0] == precision])
        i = int(np.argmin(err))
        dflt = err[np.argmin(np.abs(np.log10(EPS) + 7))]
        print(f"{precision:6s}: smallest error {err[i]:.1e} at eps = {EPS[i]:.0e}; "
              f"default eps = 1e-7: {dflt:.1e}")
    # slopes of the two branches (double): truncation ~ eps^1, round-off ~ eps^-1
    e = np.array([r[1] for r in rows if r[0] == "double"])
    d = np.array([r[2] for r in rows if r[0] == "double"])
    hi, lo = e >= 1e-4, e <= 1e-11
    print(f"double: slope for eps >= 1e-4: {np.polyfit(np.log10(e[hi]), np.log10(d[hi]), 1)[0]:.2f}, "
          f"for eps <= 1e-11: {np.polyfit(np.log10(e[lo]), np.log10(d[lo]), 1)[0]:.2f}")
    with open(HERE / "check_jvp.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["precision", "eps", "relative_error"])
        w.writerows(rows)


def plot():
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(HERE / "check_jvp.csv")))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for prec, col, mk in (("double", rbc_box.OI["blue"], "o"), ("single", rbc_box.OI["vermillion"], "s")):
        e = [float(r["eps"]) for r in rows if r["precision"] == prec]
        d = [float(r["relative_error"]) for r in rows if r["precision"] == prec]
        ax.loglog(e, d, mk + "-", color=col, mfc="none", label=f"solver in {prec} precision")
    e = np.array([1e-6, 1e-1])
    ax.loglog(e, 0.3 * e, "--", color=rbc_box.OI["black"], lw=0.8, label=r"$\propto\varepsilon$ (truncation)")
    e = np.array([1e-13, 1e-8])
    ax.loglog(e, 3e-14 / e, ":", color=rbc_box.OI["black"], lw=0.8, label=r"$\propto 1/\varepsilon$ (round-off)")
    ax.axvline(1e-7, color=rbc_box.OI["green"], lw=0.8)
    ax.text(1.3e-7, 3e-11, "default\n" + r"$\varepsilon=10^{-7}$", color=rbc_box.OI["green"], fontsize=8)
    ax.set_xlabel(r"perturbation size $\varepsilon = h\,\|v\|$")
    ax.set_ylabel(r"relative error of $DF^T v$")
    ax.set_ylim(1e-11, 1e7)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "check_jvp.png", dpi=150)
    print("wrote", HERE / "check_jvp.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSV")
    if not p.parse_args().plot:
        main()
    plot()
