"""3D Taylor-Green vortex at Re = 19 200: kinetic energy with and without LES.

    python docs/collision/taylor_green_les.py          # run, write taylor_green_les.csv / .png
    python docs/collision/taylor_green_les.py --plot   # plot only, from the CSV

D3Q19, 64^3 periodic cells, u = U (sin x cos y cos z, -cos x sin y cos z, 0)
with k = 2 pi / N, U = 0.1 (Ma = 0.17), Re = U N / nu = 19 200, so
tau = 1/2 + 3 U N / Re = 0.501. Run on the GPU (if compiled in) to
t* = t U k = 20. The grid is far too coarse for this Re: without a model the
energy piles up at the grid scale and BGK blows up. HRR (no LES model) uses
its default hrr_sigma = 0.995. E is the mean kinetic
energy 1/2 <|u|^2>, E0 its initial value.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "taylor_green_les.csv")
N, U, RE, T_END = 64, 0.1, 19200.0, 20.0
TAU = 0.5 + 3 * U * N / RE
CASES = [("BGK", "bgk", 0.0), ("TRT, Λ = 3/16", "trt", 0.0), ("MRT, Λ = 3/16", "mrt", 0.0),
         ("BGK + LES, Cs = 0.17", "bgk", 0.17), ("TRT + LES, Cs = 0.17", "trt", 0.17),
         ("TRT + LES, Cs = 0.1", "trt", 0.1), ("HRR, σ = 0.995", "hrr", 0.0)]


def energy_history(collision, cs, samples=80):
    import lattiflow
    k = 2 * np.pi / N
    x = np.arange(N) * k
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u = np.zeros((3, N, N, N))
    u[0] = U * np.sin(X) * np.cos(Y) * np.cos(Z)
    u[1] = -U * np.cos(X) * np.sin(Y) * np.cos(Z)
    rho = 1 + 3 * U * U / 16 * (np.cos(2 * X) + np.cos(2 * Y)) * (np.cos(2 * Z) + 2)
    s = lattiflow.Solver((N, N, N), tau=TAU, device="auto", collision=collision, smagorinsky=cs)
    s.set_fields(rho, u)
    steps = int(round(T_END / (U * k)))
    e0 = 0.5 * np.mean(np.sum(u * u, axis=0))
    out = [(0.0, 1.0)]
    done = 0
    for j in range(1, samples + 1):
        n = steps * j // samples - done
        s.run(n)
        done += n
        v = s.velocity()
        e = 0.5 * np.mean(np.sum(v * v, axis=0))
        if not np.isfinite(e) or e > 10 * e0:  # blown up
            out.append((done * U * k, float("nan")))
            break
        out.append((done * U * k, e / e0))
    return out


def run():
    with open(CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "t_star", "E_over_E0"])
        for label, collision, cs in CASES:
            h = energy_history(collision, cs)
            for t, e in h:
                w.writerow([label, f"{t:.4f}", f"{e:.6e}"])
            print(f"{label:22s} last t* = {h[-1][0]:6.2f}  E/E0 = {h[-1][1]:.4f}", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    style = {"BGK": ("#000000", "-"), "TRT, Λ = 3/16": ("#E69F00", ":"),
             "MRT, Λ = 3/16": ("#009E73", ":"), "BGK + LES, Cs = 0.17": ("#0072B2", "-"),
             "TRT + LES, Cs = 0.17": ("#D55E00", "--"), "TRT + LES, Cs = 0.1": ("#CC79A7", "-."),
             "HRR, σ = 0.995": ("#56B4E9", "-")}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for label, _, _ in CASES:
        r = [x for x in rows if x["case"] == label]
        t = np.array([float(x["t_star"]) for x in r])
        e = np.array([float(x["E_over_E0"]) for x in r])
        c, ls = style[label]
        ax.plot(t, e, ls, color=c, label=label)
        if np.isnan(e[-1]):  # mark the blow-up
            ax.plot(t[-2], e[-2], "x", color=c, ms=8)
    ax.set_xlabel(r"$t^* = t\,U k$")
    ax.set_ylabel(r"$E / E_0$")
    ax.set_title(f"3D Taylor–Green, D3Q19 {N}³, Re = 19 200, τ = {TAU:.4f}")
    ax.set_ylim(0, 1.6)
    ax.set_xlim(0, T_END)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "taylor_green_les.png"), dpi=150)


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
