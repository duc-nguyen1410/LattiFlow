"""Porous media: Brinkman channel, Darcy limit and Forchheimer drag.

    python docs/scalar_porous/porous_channel.py          # run (about a minute on the CPU), write CSV + PNG
    python docs/scalar_porous/porous_channel.py --plot   # plot only, from porous_channel.csv

(a) Channel of H = 32 fluid cells filled with a porous medium (porosity 0.6,
    Darcy-Brinkman: F_eps = 0), half-way bounce-back walls, driven by a body
    force G, periodic in x. Steady exact solution (guide §5.4):
        u(y) = (G K / nu) [1 - cosh(r (y - H/2)) / cosh(r H / 2)],  r = sqrt(eps / K),
    y measured from the lower wall plane. Darcy numbers Da = K / H^2 = 1e-1, 1e-2, 1e-3.
(b) Darcy's law at small Da: mean velocity / (G K / nu) against Da. Exact
    1 - tanh(R) / R with R = r H / 2; it tends to 1 (Darcy) as Da -> 0. BGK
    and TRT (Lambda = 3/16), tau = 0.8.
(c) Forchheimer drag: a uniform medium (no walls, porosity 0.5, K = 10,
    Ergun's F_eps). Steady flow solves nu / K u + F_eps / sqrt(K) u^2 = G; it
    leaves Darcy's u = G K / nu when Re_K = u sqrt(K) / nu is not small.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "porous_channel.csv")
PNG = os.path.join(HERE, "porous_channel.png")
H, EPS, TAU = 32, 0.6, 0.8
NU = (TAU - 0.5) / 3
PROFILE_DA = [1e-1, 1e-2, 1e-3]
UNI_EPS, UNI_K = 0.5, 10.0
G_SWEEP = np.logspace(-6, np.log10(1.5e-3), 9)
SWEEP_DA = [1e0, 3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]


def brinkman(y, G, K, eps=EPS, nu=NU):
    r = np.sqrt(eps / K)
    return G * K / nu * (1 - np.cosh(r * (y - H / 2)) / np.cosh(r * H / 2))


def channel(Da, collision, G=1e-5):
    import lattiflow
    K = Da * H**2
    sim = lattiflow.Solver((4, H + 2), tau=TAU, device="cpu", collision=collision, trt_lambda=3 / 16)
    wall = sim.add_boundary("wall")
    bed = sim.add_porous(porosity=EPS, permeability=K, forchheimer=0.0)
    ids = np.full(sim.shape, bed, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    sim.geometry = ids
    sim.body_force = (G, 0.0)
    # steady after a few times the slower of H^2 / nu and the Darcy time K / (eps nu)
    steps = int(8 * min(H**2, K / EPS + 50) / NU) + 2000
    sim.run(steps)
    u = sim.velocity()[0, 1, 1:-1]
    y = np.arange(1, H + 1) - 0.5
    return y, u, brinkman(y, G, K)


def uniform_medium(G, eps=UNI_EPS, K=UNI_K):
    import lattiflow
    sim = lattiflow.Solver((4, 4), tau=TAU, device="cpu")
    zone = sim.add_porous(porosity=eps, permeability=K)  # Ergun's F_eps
    sim.geometry = np.full(sim.shape, zone, np.uint8)
    sim.body_force = (G, 0.0)
    sim.run(4000)
    fe = 1.75 / np.sqrt(150 * eps**3)
    a, b = fe / np.sqrt(K), NU / K
    exact = (-b + np.sqrt(b * b + 4 * a * G)) / (2 * a)   # root of a u^2 + b u = G
    return sim.velocity()[0].mean(), exact, G * K / NU


def compute():
    import lattiflow
    lattiflow.initialize(num_threads=8)
    rows = []
    for Da in PROFILE_DA:
        y, u, ue = channel(Da, "trt")
        err = np.abs(u - ue).max() / ue.max()
        print(f"Brinkman profile Da = {Da:.0e} (TRT): max error / u_max = {err:.2e}")
        rows += [("profile", Da, "trt", yy, uu, ee) for yy, uu, ee in zip(y, u, ue)]
    for coll in ("bgk", "trt"):
        for Da in SWEEP_DA:
            y, u, ue = channel(Da, coll)
            K = Da * H**2
            R = np.sqrt(EPS / K) * H / 2
            ud = 1e-5 * K / NU
            mean, exact = u.mean() / ud, 1 - np.tanh(R) / R
            print(f"Darcy sweep {coll.upper()} Da = {Da:.0e}: <u> / (G K / nu) = {mean:.5f} "
                  f"(exact {exact:.5f}, error {abs(mean / exact - 1):.2e})")
            rows.append(("darcy", Da, coll, R, mean, exact))
    for G in G_SWEEP:
        u, exact, darcy = uniform_medium(G)
        print(f"uniform medium G = {G:.2e}: u = {u:.6e} (Forchheimer {exact:.6e}, "
              f"Darcy {darcy:.3e}), error {abs(u / exact - 1):.1e}")
        rows.append(("forchheimer", G, "bgk", darcy, u, exact))
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "param", "collision", "x", "lattiflow", "exact"])
        w.writerows(rows)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(CSV)))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    colours = ["#E69F00", "#0072B2", "#D55E00"]
    for k, Da in enumerate(PROFILE_DA):
        r = [x for x in rows if x["case"] == "profile" and abs(float(x["param"]) / Da - 1) < 1e-9]
        y = np.array([float(x["x"]) for x in r])
        u, ue = np.array([float(x["lattiflow"]) for x in r]), np.array([float(x["exact"]) for x in r])
        ax[0].plot(y / H, u / ue.max(), "o", color=colours[k], mfc="none", ms=4)
        yy = np.linspace(0, H, 200)
        ue_f = brinkman(yy, 1e-5, Da * H**2)
        ax[0].plot(yy / H, ue_f / ue_f.max(), "-", color=colours[k], label=f"Da = {Da:.0e}")
    ax[0].set_xlabel("y / H")
    ax[0].set_ylabel("u / u_max")
    ax[0].set_title("(a) Brinkman channel (TRT); lines: exact")
    ax[0].legend(fontsize=8)
    for coll, col, mk in (("bgk", "#D55E00", "o"), ("trt", "#0072B2", "s")):
        r = [x for x in rows if x["case"] == "darcy" and x["collision"] == coll]
        Da = np.array([float(x["param"]) for x in r])
        ax[1].semilogx(Da, [float(x["lattiflow"]) for x in r], mk, color=col, mfc="none",
                       label=f"Lattiflow {coll.upper()}, τ = {TAU}")
    dd = np.logspace(-5, 0, 100)
    R = np.sqrt(EPS / (dd * H**2)) * H / 2
    ax[1].semilogx(dd, 1 - np.tanh(R) / R, "-", color="#000000", label="Brinkman: 1 − tanh R / R")
    ax[1].axhline(1, color="grey", ls=":", label="Darcy")
    ax[1].set_xlabel("Da = K / H²")
    ax[1].set_ylabel("⟨u⟩ / (G K / ν)")
    ax[1].set_title(f"(b) channel, H = {H}: Darcy limit")
    ax[1].legend(fontsize=8)
    r = [x for x in rows if x["case"] == "forchheimer"]
    G = np.array([float(x["param"]) for x in r])
    darcy, u = np.array([float(x["x"]) for x in r]), np.array([float(x["lattiflow"]) for x in r])
    K, eps = UNI_K, UNI_EPS
    fe = 1.75 / np.sqrt(150 * eps**3)
    gg = np.logspace(-6, np.log10(1.5e-3), 100)
    a, b = fe / np.sqrt(K), NU / K
    ex = (-b + np.sqrt(b * b + 4 * a * gg)) / (2 * a)
    ax[2].loglog(u * np.sqrt(K) / NU, u / darcy, "o", color="#009E73", mfc="none", label="Lattiflow")
    ax[2].loglog(ex * np.sqrt(K) / NU, ex / (gg * K / NU), "-", color="#000000", label="Forchheimer (exact)")
    ax[2].axhline(1, color="grey", ls=":", label="Darcy")
    ax[2].set_xlabel("Re_K = u √K / ν")
    ax[2].set_ylabel("u / (G K / ν)")
    ax[2].set_title(f"(c) uniform medium, ε = {UNI_EPS}, K = {UNI_K:g}")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PNG, dpi=120)
    print(f"saved {PNG}")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        compute()
    plot()
