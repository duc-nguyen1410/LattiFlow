"""Buoyancy checks: Rayleigh-Benard onset and the heated-cavity Nusselt number.

    python docs/scalar_porous/rayleigh_benard.py          # run (a few minutes), write CSV + PNG
    python docs/scalar_porous/rayleigh_benard.py --plot   # plot only, from rayleigh_benard.csv

(a) Onset. A layer of H fluid cells between two no-slip walls held at T = 1
    (bottom) and T = 0 (top), periodic in x over one critical wavelength
    2 pi / (3.117 / H), gravity (0, -1), Pr = 0.71 (nu = 0.1). Start from the
    conduction profile plus a small sin(k x) sin(pi z) perturbation, and
    measure the growth rate s of the vertical-velocity mode sin(k x). Linear
    theory (rigid-rigid walls): s = 0 at Ra_c = 1707.76, k_c H = 3.117.
    Same set-up as tests/test_convection.cpp, at more Ra and two H.
(b) Differentially heated square cavity, Pr = 0.71: left wall T = 1, right
    wall T = 0, top and bottom insulated. Mean Nusselt number
    Nu = 1 + H <u_x T> / (kappa dT) against de Vahl Davis (1983).
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "rayleigh_benard.csv")
PNG = os.path.join(HERE, "rayleigh_benard.png")
RA_C, KC = 1707.76, 3.117
ONSET_RA = [1550, 1650, 1750, 1850]
ONSET_H = [24, 48]
CAVITY = [(1e3, 1.118, 32), (1e4, 2.243, 64), (1e5, 4.519, 64)]  # Ra, Nu (de Vahl Davis), N


def growth_rate(Ra, H, nu=0.1, Pr=0.71, device="auto"):
    import lattiflow
    kappa = nu / Pr
    # about 5 diffusion times H^2 / kappa (82000 steps at H = 48): the same amplification
    # at every H, so the mode stays linear (small) through the fit window at Ra = 1850
    steps = 1000 * round(5 * H**2 / kappa / 1000)
    gbeta = Ra * nu * kappa / H**3               # g beta dT with dT = 1
    nx = int(round(2 * np.pi / KC * H))
    sim = lattiflow.Solver((nx, H + 2), tau=3 * nu + 0.5, device=device, precision="double")
    hot = sim.add_boundary("wall", scalar=1.0)
    cold = sim.add_boundary("wall", scalar=0.0)
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    sim.geometry = ids
    sim.add_scalar(kappa, expansion=gbeta, reference=0.5)   # g = 1 below, so beta = gbeta
    x, y = np.indices(sim.shape)
    z = np.clip((y - 0.5) / H, 0, 1)                        # 0 at the bottom wall plane
    sim.set_scalar(1 - z + 1e-3 * np.sin(2 * np.pi * x / nx) * np.sin(np.pi * z))
    sim.gravity = (0.0, -1.0)
    t, a = [], []
    while sim.time_step < steps // 2:
        sim.run(500)
        if sim.time_step < steps // 4:
            continue
        uy = sim.velocity()[1, :, 1:-1]
        amp = np.abs(np.fft.fft(uy, axis=0)[1]).max()       # mode sin(2 pi x / nx)
        t.append(sim.time_step)
        a.append(np.log(amp))
    s = np.polyfit(t, a, 1)[0]
    return s * H**2 / kappa                                 # in units of the diffusion time H^2 / kappa


def cavity(Ra, N, Pr=0.71, U=0.1, device="auto"):
    import lattiflow
    nu = U * N * np.sqrt(Pr / Ra)                           # U = sqrt(g beta dT N): free-fall velocity
    kappa = nu / Pr
    sim = lattiflow.Solver((N + 2, N + 2), tau=3 * nu + 0.5, device=device, precision="double")
    hot = sim.add_boundary("wall", scalar=1.0)
    cold = sim.add_boundary("wall", scalar=0.0)
    insulated = sim.add_boundary("wall")
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = insulated
    ids[0, 1:-1], ids[-1, 1:-1] = hot, cold
    sim.geometry = ids
    sim.add_scalar(kappa, expansion=1.0, reference=0.5)
    sim.set_scalar(0.5)
    sim.gravity = (0.0, -U**2 / N)                          # g beta dT = U^2 / N
    prev, nu_num = -1.0, 0.0
    while sim.time_step < 400000:
        sim.run(2000)
        T, u = sim.scalar()[1:-1, 1:-1], sim.velocity()[0, 1:-1, 1:-1]
        nu_num = 1 + N / kappa * np.mean(u * T)
        if abs(nu_num - prev) < 2e-6:
            break
        prev = nu_num
    return nu_num, sim.time_step, sim.scalar()[1:-1, 1:-1]


def compute():
    import lattiflow
    lattiflow.initialize(num_threads=8)
    rows = []
    for H in ONSET_H:
        for Ra in ONSET_RA:
            s = growth_rate(Ra, H)
            rows.append(("onset", H, Ra, s, ""))
            print(f"onset H = {H}: Ra = {Ra}: growth rate {s:+.4f} kappa / H^2")
    for Ra, ref, N in CAVITY:
        nu_num, steps, T = cavity(Ra, N)
        rows.append(("cavity", N, Ra, nu_num, ref))
        print(f"cavity Ra = {Ra:.0e}, {N} x {N}: Nu = {nu_num:.4f} (de Vahl Davis {ref}), "
              f"error {abs(nu_num / ref - 1):.2%}, {steps} steps")
        if Ra == 1e5:
            np.save(os.path.join(HERE, "cavity_T_1e5.npy"), T)
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "H_or_N", "Ra", "value", "reference"])
        w.writerows(rows)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(CSV)))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    colours = {24: "#E69F00", 48: "#0072B2"}
    for H in ONSET_H:
        r = [x for x in rows if x["case"] == "onset" and int(x["H_or_N"]) == H]
        Ra, s = np.array([float(x["Ra"]) for x in r]), np.array([float(x["value"]) for x in r])
        p = np.polyfit(Ra, s, 1)
        rac = -p[1] / p[0]
        print(f"onset H = {H}: Ra_c = {rac:.1f} (theory {RA_C}, error {abs(rac / RA_C - 1):.2%})")
        ax[0].plot(Ra, s, "o", color=colours[H], mfc="none")
        rr = np.linspace(1500, 1900, 10)
        ax[0].plot(rr, np.polyval(p, rr), "-", color=colours[H], label=f"H = {H}: Ra_c = {rac:.0f}")
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].axvline(RA_C, color="#D55E00", ls="--", label="theory 1707.76")
    ax[0].set_xlabel("Ra")
    ax[0].set_ylabel("growth rate  s H²/κ")
    ax[0].set_title("(a) Rayleigh–Bénard onset, Pr = 0.71")
    ax[0].legend(fontsize=8)
    r = [x for x in rows if x["case"] == "cavity"]
    Ra = np.array([float(x["Ra"]) for x in r])
    nu_num, ref = np.array([float(x["value"]) for x in r]), np.array([float(x["reference"]) for x in r])
    for x in r:
        print(f"cavity Ra = {float(x['Ra']):.0e}: Nu = {float(x['value']):.4f} "
              f"(de Vahl Davis {x['reference']}, error {abs(float(x['value']) / float(x['reference']) - 1):.2%})")
    ax[1].loglog(Ra, ref, "s", color="#000000", ms=9, mfc="none", label="de Vahl Davis (1983)")
    ax[1].loglog(Ra, nu_num, "o", color="#009E73", label="Lattiflow (32², 64², 64²)")
    ax[1].set_xlabel("Ra")
    ax[1].set_ylabel("Nu")
    ax[1].set_title("(b) heated cavity, Pr = 0.71")
    ax[1].legend(fontsize=8)
    f = os.path.join(HERE, "cavity_T_1e5.npy")
    if os.path.exists(f):
        T = np.load(f)
        im = ax[2].imshow(T.T, origin="lower", cmap="RdBu_r", vmin=0, vmax=1)
        ax[2].contour(T.T, levels=np.linspace(0.1, 0.9, 9), colors="k", linewidths=0.5)
        fig.colorbar(im, ax=ax[2], fraction=0.046)
        ax[2].set_title("(c) cavity temperature, Ra = 10⁵")
        ax[2].set_xticks([])
        ax[2].set_yticks([])
    fig.tight_layout()
    fig.savefig(PNG, dpi=120)
    print(f"saved {PNG}")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        compute()
    plot()
