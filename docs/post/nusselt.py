"""Nusselt number: the four forms of the code, their NumPy re-computation,
their convergence in time, and 2D Rayleigh-Benard against Clever & Busse
(docs/post-guide.md section 5, Figure 4).

    python docs/post/nusselt.py          # run (about 15 s on a GPU), write nusselt.csv + .png
    python docs/post/nusselt.py --plot   # redraw the figure from the CSVs

Set-up (as tests/test_postprocess.cpp): 2D, H fluid cells between a hot wall
(T = 1, below) and a cold wall (T = 0, above), periodic in x over 2H,
gravity -y, Pr = 0.71, free-fall velocity U = sqrt(g beta dT H) = 0.1, so
nu = U H sqrt(Pr / Ra) and kappa = nu / Pr.

(a) Conduction, Ra = 1000 < Ra_c = 1708: all four forms = 1.
(b) Code = formulas: wall, volume and dissipation forms recomputed in NumPy
    (own stencils from gradients.py) from the solver's T and u. Round-off.
(c) Ra = 1e4, H = 32: the forms in time (Figure 4a); they agree only once
    the state is steady. Buoyancy flux = mean viscous dissipation.
(d) Ra = 1e4, H = 16, 32, 64: steady Nu against Clever & Busse (1974),
    2.661 for rolls of wavenumber pi / H (Figure 4b).
"""
import argparse
import csv

import numpy as np

from common import HERE, OI, check, device, done, style
from gradients import np_d1

CSV_T = HERE / "nusselt_time.csv"
CSV_H = HERE / "nusselt_resolution.csv"
PNG = HERE / "nusselt.png"
PR, U = 0.71, 0.1
NU_CB = 2.661          # Clever & Busse (1974), Ra = 1e4, Pr = 0.71, wavenumber pi (as quoted in reductions.md)
FORMS = ("wall", "volume", "dissipation_u", "dissipation_t")


def rb_cell(Ra, H, dev, amp=0.05):
    import lattiflow
    nu = U * H * np.sqrt(PR / Ra)
    kappa = nu / PR
    sim = lattiflow.Solver((2 * H, H + 2), tau=3 * nu + 0.5, device=dev)
    hot = sim.add_boundary("wall", scalar=1.0)
    cold = sim.add_boundary("wall", scalar=0.0)
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    sim.geometry = ids
    sim.add_scalar(kappa, expansion=1.0, reference=0.5)
    sim.gravity = (0.0, -U * U / H)                 # g beta dT = U^2 / H with beta = dT = 1
    x, y = np.indices(sim.shape)
    z = np.clip((y - 0.5) / H, 0, 1)
    sim.set_scalar(1 - z + amp * np.cos(2 * np.pi * x / (2 * H)) * np.sin(np.pi * z))
    return sim


def numpy_nusselt(sim):
    """The four forms from the fields, with the formulas of the guide."""
    T, u = sim.scalar(0), sim.velocity()
    ids = sim.geometry
    fluid = (ids == 0) | (ids >= 128)
    nu, kappa = sim.viscosity, sim.scalar_diffusivity(0)
    rows = np.flatnonzero(fluid.any(0))
    lo, hi = rows[0], rows[-1]
    H = hi - lo + 1
    Tw_lo, Tw_hi = T[:, lo - 1].mean(), T[:, hi + 1].mean()
    dT = Tw_lo - Tw_hi
    g_lo = (-8 * T[:, lo - 1] + 9 * T[:, lo] - T[:, lo + 1]) / 3        # dT/dy at y = 0
    g_hi = -(-8 * T[:, hi + 1] + 9 * T[:, hi] - T[:, hi - 1]) / 3     # dT/dy at y = H
    wall = 0.5 * (-g_lo.mean() * H / dT - g_hi.mean() * H / dT)
    m = lambda a: a[fluid].mean()
    volume = 1 + (m(u[1] * T) - m(u[1]) * m(T)) * H / (kappa * dT)
    G = np.array([[np_d1(u[i], fluid, j) for j in range(2)] for i in range(2)])
    eps_u = nu * m((G**2).sum((0, 1)))
    gT = np.array([np_d1(T, fluid, j) for j in range(2)])
    eps_t = kappa * m((gT**2).sum(0))
    gb = -sim.gravity[1] * 1.0
    Ra = gb * dT * H**3 / (nu * kappa)
    diss_u = 1 + eps_u * H**4 * (nu / kappa) ** 2 / (nu**3 * Ra)
    diss_t = eps_t * H**2 / (kappa * dT**2)
    return dict(wall=wall, volume=volume, dissipation_u=diss_u, dissipation_t=diss_t, rayleigh=Ra,
                height=H, delta=dT)


def part_a(dev):
    sim = rb_cell(1000, 16, dev)
    sim.run(30000)
    n = sim.nusselt()
    e = max(abs(n[k] - 1) for k in FORMS)
    print("    " + ", ".join(f"{k} {n[k]:.6f}" for k in FORMS) + f"; Ra = {n['rayleigh']:.3f}, "
          f"H = {n['height']:g}, dT = {n['delta']:g}")
    check(e < 3e-4, f"(a) conduction: all forms = 1 within {e:.1e}")


def converge(sim, tol=1e-9, chunk=2000, max_steps=10**6, record=None, every=200):
    """Run until Nu (volume form) changes by less than tol over `chunk` steps;
    call record(sim, nusselt) every `every` steps."""
    prev = 0.0
    while sim.time_step < max_steps:
        for _ in range(chunk // every):
            sim.run(every)
            if record is not None:
                record(sim, sim.nusselt())
        n = sim.nusselt()
        if abs(n["volume"] - prev) < tol:
            return n
        prev = n["volume"]
    return n


def part_bc(dev, H=32):
    sim = rb_cell(1e4, H, dev)
    t_kappa = H * H / sim.scalar_diffusivity(0)       # thermal diffusion time
    rows = [dict(t=0.0, **{k: v for k, v in sim.nusselt().items() if k in FORMS})]
    n = converge(sim, record=lambda s, n: rows.append(
        dict(t=s.time_step / t_kappa, **{k: n[k] for k in FORMS})))
    with open(CSV_T, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["t"] + list(FORMS))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.8f}" for k, v in r.items()})
    print(f"    steady after {sim.time_step} steps ({sim.time_step / t_kappa:.2f} H^2/kappa): "
          + ", ".join(f"{k} {n[k]:.5f}" for k in FORMS))
    ref = numpy_nusselt(sim)
    e = max(abs(n[k] - ref[k]) for k in FORMS + ("rayleigh",))
    print("    NumPy: " + ", ".join(f"{k} {ref[k]:.5f}" for k in FORMS) + f", Ra {ref['rayleigh']:.4f}")
    check(e < 1e-10, f"(b) code = NumPy for the four forms and Ra: max diff {e:.1e}")
    vals = [n[k] for k in FORMS]
    spread = (max(vals) - min(vals)) / n["volume"]
    check(spread < 0.01, f"(c) steady state: the four forms agree within {spread:.2%}")
    bf, eps = sim.buoyancy_flux(), sim.mean("dissipation")
    check(abs(bf / eps - 1) < 0.02, f"(c) buoyancy flux / mean dissipation = {bf / eps:.4f}")
    # transient: the largest disagreement while the rolls grow
    early = max((max(r[k] for k in FORMS) - min(r[k] for k in FORMS)) for r in rows)
    print(f"    largest spread of the forms during the transient: {early:.3f}")
    return n


def part_d(dev):
    out = []
    for H in (16, 32, 64):
        sim = rb_cell(1e4, H, dev)
        n = converge(sim, chunk=1000 * max(1, H // 16), every=1000)
        out.append(dict(H=H, **{k: n[k] for k in FORMS}))
        print(f"    H = {H:3d} ({sim.time_step} steps): " + ", ".join(f"{k} {n[k]:.5f}" for k in FORMS))
    with open(CSV_H, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["H"] + list(FORMS))
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.8f}" if k != "H" else v) for k, v in r.items()})
    e = abs(out[-1]["volume"] / NU_CB - 1)
    check(e < 0.01, f"(d) H = 64: Nu (volume) = {out[-1]['volume']:.4f}, |Nu / {NU_CB} - 1| = {e:.2%}")
    sp = [(max(r[k] for k in FORMS) - min(r[k] for k in FORMS)) for r in out]
    check(sp[-1] < sp[0], f"(d) the spread of the forms shrinks with H: {', '.join(f'{s:.4f}' for s in sp)}")


def plot():
    plt = style()
    t = np.genfromtxt(CSV_T, delimiter=",", names=True)
    h = np.genfromtxt(CSV_H, delimiter=",", names=True)
    cols = {"wall": (OI["black"], "o", "wall flux"), "volume": (OI["blue"], "s", r"volume $\langle u_zT\rangle$"),
            "dissipation_u": (OI["orange"], "^", r"$\varepsilon_u$ relation"),
            "dissipation_t": (OI["green"], "v", r"$\varepsilon_T$ relation")}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a = ax[0]
    for k, (c, m, lab) in cols.items():
        a.plot(t["t"], t[k], "-", color=c, label=lab, lw=1.2)
    a.axhline(NU_CB, color="0.5", ls=":", lw=0.8)
    a.set_xlabel(r"$t\kappa/H^2$")
    a.set_ylabel("Nu")
    a.set_xlim(0, min(t["t"][-1], 3.0))
    a.set_title("(a) Ra = $10^4$, $H = 32$: the forms in time")
    a.legend(frameon=False, loc="lower right")
    a = ax[1]
    for k, (c, m, lab) in cols.items():
        a.plot(1 / h["H"], h[k], m + "-", color=c, mfc="none", label=lab)
    a.axhline(NU_CB, color="0.5", ls=":", lw=0.8)
    a.text(0.035, NU_CB - 0.008, "Clever & Busse (1974)", color="0.3")
    a.set_xlabel(r"$1/H$ (cells)")
    a.set_ylabel("steady Nu")
    a.set_xlim(0, 0.07)
    a.set_title("(b) steady state against $H$")
    fig.tight_layout()
    fig.savefig(PNG)
    print("wrote", PNG)


def main():
    import lattiflow
    lattiflow.initialize(num_threads=4)
    dev = device()
    print(f"device {dev}")
    print("(a) conduction")
    part_a(dev)
    print("(b, c) Ra = 1e4, H = 32")
    part_bc(dev)
    print("(d) resolution")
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
