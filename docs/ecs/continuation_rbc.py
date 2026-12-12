"""Continuation of the convection roll in Ra down to the onset, with the
mirror symmetry imposed and stability at each point (docs/ecs-guide.md
section 5, Figure 6).

    python docs/ecs/continuation_rbc.py          # run (about 1 min on a GPU), write CSV + PNG
    python docs/ecs/continuation_rbc.py --plot   # redraw the figure from the CSV

Box of rbc_box.py, H = 16. The roll at Ra = 2500 is found by Newton and moved
to its mirror-symmetric phase (as symmetry_rbc.py); ecs.continuation then
follows it to lower Ra with symmetry=R (the translation mode is then absent)
and the leading growth rate of each point. Near a supercritical pitchfork
Nu - 1 grows linearly in Ra - Ra_c: a straight-line fit of the last points
gives Ra_c, compared with Arnoldi on the conduction state (onset_rbc.py:
1718.6 at H = 16).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import rbc_box

HERE = Path(__file__).resolve().parent


def main():
    from lattiflow import ecs
    s = rbc_box.box(2500, noise=0.02)
    t_diff = rbc_box.diffusive_time(s)
    T = int(0.2 * t_diff) | 1
    s.run(int(1.0 * t_diff))
    fmap = ecs.FlowMap(s)
    nrm = np.linalg.norm
    x = fmap.state()
    kw = dict(tol=1e-11 * nrm(x), krylov_dim=40, krylov_dim_min=5)
    R = lambda v: fmap.reflect(v, 0)
    r = ecs.newton(fmap, x, T, **kw)
    a = np.linspace(0, 16, 321)
    a0 = a[int(np.argmin([nrm(R(fmap.shift(r.x, ai, 0)) - fmap.shift(r.x, ai, 0)) for ai in a]))]
    x0 = fmap.shift(r.x, a0, 0)
    mass0 = fmap.mass(x0)
    branch = ecs.continuation(fmap, lambda ra: rbc_box.set_ra(s, ra), x0, 2500.0, -100.0, T,
                              n_points=40, mu_end=1700.0, ds_max=0.02, symmetry=R,
                              compute_stability=True, project_neutral=True, stability_kw=dict(n=30, tol=1e-8, nconv=2, nmodes=1),
                              **kw)
    rows = []
    for p in branch:
        rbc_box.set_ra(s, p.mu)    # the velocity includes F / 2: set the force of this point
        fmap.set_state(p.x)
        nu = rbc_box.nusselt(s)
        st = p.stability
        # skip Ritz values at arg(mu) = pi that drop_odd_even missed (onset_rbc.py, at_pi)
        k = int(np.argmax(np.abs(np.abs(np.angle(st.multiplier)) - np.pi) > 1e-3))
        if k:
            print(f"  (skipped {k} Ritz value(s) at arg(mu) = pi: mu = {st.multiplier[0]:.6f})")
        lam = st.growth_rate[k].real * t_diff
        rows.append([p.mu, nu, lam, fmap.mass(p.x) - mass0])
        print(f"Ra {p.mu:8.2f}: Nu = {nu:.6f}, leading growth rate {lam:+.4f} kappa/H^2, "
              f"mass change {fmap.mass(p.x) - mass0:+.0e}")
    ra = np.array([r_[0] for r_ in rows])
    nu = np.array([r_[1] for r_ in rows])
    near = (nu - 1 > 1e-6) & (nu - 1 < 0.06)   # on the roll branch, close to the onset
    c = np.polyfit(ra[near], nu[near] - 1, 1)
    ra_c = -c[1] / c[0]
    print(f"{len(branch)} points from Ra {ra[0]:.0f} to {ra[-1]:.1f}; fit Nu - 1 = a (Ra - Ra_c) over "
          f"Nu - 1 < 0.06: Ra_c = {ra_c:.1f} (Arnoldi on the conduction state, H = 16: 1718.6)")
    (HERE / "continuation_rbc.json").write_text(json.dumps(dict(ra_c_fit=ra_c, slope=c[0]), indent=1))
    with open(HERE / "continuation_rbc.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Ra", "Nu", "growth", "mass_change"])
        w.writerows(rows)


def plot():
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(HERE / "continuation_rbc.csv")))
    info = json.loads((HERE / "continuation_rbc.json").read_text())
    ra = np.array([float(r["Ra"]) for r in rows])
    nu = np.array([float(r["Nu"]) for r in rows])
    g = np.array([float(r["growth"]) for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ra, nu, "o-", color=rbc_box.OI["blue"], mfc="none", ms=4, label="rolls (continuation)")
    ax[0].plot([1500, 2550], [1, 1], "-", color=rbc_box.OI["black"], lw=1, label="conduction")
    rr = np.array([info["ra_c_fit"], 1850])
    ax[0].plot(rr, 1 + info["slope"] * (rr - info["ra_c_fit"]), "--", color=rbc_box.OI["vermillion"],
               label=f"linear fit, Ra$_c$ = {info['ra_c_fit']:.0f}")
    ax[0].axvline(1718.6, color="0.6", lw=0.6, ls=":")
    ax[0].set_xlabel("Ra")
    ax[0].set_ylabel("Nu")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) Nusselt number along the branch", fontsize=9)
    ax[1].plot(ra, g, "o-", color=rbc_box.OI["blue"], mfc="none", ms=4, label="continuation (rolls, then conduction)")
    onset = HERE / "onset_rbc.csv"
    if onset.exists():   # -2 x the conduction growth rate (onset_rbc.py, H = 16): the pitchfork's slope
        o = [r for r in csv.DictReader(open(onset)) if int(r["H"]) == 16]
        c = np.polyfit([float(r["Ra"]) for r in o], [float(r["growth_1"]) for r in o], 1)
        rr = np.array([1680, 1900])
        ax[1].plot(rr, -2 * np.polyval(c, rr), "--", color=rbc_box.OI["vermillion"],
                   label=r"$-2\,\sigma_{\rm conduction}$")
        ax[1].plot(rr, np.polyval(c, rr), ":", color=rbc_box.OI["black"], label=r"$\sigma_{\rm conduction}$")
    ax[1].legend(fontsize=8)
    ax[1].set_xlabel("Ra")
    ax[1].set_ylabel(r"leading growth rate ($\kappa/H^2$)")
    ax[1].set_title("(b) leading growth rate (shift mode removed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "continuation_rbc.png", dpi=150)
    print("wrote", HERE / "continuation_rbc.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSV")
    if not p.parse_args().plot:
        main()
    plot()
