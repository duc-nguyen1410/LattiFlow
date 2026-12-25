"""Bifurcation diagram of Rayleigh-Benard convection from the conduction state,
against a spectral code (Dedalus) and Clever & Busse (1974)
(docs/ecs-guide.md section 5.4, Figure 7).

    python docs/ecs/rbc_bifurcation.py --case A --H 32     # one grid (about 2 min on a GPU)
    python docs/ecs/rbc_bifurcation.py --plot              # redraw the figure from the CSVs

Two cases, both between no-slip walls (T = 1 below, 0 above), periodic in x:
    A   Pr = 1,    box length 2 H (k = pi),                 Ra up to 5000
    B   Pr = 0.71, box length 2 pi H / 3.117 (k = 3.117),   Ra up to 10^4
B has the critical wavenumber, as in Clever & Busse (1974); the box is the
nearest whole number of cells (127 at H = 63 and 254 at H = 126: k = 3.1169).

1. The conduction state at Ra = 1600 ... 1900: Newton, then Arnoldi. Ra_c is
   the zero of the leading growth rate (parabola through the four values).
2. Branch switching at 1.05 Ra_c: conduction state + 0.1 x its unstable mode
   (scaled to a temperature amplitude of 1), then Newton with the mirror
   symmetry imposed.
3. ecs.continuation of the roll upward in Ra, with the leading growth rate
   (shift mode projected out) at every point.
4. Newton at the Rayleigh numbers of the references, each started from the
   nearest point of the branch.

Writes rbc_bifurcation_<case><H>.csv (branch and reference points) and the
entry <case><H> of rbc_bifurcation.json beside this file. The reference values
in rbc_bifurcation_reference.csv are from rbc_bifurcation_dedalus.py.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import rbc_box
import rbc_theory

HERE = Path(__file__).resolve().parent
CASES = {"A": dict(pr=1.0, ra_max=5000.0, targets=(1750, 1800, 1900, 2000, 2250, 2500, 3000, 4000, 5000)),
         "B": dict(pr=0.71, ra_max=10000.0, targets=(2000, 2500, 3000, 5000, 10000))}
# Clever & Busse (1974), Pr = 0.71, k = 3.117, as tabulated by Fei et al. (2018)
CLEVER_BUSSE = {2000: 1.212, 2500: 1.475, 3000: 1.663, 5000: 2.116, 10000: 2.661}


def main(case, H, device):
    import lattiflow as lf
    from lattiflow import ecs
    c = CASES[case]
    nx, ny = (2 * H if case == "A" else round(2 * np.pi * H / 3.117)), H + 2
    s = lf.Solver((nx, ny), tau=0.8, device=device or rbc_box.device(), precision="double")
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((nx, ny), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    nu, kappa = s.viscosity, s.viscosity / c["pr"]
    s.add_scalar(kappa, expansion=1.0, reference=0.5)
    s.set_scalar(np.broadcast_to(np.linspace(1, 0, ny)[None, :], (nx, ny)).copy())

    def set_ra(ra):
        s.gravity = (0.0, -ra * nu * kappa / H ** 3)

    def at(x, ra):      # the velocity includes F / 2: set the force of the point, then the state
        set_ra(ra)
        fmap.set_state(x)

    def nusselt():      # Nu = 1 + <v T> H / kappa over the fluid cells
        return 1 + float(np.mean(s.velocity()[1][:, 1:-1] * s.scalar()[:, 1:-1])) * H / kappa

    def leading(st):    # growth rate in kappa / H^2, without Ritz values at arg(mu) = pi (odd-even)
        return [l.real * t_diff for l, m in zip(st.growth_rate, st.multiplier)
                if abs(abs(np.angle(m)) - np.pi) > 1e-3][0]

    set_ra(1600.0)
    t_diff = H * H / kappa
    T = int(0.2 * t_diff) | 1
    fmap = ecs.FlowMap(s)
    R = lambda v: fmap.reflect(v, 0)
    nrm = np.linalg.norm
    x = fmap.state()
    kw = dict(tol=1e-11 * nrm(x), krylov_dim=50, krylov_dim_min=5, max_iter=15)
    k = 2 * np.pi * H / nx
    t0 = time.time()
    tag = f"{case}{H}"
    print(f"case {case}: Pr = {c['pr']}, {nx} x {H} cells, k = {k:.4f}, flow map {T} steps")

    # 1. onset
    growth = {}
    for ra in (1600.0, 1700.0, 1800.0, 1900.0):
        set_ra(ra)
        r = ecs.newton(fmap, x, T, **kw)
        assert r.success
        x = r.x
        growth[ra] = leading(ecs.stability(fmap, x, T, n=40, tol=1e-8, nconv=4, nmodes=2))
        print(f"conduction state, Ra {ra:.0f}: leading growth rate {growth[ra]:+.5f} kappa/H^2", flush=True)
    roots = np.roots(np.polyfit(list(growth), list(growth.values()), 2))
    ra_c = float(roots[np.argmin(np.abs(roots - 1708))].real)
    ra_c_theory = float(rbc_theory.critical_ra(k, c["pr"]))
    print(f"Ra_c = {ra_c:.2f}; linear theory at this k: {ra_c_theory:.2f}", flush=True)

    # 2. branch switching
    ra_s = float(round(1.05 * ra_c))
    set_ra(ra_s)
    xb = ecs.newton(fmap, x, T, **kw).x
    st = ecs.stability(fmap, xb, T, n=40, tol=1e-8, nconv=2, nmodes=2)
    modes = [(m + R(m)) / 2 for m in (fmap.project(st.modes[:, i].real) for i in range(2))]
    mode = max(modes, key=nrm)                 # the mirror-symmetric one of the two phases
    at(xb, ra_s)
    T0 = s.scalar().copy()
    at(xb + mode, ra_s)
    mode = mode / np.abs(s.scalar() - T0).max()
    set_ra(ra_s)
    r = ecs.newton(fmap, xb + 0.1 * mode, T, symmetry=R, **kw)
    at(r.x, ra_s)
    nu_s = nusselt()
    print(f"branch switching at Ra {ra_s:.0f}: Newton {len(r.history) - 1} steps, Nu {nu_s:.6f}", flush=True)
    assert r.success and nu_s - 1 > 1e-4, "Newton went back to the conduction state"

    # 3. the roll branch upward
    branch = ecs.continuation(fmap, set_ra, r.x, ra_s, 0.03 * ra_s, T, n_points=80, mu_end=c["ra_max"],
                              ds_max=0.05, symmetry=R, compute_stability=True, project_neutral=True,
                              stability_kw=dict(n=30, tol=1e-6, nconv=2, nmodes=1), **kw)
    rows = []
    for pt in branch:
        at(pt.x, pt.mu)
        rows.append(["branch", pt.mu, nusselt(), float(np.abs(s.velocity()[1]).max()) * H / kappa,
                     leading(pt.stability), pt.residual / nrm(pt.x)])
        print(f"Ra {pt.mu:9.2f}: Nu {rows[-1][2]:.6f}, leading growth rate {rows[-1][4]:+.4f}", flush=True)

    # 4. the Rayleigh numbers of the references
    for ra in c["targets"]:
        pt = min(branch, key=lambda q: abs(q.mu - ra))
        set_ra(ra)
        r = ecs.newton(fmap, pt.x, T, symmetry=R, **kw)
        assert r.success
        at(r.x, ra)
        rows.append(["target", ra, nusselt(), float(np.abs(s.velocity()[1]).max()) * H / kappa,
                     "", r.residual / nrm(r.x)])
        print(f"Ra {ra:9.2f}: Nu {rows[-1][2]:.6f} (reference point)", flush=True)

    with open(HERE / f"rbc_bifurcation_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "Ra", "Nu", "vmax", "growth", "relative_residual"])
        w.writerows(rows)
    f = HERE / "rbc_bifurcation.json"
    info = json.loads(f.read_text()) if f.exists() else {}
    info[tag] = dict(case=case, H=H, nx=nx, Pr=c["pr"], k=k, T=T, growth=growth, ra_c=ra_c,
                     ra_c_theory=ra_c_theory, ra_switch=ra_s, nu_switch=nu_s, points=len(branch),
                     seconds=time.time() - t0)
    f.write_text(json.dumps(info, indent=1, sort_keys=True))
    print(f"{time.time() - t0:.0f} s")


def load(tag, kind):
    rows = [r for r in csv.DictReader(open(HERE / f"rbc_bifurcation_{tag}.csv")) if r["kind"] == kind]
    return np.array([float(r["Ra"]) for r in rows]), np.array([float(r["Nu"]) for r in rows])


def reference(case):
    """Ra and Nu of the spectral reference (the finest grid of each Ra)."""
    rows = [r for r in csv.DictReader(open(HERE / "rbc_bifurcation_reference.csv"))
            if float(r["Pr"]) == CASES[case]["pr"]]
    best = {}
    for r in sorted(rows, key=lambda r: int(r["Nz"])):
        best[float(r["Ra"])] = float(r["Nu"])
    ra = np.array(sorted(best))
    return ra, np.array([best[v] for v in ra])


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OI = rbc_box.OI
    info = json.loads((HERE / "rbc_bifurcation.json").read_text())
    grids = {case: sorted((v["H"] for v in info.values() if v["case"] == case)) for case in CASES}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    for a, case in zip(ax, CASES):
        H = grids[case][-1]
        v = info[f"{case}{H}"]
        ra, nu = load(f"{case}{H}", "branch")
        a.plot([1400, v["ra_c"]], [1, 1], "-", color=OI["black"], lw=1.2, label="conduction state, stable")
        a.plot([v["ra_c"], CASES[case]["ra_max"]], [1, 1], "--", color=OI["black"], lw=1.2,
               label="conduction state, unstable")
        a.plot(np.r_[v["ra_c"], ra], np.r_[1, nu], "-", color=OI["blue"], lw=1.4,
               label=f"lattiflow.ecs, rolls (H = {H} cells)")
        a.plot([v["ra_c"]], [1], "o", color=OI["blue"], ms=5)
        rr, rn = reference(case)
        a.plot(rr, rn, "o", color=OI["vermillion"], mfc="none", ms=7, label="Dedalus (spectral)")
        if case == "B":
            a.plot(list(CLEVER_BUSSE), list(CLEVER_BUSSE.values()), "s", color=OI["green"], mfc="none", ms=7,
                   label="Clever & Busse (1974)")
        a.set_xlabel("Ra")
        a.set_ylabel("Nu")
        a.set_title(f"({'ab'[case == 'B']}) Pr = {v['Pr']:g}, k = {v['k']:.3f}: "
                    f"Ra$_c$ = {v['ra_c']:.1f} (theory {v['ra_c_theory']:.1f})", fontsize=9)
        a.legend(fontsize=7.5, loc="upper left")
    a = ax[2]
    for case, color in (("A", OI["blue"]), ("B", OI["orange"])):
        Hs = np.array(grids[case], float)
        rr, rn = reference(case)
        top = CASES[case]["ra_max"]
        err_nu = [abs(dict(zip(*load(f"{case}{int(H)}", "target")))[top] / rn[list(rr).index(top)] - 1) for H in Hs]
        err_ra = [abs(info[f"{case}{int(H)}"]["ra_c"] / info[f"{case}{int(H)}"]["ra_c_theory"] - 1) for H in Hs]
        a.loglog(Hs, err_ra, "o-", color=color, ms=5, label=f"Ra$_c$, case {case}")
        a.loglog(Hs, err_nu, "s--", color=color, mfc="none", ms=5, label=f"Nu at Ra = {top:g}, case {case}")
    hh = np.array([16.0, 128.0])
    a.loglog(hh, 2e-3 * (hh / 16) ** -2, ":", color=OI["black"], lw=1, label="slope $-2$")
    a.set_xlabel("H (cells across the layer)")
    a.set_ylabel("relative difference from the reference")
    a.set_title("(c) grid convergence", fontsize=9)
    a.legend(fontsize=7.5)
    fig.savefig(HERE / "rbc_bifurcation.png", dpi=150)
    print("wrote", HERE / "rbc_bifurcation.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSVs")
    p.add_argument("--case", choices=tuple(CASES), default="A")
    p.add_argument("--H", type=int, default=32, help="cells across the layer")
    p.add_argument("--device", help="cpu or gpu (default: the GPU if there is one)")
    a = p.parse_args()
    if a.plot:
        plot()
    else:
        main(a.case, a.H, a.device)
