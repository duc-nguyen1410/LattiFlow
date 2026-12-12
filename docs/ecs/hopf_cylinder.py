"""The Hopf bifurcation of the cylinder wake: continuation of the steady wake
in Re with Arnoldi at every point, the aliasing check, and the growth seen in
time stepping (docs/ecs-guide.md sections 4-5, Figure 4).

    python docs/ecs/hopf_cylinder.py           # run (about 13 min on a shared GPU), write CSV + PNG
    python docs/ecs/hopf_cylinder.py --plot    # redraw the figure from the CSV

Domain of examples/ecs_cylinder.py (x in [-14.5, 44.5] D, |y| <= 24.5 D,
velocity U on the inlet and the sides, pressure outlet), D = 8 cells,
U = 0.1 (Ma = 0.17), 80 steps per D/U, flow-map time T = 2 D/U (161 steps).
1. ecs.continuation in Re = U D / nu (set through tau), from Re = 40 to about
   60, with compute_stability: the leading vortical eigenvalue of the steady
   wake at each point (sound modes, density share >= 0.1, are skipped);
   Re_c where its real part crosses zero (quadratic fit).
2. Aliasing: at Re = 60 Arnoldi with T = 2 and T = 6 D/U. A multiplier
   mu = exp(lambda T) only gives Im lambda modulo 2 pi / T.
3. Time stepping at Re = 60 from the steady wake plus 1e-6 times the leading
   mode: growth rate and frequency of the probe signal v(3 D behind the
   cylinder) against Arnoldi.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import rbc_box

HERE = Path(__file__).resolve().parent
D, U = 8, 0.1
SPU = D / U                    # steps per D/U


def cylinder(re):
    import lattiflow
    x0, x1, h = -14.5, 44.5, 24.5
    nx, ny = round((x1 - x0) * D), round(2 * h * D)
    cx, cy = -x0 * D, h * D
    s = lattiflow.Solver((nx, ny), tau=3 * U * D / re + 0.5, device=rbc_box.device(), precision="double")
    far = s.add_boundary("velocity", velocity=(U, 0))
    outlet = s.add_boundary("pressure", density=1.0)
    ids = np.zeros((nx, ny), np.uint8)
    ids[:, 0] = ids[:, -1] = far
    ids[0, :] = far
    ids[-1, 1:-1] = outlet
    s.geometry = ids
    s.add_geometry(lattiflow.circle((cx, cy), D / 2), method="interpolated")
    s.set_uniform(1.0, (U, 0))
    return s, (int(cx + 3 * D), int(cy))


def set_re(s, re):
    s.set_tau(3 * U * D / re + 0.5)


def odd(n):
    n = int(round(n))
    return n + 1 - n % 2


def onset(rows):
    """Re where the growth rate of the vortical mode crosses zero: quadratic fit
    through the points that have a vortical mode, root inside their Re range
    (or just below it)."""
    r = np.array([[float(v) for v in row[:3]] for row in rows])
    r = r[~np.isnan(r[:, 1])]
    roots = np.roots(np.polyfit(r[:, 0], r[:, 1], 2))
    re_c = min((x.real for x in roots if abs(x.imag) < 1e-12 and x.real > r[0, 0] - 10),
               key=lambda x: abs(x - r[0, 0]))
    return re_c, float(np.interp(re_c, r[:, 0], r[:, 2]))


def main():
    from lattiflow import ecs
    out = {}
    s, probe = cylinder(40)
    s.run(round(60 * SPU))                       # steady wake at Re 40 (stable)
    fmap = ecs.FlowMap(s)
    T = odd(2 * SPU)
    x0 = fmap.state()
    tol = 1e-10 * np.linalg.norm(x0)
    # 1. continuation with stability
    branch = ecs.continuation(fmap, lambda re: set_re(s, re), x0, 40.0, 5.0, T, n_points=5, mu_end=58,
                              ds_max=0.12, tol=tol, krylov_dim=40, max_iter=10,
                              compute_stability=True, stability_kw=dict(n=100, tol=1e-6, nconv=2, nmodes=3))
    rows = []
    for p in branch:
        st = p.stability
        frac = ecs.density_fraction(fmap, p.x, st.modes)    # ~0.5 acoustic, ~0 vortical
        vortical = frac < 0.1
        if not vortical.any():                               # only sound modes converged: no data
            print(f"Re {p.mu:6.2f}: no vortical mode among the {len(frac)} leading modes "
                  f"(density shares {', '.join(f'{f:.2f}' for f in frac)}); point skipped")
            rows.append([p.mu, np.nan, np.nan, np.nan, frac[0]])
            continue
        k = int(np.argmax(vortical))                         # leading vortical mode
        if k:
            print("  skipped acoustic mode(s): " + ", ".join(
                f"{l.real * SPU:+.5f} +- {abs(l.imag) * SPU:.5f}i (density share {f:.2f})"
                for l, f in zip(st.growth_rate[:k], frac[:k])))
        lam = st.growth_rate[k] * SPU
        rows.append([p.mu, lam.real, abs(lam.imag), st.residual[k], frac[k]])
        print(f"Re {p.mu:6.2f}: Newton residual {p.residual / np.linalg.norm(p.x):.1e} (relative); "
              f"leading eigenvalue {lam.real:+.5f} +- {abs(lam.imag):.5f}i U/D, Ritz residual "
              f"{st.residual[k]:.0e}, density share {frac[k]:.3f}")
    re_c, w_c = onset(rows)
    print(f"Hopf: Re_c = {re_c:.2f}, frequency {w_c:.4f} U/D, St = {w_c / (2 * np.pi):.4f}")
    out.update(re_c=re_c, omega_c=w_c, strouhal_c=w_c / (2 * np.pi), branch=rows)
    # 2. aliasing at Re = 60
    set_re(s, 60)
    r = ecs.newton(fmap, branch[-1].x, T, tol=tol, krylov_dim=40, max_iter=10)
    x60 = r.x
    for T_du in (2.0, 6.0):
        Tn = odd(T_du * SPU)
        st = ecs.stability(fmap, x60, Tn, n=100, tol=1e-6, nconv=2, nmodes=1)
        lam = st.growth_rate[0] * SPU
        print(f"Re 60, T = {Tn} steps ({Tn / SPU:.4f} D/U): leading eigenvalue {lam.real:+.5f} +- "
              f"{abs(lam.imag):.5f}i U/D (Ritz residual {st.residual[0]:.0e}); Nyquist limit pi / T = {np.pi / (Tn / SPU):.4f} U/D")
        out[f"aliasing_T{T_du:g}"] = [lam.real, abs(lam.imag), np.pi / (Tn / SPU)]
        if T_du == 2.0:
            st60 = st
    # 3. time stepping from the perturbed steady wake
    lam = st60.growth_rate[0] * SPU
    m = st60.modes[:, 0].real
    x = x60 + 1e-6 * np.linalg.norm(x60) * m / np.linalg.norm(m)
    fmap.set_state(x60)
    v0 = s.velocity()[1][probe]                  # probe value of the steady wake
    fmap.set_state(x)
    every, t, v = 4, [], []
    for k in range(round(120 * SPU / every)):
        s.run(every)
        t.append((k + 1) * every / SPU)
        v.append(s.velocity()[1][probe] - v0)
    t, v = np.array(t), np.array(v)
    keep = t > 20                                # after the other modes have decayed
    peaks = [i for i in range(1, len(v) - 1) if keep[i] and v[i] > v[i - 1] and v[i] >= v[i + 1] and v[i] > 0]
    tp, vp = t[peaks], v[peaks]
    growth = np.polyfit(tp, np.log(vp), 1)[0]
    omega = 2 * np.pi / np.mean(np.diff(tp))
    print(f"Re 60 time stepping: growth {growth:+.5f} U/D, frequency {omega:.5f} U/D; "
          f"Arnoldi {lam.real:+.5f}, {abs(lam.imag):.5f} (differences {growth - lam.real:+.1e}, "
          f"{omega - abs(lam.imag):+.1e})")
    out["time_stepping_60"] = dict(growth=growth, omega=omega, arnoldi=[lam.real, abs(lam.imag)])
    (HERE / "hopf_cylinder.json").write_text(json.dumps(out, indent=1))
    with open(HERE / "hopf_cylinder.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Re", "growth", "frequency", "ritz_residual", "density_share"])
        w.writerows(rows)
    np.savez_compressed(HERE / "hopf_cylinder_probe.npz", t=t, v=v)


def plot():
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(HERE / "hopf_cylinder.csv")))
    info = json.loads((HERE / "hopf_cylinder.json").read_text())
    pr = np.load(HERE / "hopf_cylinder_probe.npz")
    rows = [r for r in rows if r["growth"] not in ("", "nan")]
    re = [float(r["Re"]) for r in rows]
    re_c, _ = onset([[r["Re"], r["growth"], r["frequency"]] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(re, [float(r["growth"]) for r in rows], "o-", color=rbc_box.OI["blue"], mfc="none",
               label=r"Re $\lambda$")
    ax[0].plot(re, [float(r["frequency"]) / 10 for r in rows], "s--", color=rbc_box.OI["orange"], mfc="none",
               label=r"$|$Im $\lambda| / 10$")
    ax[0].axhline(0, color="0.6", lw=0.6)
    ax[0].axvline(re_c, color="0.6", lw=0.6, ls=":")
    ax[0].text(re_c + 0.4, 0.045, f"Re$_c$ = {re_c:.1f}", fontsize=8)
    ax[0].set_xlim(re_c - 1.5, max(re) + 1)
    ax[0].set_xlabel("Re")
    ax[0].set_ylabel(r"leading eigenvalue ($U/D$)")
    ax[0].legend(fontsize=8)
    ax[0].set_title("(a) steady wake, continuation in Re", fontsize=9)
    ts = info["time_stepping_60"]
    ax[1].plot(pr["t"], pr["v"] / U, "-", color=rbc_box.OI["black"], lw=0.7, label="time stepping")
    t = pr["t"][pr["t"] > 20]
    a = np.abs(pr["v"][pr["t"] > 20]).max() * np.exp(ts["arnoldi"][0] * (t - t[-1])) / U
    ax[1].plot(t, a, "--", color=rbc_box.OI["vermillion"], label=r"$\propto e^{\mathrm{Re}\,\lambda\, t}$, Arnoldi")
    ax[1].plot(t, -a, "--", color=rbc_box.OI["vermillion"])
    ax[1].set_xlabel(r"$t$ ($D/U$)")
    ax[1].set_ylabel(r"$v - v^*$ at the probe ($U$)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("(b) Re = 60: perturbed steady wake", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "hopf_cylinder.png", dpi=150)
    print("wrote", HERE / "hopf_cylinder.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSV")
    if not p.parse_args().plot:
        main()
    plot()
