"""Onset of Rayleigh-Benard convection from Newton + Arnoldi, against linear
theory and against time stepping (docs/ecs-guide.md section 4, Figure 3).

    python docs/ecs/onset_rbc.py           # run (about 1 min on a GPU), write CSV + PNG
    python docs/ecs/onset_rbc.py --plot    # redraw the figure from the CSV

Box 2H x H (k = pi / H), Pr = 1, tau = 0.8 (docs/ecs/rbc_box.py), H = 16 and 32.
1. At each Ra: Newton converges the conduction state, ecs.stability gives the
   leading growth rates of DF^T, T = 0.2 H^2/kappa; growth rate
   lambda = log(mu) / T, in units kappa / H^2. Ra_c by linear interpolation
   of the leading growth rate. Reference: Chebyshev solution of the linear
   problem at the same k (rbc_theory.py; Ra_c(k = pi) = 1707.92).
2. Time stepping (H = 16, Ra = 1500 and 1900): perturb the steady state by
   1e-6 |x| along the leading mode, run, and fit the growth of |x(t) - x*|.
3. The same growth rate from three flow-map times T (0.1, 0.2, 0.4 H^2/kappa),
   and the Ritz values that drop_odd_even removes (H = 16, Ra = 1900).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import rbc_box
import rbc_theory

HERE = Path(__file__).resolve().parent
RAS = [1500, 1600, 1700, 1800, 1900]
HS = [16, 32]


def at_pi(st, T, tol=1e-3):
    """Ritz values with |arg mu| within tol of pi (Im lambda T = +-pi): odd-even
    lattice modes that drop_odd_even missed because Arnoldi split a (nearly)
    double multiplier -1 into a pair -1 +- i delta with delta > 1e-10."""
    return np.abs(np.abs(np.angle(st.multiplier)) - np.pi) < tol


def steady(ra, H, T_frac=0.2):
    """Solver, flow map, T and the Newton-converged conduction state."""
    from lattiflow import ecs
    s = rbc_box.box(ra, H=H)
    t_diff = rbc_box.diffusive_time(s, H)
    T = int(T_frac * t_diff) | 1
    fmap = ecs.FlowMap(s)
    x0 = fmap.state()
    r = ecs.newton(fmap, x0, T, tol=1e-11 * np.linalg.norm(x0), krylov_dim=40, krylov_dim_min=5)
    assert r.success
    return s, fmap, T, t_diff, r


def main():
    from lattiflow import ecs
    rows, out = [], {"theory_ra_c_k_pi": rbc_theory.critical_ra(np.pi)}
    # 1. growth rates against Ra
    for H in HS:
        g0 = []
        for ra in RAS:
            s, fmap, T, t_diff, r = steady(ra, H)
            st = ecs.stability(fmap, r.x, T, n=40, tol=1e-8, nconv=4, nmodes=2)
            odd = at_pi(st, T)
            lam = st.growth_rate[~odd] * t_diff
            theory = rbc_theory.growth_rates(ra, np.pi)[0].real
            g0.append(lam[0].real)
            print(f"H = {H:2d}, Ra {ra}: Newton {len(r.history) - 1} its; leading growth rates "
                  + ", ".join(f"{v.real:+.4f}" for v in lam[:4])
                  + f"  (theory {theory:+.4f}); Ritz residual {st.residual[0]:.0e}, "
                  f"odd-even dropped {st.odd_even} + {odd.sum()} more at arg(mu) = pi")
            rows.append([H, ra, lam[0].real, lam[1].real, lam[2].real, theory])
        i = int(np.argmax(np.array(g0) > 0))
        ra_c = RAS[i - 1] - g0[i - 1] * (RAS[i] - RAS[i - 1]) / (g0[i] - g0[i - 1])
        out[f"ra_c_H{H}"] = ra_c
        print(f"H = {H}: Ra_c = {ra_c:.1f} (theory at k = pi: {out['theory_ra_c_k_pi']:.2f}, "
              f"{100 * (ra_c / out['theory_ra_c_k_pi'] - 1):+.2f} %)")
    # 2. time stepping from the perturbed steady state
    for ra in (1500, 1900):
        s, fmap, T, t_diff, r = steady(ra, 16)
        st = ecs.stability(fmap, r.x, T, n=40, tol=1e-8, nconv=2, nmodes=1)
        m = fmap.project(st.modes[:, 0].real)
        x = r.x + 1e-6 * np.linalg.norm(r.x) * m / np.linalg.norm(m)
        t, a = [], []
        for k in range(12):
            t.append(k * T)
            a.append(np.log(np.linalg.norm(x - r.x)))
            x = fmap(x, T)
        slope = np.polyfit(t[2:], a[2:], 1)[0] * t_diff
        arn = st.growth_rate[0].real * t_diff
        print(f"Ra {ra}: growth rate by time stepping {slope:+.4f}, by Arnoldi {arn:+.4f} "
              f"(difference {abs(slope - arn):.1e})")
        out[f"time_stepping_{ra}"] = dict(time_stepping=slope, arnoldi=arn)
    # 3. independence of T; the odd-even Ritz values
    for frac in (0.1, 0.2, 0.4):
        s, fmap, T, t_diff, r = steady(1900, 16, frac)
        st = ecs.stability(fmap, r.x, T, n=40, tol=1e-8, nconv=2, nmodes=1)
        print(f"T = {T:4d} steps ({frac} H^2/kappa): leading growth rate "
              f"{st.growth_rate[0].real * t_diff:+.6f}, multiplier {st.multiplier[0].real:.4f}")
        out[f"T_{T}"] = st.growth_rate[0].real * t_diff
    s, fmap, T, t_diff, r = steady(1900, 16)
    st = ecs.stability(fmap, r.x, T, n=40, tol=1e-8, nconv=6, nmodes=1, drop_odd_even=False)
    odd = [(m, l) for m, l in zip(st.multiplier, st.growth_rate) if abs(abs(np.angle(m)) - np.pi) < 1e-3]
    print(f"drop_odd_even=False: {len(odd)} of the {len(st.multiplier)} Ritz values have arg(mu) = pi, e.g. "
          + ", ".join(f"mu = {m.real:+.6f}{m.imag:+.1e}i (Im lambda T = {l.imag * T:+.6f})" for m, l in odd[:4]))
    out["odd_even"] = [[float(m.real), float(m.imag), float(l.imag * T)] for m, l in odd]
    (HERE / "onset_rbc.json").write_text(json.dumps(out, indent=1))
    with open(HERE / "onset_rbc.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["H", "Ra", "growth_1", "growth_2", "growth_3", "theory"])
        w.writerows(rows)


def plot():
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(HERE / "onset_rbc.csv")))
    info = json.loads((HERE / "onset_rbc.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ra = np.linspace(1450, 1950, 41)
    ax.plot(ra, [rbc_theory.growth_rates(r, np.pi)[0].real for r in ra], "-", color=rbc_box.OI["black"],
            lw=1, label=r"linear theory, $k = \pi/H$")
    for H, col, mk in ((16, rbc_box.OI["vermillion"], "s"), (32, rbc_box.OI["blue"], "o")):
        r = [float(v["Ra"]) for v in rows if int(v["H"]) == H]
        g = [float(v["growth_1"]) for v in rows if int(v["H"]) == H]
        ax.plot(r, g, mk, color=col, mfc="none", label=f"Newton + Arnoldi, H = {H}")
    for ra_ in (1500, 1900):
        ts = info[f"time_stepping_{ra_}"]["time_stepping"]
        ax.plot([ra_], [ts], "+", color=rbc_box.OI["green"], ms=10,
                label="time stepping, H = 16" if ra_ == 1500 else None)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvline(info["theory_ra_c_k_pi"], color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("Ra")
    ax.set_ylabel(r"leading growth rate $\lambda$  ($\kappa/H^2$)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "onset_rbc.png", dpi=150)
    print("wrote", HERE / "onset_rbc.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSV")
    if not p.parse_args().plot:
        main()
    plot()
