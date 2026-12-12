"""Newton-Krylov on the Rayleigh-Benard box: a steady convection roll at
Ra = 2500 (docs/ecs-guide.md section 3.6, Figure 2).

    python docs/ecs/newton_roll.py           # run (about 30 s on a GPU), write CSV + PNG
    python docs/ecs/newton_roll.py --plot    # redraw the figure from the CSV

1. Time stepping from a noisy conduction state for 1.0 diffusive time gives
   a roll that is still growing (Nu = 1.33; relative residual 2e-2).
2. ecs.newton from that state, T = 0.2 H^2/kappa (511 steps), four times:
   the defaults (eps = 1e-7, krylov_dim_min = 20), krylov_dim_min = 5,
   a poor JVP (eps = 1e-3, relative error ~1e-4 by check_jvp.py) and a small
   Krylov space (krylov_dim = 5). Residual history, the number of time steps
   each run costs, and the change of the total mass (which Newton should keep).
3. Checks that do not use Newton: the roll is invariant under F over 1, 2, 10
   periods T; long time stepping (30 diffusive times) reaches the same roll
   (same Nu, same temperature field after the best periodic shift).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import rbc_box

HERE = Path(__file__).resolve().parent
RA = 2500
START = 1.0          # diffusive times of time stepping before Newton


def counted(s):
    """Count the time steps the solver runs (the cost of Newton)."""
    run, s.steps_run = s.run, 0
    def wrapped(n):
        s.steps_run += n
        run(n)
    s.run = wrapped
    return s


def main():
    from lattiflow import ecs
    s = rbc_box.box(RA, noise=0.02)
    t_diff = rbc_box.diffusive_time(s)
    T = int(0.2 * t_diff) | 1
    s.run(int(START * t_diff))
    x0 = ecs.FlowMap(s).state()
    nx0 = np.linalg.norm(x0)
    print(f"T = {T} steps; start: Nu = {rbc_box.nusselt(s):.4f}")
    runs = {"default": dict(), "krylov_dim_min=5": dict(krylov_dim_min=5), "eps=1e-3": dict(eps=1e-3),
            "krylov_dim=5": dict(krylov_dim=5, krylov_dim_min=5)}
    rows, out = [], {}
    for name, kw in runs.items():
        sim = counted(rbc_box.box(RA))
        fmap = ecs.FlowMap(sim)
        r = ecs.newton(fmap, x0, T, tol=1e-11 * nx0, max_iter=12, krylov_dim=kw.pop("krylov_dim", 40),
                       **kw)
        rel = [h / nx0 for h in r.history]
        q = [np.log(rel[i + 1]) / np.log(rel[i]) for i in range(len(rel) - 1) if rel[i + 1] > 2e-11]
        dm = fmap.mass(r.x) - fmap.mass(x0)
        print(f"{name:16s}: {'converged' if r.success else 'NOT converged'} in {len(rel) - 1} iterations, "
              f"{sim.steps_run} time steps ({sim.steps_run / T:.0f} flow maps), mass change {dm:+.1e}; "
              "relative residuals " + ", ".join(f"{v:.1e}" for v in rel))
        print(f"{'':16s}  order estimate log r(k+1) / log r(k): " + ", ".join(f"{v:.2f}" for v in q))
        rows += [[name, i, v] for i, v in enumerate(rel)]
        out[name] = dict(iterations=len(rel) - 1, steps=sim.steps_run, residuals=rel,
                         success=bool(r.success), mass_change=dm)
        if name == "krylov_dim_min=5":
            x, fmap_n, sim_n = r.x, fmap, sim
    # the same from an earlier, weaker roll: Newton lands on another equilibrium
    early = rbc_box.box(RA, noise=0.02)
    early.run(int(0.7 * t_diff))
    nu_early = rbc_box.nusselt(early)
    fe = ecs.FlowMap(early)
    xe = fe.state()
    re = ecs.newton(fe, xe, T, tol=1e-11 * nx0, krylov_dim=40, krylov_dim_min=5)
    fe.set_state(re.x)
    print(f"from 0.7 diffusive times (Nu = {nu_early:.4f}): converged {re.success} in {len(re.history) - 1} "
          f"iterations to Nu = {rbc_box.nusselt(early):.6f}, max |u| = {np.abs(early.velocity()).max():.1e}"
          " (the conduction state)")
    out["from_0.7"] = dict(nu_start=nu_early, nu_end=rbc_box.nusselt(early), success=bool(re.success),
                           residuals=[h / nx0 for h in re.history])
    # 3. checks without Newton
    inv = {k: float(np.linalg.norm(fmap_n(x, k * T) - x) / np.linalg.norm(x)) for k in (1, 2, 10)}
    fmap_n.set_state(x)
    nu_n, T_n = rbc_box.nusselt(sim_n), sim_n.scalar()
    d = rbc_box.box(RA, noise=0.02)
    d.run(int(30 * t_diff))
    fm = ecs.FlowMap(d)
    xa = fm.state()
    d.run(1)
    x_dns = 0.5 * (xa + fm.state())          # mean of two steps: removes the odd-even part
    fm.set_state(x_dns)
    nu_dns, T_dns = rbc_box.nusselt(d), d.scalar()
    best = min(range(T_dns.shape[0]), key=lambda k: np.abs(np.roll(T_n, k, 0) - T_dns).max())
    dT = float(np.abs(np.roll(T_n, best, 0) - T_dns).max())
    dns_res = float(np.linalg.norm(fm(x_dns, T) - x_dns) / np.linalg.norm(x_dns))
    print(f"invariance |F^kT(x) - x| / |x|: " + ", ".join(f"k={k}: {v:.1e}" for k, v in inv.items()))
    print(f"Nu: Newton {nu_n:.6f}, time stepping 30 H^2/kappa {nu_dns:.6f} (its residual {dns_res:.1e}); "
          f"max |T_newton - T_dns| after a shift of {best} cells: {dT:.1e}")
    out.update(T=T, invariance=inv, nu_newton=nu_n, nu_dns=nu_dns, dns_residual=dns_res, max_dT=dT)
    (HERE / "newton_roll.json").write_text(json.dumps(out, indent=1))
    with open(HERE / "newton_roll.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "iteration", "relative_residual"])
        w.writerows(rows)


def plot():
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(HERE / "newton_roll.csv")))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    style = {"default": (rbc_box.OI["black"], "x", r"defaults ($\varepsilon=10^{-7}$, $k_{min}=20$)"),
             "krylov_dim_min=5": (rbc_box.OI["blue"], "o", r"$k_{min}=5$"),
             "eps=1e-3": (rbc_box.OI["vermillion"], "s", r"poor JVP ($\varepsilon=10^{-3}$)"),
             "krylov_dim=5": (rbc_box.OI["green"], "^", r"small Krylov space ($k_{max}=5$)")}
    for name, (col, mk, lab) in style.items():
        it = [int(r["iteration"]) for r in rows if r["run"] == name]
        res = [float(r["relative_residual"]) for r in rows if r["run"] == name]
        ax.semilogy(it, res, mk + "-", color=col, mfc="none", label=lab)
    ax.axhline(1e-11, color=rbc_box.OI["black"], lw=0.8, ls="--")
    ax.text(0.1, 1.6e-11, "tolerance", fontsize=8)
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel(r"$\|x - F^T(x)\| \,/\, \|x\|$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "newton_roll.png", dpi=150)
    print("wrote", HERE / "newton_roll.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSV")
    if not p.parse_args().plot:
        main()
    plot()
