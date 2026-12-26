"""Bifurcation diagram of the cylinder wake (docs/ecs-guide.md section 4.8):
the steady wake and the shedding periodic orbit followed in Re, against nekecs.

    python docs/ecs/cylinder_branches.py --quick               # D = 8, few points (minutes)
    python docs/ecs/cylinder_branches.py --branch eq           # steady branch, D = 20 (GPU)
    python docs/ecs/cylinder_branches.py --branch po           # orbit branch, D = 20 (GPU)
    python docs/ecs/cylinder_branches.py --plot                # redraw the PNG from the CSVs
    python docs/ecs/cylinder_branches.py --refine 1 --outlet pressure_extrapolated
                                                               # the same on a refined grid (GPU)
    python docs/ecs/cylinder_branches.py --plot --refine 1     # the figure of both grids, from the CSVs

Domain of examples/ecs_cylinder.py (the nekecs domain: x in [-14.5, 44.5] D,
|y| <= 24.5 D, velocity U on the inlet and the sides, pressure outlet),
D = 20 cells, U = 0.1, D / U = 200 steps.
1. Steady wake: Newton (flow map T = 2 D/U, odd number of steps) at each Re
   of a fixed list from 36 to 100, the guess extrapolated from the last two
   points (secant). Then Arnoldi at every point from Re 100 down, each
   warm-started from the mode of the point above, keeping the leading
   vortical mode (density share < 0.1, section 4.6; odd-even modes dropped)
   if its Ritz residual is below 1e-3 (if there is none, Arnoldi again on
   the modes antisymmetric in y, as the shedding mode is). Re_c and St_c: linear interpolation
   of the zero crossing of Re(lambda). Aliasing check at Re 100: Arnoldi
   with T = 3 D/U.
2. Shedding orbit: at the first Re (above Re_c), time stepping from the
   steady wake plus its leading mode until the shedding saturates, then
   Newton with search_period=True. Each next Re starts from the previous
   orbit, time-stepped 3 periods at the new Re, with the period extrapolated.
   Floquet multipliers at Re 100.
Every converged point is saved (npy + json) in the runs folder, so a run that
was stopped restarts where it stopped. Failed points are recorded and skipped.
"""
import argparse
import csv
import json
import logging
import time
from pathlib import Path

import numpy as np

import rbc_box

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
U = 0.1
NEKECS = dict(re_c=46.05, omega_c=0.7483, st_c=0.1191, lam100=[0.127049, 0.740684],
              T100=5.98417083, st100=0.167108)
RE_EQ = [36, 40, 44, 46, 48, 50, 54, 58, 62, 66, 70, 75, 80, 85, 90, 95, 100]
RE_PO = [48, 50, 53, 56, 60, 65, 70, 75, 80, 85, 90, 95, 100]
QUICK_EQ, QUICK_PO = [40, 44, 48, 52, 56, 60], [52, 56, 60]
RITZ_MAX = 1e-3                 # report an eigenvalue only below this Ritz residual
SAME_MODE = 0.8                 # least overlap with the mode of the point above for the same mode
REFINE = 0                      # --refine: levels of refinement; D then counts the cells of level 0
OUTLET = "pressure"             # --outlet: kind of the outlet
log = logging.getLogger("branches")


def cylinder(D, re):
    """Solver of the nekecs domain with D cells per diameter at Re = U D / nu;
    returns it and the probe cell 3 D behind the cylinder on the centreline.
    With REFINE levels, D counts the cells of level 0 and the boxes of
    examples/ecs_cylinder.py around the cylinder and the wake are refined."""
    import lattiflow as lf
    x0, x1, h = -14.5, 44.5, 24.5
    nx, ny = round((x1 - x0) * D), round(2 * h * D)
    refined = {}
    if REFINE:                                # whole blocks of 16 cells; finer boxes, sizes in D
        nx, ny = -(-nx // 16) * 16, -(-ny // 16) * 16
        boxes = [((-3, -3), (20, 3)), ((-1.5, -1.5), (8, 1.5))][:REFINE]
        refined["refine"] = [(tuple(c + k * D for c, k in zip((-x0 * D, ny / 2), lo)),
                              tuple(c + k * D for c, k in zip((-x0 * D, ny / 2), hi)), level)
                             for level, (lo, hi) in enumerate(boxes, 1)]
    cx, cy = -x0 * D, ny / 2
    s = lf.Solver((nx, ny), tau=3 * U * D / re + 0.5, device=rbc_box.device(), precision="double",
                  **refined)
    far = s.add_boundary("velocity", velocity=(U, 0))
    outlet = s.add_boundary(OUTLET, density=1.0)
    ids = np.zeros((nx, ny), np.uint8)
    ids[:, 0] = ids[:, -1] = far
    ids[0, :] = far
    ids[-1, 1:-1] = outlet
    s.geometry = ids
    s.add_geometry(lf.circle((cx, cy), D / 2), method="interpolated")
    s.set_uniform(1.0, (U, 0))
    m = 2 ** REFINE                           # velocity() is on the grid of the finest level
    return s, (int((cx + 3 * D) * m), int(cy * m))


def residuals(st):
    """The 16 leading Ritz residuals as text."""
    return np.array2string(st.residual[:16], formatter={"float_kind": "{:.0e}".format})


def odd(n):
    n = int(round(n))
    return n + 1 - n % 2


def tag(kind, re):
    return f"{kind}_Re{re:06.2f}"


def done(runs, kind, re):
    """Saved result of a point: its json (converged or failed) or None."""
    f = runs / f"{tag(kind, re)}.json"
    return json.loads(f.read_text()) if f.exists() else None


def save(runs, kind, re, row, x=None, mode=None):
    if x is not None:
        np.save(runs / f"{tag(kind, re)}.npy", x)
    if mode is not None:
        np.save(runs / f"{tag(kind, re)}_mode.npy", mode)
    (runs / f"{tag(kind, re)}.json").write_text(json.dumps(row, indent=1))


def leading_vortical(fmap, x, st, guess=None):
    """Index of the leading converged mode (Ritz residual < RITZ_MAX) with
    density share < 0.1, and the density shares of the modes. With a guess (the
    mode of the point above) it is the mode with the largest overlap instead, if
    that is above SAME_MODE: below Re 44 a standing sound wave of the box, omega 0.57
    and antisymmetric in y too, decays more slowly than the shedding mode, and its
    density share is only 0.01, because the wake follows it. The overlap of
    neighbouring points is 0.97 or more, that of the two modes 0.2."""
    from lattiflow import ecs
    frac = ecs.density_fraction(fmap, x, st.modes)
    good = (frac < 0.1) & (st.residual[:len(frac)] < RITZ_MAX)
    if guess is not None:
        g, m = guess / np.linalg.norm(guess), st.modes / np.linalg.norm(st.modes, axis=0)
        overlap = np.maximum(abs(g.conj() @ m), abs(g @ m)) * good        # a mode or its conjugate
        k = int(np.argmax(overlap))
        return (k if overlap[k] > SAME_MODE else None), frac
    vort = np.nonzero(good)[0]
    return (int(vort[0]) if len(vort) else None), frac


def arnoldi(fmap, x, steps, guess, n, symmetry=None):
    from lattiflow import ecs
    st = ecs.stability(fmap, x, steps, n=n, tol=1e-6, nconv=4, nmodes=16,
                       guess=None if guess is None else [guess], symmetry=symmetry)
    k, frac = leading_vortical(fmap, x, st, guess)
    return st, k, frac


# ----------------------------------------------------------------------
# 1. steady branch
# ----------------------------------------------------------------------
def steady(D, res, runs, arnoldi_n, krylov):
    """Newton at every Re going up, then Arnoldi at every Re going down: above
    Re_c the vortical mode leads and Arnoldi finds it easily; each lower point
    starts from the mode of the point above (warm start)."""
    from lattiflow import ecs
    spu = D / U
    T = odd(2 * spu)
    s, _ = cylinder(D, res[0])
    fmap = ecs.FlowMap(s)
    log.info(f"steady branch D = {D}: {s}, T = {T} steps, Krylov vectors on {fmap.xp.__name__}")
    hist = []                                 # converged (Re, x)
    for re in res:
        old = done(runs, "eq", re)
        if old is not None:
            if old["converged"]:
                hist.append((re, np.load(runs / f"{tag('eq', re)}.npy")))
            log.info(f"Re {re}: Newton done earlier ({'converged' if old['converged'] else 'failed'})")
            continue
        t0 = time.time()
        s.set_tau(3 * U * D / re + 0.5)
        if not hist:                          # first point: time stepping from uniform flow
            s.set_uniform(1.0, (U, 0))
            s.run(round(60 * spu))
            x0 = fmap.state()
        elif len(hist) == 1:
            x0 = hist[-1][1]
        else:                                 # secant predictor in Re
            (ra, xa), (rb, xb) = hist[-2], hist[-1]
            x0 = xb + (re - rb) / (rb - ra) * (xb - xa)
        tol = 1e-10 * np.linalg.norm(x0)
        r = ecs.newton(fmap, x0, T, tol=tol, max_iter=8, krylov_dim=krylov, krylov_dim_min=krylov)
        rel = [v / np.linalg.norm(r.x) for v in r.history]
        row = dict(Re=re, converged=bool(r.success), newton_rel=rel, newton_iters=len(rel) - 1,
                   seconds=time.time() - t0)
        log.info(f"Re {re}: Newton {'converged' if r.success else 'FAILED (point dropped)'}, relative "
                 f"residuals {', '.join(f'{v:.1e}' for v in rel)}, {row['seconds']:.0f} s")
        save(runs, "eq", re, row, r.x if r.success else None)
        if r.success:
            hist.append((re, r.x))
    mode = None
    for re, x in reversed(hist):
        f = runs / f"eqst_Re{re:06.2f}.json"
        if f.exists():
            m = runs / f"{tag('eq', re)}_mode.npy"
            mode = np.load(m) if m.exists() else mode
            continue
        t0 = time.time()
        s.set_tau(3 * U * D / re + 0.5)
        st, k, frac = arnoldi(fmap, x, T, mode, arnoldi_n)
        subspace = "full"
        if k is None:   # sound modes in the way: retry among modes antisymmetric in y (as the shedding mode)
            log.info(f"Re {re}: no converged vortical mode in the full space (Ritz residuals "
                     f"{residuals(st)}); Arnoldi on R v = -v")
            st, k, frac = arnoldi(fmap, x, T, mode, arnoldi_n, symmetry=lambda v: -fmap.reflect(v, 1))
            subspace = "antisymmetric"
        row = dict(Re=re, subspace=subspace, arnoldi_steps=int(len(st.growth_rate) + st.odd_even),
                   odd_even_dropped=int(st.odd_even), seconds=time.time() - t0,
                   leading=[[float(l.real * spu), float(l.imag * spu), float(r_), float(fr)]
                            for l, r_, fr in zip(st.growth_rate[:16], st.residual[:16], frac)])
        if k is None:
            log.info(f"Re {re}: no converged vortical mode among the 16 leading (density shares "
                     f"{np.round(frac, 2)}, Ritz residuals {residuals(st)})")
        else:
            lam = st.growth_rate[k] * spu
            row.update(growth=float(lam.real), omega=float(abs(lam.imag)), ritz=float(st.residual[k]),
                       density_share=float(frac[k]), skipped_acoustic=int(k))
            mode = st.modes[:, k]
            np.save(runs / f"{tag('eq', re)}_mode.npy", mode)
            log.info(f"Re {re}: lambda = {lam.real:+.6f} +- {abs(lam.imag):.6f}i U/D, Ritz residual "
                     f"{st.residual[k]:.1e}, density share {frac[k]:.3f}, {k} modes ranked above, "
                     f"{row['arnoldi_steps']} Arnoldi steps, {row['seconds']:.0f} s")
        f.write_text(json.dumps(row, indent=1))
        summarize(runs, D)
    # aliasing / T-independence check at the highest Re: Arnoldi with T = 3 D/U
    if hist and not (runs / "eq_aliasing.json").exists():
        re, x = hist[-1]
        m = runs / f"{tag('eq', re)}_mode.npy"
        s.set_tau(3 * U * D / re + 0.5)
        T3 = odd(3 * spu)
        st, k, frac = arnoldi(fmap, x, T3, np.load(m) if m.exists() else None, arnoldi_n)
        if k is None:
            log.info(f"aliasing check Re {re}: no converged vortical mode (Ritz residuals {residuals(st)})")
        else:
            lam = st.growth_rate[k] * spu
            ritz = max(float(st.residual[k]), np.finfo(float).eps)   # started from the mode itself, it underflows to 0
            out = dict(Re=re, T_steps=T3, growth=float(lam.real), omega=float(abs(lam.imag)),
                       ritz=ritz, nyquist=float(np.pi / (T3 / spu)))
            log.info(f"aliasing check Re {re}, T = {T3} steps: lambda = {lam.real:+.6f} +- {abs(lam.imag):.6f}i "
                     f"(Ritz residual {ritz:.1e}), Nyquist pi/T = {out['nyquist']:.4f}")
            (runs / "eq_aliasing.json").write_text(json.dumps(out, indent=1))
    summarize(runs, D)


# ----------------------------------------------------------------------
# 2. periodic orbit branch
# ----------------------------------------------------------------------
def probe_v(s, probe):
    return float(s.velocity()[1][probe])


def saturate(s, probe, spu, max_time):
    """Time-step until the probe oscillation is periodic: returns the period
    in steps (mean of the last 4 periods) and the elapsed time in D/U."""
    every = 10
    v, n, amps, crossings = [probe_v(s, probe)], 0, [], []
    while n < max_time * spu:
        s.run(every)
        n += every
        v.append(probe_v(s, probe))
        if v[-2] < 0 <= v[-1]:                # upward zero crossing
            crossings.append(n - every + every * v[-2] / (v[-2] - v[-1]))
            if len(crossings) >= 2:
                per = crossings[-1] - crossings[-2]
                m = round(per / every)
                amps.append(np.ptp(v[-m:]) / 2)
                if len(amps) % 10 == 0:
                    log.info(f"  t = {n / spu:.0f} D/U: probe amplitude {amps[-1] / U:.4f} U, period {per / spu:.4f} D/U")
                if len(amps) >= 5 and amps[-1] > 1e-3 * U and \
                        max(abs(amps[-1] - amps[-j]) for j in (2, 3)) < 1e-3 * amps[-1] and \
                        np.ptp(np.diff(crossings[-5:])) < 1e-3 * per:
                    return float(np.mean(np.diff(crossings[-5:]))), n / spu, amps[-1] / U
    raise RuntimeError(f"no saturated shedding after {max_time} D/U")


def orbit(D, res, runs, krylov, floquet_n):
    from lattiflow import ecs
    spu = D / U
    s, probe = cylinder(D, res[0])
    fmap = ecs.FlowMap(s)
    log.info(f"orbit branch D = {D}: {s}, Krylov vectors on {fmap.xp.__name__}")
    hist = []                                 # (Re, x, period in steps)
    for i, re in enumerate(res):
        old = done(runs, "po", re)
        if old is not None:
            if old["converged"]:
                hist.append((re, np.load(runs / f"{tag('po', re)}.npy"), old["period_steps"]))
            log.info(f"Re {re}: done earlier ({'converged' if old['converged'] else 'failed'})")
            continue
        t0 = time.time()
        s.set_tau(3 * U * D / re + 0.5)
        info = {}
        if not hist:
            # steady wake + leading mode at this Re (its own solve: the eq job may run in parallel)
            T = odd(2 * spu)
            s.set_uniform(1.0, (U, 0))
            s.run(round(60 * spu))
            r = ecs.newton(fmap, fmap.state(), T, tol=1e-10 * np.linalg.norm(fmap.state()),
                           max_iter=8, krylov_dim=krylov, krylov_dim_min=krylov)
            g = runs / f"{tag('eq', re)}_mode.npy"   # warm start, if the eq job saved the mode at this Re
            g = np.load(g) if g.exists() else None
            st, k, _ = arnoldi(fmap, r.x, T, g, 100)
            if k is None:   # as in steady(): among the modes antisymmetric in y
                log.info(f"Re {re}: no converged vortical mode in the full space (Ritz residuals "
                         f"{residuals(st)}); Arnoldi on R v = -v")
                st, k, _ = arnoldi(fmap, r.x, T, g, 100, symmetry=lambda v: -fmap.reflect(v, 1))
            if k is None:
                raise RuntimeError(f"Re {re}: no converged vortical mode of the steady wake to start the "
                                   f"orbit from (Ritz residuals {residuals(st)})")
            lam = st.growth_rate[k] * spu
            m = st.modes[:, k].real
            # scale the mode to a peak velocity perturbation of 1e-2 U
            fmap.set_state(r.x)
            u0 = s.velocity()
            fmap.set_state(r.x + 1e-6 * m / np.linalg.norm(m))
            du = np.abs(s.velocity() - u0).max() / 1e-6
            x = r.x + 1e-2 * U / du * m / np.linalg.norm(m)
            log.info(f"Re {re}: steady wake (Newton {'converged' if r.success else 'FAILED'}), leading "
                     f"lambda = {lam.real:+.6f} +- {abs(lam.imag):.6f}i U/D; time stepping from wake + mode")
            fmap.set_state(x)
            period, t_sat, amp = saturate(s, probe, spu, 4000)
            info = dict(start="steady wake + leading mode", start_growth=float(lam.real),
                        start_omega=float(abs(lam.imag)), saturation_DU=t_sat, probe_amplitude=amp)
            log.info(f"  saturated after {t_sat:.0f} D/U, probe amplitude {amp:.4f} U, period {period / spu:.5f} D/U")
            x0 = fmap.state()
        else:
            # previous orbit, 3 periods of time stepping at the new Re; period extrapolated
            x0, period = hist[-1][1], hist[-1][2]
            if len(hist) >= 2:
                (ra, _, Ta), (rb, _, Tb) = hist[-2], hist[-1]
                period = Tb + (re - rb) / (rb - ra) * (Tb - Ta)
            fmap.set_state(x0)
            s.run(round(3 * hist[-1][2]))
            x0 = fmap.state()
            info = dict(start=f"orbit at Re {hist[-1][0]} + 3 periods")
        tol = 1e-9 * np.linalg.norm(x0)
        r = ecs.newton(fmap, x0, period, tol=tol, max_iter=8, krylov_dim=krylov,
                       krylov_dim_min=krylov, search_period=True)
        rel = [v / np.linalg.norm(r.x) for v in r.history]
        if not r.success:
            log.info(f"Re {re}: Newton FAILED, residuals {', '.join(f'{v:.1e}' for v in rel)}; point dropped")
            save(runs, "po", re, dict(Re=re, converged=False, newton_rel=rel, seconds=time.time() - t0, **info))
            continue
        closure = float(np.linalg.norm(fmap(r.x, 2 * r.period) - r.x) / np.linalg.norm(r.x))
        T = r.period / spu
        row = dict(Re=re, converged=True, newton_rel=rel, newton_iters=len(rel) - 1,
                   period_guess_steps=float(period), period_steps=float(r.period), period_DU=T,
                   strouhal=1 / T, closure_2T=closure, seconds=time.time() - t0, **info)
        log.info(f"Re {re}: Newton {len(rel) - 1} its (relative residuals {', '.join(f'{v:.1e}' for v in rel)}), "
                 f"T = {T:.6f} D/U, St = {1 / T:.6f}, closure 2T {closure:.1e}, {time.time() - t0:.0f} s")
        save(runs, "po", re, row, r.x)
        hist.append((re, r.x, r.period))
        summarize(runs, D)
    # Floquet multipliers of the last orbit (Re 100)
    if floquet_n and hist and not (runs / "po_floquet.json").exists():
        re, x, period = hist[-1]
        s.set_tau(3 * U * D / re + 0.5)
        t0 = time.time()
        st = ecs.stability(fmap, x, period, n=floquet_n, tol=1e-6, nconv=4, nmodes=8)
        frac = ecs.density_fraction(fmap, x, st.modes)
        out = dict(Re=re, arnoldi_n=floquet_n, seconds=time.time() - t0,
                   multipliers=[[float(m.real), float(m.imag), float(r_), float(f)]
                                for m, r_, f in zip(st.multiplier[:8], st.residual[:8], frac)])
        for m, r_, f in zip(st.multiplier[:8], st.residual[:8], frac):
            log.info(f"  Floquet {m.real:+.6f} {m.imag:+.6f}i |mu| {abs(m):.6f} residual {r_:.1e} density share {f:.3f}")
        (runs / "po_floquet.json").write_text(json.dumps(out, indent=1))
    summarize(runs, D)


# ----------------------------------------------------------------------
# CSV / JSON from the saved points
# ----------------------------------------------------------------------
def hopf(re, sig, om):
    """Linear interpolation of the zero of Re(lambda) along the branch (as nekecs)."""
    for i in range(1, len(re)):
        if sig[i - 1] * sig[i] < 0:
            a = sig[i - 1] / (sig[i - 1] - sig[i])
            return re[i - 1] + a * (re[i] - re[i - 1]), om[i - 1] + a * (om[i] - om[i - 1])
    return None, None


def summarize(runs, D):
    """Write cylinder_branches_eq.csv, _po.csv and .json into the runs folder."""
    load = lambda kind: sorted((json.loads(f.read_text()) for f in runs.glob(f"{kind}_Re*.json")),
                               key=lambda r: r["Re"])
    eq, po = load("eq"), load("po")
    for r in eq:   # Arnoldi results of the steady points
        f = runs / f"eqst_Re{r['Re']:06.2f}.json"
        if f.exists():
            r.update(json.loads(f.read_text()), seconds=r["seconds"] + json.loads(f.read_text())["seconds"])
    eq_ok = [r for r in eq if r["converged"] and r.get("ritz", 1) < RITZ_MAX]
    po_ok = [r for r in po if r["converged"]]
    with open(runs / "cylinder_branches_eq.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Re", "growth", "omega", "St", "ritz_residual", "density_share",
                    "newton_rel_residual", "newton_iters", "arnoldi_subspace", "seconds"])
        for r in eq_ok:
            w.writerow([r["Re"], f"{r['growth']:.7f}", f"{r['omega']:.7f}", f"{r['omega'] / (2 * np.pi):.7f}",
                        f"{r['ritz']:.1e}", f"{r['density_share']:.4f}", f"{r['newton_rel'][-1]:.1e}",
                        r["newton_iters"], r.get("subspace", "full"), f"{r['seconds']:.0f}"])
    with open(runs / "cylinder_branches_po.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Re", "period_steps", "period", "St", "newton_rel_residual", "newton_iters",
                    "closure_2T", "seconds"])
        for r in po_ok:
            w.writerow([r["Re"], f"{r['period_steps']:.5f}", f"{r['period_DU']:.8f}", f"{r['strouhal']:.7f}",
                        f"{r['newton_rel'][-1]:.1e}", r["newton_iters"], f"{r['closure_2T']:.1e}",
                        f"{r['seconds']:.0f}"])
    out = dict(D=D * 2 ** REFINE, refine=REFINE, outlet=OUTLET, U=U, nekecs=NEKECS,
               eq_points=len(eq_ok), eq_dropped=[dict(Re=r["Re"], reason="Newton failed" if not r["converged"] else
                                    "Arnoldi pending" if "leading" not in r else "no converged vortical mode in 16 Ritz values"
                                    if "ritz" not in r else f"Ritz residual {r['ritz']:.1e} > {RITZ_MAX:g}")
                               for r in eq if r not in eq_ok],
               po_points=len(po_ok), po_dropped=[dict(Re=r["Re"], reason="Newton failed")
                                                 for r in po if not r["converged"]])
    if eq_ok:
        re_c, w_c = hopf([r["Re"] for r in eq_ok], [r["growth"] for r in eq_ok], [r["omega"] for r in eq_ok])
        if re_c is not None:
            out.update(re_c=re_c, omega_c=w_c, st_c=w_c / (2 * np.pi))
        last = eq_ok[-1]
        out["eq_last"] = dict(Re=last["Re"], growth=last["growth"], omega=last["omega"], ritz=last["ritz"])
    if po_ok:
        last = po_ok[-1]
        out["po_last"] = dict(Re=last["Re"], period=last["period_DU"], St=last["strouhal"],
                              closure_2T=last["closure_2T"])
    for name in ("eq_aliasing", "po_floquet"):
        f = runs / f"{name}.json"
        if f.exists():
            out[name] = json.loads(f.read_text())
    out["seconds_eq"] = sum(r.get("seconds", 0) for r in eq)
    out["seconds_po"] = sum(r.get("seconds", 0) for r in po)
    (runs / "cylinder_branches.json").write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------
def williamson(re):
    """Williamson (1988, Phys. Fluids 31, 2742) fit to experiments, 49 < Re < 178."""
    return -3.3265 / re + 0.1816 + 1.6e-4 * re


def plot(folder, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OI = rbc_box.OI
    rd = lambda f: list(csv.DictReader(open(folder / f)))
    eq, po = rd("cylinder_branches_eq.csv"), rd("cylinder_branches_po.csv")
    info = json.loads((folder / "cylinder_branches.json").read_text())
    f = lambda rows, k: np.array([float(r[k]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.axhline(0, color="0.6", lw=0.8)
    ax.plot(f(eq, "Re"), f(eq, "growth"), "o-", color=OI["blue"], ms=4,
            label=r"steady wake: leading Re($\lambda$)")
    re_c = info.get("re_c")
    if re_c is not None:
        ax.axvline(re_c, color=OI["vermillion"], ls="--", lw=1)
        ax.annotate(f"Hopf  Re$_c$ = {re_c:.2f}\n(nekecs {NEKECS['re_c']:.2f})", (re_c, 0), xytext=(8, -36),
                    textcoords="offset points", color=OI["vermillion"], fontsize=9)
    ax.set_xlabel("Re")
    ax.set_ylabel(r"growth rate  Re($\lambda$) D / U")
    ax.set_title("Steady wake: leading eigenvalue along the branch", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    ax.plot(f(eq, "Re"), f(eq, "St"), "o-", color=OI["blue"], ms=4,
            label=r"linear mode of the steady wake, $\omega / 2\pi$")
    if po:
        ax.plot(f(po, "Re"), f(po, "St"), "s-", color=OI["orange"], ms=4,
                label="shedding periodic orbit, D / (U T)")
    r = np.linspace(49, 160, 200)
    ax.plot(r, williamson(r), ":", color=OI["black"], lw=1, label="Williamson (1988) fit to experiments")
    if re_c is not None:
        st_c = info["st_c"]
        ax.plot([re_c], [st_c], "*", color=OI["vermillion"], ms=11,
                label=f"Hopf point, St$_c$ = {st_c:.4f} (nekecs {NEKECS['st_c']:.4f})")
    ax.set_xlabel("Re")
    ax.set_ylabel(r"Strouhal number  f D / U")
    ax.set_title("Frequencies along the branches", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(png, dpi=150)
    print("wrote", png)


def plot_refined(png):
    """Both branches on the uniform grid (filled symbols) and on two levels (open symbols) against the
    points of nekecs (lines), and the differences from nekecs, from the CSVs next to this script."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import CubicSpline
    OI = rbc_box.OI

    def rd(name):
        rows = list(csv.DictReader(open(HERE / f"cylinder_branches{name}.csv")))
        return {k: np.array([float(r[k]) for r in rows]) for k in ("Re", "growth", "omega", "St") if k in rows[0]}

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), constrained_layout=True, sharex=True)
    for ax in axes.flat:
        ax.axhline(0, color="0.6", lw=0.8)
    grids = (("", "uniform grid", dict(ms=4)), ("_refined", "two levels", dict(ms=8, mfc="none")))
    for kind, key, col, color, marker, what in (("eq", "growth", 0, OI["blue"], "o", "steady wake"),
                                                ("eq", "St", 1, OI["blue"], "o", r"linear mode, $\omega / 2\pi$"),
                                                ("po", "St", 1, OI["orange"], "s", "shedding orbit, D / (U T)")):
        ref = rd(f"_nekecs_{kind}")
        line = CubicSpline(ref["Re"], ref[key])
        r = np.linspace(ref["Re"][0], ref["Re"][-1], 200)
        axes[0, col].plot(r, line(r), color=color, lw=1, label=f"{what}: nekecs")
        for name, grid, style in grids:
            d = rd(f"{name}_{kind}")
            axes[0, col].plot(d["Re"], d[key], marker, color=color, label=f"{what}: {grid}", **style)
            e = d[key] - line(d["Re"]) if key == "growth" else 100 * (d[key] / line(d["Re"]) - 1)
            axes[1, col].plot(d["Re"], e, marker + "-", color=color, lw=0.8, label=f"{what}: {grid}", **style)
    axes[0, 1].set_ylim(0.11, 0.17)
    axes[0, 0].set_ylabel(r"growth rate  Re($\lambda$) D / U")
    axes[0, 1].set_ylabel("Strouhal number  f D / U")
    axes[1, 0].set_ylabel("growth rate: difference from nekecs")
    axes[1, 1].set_ylabel("Strouhal number: difference from nekecs, %")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Re")
    fig.savefig(png, dpi=150)
    print("wrote", png)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plot", action="store_true", help="only redraw the figure from the CSVs")
    p.add_argument("--quick", action="store_true", help="D = 8, few points, runs/ecs_branches/quick")
    p.add_argument("--branch", choices=("eq", "po", "both"), default="both")
    p.add_argument("--runs", type=Path, help="folder of the saved points (default runs/ecs_branches[/quick])")
    p.add_argument("--krylov", type=int, default=60, help="GMRES Krylov dimension")
    p.add_argument("--arnoldi", type=int, default=100, help="maximum Arnoldi steps")
    p.add_argument("--floquet", type=int, default=100, help="Arnoldi steps for the Floquet multipliers (0: skip)")
    p.add_argument("--refine", type=int, default=0, choices=(0, 1, 2),
                   help="levels of refinement around the cylinder and the wake (boxes of "
                        "examples/ecs_cylinder.py); the diameter stays 20 cells of the finest level")
    p.add_argument("--outlet", default="pressure", choices=("pressure", "pressure_extrapolated"),
                   help="kind of the outlet; pressure_extrapolated stays stable when tau is close to 1/2, "
                        "as on level 0 of a refined grid")
    a = p.parse_args()
    REFINE, OUTLET = a.refine, a.outlet
    D = (8 if a.quick else 20) // 2 ** REFINE     # cells of level 0 per diameter
    runs = a.runs or ROOT / "runs" / "ecs_branches" / (("quick" if a.quick else "D20")
                                                       + (f"_refine{REFINE}" if REFINE else "")
                                                       + ("_extrapolated" if OUTLET != "pressure" else ""))
    if a.plot:   # the committed CSVs (docs/ecs), or the quick run's
        folder = runs if a.quick else HERE
        name = "cylinder_branches.png"
        if not a.quick:
            for k in ("_eq.csv", "_po.csv", ".json"):
                assert (HERE / f"cylinder_branches{k}").exists(), "run the branches first"
        if REFINE and not a.quick:
            plot_refined(HERE / "cylinder_branches_refined.png")
        else:
            plot(folder, folder / name)
        raise SystemExit
    runs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(runs / f"log_{a.branch}.txt", "a"), logging.StreamHandler()])
    if a.branch in ("eq", "both"):
        steady(D, QUICK_EQ if a.quick else RE_EQ, runs, a.arnoldi, a.krylov)
    if a.branch in ("po", "both"):
        orbit(D, QUICK_PO if a.quick else RE_PO, runs, a.krylov, a.floquet)
    out = summarize(runs, D)
    log.info(json.dumps({k: v for k, v in out.items() if k not in ("nekecs",)}, indent=1))
    if a.quick:
        try:
            plot(runs, runs / "cylinder_branches.png")
        except ImportError:
            log.info("no matplotlib here: redraw with --quick --plot elsewhere")
    elif (REFINE, OUTLET) in ((0, "pressure"), (1, "pressure_extrapolated")):
        # the two runs of the guide: the CSVs and the JSON that it and --plot use
        for k in ("_eq.csv", "_po.csv", ".json"):
            (HERE / f"cylinder_branches{'_refined' if REFINE else ''}{k}").write_bytes(
                (runs / f"cylinder_branches{k}").read_bytes())
