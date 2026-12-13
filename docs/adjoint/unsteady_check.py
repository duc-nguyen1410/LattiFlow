"""Unsteady adjoint check (docs/adjoint-guide.md §13): the gradient of the
time-averaged drag of a cylinder shedding vortices, against finite differences.

D2Q9 TRT channel 200 x 50 (walls top and bottom), velocity inlet U = 0.08,
pressure outlet, a cylinder of diameter D = 10 (staircase), Re = U D / nu = 100,
and a porous Brinkman plate (alpha = 0.01) five diameters behind the cylinder,
which the vortices cross (it lowers the lift amplitude by 2 %, not more). After a
transient the wake sheds periodically; from that state f0,

    J = (1/N) sum_{n=1}^{N} F_x(f*_n),   N = 1200 steps (about two periods),

the drag on the cylinder averaged over the window. Checked:
  * dJ/dalpha at the two plate cells of largest sensitivity and along a random
    direction over the plate, dJ/du_inlet, dJ/drho_outlet and dJ/df0 along a
    random direction, against fourth-order central differences of J;
  * the gradient with K = 30 stored states (binomial checkpointing) against the
    one that stores all N + 1 states;
  * the figure unsteady_cylinder.png: vorticity at f0 and dJ/dalpha.

    PYTHONPATH=build/release/python python docs/adjoint/unsteady_check.py   # GPU if built, else CPU
Output: docs/adjoint/unsteady_check.txt (and the figure).
"""
import os
import sys
import time

import numpy as np

import lattiflow
from lattiflow import adjoint as adj

HERE = os.path.dirname(os.path.abspath(__file__))
NX, NY, D, U, RE = 200, 50, 10, 0.08, 100.0
N, K, EPS = 1200, 30, 1e-4
TRANSIENT = 30000
out_lines = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    out_lines.append(line)


nu = U * D / RE
tau = 3 * nu + 0.5
xc, yc = 50, NY // 2 + 0.5  # slightly off the centre line: shedding starts sooner
X, Y = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
cyl = (X - xc) ** 2 + (Y - yc) ** 2 <= (D / 2) ** 2
alpha0 = np.zeros((NX, NY))
plate = (X >= 100) & (X < 104) & (Y >= NY // 2 - 8) & (Y < NY // 2 + 8)
alpha0[plate] = 0.01


def make(alpha=alpha0, u_in=U, rho_out=1.0):
    s = lattiflow.Solver((NX, NY), tau=tau, collision="trt")
    ids = {"wall": s.add_boundary("wall"), "cyl": s.add_boundary("wall"),
           "inlet": s.add_boundary("velocity", velocity=(u_in, 0)),
           "outlet": s.add_boundary("pressure", density=rho_out)}
    g = np.zeros((NX, NY), np.uint8)
    g[:, 0] = g[:, -1] = ids["wall"]
    g[0, 1:-1], g[-1, 1:-1] = ids["inlet"], ids["outlet"]
    g[cyl] = ids["cyl"]
    s.geometry = g
    s.set_brinkman(alpha)
    return s, ids


s, ids = make()
say(f"device {s.device}; grid {NX} x {NY}, D = {D}, U = {U}, Re = {RE:g}, tau = {tau:.4f}, TRT")
s.set_uniform(1.0, (U, 0))
t0 = time.time()
s.run(TRANSIENT - 2000)
lift = []
for _ in range(2000 // 10):  # last 2000 steps: lift signal for the period
    s.run(10)
    lift.append(s.boundary_force(ids["cyl"])[0][1])
lift = np.array(lift) - np.mean(lift)
cross = np.where((lift[:-1] < 0) & (lift[1:] >= 0))[0]
period = 10 * np.mean(np.diff(cross)) if len(cross) > 2 else float("nan")
say(f"transient {TRANSIENT} steps ({time.time() - t0:.1f} s); shedding period {period:.0f} steps, "
    f"St = f D / U = {D / (period * U):.3f}; lift amplitude {np.abs(lift).max():.2e}")
f0 = s.populations()
vel = s.velocity()

drag = adj.force(ids["cyl"], (1.0, 0.0))


def J(alpha=alpha0, u_in=U, rho_out=1.0, df0=None):
    t, _ = make(alpha, u_in, rho_out)
    t.set_populations(f0 if df0 is None else f0 + df0)
    return t.unsteady_adjoint(drag, N, 1, gradient=False)["objective"]


s.set_populations(f0)
t0 = time.time()
Jv = J()
t_fwd = time.time() - t0
t0 = time.time()
r = s.unsteady_adjoint(drag, N, 1, checkpoints=K)
t_adj = time.time() - t0
cd = 2 * r["objective"] / (U * U * D)
say(f"J = mean drag over {N} steps = {r['objective']:.12e} (C_D = {cd:.3f}); "
    f"J alone (gradient=False) differs by {abs(Jv - r['objective']) / abs(Jv):.1e}")
say(f"adjoint with K = {K} stored states: {r['forward_steps']} forward steps "
    f"({r['forward_steps'] / N:.2f} N), {t_adj:.1f} s; J alone {t_fwd:.1f} s")


def fd4(fn):
    return (fn(-2) - 8 * fn(-1) + 8 * fn(1) - fn(2)) / (12 * EPS)


rows = []
g = np.where(plate, np.abs(r["gradient"]), 0).ravel()
for k in np.argsort(g)[-2:]:
    c = np.unravel_index(k, (NX, NY))
    e = np.zeros((NX, NY))
    e[c] = 1
    rows.append((f"dJ/dalpha at {tuple(int(i) for i in c)}", fd4(lambda h: J(alpha=alpha0 + h * EPS * e)), r["gradient"][c]))
d = np.where(plate, np.random.default_rng(1).random((NX, NY)), 0.0)
rows.append(("dJ/dalpha . d (random d on the plate)", fd4(lambda h: J(alpha=alpha0 + h * EPS * d)),
             float(np.sum(r["gradient"] * d))))
rows.append(("dJ/du_inlet", fd4(lambda h: J(u_in=U + h * EPS)), r["boundary_gradient"][ids["inlet"], 0]))
rows.append(("dJ/drho_outlet", fd4(lambda h: J(rho_out=1.0 + h * EPS)),
             r["boundary_gradient"][ids["outlet"], 3]))
v = np.random.default_rng(2).standard_normal(f0.shape) * (s.geometry == 0)[..., None]
rows.append(("dJ/df0 . v (random v)", fd4(lambda h: J(df0=h * EPS * v)), float(np.sum(r["initial"] * v))))
say("")
say(f"{'derivative':40s} {'finite differences':>20s} {'adjoint':>20s} {'rel. error':>10s}")
for name, fd, ad in rows:
    say(f"{name:40s} {fd:20.12e} {ad:20.12e} {abs(fd - ad) / abs(fd):10.1e}")
say(f"worst relative error {max(abs(fd - ad) / abs(fd) for _, fd, ad in rows):.1e} "
    f"(fourth-order central differences, step {EPS:g})")

s.set_populations(f0)
t0 = time.time()
full = s.unsteady_adjoint(drag, N, 1, checkpoints=N + 1)
t_full = time.time() - t0
say("")
say(f"store all {N + 1} states: {full['forward_steps']} forward steps, {t_full:.1f} s; "
    f"K = {K}: {r['forward_steps']} forward steps, {t_adj:.1f} s")
for k in ("gradient", "boundary_gradient", "initial"):
    e = np.abs(full[k] - r[k]).max() / np.abs(full[k]).max()
    say(f"  {k:18s} max |K={K} - all| / max |all| = {e:.1e}")
mem = f0.size * 8
say(f"  memory of the stored states: {K} x {mem / 1e6:.2f} MB vs {N + 1} x {mem / 1e6:.2f} MB")

with open(os.path.join(HERE, "unsteady_check.txt"), "w") as fh:
    fh.write("\n".join(out_lines) + "\n")

if "--no-figure" not in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = np.gradient(vel[1], axis=0) - np.gradient(vel[0], axis=1)
    w[s.geometry != 0] = np.nan
    gr = np.where(s.geometry == 0, r["gradient"], np.nan)
    fig, ax = plt.subplots(2, 1, figsize=(7.5, 4.4), constrained_layout=True)
    m = np.nanmax(np.abs(w)) * 0.6
    im = ax[0].imshow(w.T, origin="lower", cmap="RdBu_r", vmin=-m, vmax=m)
    ax[0].set_title(r"(a) vorticity at the start of the window")
    fig.colorbar(im, ax=ax[0], shrink=0.8)
    m = np.nanmax(np.abs(gr)) * 0.3
    im = ax[1].imshow(gr.T, origin="lower", cmap="PuOr_r", vmin=-m, vmax=m)
    ax[1].contour(plate.T.astype(float), levels=[0.5], colors="k", linewidths=0.8)
    ax[1].set_title(r"(b) $dJ/d\alpha$, $J$ = drag averaged over %d steps" % N)
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.savefig(os.path.join(HERE, "unsteady_cylinder.png"), dpi=150)
