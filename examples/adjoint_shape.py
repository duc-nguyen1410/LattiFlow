"""Shape optimization with the shape adjoint: the body of least drag in a channel.

    python examples/adjoint_shape.py [--device gpu|cpu] [--cells 48] [--reynolds 40]
                                     [--iterations 8] [--modes 8] [--gif PATH]

A channel of height H and length 3 H between two no-slip walls, with a uniform
velocity U at the inlet and a fixed pressure at the outlet. A body of area
pi D^2 / 4 with D = H / 3 sits on the centreline. The Reynolds number U D / nu
is 40, and the flow is steady. The quantity to make small is the drag
coefficient

    C_D = F_x / (rho U^2 D / 2)          (F_x: force of the flow on the body)

The outline of the body is written as a function, outline(b, s):

    x + i y = D/2 (c exp(i s) + sum_{k=1..K} b_k exp(-i k s)),    0 <= s <= 2 pi

around its centre. The design variables are b_1 .. b_K, all zero for the
cylinder at the start. b_1 alone makes an ellipse with the half axes
D/2 (c + b_1) and D/2 (c - b_1), b_2 makes the front and the back different,
the others change the outline in shorter waves. c^2 = 1 + sum k b_k^2 keeps the
area. Real b_k make the body symmetric about the centreline. The body is held
by immersed-boundary markers on the outline (lattiflow.shape.CurveShape); any
other closed curve can take the place of outline().

1. Sensitivity. One steady adjoint solve gives the derivative of the drag with
   respect to the position and the weight of every marker
   (lattiflow.shape.adjoint); CurveShape.gradient turns them into dC_D / db_k
   for all k. The script checks dC_D / db_1 against a central finite difference
   of two more flow solutions.
2. Optimization. L-BFGS-B (scipy) changes b_1 .. b_K. Each evaluation is one
   steady flow (started from the last one) and one adjoint solve. The cylinder
   becomes a slender body, about five times as long as thick and pointed at
   both ends. The optimizer works with b_k (k + 1)^1.5 / sqrt(2), so that a
   short wave of the outline changes by little in one step.

The channel, the inlet and the outlet are set up with lattiflow.Simulation,
with D, U and the density as the units, so the viscosity is 1 / Re. --cells
is the number of cells across H = 3 D; the grid holds the boundary cells of
the walls, the inlet and the outlet, which therefore lie one cell inside the
box of 3 H by H. The adjoint is not wrapped by Simulation yet: lattiflow.shape
(set_markers, objective, adjoint) is called on sim.solver in lattice units,
so the outline of the body and its markers are in cells. docs/adjoint-guide.md,
section 15, has the method and the gradient checks of all objectives.

Prints the adjoint and the finite-difference value of dC_D / db_1 with their
relative difference, C_D after every iteration, and one result line: C_D and
the area of the body before and after, and the number of iterations. Saves
adjoint_shape.png (speed of the flow around the cylinder, with the
sensitivity of C_D on its outline, and around the optimized body; C_D against
the iteration); with --gif PATH also an animation of the
optimization, one frame per iteration (needs Pillow). The default
(H = 48 cells) takes 4.5 minutes on 8 cores of a server and lowers C_D from
4.71 to 2.72, by 42 %. The case on the page of this example is

    python examples/adjoint_shape.py --cells 96 --iterations 12 --device gpu

with C_D from 4.55 to 2.55, by 44 %.
"""
import argparse

import numpy as np
from scipy.optimize import minimize

import lattiflow as lf
from lattiflow import shape as sh

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", "--n", dest="n", type=int, default=48, help="cells across the channel")
p.add_argument("--reynolds", type=float, default=40.0, help="U D / nu; the flow must be steady")
p.add_argument("--iterations", type=int, default=8, help="iterations of the optimization")
p.add_argument("--modes", type=int, default=8, help="number K of the design variables of the outline")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the optimization")
args = p.parse_args()

N, RE = args.n, args.reynolds   # cells across H; Reynolds number U D / nu
D, U, rho = 1.0, 1.0, 1.0       # diameter of the cylinder of the same area, inlet speed, density: the units
nu = U * D / RE                 # viscosity
H = 3 * D                       # height of the box; it is 3 H long
dx = H / N                      # cell size
NA = args.modes                 # design variables b_1 .. b_K, in units of the radius

# x and y: where the fluid lies, one cell inside the box (see the top). ref_length, ref_velocity:
# the reference length and velocity; lattice_velocity: U in cells per step, which fixes the time
# step: 0.05, or less where the relaxation time would be above 0.8.
sim = lf.Simulation(x=(dx, 3 * H - dx), y=(dx, H - dx), ref_length=H, cells=N, ref_velocity=U,
                    lattice_velocity=min(0.05, 0.1 * U * dx / nu), viscosity=nu, density=rho,
                    periodic=(False, False),            # resting walls at the bottom and the top
                    collision="trt", device=args.device)
sim.set_boundary("x-", "velocity", velocity=(U, 0.0))   # inlet
sim.set_boundary("x+", "pressure", pressure=0.0)        # outlet (the adjoint takes this kind)
sim.set_velocity((U, 0.0))
solver, units = sim.solver, sim.units

# The body, in lattice units: lengths in cells, positions in the cells of sim.solver.
R = units.to_lattice(D, "length") / 2                   # radius of the cylinder
centre = (np.array([0.75 * H, H / 2]) - sim.lower) / dx + sim.origin


def outline(b, s):
    """The curve at the positions s for the design variables b, see the top of this file."""
    k = np.arange(1, len(b) + 1)
    c = np.sqrt(1 + np.sum(k * b**2))
    x = c * np.cos(s) + np.cos(np.outer(s, k)) @ b
    y = c * np.sin(s) - np.sin(np.outer(s, k)) @ b
    return centre[0] + R * x, centre[1] + R * y


body = sh.CurveShape(outline, n_markers=int(24 * R))    # neighbours stay closer than a cell
CD = units.factor("force_per_length") / (0.5 * rho * U**2 * D)   # lattice force -> drag coefficient


def flow(b, tol):
    """Steady flow around the body with the design variables b (starts from the current state)."""
    X, w, _, _ = body.markers(b)
    sh.set_markers(solver, X, w)
    chunk = 10 * N
    prev = sim.velocity()
    for k in range(1, 4000):
        sim.run(steps=chunk)
        u = sim.velocity()
        if np.abs(u - prev).max() <= tol * np.abs(u).max():
            return k * chunk
        prev = u
    raise RuntimeError("no steady state")


def drag(b, tol):
    flow(b, tol)
    return sh.objective(solver, marker_force=(1, 0)) * CD


def speed():
    u = sim.velocity()
    return np.hypot(u[0], u[1]).T / U


# ---- 1. sensitivity of the drag to the shape, checked for b_1 -----------------------
b0 = np.zeros(NA)
print(f"channel {3 * N} x {N} cells, D = {2 * R:.1f}, Re = {RE:g}, {body.n} markers, "
      f"{args.modes} design variables")
n = flow(b0, 1e-11)
r = sh.adjoint(solver, marker_force=(1, 0), tolerance=1e-10)
grad0 = body.gradient(b0, r) * CD
cd_start = r["objective"] * CD
print(f"cylinder: C_D = {cd_start:.5f}; flow steady in {n} steps, adjoint converged in "
      f"{r['steps']} steps")
# the same gradient as a function on the outline: C_D changes by the integral of
# sens(theta) dr(theta) d theta for a change dr of the radius made of b_1 .. b_K, that is of
# cos(2 theta) .. cos((K + 1) theta)
theta = np.linspace(0, 2 * np.pi, 240, endpoint=False)
sens = np.cos(np.outer(theta, np.arange(2, args.modes + 2))) @ grad0 / np.pi
u_start = speed()

h = 1e-3 / R                    # a thousandth of a cell
e = np.zeros(NA)
e[0] = h
fd = (drag(b0 + e, 1e-11) - drag(b0 - e, 1e-11)) / (2 * h)
print(f"dC_D/db_1: adjoint {grad0[0]:.6e}, finite difference {fd:.6e}, "
      f"relative difference {abs(grad0[0] - fd) / abs(fd):.1e}")

# ---- 2. optimization -----------------------------------------------------------------
evals = []                      # (b, C_D) of every flow and adjoint solve
history = [cd_start]            # C_D after each iteration
frames = [(0, body.curve(b0), cd_start, u_start)]

# The optimizer changes y_k = b_k / SCALE_k. Its first step has the length 1 in y: b_1 changes by
# 0.5 at most and a short wave by little, so the outline stays smooth.
SCALE = 2**0.5 / np.arange(2, args.modes + 2) ** 1.5


def fun(y):
    b = SCALE * y
    flow(b, 1e-9)
    r = sh.adjoint(solver, marker_force=(1, 0), tolerance=1e-8)
    evals.append((b, r["objective"] * CD))
    return r["objective"] * CD, SCALE * body.gradient(b, r) * CD


def step(y):
    """Called by the optimizer after every iteration."""
    b = SCALE * y
    cd = min(evals, key=lambda v: np.abs(v[0] - b).max())[1]
    history.append(cd)
    frames.append((len(history) - 1, body.curve(b), cd, speed()))
    print(f"  it {len(history) - 1:3d}  C_D = {cd:.5f}", flush=True)


res = minimize(fun, b0, jac=True, method="L-BFGS-B", callback=step,
               options=dict(maxiter=args.iterations, ftol=1e-7))
best = SCALE * res.x
flow(best, 1e-9)
u_end = speed()
area = [body.area_of(b) for b in (b0, best)]
print("b_k / (D/2): " + " ".join(f"{v:+.3f}" for v in best))
print(f"optimized: C_D {cd_start:.4f} -> {res.fun:.4f} ({100 * (1 - res.fun / cd_start):.1f} % lower), "
      f"area {area[0]:.4f} -> {area[1]:.4f}, {len(history) - 1} iterations "
      f"({len(evals)} flow and adjoint solves)")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed; skipping the picture")
else:
    cx, cy = centre                             # in cells, like the outline
    (ox, oy), (nx, ny), d = sim.origin, sim.shape, 2 * R    # the fluid cells of sim.solver
    box = [(ox - cx) / d, (ox + nx - cx) / d, (oy - cy) / d, (oy + ny - cy) / d]
    view = dict(xlim=(-1.6, 2.4), ylim=(-1.1, 1.1), aspect="equal")
    first, last = frames[0][1], body.curve(best)
    vmax = max(u_start.max(), u_end.max())

    def in_diameters(c):
        return (c[0] - cx) / d, (c[1] - cy) / d

    fig, ax = plt.subplots(1, 3, figsize=(11.5, 2.9), width_ratios=(1.25, 1, 0.75))
    for a, u in zip(ax[:2], (u_start, u_end)):
        a.imshow(u, origin="lower", extent=box, cmap="Blues", vmin=0, vmax=vmax)
        a.set(xlabel="x / D", **view)
    m = np.abs(sens).max()
    x, y = in_diameters(first)
    ax[0].fill(x, y, color="0.85")
    sc = ax[0].scatter(0.5 * np.cos(theta), 0.5 * np.sin(theta), c=sens, s=10, cmap="RdBu_r",
                       vmin=-m, vmax=m)
    fig.colorbar(sc, ax=ax[0], shrink=0.75, label="change of $C_D$ for a larger radius")
    ax[0].set(ylabel="y / D", title=f"cylinder, $C_D$ = {cd_start:.2f}")
    x, y = in_diameters(last)
    ax[1].fill(x, y, color="0.85", ec="k", lw=1)
    x, y = in_diameters(first)
    ax[1].plot(x, y, "--", color="0.3", lw=1)
    ax[1].set_title(f"optimized, $C_D$ = {res.fun:.2f}")
    ax[2].plot(history, "o-", ms=3, color="k")
    ax[2].set(xlabel="iteration", ylabel="drag coefficient $C_D$")
    ax[2].xaxis.get_major_locator().set_params(integer=True)
    fig.tight_layout()
    fig.savefig("adjoint_shape.png", dpi=120)
    print("saved adjoint_shape.png")

    if args.gif:                                # the same axes in every frame
        from matplotlib import animation
        fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.9), dpi=100, width_ratios=(1.7, 1))
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.17, top=0.86, wspace=0.26)
        image = a.imshow(u_start, origin="lower", extent=box, cmap="Blues", vmin=0, vmax=vmax)
        x, y = in_diameters(first)
        patch, = a.fill(x, y, color="0.85", ec="k", lw=1, zorder=2)
        a.plot(x, y, "--", color="0.3", lw=1, zorder=3)
        a.set(xlabel="x / D", ylabel="y / D", **view)
        b.plot(history, color="0.6")
        dot, = b.plot([0], history[:1], "o", color="C3")
        b.set(xlabel="iteration", ylabel="drag coefficient $C_D$")
        b.xaxis.get_major_locator().set_params(integer=True)
        title = fig.suptitle("", y=0.95, fontsize=10)   # inside the frame, above both panels
        order = list(range(len(frames))) + [len(frames) - 1] * 5   # hold the last shape

        def draw(k):
            it, c, cd, u = frames[order[k]]
            x, y = in_diameters(c)
            image.set_data(u)
            patch.set_xy(np.column_stack([x, y]))
            dot.set_data([it], [cd])
            title.set_text(f"iteration {it}: $C_D$ = {cd:.3f}")

        movie = animation.FuncAnimation(fig, draw, frames=len(order))
        movie.save(args.gif, writer=animation.PillowWriter(fps=4))
        print(f"saved {args.gif} ({len(order)} frames)")
