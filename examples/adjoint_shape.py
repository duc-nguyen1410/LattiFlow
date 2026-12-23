"""Shape optimization with the shape adjoint: the body of least drag in a channel.

    python examples/adjoint_shape.py [--device gpu|cpu] [--cells 48] [--iterations 15]
                                    [--modes 6] [--gif PATH]

A channel of height H and length 2 H between two no-slip walls, with a uniform
velocity U at the inlet and a fixed pressure at the outlet. A body of area
pi D^2 / 4 with D = H / 3 sits on the centreline; the Reynolds number
U D / nu is 5, so the flow is steady. The quantity to make small is the drag
coefficient

    C_D = F_x / (rho U^2 D / 2)          (F_x: force of the flow on the body)

The outline of the body is the curve

    r(theta) = r0 + sum_{k=2..K} a_k cos(k theta)

around its centre (symmetric about the centreline). The design variables are
a_2 .. a_K; r0 follows from the area, so the area stays the same for every
choice of a_k. The body starts as a cylinder (all a_k = 0). The body is held
by immersed-boundary markers on the curve (lattiflow.shape.FourierShape).

1. Sensitivity. One steady adjoint solve gives the derivative of the drag with
   respect to the position and the weight of every marker
   (lattiflow.shape.adjoint); FourierShape.gradient turns them into
   dC_D / da_k for all k. The script checks dC_D / da_2 against a central
   finite difference of two more flow solutions.
2. Optimization. L-BFGS-B (scipy) changes a_2 .. a_K with |a_2| <= 0.6 D / 2
   and |a_k| <= 0.3 D / 2 for k > 2. Each evaluation is one steady flow
   (started from the last one) and one adjoint solve. The cylinder becomes a
   slender body along the flow with rounded ends. The result is the shape
   after N iterations with the modes 2..K, not the body of least drag among
   all shapes: more modes change it (compare --modes 6 and --modes 10).

The case is the one of docs/adjoint/shape_optimize.py (drag at fixed area,
the same curve, markers and optimizer) in a small channel instead of a large
box, so that it runs in about a minute. docs/adjoint-guide.md, section 15, has the
method and the gradient checks of all objectives.

The channel, the inlet and the outlet are set up with lattiflow.Simulation,
with D, U and the density as the units, so the viscosity is 1 / Re. --cells
is the number of cells across H = 3 D; the grid holds the boundary cells of
the walls, the inlet and the outlet, which therefore lie one cell inside the
box of 2 H by H. The time step is chosen such that the relaxation time is
0.8. The adjoint is not wrapped by Simulation yet: lattiflow.shape
(set_markers, objective, adjoint) is called on sim.solver in lattice units,
so the outline of the body and its markers are in cells.

Prints the adjoint and the finite-difference value of dC_D / da_2 with their
relative difference, C_D after every iteration, and one result line: C_D and
the area of the body before and after, and the number of iterations. Saves
adjoint_shape.png (speed of the flow around the cylinder, with the
sensitivity of C_D on its outline, and around the optimized body; C_D against
the iteration); with --gif PATH also an animation of the
optimization, one frame per iteration (needs Pillow). The default
(H = 48 cells, modes 2..6) takes about a minute on 8 CPU threads and lowers C_D
from 22.46 to 16.79 (25.3 %) in 11 iterations. C_D is flat from about
iteration 7 on because the iteration has converged for these modes (the
optimizer stops by itself when C_D changes by less than 1e-7 of its value);
no mode is on its bound (a_2 = 0.52 D / 2, a_4 = 0.20 D / 2). The finer case
with more modes is

    python examples/adjoint_shape.py --cells 96 --iterations 40 --modes 10 --device gpu

It lowers C_D from 21.46 to 15.72 (26.7 %) in 16 iterations, again with no
mode on its bound, and takes about 7 minutes on a GPU.
"""
import argparse

import numpy as np
from scipy.optimize import minimize

import lattiflow as lf
from lattiflow import shape as sh

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--device", default="auto")
p.add_argument("--cells", "--n", dest="n", type=int, default=48, help="cells across the channel")
p.add_argument("--iterations", type=int, default=15, help="iterations of the optimization")
p.add_argument("--modes", type=int, default=6, help="highest mode K of the outline")
p.add_argument("--gif", metavar="PATH", help="also save an animation of the optimization")
args = p.parse_args()

N, RE, TAU = args.n, 5.0, 0.8   # cells across H; Reynolds number U D / nu; relaxation time
D, U, rho = 1.0, 1.0, 1.0       # diameter of the cylinder of the same area, inlet speed, density: the units
nu = U * D / RE                 # viscosity
H = 3 * D                       # height of the box
dx = H / N                      # cell size
NA = args.modes - 1             # design variables a_2 .. a_K, in units of the radius

# x and y: where the fluid lies, one cell inside the box (see the top). ref_length, ref_velocity:
# the reference length and velocity; lattice_velocity: U in cells per step, which fixes the time
# step: this value gives the relaxation time TAU for every --cells.
sim = lf.Simulation(x=(dx, 2 * H - dx), y=(dx, H - dx), ref_length=H, cells=N, ref_velocity=U,
                    lattice_velocity=(TAU - 0.5) / 3 * U * dx / nu, viscosity=nu, density=rho,
                    periodic=(False, False),            # resting walls at the bottom and the top
                    collision="trt", device=args.device)
sim.set_boundary("x-", "velocity", velocity=(U, 0.0))   # inlet
sim.set_boundary("x+", "pressure", pressure=0.0)        # outlet (the adjoint takes this kind)
sim.set_velocity((U, 0.0))
solver, units = sim.solver, sim.units

# The body, in lattice units: lengths in cells, positions in the cells of sim.solver.
R = units.to_lattice(D, "length") / 2                   # radius of the cylinder
centre = (np.array([0.75 * H, H / 2]) - sim.lower) / dx + sim.origin
body = sh.FourierShape(center=centre, modes=args.modes, area=np.pi * R**2)
CD = units.factor("force_per_length") / (0.5 * rho * U**2 * D)   # lattice force -> drag coefficient


def params(a):
    """All parameters of the curve: cosine modes a (in units of R), sine modes zero."""
    return np.concatenate([R * np.asarray(a), np.zeros(NA)])


def flow(a, tol):
    """Steady flow around the body with modes a (starts from the current state)."""
    X, w, _, _ = body.markers(params(a))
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


def drag(a, tol):
    flow(a, tol)
    return sh.objective(solver, marker_force=(1, 0)) * CD


def speed():
    u = sim.velocity()
    return np.hypot(u[0], u[1]).T / U


# ---- 1. sensitivity of the drag to the shape, checked for a_2 -----------------------
a0 = np.zeros(NA)
print(f"channel {2 * N} x {N} cells, D = {2 * R:.1f}, Re = {RE:g}, {body.n} markers, "
      f"modes 2..{args.modes}")
n = flow(a0, 1e-11)
r = sh.adjoint(solver, marker_force=(1, 0), tolerance=1e-10)
grad0 = body.gradient(params(a0), r)[:NA] * R * CD
cd_start = r["objective"] * CD
print(f"cylinder: C_D = {cd_start:.5f}; flow steady in {n} steps, adjoint converged in "
      f"{r['steps']} steps")
# the same gradient as a function on the outline: C_D changes by the integral of
# sens(theta) dr(theta) d theta for a change dr of the radius made of the modes 2..K
theta = np.linspace(0, 2 * np.pi, 240, endpoint=False)
sens = np.cos(np.outer(theta, np.arange(2, args.modes + 1))) @ grad0 / np.pi
u_start = speed()

h = 1e-3 / R                    # a thousandth of a cell
e =np.zeros(NA)
e[0] = h
fd = (drag(a0 + e, 1e-11) - drag(a0 - e, 1e-11)) / (2 * h)
print(f"dC_D/da_2 (a_2 in units of D/2): adjoint {grad0[0]:.6e}, finite difference {fd:.6e}, "
      f"relative difference {abs(grad0[0] - fd) / abs(fd):.1e}")

# ---- 2. optimization -----------------------------------------------------------------
evals = []                      # (a, C_D) of every flow and adjoint solve
history = [cd_start]            # C_D after each iteration
frames = [(0, body.curve(params(a0)), cd_start)]


def fun(a):
    flow(a, 1e-9)
    r = sh.adjoint(solver, marker_force=(1, 0), tolerance=1e-8)
    evals.append((a.copy(), r["objective"] * CD))
    return r["objective"] * CD, body.gradient(params(a), r)[:NA] * R * CD


def step(a):
    """Called by the optimizer after every iteration."""
    cd = min(evals, key=lambda v: np.abs(v[0] - a).max())[1]
    history.append(cd)
    frames.append((len(history) - 1, body.curve(params(a)), cd))
    print(f"  it {len(history) - 1:3d}  C_D = {cd:.5f}")


res = minimize(fun, a0, jac=True, method="L-BFGS-B", callback=step,
               bounds=[(-0.6, 0.6)] + [(-0.3, 0.3)] * (NA - 1),
               options=dict(maxiter=args.iterations, ftol=1e-7))
flow(res.x, 1e-9)
u_end = speed()
area = [body.area_of(params(a)) for a in (a0, res.x)]
print("modes a_k / (D/2): " + " ".join(f"{v:+.3f}" for v in res.x))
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
    cx, cy = body.center                        # in cells, like the outline
    (ox, oy), (nx, ny), d = sim.origin, sim.shape, 2 * R    # the fluid cells of sim.solver
    box = [(ox - cx) / d, (ox + nx - cx) / d, (oy - cy) / d, (oy + ny - cy) / d]
    view = dict(xlim=(-1.6, 1.6), ylim=(-1.1, 1.1), aspect="equal")
    first, last = frames[0][1], body.curve(params(res.x))
    vmax = max(u_start.max(), u_end.max())

    def outline(c, **kw):
        return (c[0] - cx) / d, (c[1] - cy) / d, kw

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for a, u in zip(ax[:2], (u_start, u_end)):
        a.imshow(u, origin="lower", extent=box, cmap="Blues", vmin=0, vmax=vmax)
        a.set(xlabel="x / D", **view)
    m = np.abs(sens).max()
    x, y, _ = outline(first)
    ax[0].fill(x, y, color="0.85")
    sc = ax[0].scatter(0.5 * np.cos(theta), 0.5 * np.sin(theta), c=sens, s=10, cmap="RdBu_r",
                       vmin=-m, vmax=m)
    fig.colorbar(sc, ax=ax[0], shrink=0.75, label="change of $C_D$ for a larger radius")
    ax[0].set(ylabel="y / D", title=f"cylinder, $C_D$ = {cd_start:.2f}")
    x, y, _ = outline(last)
    ax[1].fill(x, y, color="0.85", ec="k", lw=1)
    x, y, _ = outline(first)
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
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.0), dpi=100)
        fig.subplots_adjust(left=0.11, right=0.98, bottom=0.17, top=0.84, wspace=0.32)
        x, y, _ = outline(first)
        a.plot(x, y, "--", color="0.5", lw=1)
        patch, = a.fill(x, y, color="0.3")
        a.set(xlabel="x / D", ylabel="y / D", **view)
        b.plot(history, color="0.6")
        dot, = b.plot([0], history[:1], "o", color="C3")
        b.set(xlabel="iteration", ylabel="drag coefficient $C_D$")
        b.xaxis.get_major_locator().set_params(integer=True)
        title = fig.suptitle("", y=0.95, fontsize=10)   # inside the frame, above both panels
        order = list(range(len(frames))) + [len(frames) - 1] * 5   # hold the last shape

        def draw(k):
            it, c, cd = frames[order[k]]
            x, y, _ = outline(c)
            patch.set_xy(np.column_stack([x, y]))
            dot.set_data([it], [cd])
            title.set_text(f"iteration {it}: $C_D$ = {cd:.3f}")

        movie = animation.FuncAnimation(fig, draw, frames=len(order))
        movie.save(args.gif, writer=animation.PillowWriter(fps=4))
        print(f"saved {args.gif} ({len(order)} frames)")
