"""Figures that show each term of the equations, and each part of the domain, with
the call that sets it: the page "Equations and their terms" (equations_map.png,
domain_map.png), two-phase flow and porous media. Two more show the order of the calls:
optimization (adjoint_map.png) and steady states (ecs_map.png).

    python docs/user-guide/equations_map.py        # writes the six pictures
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "DejaVu Sans"})
W = 12.0                                             # width in inches; data units are inches
INK, GREY = "#1f2933", "#5f6b76"
COLOUR = {                                           # one colour per kind of term
    "flow": "#3b6ea5", "force": "#b7791f", "buoyancy": "#c2410c", "rotation": "#7c3aed",
    "drag": "#0f766e", "sponge": "#be185d", "scalar": "#2f7d32", "grid": "#475569"}


def canvas(height):
    """Start a new picture."""
    global fig, ax
    fig = plt.figure(figsize=(W, height), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(0, height))
    ax.axis("off")


def save(name):
    out = Path(__file__).with_name(name)
    fig.savefig(out, dpi=160)
    print(f"saved {out}")


def arrow(start, end, color, lw=1.4):
    ax.annotate("", end, start, zorder=5, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                                          shrinkA=0, shrinkB=0))


def size(t):
    b = t.get_window_extent(fig.canvas.get_renderer())
    return b.width / fig.dpi, b.height / fig.dpi


def tint(kind, a=0.13):
    c = np.array(matplotlib.colors.to_rgb(COLOUR[kind]))
    return tuple(1 - a * (1 - c))


def equation(y, parts, x0, x1, fs=23):
    """Write the parts from x0 to x1 with equal gaps; returns the centre x of each."""
    texts = [ax.text(0, y, s, fontsize=fs, color=COLOUR[k] if k else INK, va="center", zorder=4)
             for s, k in parts]
    w = [size(t)[0] for t in texts]
    gap = (x1 - x0 - sum(w)) / (len(parts) - 1)
    x, centre = x0, []
    for t, wi, (_, k) in zip(texts, w, parts):
        t.set_x(x)
        if k:
            ax.add_patch(FancyBboxPatch((x - 0.05, y - 0.31), wi + 0.10, 0.62, zorder=2,
                                        boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=tint(k), ec="none"))
        centre.append(x + wi / 2)
        x += wi + gap
    return centre


def box(x, y, kind, title, *calls, to=None):
    """A box centred at (x, y); `to` = the point its line ends at."""
    t = ax.text(x, 0, title, fontsize=12, color=GREY, ha="center", va="center", zorder=6)
    c = [ax.text(x, 0, s, fontsize=12, color=COLOUR[kind], ha="center", va="center", zorder=6,
                 family="DejaVu Sans Mono", weight="bold") for s in calls]
    w = max(size(s)[0] for s in [t, *c]) + 0.24
    h = 0.25 * (1 + len(c)) + 0.14
    for k, s in enumerate([t, *c]):
        s.set_y(y + h / 2 - 0.20 - 0.25 * k)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=5, fc="white", ec=COLOUR[kind],
                                lw=1.5, boxstyle="round,pad=0,rounding_size=0.08"))
    if to is not None:
        tx, ty = to
        sx = np.clip(tx, x - w / 2 + 0.15, x + w / 2 - 0.15)
        sy = np.clip(ty, y - h / 2, y + h / 2)
        if y - h / 2 < ty < y + h / 2:
            sx = x + np.sign(tx - x) * w / 2
        ax.plot([sx, tx], [sy, ty], color=COLOUR[kind], lw=1.5, zorder=3, solid_capstyle="round")
        ax.plot(tx, ty, "o", color=COLOUR[kind], ms=5, zorder=6)


def step(x, y, w, kind, title, formula, *calls):
    """One step of a workflow: a box of width w with a title, a formula and its calls."""
    h = 1.00 + 0.25 * len(calls)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, zorder=5, fc=tint(kind, 0.08),
                                ec=COLOUR[kind], lw=1.8, boxstyle="round,pad=0,rounding_size=0.10"))
    ax.text(x, y + h / 2 - 0.22, title, fontsize=12.5, color=INK, weight="bold", ha="center", va="center", zorder=6)
    ax.text(x, y + h / 2 - 0.60, formula, fontsize=19, color=INK, ha="center", va="center", zorder=6,
            family="STIXGeneral")
    for k, c in enumerate(calls):
        ax.text(x, y - h / 2 + 0.20 + 0.25 * (len(calls) - 1 - k), c, fontsize=12, color=COLOUR[kind],
                ha="center", va="center", zorder=6, family="DejaVu Sans Mono", weight="bold")


def band(y0, y1, title):
    ax.add_patch(FancyBboxPatch((0.15, y0), W - 0.30, y1 - y0, zorder=0, fc="#f6f8fa", ec="none",
                                boxstyle="round,pad=0,rounding_size=0.15"))
    ax.text(0.35, y1 - 0.25, title, fontsize=14, color=INK, weight="bold", va="center")


canvas(7.35)
# ---- momentum -----------------------------------------------------------------------------
band(3.50, 7.20, "Momentum")
y = 5.30
m = equation(y, [
    (r"$\frac{\partial\mathbf{u}}{\partial t}+\mathbf{u}\cdot\nabla\mathbf{u}$", None), ("$=$", None),
    (r"$-\frac{1}{\rho}\nabla p$", None), ("$+$", None), (r"$\nu\nabla^2\mathbf{u}$", "flow"), ("$+$", None),
    (r"$\mathbf{a}$", "force"), ("$+$", None), (r"$\mathbf{b}\,(C-C_0)$", "buoyancy"), ("$-$", None),
    (r"$\mathbf{f}\times\mathbf{u}$", "rotation"), ("$-$", None), (r"$\mathbf{r}\,\mathbf{u}$", "drag"),
    ("$-$", None), (r"$\sigma(\mathbf{u}-\mathbf{u}_t)$", "sponge")], 0.45, 11.55)
up, dn = y + 0.33, y - 0.33
box(3.00, 6.45, "flow", "viscosity", "Simulation(viscosity=nu)", to=(m[4], up))
box(6.55, 6.45, "buoyancy", "buoyancy", "add_scalar(kappa, buoyancy=b)", to=(m[8], up))
box(10.05, 6.45, "drag", "drag, strong magnetic field", "set_drag((rx, ry))", to=(m[12], up))
box(3.05, 4.10, "force", "force or mean pressure gradient", "set_body_force(a)",
    "set_body_force_field(function)", to=(m[6], dn))
box(7.0, 4.10, "rotation", "Coriolis force", "set_rotation(f)", to=(m[10], dn))
box(10.0, 4.10, "sponge", "sponge layer", "set_sponge(rate, velocity=ut)", to=(m[14], dn))

# ---- scalars ------------------------------------------------------------------------------
band(0.15, 3.35, "Temperature, salinity, dye, ... (up to 4 scalars)")
y = 1.70
s = equation(y, [
    (r"$\frac{\partial C}{\partial t}+\mathbf{u}\cdot\nabla C$", None), ("$=$", None),
    (r"$\kappa\nabla^2 C$", "scalar"), ("$+$", None), (r"$q$", "scalar"), ("$-$", None),
    (r"$\mathbf{G}\cdot\mathbf{u}$", "scalar"), ("$-$", None), (r"$\sigma(C-C_t)$", "sponge")], 1.2, 10.8)
up, dn = y + 0.33, y - 0.33
box(4.35, 2.62, "scalar", "diffusion", 'add_scalar(kappa, name="T")', to=(s[2], up))
box(8.40, 2.62, "scalar", "background gradient", "add_scalar(kappa, background_gradient=G)",
    to=(s[6], up))
box(4.90, 0.65, "scalar", "source", "add_scalar(kappa, source=q)", to=(s[4], dn))
box(9.60, 0.65, "sponge", "sponge layer", 'set_sponge(rate, scalars={"T": Tt})', to=(s[8], dn))

save("equations_map.png")

canvas(5.40)
# ---- domain -------------------------------------------------------------------------------
band(0.15, 5.25, "Domain, boundaries and start")
X0, X1, Y0, Y1 = 3.35, 8.65, 1.50, 3.95
ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc="white", ec="none", zorder=1))
shade = np.linspace(0, 1, 64)[None, :] ** 2
ax.imshow(shade, extent=(X1 - 1.0, X1, Y0, Y1), aspect="auto", zorder=2, vmin=0, vmax=1,
          cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", ["white", tint("sponge", 0.45)]))
ax.set(xlim=(0, W), ylim=(0, 5.40))
cx, cy, r = 5.35, 2.72, 0.27                         # body and the refined box around it
for x in np.arange(X0, X1 + 1e-9, (X1 - X0) / 14):
    ax.plot([x, x], [Y0, Y1], color="#d5dbe1", lw=0.6, zorder=2)
for yy in np.arange(Y0, Y1 + 1e-9, (Y1 - Y0) / 7):
    ax.plot([X0, X1], [yy, yy], color="#d5dbe1", lw=0.6, zorder=2)
dx = (X1 - X0) / 28
bx0, bx1, by0, by1 = X0 + 7 * dx - dx, X0 + 18 * dx, Y0 + 2 * (Y1 - Y0) / 7, Y0 + 5 * (Y1 - Y0) / 7
ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc="#eef3f8", ec=COLOUR["grid"], lw=1.3, zorder=3))
for x in np.linspace(bx0, bx1, 13)[1:-1]:
    ax.plot([x, x], [by0, by1], color="#c3ccd5", lw=0.5, zorder=3)
for yy in np.linspace(by0, by1, 7)[1:-1]:
    ax.plot([bx0, bx1], [yy, yy], color="#c3ccd5", lw=0.5, zorder=3)
ax.add_patch(Circle((cx, cy), r, fc=COLOUR["grid"], ec=INK, lw=1, zorder=4))
ax.plot([X0, X1], [Y0, Y0], color=INK, lw=4, zorder=4, solid_capstyle="butt")     # wall
for x in np.arange(X0 + 0.1, X1 + 0.05, 0.2):
    ax.plot([x, x - 0.1], [Y0 - 0.02, Y0 - 0.13], color=INK, lw=0.8, zorder=3)
ax.plot([X0, X1], [Y1, Y1], color=INK, lw=1.6, ls=(0, (5, 3)), zorder=4)          # free slip
ax.plot([X0, X0], [Y0, Y1], color=COLOUR["flow"], lw=1.6, zorder=4)
ax.plot([X1, X1], [Y0, Y1], color=COLOUR["flow"], lw=1.6, zorder=4)
for yy in np.linspace(Y0 + 0.22, Y1 - 0.18, 7):                                   # sheared inflow
    u = 0.50 + 0.22 * np.tanh(2.5 * (yy - (Y0 + Y1) / 2))
    arrow((X0, yy), (X0 + u, yy), COLOUR["flow"])
    arrow((X1 + 0.02, yy), (X1 + 0.30, yy), COLOUR["flow"], 1.2)

box(7.65, 4.55, "flow", "free slip", 'set_boundary("y+", "free_slip")', to=(7.65, Y1))
box(7.85, 0.80, "flow", "wall with a fixed temperature", 'set_boundary("y-", "wall", scalar=1.0)', to=(7.0, Y0))
box(1.72, 3.75, "flow", "inlet", 'set_boundary("x-",', '"velocity",', "velocity=(U, 0))", to=(X0, 3.45))
box(1.72, 2.35, "flow", "background flow U(x)", "Simulation(", "background_velocity=U)", to=(X0, 2.35))
box(10.32, 3.72, "flow", "outlet", 'set_boundary("x+",', '"outflow")', to=(X1, 3.60))
box(10.48, 2.72, "sponge", "where the sponge acts", "rate = sponge_ramp(...)", to=(X1 - 0.35, 2.55))
box(4.65, 4.55, "grid", "body in the flow", "add_geometry(shape)", to=(cx, cy + 0.10))
box(3.90, 0.80, "grid", "finer cells", "Simulation(refine=[...])", to=(4.95, by0))
box(10.38, 1.72, "scalar", "start of the run", "set_velocity  set_scalar", "add_noise")
save("domain_map.png")

# ---- two-phase flow --------------------------------------------------------------------------
canvas(9.80)
band(6.60, 9.65, "Interface: phase field (0 light fluid, 1 heavy fluid)")
y = 8.00
s = equation(y, [
    (r"$\frac{\partial\phi}{\partial t}+\nabla\cdot(\phi\mathbf{u})$", "flow"), ("$=$", None), (r"$\nabla\cdot$", None),
    (r"$M$", "scalar"), (r"$\left(\nabla\phi-\right.$", None),
    (r"$\frac{4\phi(1-\phi)}{W}\,\mathbf{n}$", "grid"), (r"$\left.\right)$", None)], 2.9, 8.9)
box(5.60, 8.93, "scalar", "mobility", "add_phase_field(..., mobility=M)", to=(s[3], y + 0.33))
box(8.55, 7.03, "grid", "width of the interface in cells", "add_phase_field(..., width=W)", to=(s[5], y - 0.33))
box(3.60, 7.03, "flow", "moved by populations or finite volumes", 'add_phase_field(..., scheme="weno5")',
    to=(s[0], y - 0.33))

band(3.35, 6.45, "Momentum")
y = 4.83
s = equation(y, [
    (r"$\rho$", "flow"), (r"$\left(\frac{\partial\mathbf{u}}{\partial t}+\mathbf{u}\cdot\nabla\mathbf{u}\right)$", None),
    ("$=$", None), (r"$-\nabla p$", None), ("$+$", None),
    (r"$\nabla\cdot\mu(\nabla\mathbf{u}+\nabla\mathbf{u}^T)$", "drag"), ("$+$", None),
    (r"$\mu_\phi\nabla\phi$", "sponge"), ("$+$", None), (r"$\rho\,\mathbf{g}$", "buoyancy"), ("$+$", None),
    (r"$\mathbf{F}$", "force")], 0.6, 11.3)
up, dn = y + 0.33, y - 0.33
box(2.15, 3.88, "flow", "densities", "add_phase_field(rho_light=,", "rho_heavy=, ...)", to=(s[0], dn))
box(4.95, 5.80, "drag", "kinematic viscosities", "add_phase_field(..., nu_light=, nu_heavy=)", to=(s[5], up))
box(7.00, 3.95, "sponge", "surface tension", "add_phase_field(..., sigma=)", to=(s[7], dn))
box(9.70, 5.80, "buoyancy", "gravity", "gravity = (0, -g)", to=(s[9], up))
box(10.35, 3.95, "force", "uniform force", "body_force = (Fx, Fy)", to=(s[11], dn))

band(0.15, 3.20, "Domain and start")
X0, X1, Y0, Y1 = 4.50, 7.50, 0.50, 2.75
ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc=tint("flow", 0.10), ec="none", zorder=1))
for k in range(12):                                  # a drop with a smooth edge
    ax.add_patch(Circle((6.0, 1.75), 0.62 - 0.012 * k, fc=tint("flow", 0.10 + 0.06 * k), ec="none", zorder=2))
ax.text(6.0, 1.75, r"$\phi=1$", fontsize=17, color="white", ha="center", va="center", zorder=4)
ax.text(4.95, 0.82, r"$\phi=0$", fontsize=17, color=COLOUR["flow"], ha="center", va="center", zorder=4)
arrow((7.15, 2.35), (7.15, 1.65), COLOUR["buoyancy"], 2)
ax.text(6.98, 2.0, r"$\mathbf{g}$", fontsize=17, color=COLOUR["buoyancy"], ha="center", va="center", zorder=4)
for yy, d in ((Y0, -1), (Y1, 1)):
    ax.plot([X0, X1], [yy, yy], color=INK, lw=4, zorder=4, solid_capstyle="butt")
box(2.05, 1.75, "flow", "start: where each fluid is", "set_phase(phi)", to=(5.40, 1.75))
box(9.75, 1.07, "grid", "walls and their contact angle", 'w = add_boundary("wall",',
    "contact_angle=60)", "geometry = ids", to=(X1, Y0))
box(9.75, 2.38, "scalar", "results", "phase()  velocity()", "pressure()  density()")
save("two_phase_map.png")

# ---- porous media ----------------------------------------------------------------------------
canvas(6.70)
band(3.35, 6.55, "Momentum inside a porous zone (u: volume of fluid per area and time)")
y = 5.00
s = equation(y, [
    (r"$\frac{\partial\mathbf{u}}{\partial t}+\mathbf{u}\cdot\nabla\frac{\mathbf{u}}{\varepsilon}$", None), ("$=$", None),
    (r"$-\frac{1}{\rho}\nabla(\varepsilon p)$", None), ("$+$", None), (r"$\nu\nabla^2\mathbf{u}$", "flow"), ("$-$", None),
    (r"$\frac{\varepsilon\nu}{K}\mathbf{u}$", "drag"), ("$-$", None),
    (r"$\frac{\varepsilon F_\varepsilon}{\sqrt{K}}|\mathbf{u}|\mathbf{u}$", "rotation"), ("$+$", None),
    (r"$\varepsilon\,\mathbf{G}$", "force")], 0.6, 11.3)
up, dn = y + 0.33, y - 0.33
box(3.60, 5.85, "flow", "viscosity, from the relaxation time", "Solver(shape, tau=tau)", to=(s[4], up))
box(9.10, 5.85, "rotation", "inertial drag (Forchheimer); default: Ergun", "add_geometry(..., forchheimer=F)",
    to=(s[8], up))
box(4.45, 3.95, "drag", "Darcy drag", "add_geometry(shape, porosity=eps,", "permeability=K)", to=(s[6], dn))
box(9.60, 3.95, "force", "force and buoyancy", "body_force = (Gx, Gy)", "add_scalar(..., expansion=beta)",
    to=(s[10], dn))

band(0.15, 3.20, "Domain: a zone is a shape, fluid flows through it")
X0, X1, Y0, Y1 = 4.10, 7.90, 0.55, 2.55
ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc="white", ec="none", zorder=1))
for x, n, k in ((5.05, 60, 0.10), (6.25, 190, 0.22)):          # loose and dense zone
    ax.add_patch(Circle((x, 1.55), 0.48, fc=tint("drag", k), ec=COLOUR["drag"], lw=1.4, zorder=2))
    rng = np.random.default_rng(3)
    a, q = rng.uniform(0, 2 * np.pi, n), 0.44 * np.sqrt(rng.uniform(0, 1, n))
    ax.plot(x + q * np.cos(a), 1.55 + q * np.sin(a), ".", color=COLOUR["drag"], ms=3.2, zorder=3)
ax.add_patch(Circle((7.25, 1.55), 0.27, fc=COLOUR["grid"], ec=INK, lw=1, zorder=3))
for yy in (0.82, 1.55, 2.28):
    arrow((X0 + 0.04, yy), (X0 + 0.38, yy), COLOUR["flow"])
for yy in (Y0, Y1):
    ax.plot([X0, X1], [yy, yy], color=INK, lw=4, zorder=4, solid_capstyle="butt")
box(2.00, 2.10, "drag", "loose zone", "porosity=0.8", "permeability=50", to=(4.68, 1.85))
box(2.00, 0.90, "drag", "change a zone between runs", "update_porous(id, eps, K)", to=(4.68, 1.25))
box(10.00, 2.10, "drag", "dense zone", "porosity=0.4", "permeability=2", to=(6.62, 1.85))
box(10.00, 0.90, "grid", "solid body: no porosity", "add_geometry(shape)", to=(7.47, 1.40))
save("porous_map.png")

# ---- optimization ----------------------------------------------------------------------------
canvas(9.00)
band(3.35, 8.85, "Optimization: one turn of the loop")
step(2.75, 7.60, 4.0, "drag", "1  design", r"$\alpha(\mathbf{x})$: 0 fluid, large = solid",
     "sim.set_brinkman(alpha)")
step(9.25, 7.60, 4.0, "flow", "2  steady flow", r"$f=F(f,\alpha)$", "optimize.steady(sim)")
step(9.25, 5.65, 4.0, "rotation", "3  gradient, from one adjoint solve", r"$dJ/d\alpha$ in every cell",
     "r = sim.adjoint(J)", 'r["gradient"]')
step(2.75, 5.65, 4.0, "scalar", "4  better design", r"lower $J$, fixed volume of fluid",
     "optimize.MMA(...).update(...)")
arrow((4.80, 7.60), (7.20, 7.60), INK, 2)
arrow((9.25, 6.95), (9.25, 6.45), INK, 2)
arrow((7.20, 5.65), (4.80, 5.65), INK, 2)
arrow((2.75, 6.32), (2.75, 6.93), INK, 2)
ax.text(6.0, 6.63, "repeat until J\nstops falling", fontsize=13, color=GREY, ha="center", va="center")
box(9.25, 4.05, "buoyancy", "objective J: one of these, or a sum", "dissipation  pressure_drop",
    "force  flow_rate  nusselt", to=(9.25, 4.88))
box(2.75, 4.05, "scalar", "steps 1 to 4 in one call", "optimize.topology_optimize(", "sim, J, design, ...)",
    to=(2.75, 5.00))

band(0.15, 3.05, "What can be changed, and where its gradient is")
box(1.75, 2.10, "drag", "material in each cell", "set_brinkman(alpha)", 'r["gradient"]')
box(4.60, 2.10, "scalar", "diffusivity in each cell", "set_diffusivity_field(D)", 'r["diffusivity_gradient"]')
box(7.45, 2.10, "flow", "boundary values", "add_boundary(...)", 'r["boundary_gradient"]')
box(10.20, 2.10, "grid", "shape of a body", "shape.set_markers(...)", "shape.adjoint(sim, J)")
box(3.40, 0.85, "rotation", "flow that changes in time", "sim.unsteady_adjoint(J, steps=N)")
box(8.60, 0.85, "buoyancy", "value of J alone", "sim.objective(J)")
save("adjoint_map.png")

# ---- steady states and stability -------------------------------------------------------------
canvas(8.60)
band(4.60, 8.45, "Steady states and their stability")
step(2.12, 7.20, 3.55, "flow", "1  first guess", r"$x_0$ = state of the solver", "fmap = ecs.FlowMap(sim)",
     "x0 = fmap.state()")
step(6.00, 7.20, 3.55, "scalar", "2  steady state (Newton)", r"$x=F^T(x)$", "eq = ecs.newton(", "fmap, x0, steps)")
step(9.88, 7.20, 3.55, "rotation", "3  stability (Arnoldi)", r"$DF^T v=\mu\,v$", "st = ecs.stability(",
     "fmap, eq.x, steps)")
arrow((3.92, 7.20), (4.20, 7.20), INK, 2)
arrow((7.80, 7.20), (8.08, 7.20), INK, 2)
for x, title, call, tx in ((2.12, "periodic orbit, period unknown", "newton(..., search_period=True)", 4.9),
                           (6.00, "travelling wave along x", "newton(..., search_shift=0)", 6.0),
                           (9.88, "keep a symmetry R", "newton(..., symmetry=R)", 7.1)):
    box(x, 5.20, "scalar", title, call, to=(tx, 6.44))

band(0.15, 4.30, "Follow the states in a parameter")
X0, Y0, XC, YC = 4.55, 0.75, 6.00, 2.15              # corner of the axes, the bifurcation
arrow((X0, Y0), (8.15, Y0), INK)
arrow((X0, Y0), (X0, 3.75), INK)
ax.text(6.3, 0.48, "parameter, for example Re or Ra", fontsize=12, color=GREY, ha="center", va="center")
ax.text(X0 - 0.20, 2.25, "state", fontsize=12, color=GREY, ha="center", va="center", rotation=90)
a = np.linspace(-1.15, 1.15, 200)
ax.plot([X0 + 0.1, XC], [YC, YC], color=COLOUR["flow"], lw=3, zorder=3)
ax.plot([XC, 7.95], [YC, YC], color=COLOUR["buoyancy"], lw=3, ls=(0, (3, 1.5)), zorder=3)
ax.plot(XC + 1.45 * a**2, YC + a, color=COLOUR["flow"], lw=3, zorder=3)
ax.plot(XC, YC, "o", color=INK, ms=9, zorder=6)
b = np.array([0.45, 0.68, 0.86, 1.01])               # points found by the continuation
ax.plot(XC + 1.45 * b**2, YC + b, "o", mfc="white", mec=COLOUR["scalar"], mew=2, ms=8, zorder=6)
box(2.25, 3.05, "scalar", "follow a state", "ecs.continuation(fmap,", "set_param, x0, mu0, dmu,", "steps)",
    to=(XC + 1.45 * b[0]**2 - 0.08, YC + b[0] + 0.04))
box(2.25, 1.35, "rotation", "change of stability: growth rate 0", "st.growth_rate", to=(XC - 0.06, YC - 0.07))
box(10.00, 3.35, "flow", "solid line: stable", "sim.run(steps) reaches it", to=(XC + 1.45 * 1.12**2, YC + 1.12))
box(10.00, 2.15, "buoyancy", "dashed line: unstable", "only newton finds it", to=(7.95, YC))
box(10.00, 0.95, "drag", "largest growth of a disturbance", "ecs.optimal_perturbation(", "fmap, x, steps)")
save("ecs_map.png")
