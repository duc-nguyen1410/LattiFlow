# Lattiflow numerical methods

This document explains every algorithm in Lattiflow: what equation it solves, the
formulas, and where the code is. It is written to be read next to the source.
Each section ends with a **Code** line naming the file and function.

All quantities are in **lattice units**: cell size Δx = 1, time step Δt = 1,
reference density 1. Physical units are the user's business (choose Δx, Δt
and scale velocities, viscosity and forces accordingly).

Contents

1. [The lattice Boltzmann method](#1-the-lattice-boltzmann-method)
2. [Velocity sets](#2-velocity-sets)
3. [Populations and precision](#3-populations-and-precision)
4. [One time step: pull streaming + BGK collision](#4-one-time-step-pull-streaming--bgk-collision)
5. [Body force (Guo forcing)](#5-body-force-guo-forcing)
6. [Boundary conditions](#6-boundary-conditions)
7. [Scalar transport (temperature, concentration)](#7-scalar-transport)
8. [Buoyancy (Boussinesq)](#8-buoyancy-boussinesq)
9. [Porous media (Brinkman–Forchheimer)](#9-porous-media-brinkmanforchheimer)
10. [Bodies: rasterisation of STL meshes and polygons](#10-bodies-rasterisation-of-stl-meshes-and-polygons)
11. [Interpolated bounce-back (Bouzidi)](#11-interpolated-bounce-back-bouzidi)
12. [Force and torque by momentum exchange](#12-force-and-torque-by-momentum-exchange)
13. [Immersed boundary method (moving bodies)](#13-immersed-boundary-method-moving-bodies)
14. [Grid refinement (RefinedSolver)](#14-grid-refinement-refinedsolver)
15. [Output: VTK files](#15-output-vtk-files)
16. [Implementation notes (GPU / CPU)](#16-implementation-notes-gpu--cpu)
17. [Exact coherent structures (Newton, Arnoldi, continuation)](#17-exact-coherent-structures-newton-arnoldi-continuation)
18. [Post-processing](#18-post-processing)
19. [References](#19-references)

---

## 1. The lattice Boltzmann method

The fluid is described by populations $f_i(\mathbf{x}, t)$: the density of
particles at cell $\mathbf{x}$ moving with the discrete velocity
$\mathbf{c}_i$. Density and momentum are moments:

$$
\rho = \sum_i f_i, \qquad \rho\mathbf{u} = \sum_i \mathbf{c}_i f_i \;(+\,\mathbf{F}/2,\ \text{see §5}).
$$

Each time step, every population first relaxes towards a local equilibrium
(collision) and then moves one cell along its velocity (streaming). With the
BGK (single-relaxation-time) collision:

$$
f_i(\mathbf{x} + \mathbf{c}_i, t + 1) = f_i(\mathbf{x}, t) + \omega\left[f_i^{eq}(\mathbf{x}, t) - f_i(\mathbf{x}, t)\right],
\qquad \omega = 1/\tau,
$$

with the second-order equilibrium

$$
f_i^{eq} = w_i \rho\left[1 + 3\,\mathbf{c}_i\cdot\mathbf{u} + \tfrac{9}{2}(\mathbf{c}_i\cdot\mathbf{u})^2 - \tfrac{3}{2}\mathbf{u}\cdot\mathbf{u}\right].
$$

A Chapman–Enskog expansion shows that this recovers the weakly compressible
Navier–Stokes equations

$$
\partial_t \rho + \nabla\cdot(\rho\mathbf{u}) = 0, \qquad
\partial_t(\rho\mathbf{u}) + \nabla\cdot(\rho\mathbf{u}\mathbf{u}) = -\nabla p + \nabla\cdot\left[\rho\nu(\nabla\mathbf{u} + \nabla\mathbf{u}^T)\right] + \mathbf{F},
$$

with pressure $p = c_s^2 \rho$, sound speed $c_s^2 = 1/3$ and kinematic viscosity

$$
\nu = c_s^2(\tau - \tfrac12) = (\tau - \tfrac12)/3 .
$$

Things to keep in mind when choosing parameters:

- **Stability:** $\tau > 1/2$. Values very close to 1/2 (high Reynolds number on
  a coarse grid) make BGK unstable.
- **Compressibility error:** the method is accurate when the Mach number
  $|\mathbf{u}|/c_s$ is small; keep $|\mathbf{u}| \lesssim 0.1$ (errors grow as $Ma^2$).
- **Wall position and τ:** with BGK the effective position of bounce-back
  walls drifts slightly with τ (measured: sphere drag −0.7 % at τ = 0.6,
  −2.7 % at τ = 1). Use τ ≲ 0.8 for accurate wall forces.

**Code:** `flow_cell()` in `include/lattiflow/detail/time_step.hpp`; `feq()` in `equilibrium.hpp`.

## 2. Velocity sets

A set "DdQq" has q velocities in d dimensions. Each comes with weights $w_i$
and the index of the opposite velocity `opp(i)` (used by bounce-back).

| Set | Use | Velocities | Weights | $c_s^2$ |
|---|---|---|---|---|
| D2Q9 | 2D flow | rest, 4 axis, 4 diagonal | 4/9, 1/9, 1/36 | 1/3 |
| D3Q19 | 3D flow (default) | rest, 6 faces, 12 edges | 1/3, 1/18, 1/36 | 1/3 |
| D3Q27 | 3D flow, better isotropy | + 8 corners | 8/27, 2/27, 1/54, 1/216 | 1/3 |
| D2Q5 | 2D scalars | rest, 4 axis | 1/3, 1/6 | 1/3 |
| D3Q7 | 3D scalars | rest, 6 faces | 1/4, 1/8 | 1/4 |

The 3D sets share one ordering (rest, faces, edges, corners), so D3Q7 and
D3Q19 are prefixes of D3Q27. A `static_assert` checks at compile time that
each set's weights sum to 1, its first moments vanish, its second moments are
isotropic with the stated $c_s^2$, and `opp` is correct.

**Code:** `include/lattiflow/detail/stencils.hpp`.

## 3. Populations and precision

Lattiflow stores the populations $f_i$ themselves, so every formula in this
document and in the code is the textbook one (Krüger et al. 2017):
$\rho = \sum_i f_i$, $\rho\mathbf{u} = \sum_i \mathbf{c}_i f_i$ (+ $\mathbf{F}/2$).

**Precision.** Near rest $f_i \approx w_i$ (between 0.005 and 0.44), while the
part that carries the flow, $f_i - w_i$, is only of order
$w_i(\delta\rho + 3\,\mathbf{c}_i\cdot\mathbf{u})$, about $10^{-3}$ to
$10^{-6}$ at low Mach number. A floating-point number keeps a fixed number of
significant digits of $f_i$ itself:

| Precision | Digits of $f_i$ | Digits left for $f_i - w_i$ | Use |
|---|---|---|---|
| double (default) | 16 | about 11–14 | research: far below the discretisation error |
| single | 7 | about 2–5 | fast previews at Ma ≳ 0.05; small pressure differences and long-run mass conservation lose accuracy |

Storing $f_i - w_i$ instead ("shifted populations", Skordos 1993; Lehmann et
al. 2022) would make single precision accurate, at the price of formulas that
differ from the textbook. Lattiflow chose readable formulas; use double
precision for research.

What this costs, measured by the test suite (`tests/`):

| Quantity | Double | Single |
|---|---|---|
| total mass drift, Taylor–Green vortex (periodic) | < 1e-12 | up to 8e-6 |
| total mass drift, Poiseuille channel, 25 000 steps | 1.7e-12 | up to 2e-4 |
| uniform porous flow, error of $u$ | ~1e-12 | up to 7e-4 |
| total scalar drift | < 1e-12 | up to 5e-5 |

In a channel the drift grows linearly, about $0.3\,\varepsilon$ per step
($\varepsilon$ = machine precision): all cells are in nearly the same state,
so their rounding errors add up instead of cancelling. In double precision
this is $3\times10^{-11}$ after a million steps. The test tolerances are set
about five times above these values.

The total mass $\sum f_i$ over the fluid cells is accumulated in double; in
double precision it is conserved to round-off.

**Code:** `sum_populations()` in `include/lattiflow/detail/fields.hpp`.

## 4. One time step: pull streaming + BGK collision

Lattiflow uses the **pull** scheme with two population buffers (`f_` and
`f_next_`). One kernel does everything for one cell, in this order (each step
is one function in its own file):

1. **Stream (pull)**, `stream()` in `streaming.hpp`: read $f_i$ from the
   upstream neighbour $\mathbf{x} - \mathbf{c}_i$ (post-collision values of the
   previous step).
2. **Boundaries**, `apply_boundaries()` in `boundary.hpp`: if that neighbour
   is a boundary cell, use a boundary rule instead (§6).
3. **Moments**, `density_momentum()` and `velocity()` in `moments.hpp`:
   $\rho$, $\mathbf{u}$ (with the Guo half force, §5).
4. **Collide**, `collide()` in `collision.hpp`:
   $f_i^* = f_i - \omega(f_i - f_i^{eq}) + (1 - \omega/2)F_i$, written to the
   second buffer.
5. **Scalars**, `ScalarSet::update()` in `scalar.hpp` (§7).

Then the buffers are swapped. Every population is read once and written once
per step, which is the minimum memory traffic for a two-buffer scheme. The
domain is periodic in every direction unless boundary cells close it
(`wrap()` handles the periodic index).

There are three compiled variants of the kernel, chosen per `run()` call:

| Variant | When | Extra work |
|---|---|---|
| `General = false` | fully periodic, no force | none (fastest) |
| `General = true` | boundary cells, porous zones, a force, or IBM bodies | reads cell ids, boundary rules, force |
| `Scalars = true` | scalars present | also updates every scalar at the same cell |

**Code:** `flow_cell()` and `StreamCollide` in `time_step.hpp`; the time loop `KokkosSolver::run_steps()` in `solver_impl.hpp`.

### 4.1 TRT, MRT and the Smagorinsky LES model

`Config::collision` (Python `collision=`) picks the collision; τ sets the
shear viscosity ν = (τ − ½)/3 in all of them. Only the regular `Solver`
supports them; `RefinedSolver` rejects anything but BGK without LES.

**TRT** (Ginzburg, Verhaeghe & d'Humières 2008). Split every quantity into
even and odd parts over opposite directions,
$g_i^\pm = (g_i \pm g_{\bar\imath})/2$, and relax them at two rates:

$$
f_i^* = f_i - \omega_+(f_i^+ - f_i^{eq+}) - \omega_-(f_i^- - f_i^{eq-})
      + \left(1 - \tfrac{\omega_+}{2}\right)F_i^+ + \left(1 - \tfrac{\omega_-}{2}\right)F_i^-,
$$

with $\omega_+ = 1/\tau$ and $\omega_-$ from the "magic" parameter
$\Lambda = (1/\omega_+ - \tfrac12)(1/\omega_- - \tfrac12)$ (`trt_lambda`,
default 3/16). The Guo term is split the same way, so the momentum is still
$\mathbf j + \mathbf F$ and the velocity output (§5) is unchanged. Steady
solutions of TRT depend on τ only through ν and Λ; with Λ = 3/16 half-way
bounce-back puts the wall of a Poiseuille flow exactly half-way between cells
for every τ, while with BGK (Λ = (τ − ½)², i.e. ω₋ = ω₊) the wall moves with τ.

**MRT** (D2Q9: Lallemand & Luo 2000; D3Q19: d'Humières et al. 2002). The
populations are mapped to orthogonal moments $m = Mf$ (density, energy e, ε,
momentum, energy fluxes q, stresses, and in 3D the ghost moments π and m),
each relaxed at its own rate:
$f^* = f - M^{-1}[S(m - m^{eq}) - (I - S/2) M F]$ with $m^{eq} = M f^{eq}$.
Rates in Lattiflow: shear stresses $1/\tau$; odd non-conserved moments (q,
and m in 3D) $\omega_-$ from Λ as in TRT, so the wall location is the same as
TRT's; the other even moments at fixed rates — D2Q9 $s_e = 1.64$,
$s_\varepsilon = 1.54$ (Lallemand & Luo); D3Q19 $s_e = 1.19$,
$s_\varepsilon = s_\pi = 1.4$ (d'Humières et al.). The odd-moment rates
differ from those papers (1.9 / 1.2 for q, 1.98 for m in 3D), on purpose. Since only
the fixed-rate rows differ from TRT, the code computes TRT and corrects
those 2 (D2Q9) or 4 (D3Q19) moments. D3Q27 has no MRT basis here: use TRT.

**Smagorinsky LES** (Smagorinsky 1963; in LBM after Hou et al. 1996).
`smagorinsky` = $C_s$ (0 = off). The eddy viscosity
$\nu_t = (C_s\Delta)^2|\bar S|$, $|\bar S| = \sqrt{2\bar S_{\alpha\beta}\bar S_{\alpha\beta}}$,
Δ = one cell, is added through a local relaxation time. The strain rate comes
from the non-equilibrium stress of the cell,
$\Pi_{\alpha\beta} = \sum_i c_{i\alpha}c_{i\beta}(f_i - f_i^{eq} + F_i/2)$
(the $F_i/2$ removes the forcing part), with
$\bar S = -\Pi/(2\rho c_s^2\tau)$; solving $c_s^2(\tau - \tau_0) = C_s^2|\bar S|$
for τ gives

$$
\tau = \tfrac12\left(\tau_0 + \sqrt{\tau_0^2 + 18\sqrt2\, C_s^2\,\lVert\Pi\rVert/\rho}\right),
\qquad \lVert\Pi\rVert = \sqrt{\Pi_{\alpha\beta}\Pi_{\alpha\beta}}.
$$

It replaces $\omega_+$ in BGK, TRT (ω₋ follows from Λ cell by cell) and MRT.
The porous drag (§9) keeps the molecular ν. `viscosity()` reports the
molecular ν.

**Default and cost.** With BGK and $C_s = 0$ the kernel is compiled with the
plain `collide()` (tag `BgkOnly`): results are bit-identical to Lattiflow
without these options. Other choices compile a second kernel
(`CollisionModel`).

**Validation** (`tests/test_collision.cpp`): see the table in the readme.

**Code:** `CollisionModel`, `MrtBasis`, `omega_minus()`,
`smagorinsky_omega()` in `collision.hpp`; chosen in `KokkosSolver::advance()`.

## 5. Body force (Guo forcing)

A force density $\mathbf{F}(\mathbf{x})$ (body force, buoyancy, porous drag,
IBM force) enters in two places (Guo, Zheng & Shi 2002):

- the velocity includes half the force:
  $\mathbf{u} = (\sum_i \mathbf{c}_i f_i + \mathbf{F}/2)/\rho$;
- a source term is added in the collision:

$$
S_i = \left(1 - \frac{\omega}{2}\right) w_i\left[3\,\mathbf{c}_i\cdot\mathbf{F} + 9(\mathbf{c}_i\cdot\mathbf{u})(\mathbf{c}_i\cdot\mathbf{F}) - 3\,\mathbf{u}\cdot\mathbf{F}\right].
$$

This is second-order accurate and free of discrete-lattice artefacts. All
velocities that Lattiflow reports include the half-force correction.

The force per cell is assembled by `Forcing::at()`:

$$
\mathbf{F}(\mathbf{x}) = \mathbf{F}_{body} + \sum_s \mathbf{b}_s\, C_s(\mathbf{x}) + \mathbf{f}_{IBM}(\mathbf{x}),
$$

(the buoyancy terms are explained in §8, the IBM field in §13).

**Code:** `Forcing` and `guo_force()` in `forcing.hpp`; `collide()` in `collision.hpp`.

## 6. Boundary conditions

Any cell can be a boundary cell. Its id (1–127) selects an entry of a small
table (`BcEntry`): type, velocity, density, and scalar conditions. Boundary
cells are never updated; they only decide what flows *out of* them into the
fluid. The wall sits half-way between the fluid cell and the boundary cell.

In the pull scheme, the population $f_i(\mathbf{x})$ that would come from a
boundary cell at $\mathbf{x} - \mathbf{c}_i$ is replaced using the fluid
cell's own post-collision values $f^*$ of the previous step.

**Wall and velocity inlet** — half-way bounce-back with the moving-wall term
(Ladd 1994):

$$
f_i(\mathbf{x}) = f^*_{\bar i}(\mathbf{x}) + 6\, w_i\, \rho_w\, \mathbf{c}_i\cdot\mathbf{u}_w ,
$$

where $\bar i$ = `opp(i)`, $\mathbf{u}_w$ the wall (or inlet) velocity and
$\rho_w$ the boundary density (1 by default). A resting wall is $\mathbf{u}_w = 0$.

**Pressure outlet** — anti-bounce-back with the local fluid velocity
$\mathbf{u}$ (computed from the cell's own $f^*$):

$$
f_i(\mathbf{x}) = -f^*_{\bar i}(\mathbf{x}) + 2 w_i\,\rho_w\left(1 + \tfrac92(\mathbf{c}_i\cdot\mathbf{u})^2 - \tfrac32 u^2\right).
$$

This imposes the density $\rho_w$ (i.e. the pressure $\rho_w/3$) at the wall
position.

**Periodic** — the default on every domain edge without boundary cells.

**Code:** `apply_boundaries()`, `bounce_back()`, `anti_bounce_back()` in `boundary.hpp`; table entries from `make_bc_entry()` in `boundary_table.hpp`.

## 7. Scalar transport

Up to four scalar fields $C_s$ (temperature, salinity, a dye, ...) obey the
advection–diffusion equation

$$
\partial_t C + \nabla\cdot(C\mathbf{u}) = \nabla\cdot(D\nabla C).
$$

Each scalar has its own populations $h_i$ on a smaller lattice (D2Q5 / D3Q7,
which is enough for a scalar) with a linear equilibrium and BGK relaxation:

$$
h_i^{eq} = w_i C\left(1 + \frac{\mathbf{c}_i\cdot\mathbf{j}}{c_s^2}\right), \qquad
D = c_s^2\left(\tau_s - \tfrac12\right),
$$

with $c_s^2 = 1/3$ (D2Q5) or $1/4$ (D3Q7), and $C = \sum_i h_i$.

**Advecting with the mass flux.** The equilibrium uses $\mathbf{j} = \rho\mathbf{u}$
(including the Guo half force), not $\mathbf{u}$. In steady flow
$\nabla\cdot(\rho\mathbf{u}) = 0$ exactly, so a uniform scalar stays exactly
uniform; with $\mathbf{u}$ a spurious source $C\,\nabla\cdot\mathbf{u} = O(Ma^2)$
would appear in this weakly compressible model.

**Boundaries** (per boundary id and per scalar):

| Condition | Rule | Meaning |
|---|---|---|
| zero flux | $h_i = h^*_{\bar i}$ | bounce-back: insulated wall |
| value $C_w$ | $h_i = -h^*_{\bar i} + 2 w_i C_w$ | anti-bounce-back: fixed temperature / concentration |
| outflow | $h_i = h^*_i$ (own cell) | zero normal gradient (first order) |

Defaults: velocity inlets impose a value, pressure outlets are outflow, walls
are zero flux.

**Fused update.** The scalars are updated inside the flow kernel, right after
the flow at the same cell, so the advecting flux never leaves registers and
the cell ids are read once.

**Code:** `scalar_feq()`, `scalar_boundary()`, `ScalarSet::update()`, `fill_scalar()`, `compute_scalar()` in `scalar.hpp`.

## 8. Buoyancy (Boussinesq)

With gravity $\mathbf{g}$ and expansion coefficients $\beta_s$, each buoyant
scalar adds a force

$$
\mathbf{F} = -\rho_0\,\mathbf{g} \sum_s \beta_s (C_s - C_{0,s}),
$$

(Boussinesq: density changes only act through gravity). For temperature,
$\beta > 0$ and warm fluid rises; for salinity $\beta < 0$ in this sign
convention (salty fluid sinks). Several scalars give double-diffusive
convection (salt fingers).

In the code the reference values are folded into the uniform part:
$\mathbf{F} = \mathbf{f} + \sum_s \mathbf{b}_s C_s(\mathbf{x})$ with
$\mathbf{b}_s = -\mathbf{g}\beta_s$ and $\mathbf{f} = \mathbf{F}_{body} + \sum_s \mathbf{g}\beta_s C_{0,s}$.
$C_s(\mathbf{x})$ is the value stored by the scalar update of the previous
step (one step lag, which is consistent with the first-order coupling).

**Code:** `KokkosSolver::forcing()` in `solver_impl.hpp`; `Forcing::at()` in `forcing.hpp`.

## 9. Porous media (Brinkman–Forchheimer)

Porous zones (ids 128–255) are fluid cells that feel the drag of an
unresolved solid matrix. Lattiflow uses the generalised LBM of Guo & Zhao (2002),
which solves

$$
\partial_t\mathbf{u} + (\mathbf{u}\cdot\nabla)\frac{\mathbf{u}}{\varepsilon} = -\frac{1}{\rho}\nabla(\varepsilon p) + \nu\nabla^2\mathbf{u} + \mathbf{F}, \qquad
\mathbf{F} = -\frac{\varepsilon\nu}{K}\mathbf{u} - \frac{\varepsilon F_\varepsilon}{\sqrt K}|\mathbf{u}|\mathbf{u} + \varepsilon\mathbf{G},
$$

for the superficial (Darcy) velocity $\mathbf{u}$, porosity $\varepsilon$,
permeability $K$ and body force $\mathbf{G}$. The Forchheimer coefficient
defaults to Ergun's $F_\varepsilon = 1.75/\sqrt{150\,\varepsilon^3}$.

Because the drag depends on $\mathbf{u}$, the velocity is found from a
quadratic equation:

$$
\mathbf{v} = \frac{\mathbf{j} + \varepsilon\mathbf{G}/2}{\rho}, \quad
c_0 = \tfrac12\left(1 + \frac{\varepsilon\nu}{2K}\right), \quad
c_1 = \frac{\varepsilon F_\varepsilon}{2\sqrt K}, \quad
\mathbf{u} = \frac{\mathbf{v}}{c_0 + \sqrt{c_0^2 + c_1|\mathbf{v}|}} .
$$

The equilibrium and the Guo source get a factor $1/\varepsilon$ on their
quadratic terms:

$$
f_i^{eq} = w_i\rho\left[1 + 3\,\mathbf{c}_i\cdot\mathbf{u} + \frac{1}{\varepsilon}\left(\tfrac92(\mathbf{c}_i\cdot\mathbf{u})^2 - \tfrac32u^2\right)\right],
\quad
S_i = \left(1-\frac\omega2\right)w_i\left[3\,\mathbf{c}_i\cdot\mathbf{F} + \frac1\varepsilon\left(9(\mathbf{c}_i\cdot\mathbf{u})(\mathbf{c}_i\cdot\mathbf{F}) - 3\,\mathbf{u}\cdot\mathbf{F}\right)\right].
$$

With $\varepsilon = 1$, $K \to \infty$ this is exactly the clear-fluid scheme,
so clear and porous cells share one kernel.

Known limitation: with BGK, very low permeabilities ($\sqrt{K}$ below about one
cell) give a τ-dependent error in the thin Brinkman layer at walls. A
two-relaxation-time collision (roadmap) would remove it.

**Code:** `porous_flow()` in `forcing.hpp`, `make_porous_entry()` in `boundary_table.hpp`, and the porous branch of `flow_cell()` in `time_step.hpp`.

## 10. Bodies: rasterisation of STL meshes and polygons

`add_geometry()` turns a closed surface (a triangle mesh in 3D, a polygon in
2D) into grid information. First the shape is placed:
$\mathbf{x}_{lattice} = s\,\mathbf{x} + \mathbf{o}$ (scale and offset).
Cell $(i, j, k)$ spans $[i, i+1)\times[j, j+1)\times[k, k+1)$; its centre is
at $(i + \tfrac12, j + \tfrac12, k + \tfrac12)$.

**STL reading.** Binary STL is recognised by its size
($84 + 50 \times$ triangle count bytes; the header text cannot be trusted
because many binary files also start with "solid"), otherwise the file is read
as ASCII. Duplicate vertices are merged.

**Inside cells (ray parity).** For every row of cell centres along x, a ray
along +x is intersected with all triangles (3D) or edges (2D). Sorting the
crossing points, cells between the 1st and 2nd, 3rd and 4th, ... crossing are
inside (even–odd rule). A tiny offset of the ray (≈10⁻⁷ cells) keeps it off
mesh edges and vertices, where a crossing could be counted twice. The mesh
must be closed (watertight); its triangle orientation does not matter here.

**Link fractions.** For every fluid cell $\mathbf{x}_f$ next to the body and
every direction $\mathbf{c}_k$ that points into an inside cell, the segment
$\mathbf{x}_f + s\,\mathbf{c}_k$, $s \in [0, 1]$, is intersected with the
surface (Möller–Trumbore ray–triangle test in 3D, segment–segment in 2D). The
smallest $s$ is the link fraction $q_k \in (0, 1]$: the wall is at distance
$q_k|\mathbf{c}_k|$ from the cell centre. To make this fast, triangles are
first sorted into bins of 4×4×4 cells. If no crossing is found (grazing
link), $q = 1/2$ (plain bounce-back); $q$ is kept ≥ 10⁻³.

**Code:** `rasterize()`, `fill_rows()`, `make_links()`, `load_stl()` in `src/geometry.cpp`.

## 11. Interpolated bounce-back (Bouzidi)

Plain half-way bounce-back puts the wall exactly half-way between cells, so a
curved body becomes a staircase and its effective shape changes with the grid.
Interpolated bounce-back (Bouzidi, Firdaouss & Lallemand 2001) uses the link
fraction $q$ to place the wall at its true position. For the population
$i = \bar k$ coming back into a fluid cell $\mathbf{x}$ whose link $k$ hits the
wall (linear version):

$$
f_i(\mathbf{x}) =
\begin{cases}
2q\, f^*_k(\mathbf{x}) + (1 - 2q)\, f^*_k(\mathbf{x} - \mathbf{c}_k), & q < \tfrac12,\\[4pt]
\dfrac{1}{2q}\, f^*_k(\mathbf{x}) + \dfrac{2q - 1}{2q}\, f^*_i(\mathbf{x}), & q \ge \tfrac12 .
\end{cases}
$$

For $q = 1/2$ both reduce to plain bounce-back. If the second cell $\mathbf{x} - \mathbf{c}_k$ needed for $q < 1/2$ is
not fluid (a gap one cell wide), plain bounce-back is used for that link.
Bodies added with `add_geometry()` are static walls (velocity 0).

Measured: Schäfer–Turek cylinder (D = 20 cells) drag error +0.06 % versus
+1.7 % with staircase bounce-back.

**Storage.** Only fluid cells next to a body have link data: a per-cell row
index (`link_row_`, −1 for most cells) into a small table of $q$ values per
direction (`link_q_`, −1 where a link does not hit a body).

**Code:** `interpolated_bb()` and `apply_boundaries()` in `boundary.hpp`; `KokkosSolver::add_body()` in `solver_impl.hpp`.

## 12. Force and torque by momentum exchange

The force of the fluid on a wall is the momentum carried across its links
each time step (Ladd 1994; Mei et al. 2002). For every link from a fluid cell
$\mathbf{x}$ along $\mathbf{c}_k$ into a cell of the body, the population
$f^*_k(\mathbf{x})$ goes into the wall and $f_{\bar k}(\mathbf{x})$ comes back,
so the body receives

$$
\Delta\mathbf{P} = \mathbf{c}_k\left[f^*_k(\mathbf{x}) + f_{\bar k}(\mathbf{x})\right], \qquad
\mathbf{F} = \sum_{\text{links}} \Delta\mathbf{P}, \qquad
\mathbf{T} = \sum_{\text{links}} (\mathbf{x}_w - \mathbf{x}_c)\times\Delta\mathbf{P},
$$

with the returning population computed by the same (interpolated) bounce-back
rule as in the time step, and the torque arm taken at the wall point
$\mathbf{x}_w = \mathbf{x} + q\,\mathbf{c}_k$ relative to the chosen centre
$\mathbf{x}_c$. This works for any boundary id (bodies, channel walls, a moving lid).

**Code:** `MomentumExchange` in `momentum_exchange.hpp`; `KokkosSolver::boundary_force()` in `solver_impl.hpp`.

## 13. Immersed boundary method (moving bodies)

Bounce-back needs the body to coincide with grid cells, which is awkward when
it moves. The immersed boundary method (IBM) instead represents the surface by
**markers** that move freely, and makes the fluid follow the body through a
force spread near the surface. Lattiflow uses explicit direct forcing with
several iterations (multi-direct forcing, Wang et al. 2008) and Peskin's
4-point regularised delta function.

**Markers.** The surface is cut into small patches, one marker per patch at
position $\mathbf{X}_m$ with weight $w_m$ (patch area in 3D, length in 2D):

- triangles are split until every edge is ≤ 0.7 cells, then one marker per
  triangle at its centroid;
- markers that fall in the same bin of 0.7 cells are merged (weighted mean
  position, summed weight), so a mesh much finer than the grid does not create
  needless markers;
- every marker is moved 0.5 cell **inward** along the surface normal (marker
  retraction, Breugem 2012). The delta function smears the surface over about
  two cells, which makes the body act about half a cell larger; retraction
  compensates. The value 0.5 was calibrated on circular Couette flow (torque)
  and checked independently on the Schäfer–Turek cylinder: both errors drop
  from +9 % / +5.6 % to below 0.6 %. The inward direction comes from the sign
  of the enclosed volume (3D) or area (2D).

**Delta function.** In $d$ dimensions
$\delta(\mathbf{r}) = \prod_a \phi(r_a)$ with

$$
\phi(r) =
\begin{cases}
\tfrac18\left(3 - 2|r| + \sqrt{1 + 4|r| - 4r^2}\right), & |r| < 1,\\
\tfrac18\left(5 - 2|r| - \sqrt{-7 + 12|r| - 4r^2}\right), & 1 \le |r| < 2,\\
0, & \text{otherwise},
\end{cases}
$$

so each marker talks to 4×4 (2D) or 4×4×4 (3D) cells.

**Algorithm per time step** (before the stream-collide kernel):

1. Compute $\rho$ and the velocity without IBM force,
   $\mathbf{u}_0 = (\mathbf{j} + \mathbf{F}_{other}/2)/\rho$, from the
   post-streaming populations, for the cells in a box around each body.
2. Start from a zero IBM force field $\mathbf{f}(\mathbf{x}) = 0$ and zero
   marker forces $\mathbf{F}_m = 0$. Repeat 4 times:
   - interpolate the velocity at each marker,
     $\mathbf{u}_m = \sum_{\mathbf{x}} \left(\mathbf{u}_0 + \mathbf{f}/(2\rho)\right)\delta(\mathbf{x} - \mathbf{X}_m)$,
     and $\rho_m$ the same way;
   - force correction $\Delta\mathbf{F}_m = 2\rho_m(\mathbf{U}_m - \mathbf{u}_m)$,
     where $\mathbf{U}_m$ is the body velocity at the marker; this is the
     force that would make the Guo velocity equal $\mathbf{U}_m$;
   - accumulate $\mathbf{F}_m \mathrel{+}= \Delta\mathbf{F}_m$ and spread
     $\mathbf{f}(\mathbf{x}) \mathrel{+}= \Delta\mathbf{F}_m w_m \delta(\mathbf{x} - \mathbf{X}_m)$.
3. Run the normal stream-collide kernel with $\mathbf{f}$ added to the force (§5).
4. Move the markers (below).

The iterations are needed because the delta functions of neighbouring markers
overlap: a single pass leaves a slip velocity at the surface.

**Prescribed rigid motion.** Each body has a centre $\mathbf{c}$ (the centroid
of its surface), a velocity $\mathbf{V}$ and an angular velocity
$\boldsymbol\Omega$ (constant until `set_body_motion()` changes them). The
surface velocity is $\mathbf{U}_m = \mathbf{V} + \boldsymbol\Omega\times(\mathbf{X}_m - \mathbf{c})$.
After the step, markers move exactly as a rigid body:
$\mathbf{X}_m \leftarrow \mathbf{c} + \mathbf{V} + R\,(\mathbf{X}_m - \mathbf{c})$, $\mathbf{c} \leftarrow \mathbf{c} + \mathbf{V}$,
where $R$ is the rotation by the angle $|\boldsymbol\Omega|$ about $\boldsymbol\Omega$
(Rodrigues' formula). Using the exact rotation instead of
$\mathbf{X} \mathrel{+}= \mathbf{U}$ avoids the slow outward drift of explicit
integration.

**Force and torque on the body.** The fluid pushes the body with minus the
force the markers apply:

$$
\mathbf{F}_{body} = -\sum_m \mathbf{F}_m w_m + V_b\,\frac{\Delta\mathbf{V}}{\Delta t}, \qquad
\mathbf{T}_{body} = -\sum_m (\mathbf{X}_m - \mathbf{x}_c)\times\mathbf{F}_m w_m .
$$

The second term is the inertia of the fluid inside the body (volume $V_b$,
which moves with the body), following Uhlmann (2005); it only matters while
the body accelerates. Notes:

- with a body force $\mathbf{G}$, the markers also hold the force on the fluid
  inside the body: subtract $\mathbf{G} V_b$ to get the drag;
- the rotational inertia of the enclosed fluid is not included (it matters
  only for angular acceleration);
- a sudden start in a small periodic box sends sound waves around that make
  the instantaneous force oscillate; average it in time.

No cell is marked as solid: the body moves freely, also across periodic
boundaries, and the fluid inside follows it.

**Cost.** Steps 1–4 are about 15 small kernels per time step; their cost
depends on the number of markers, not on the grid size.

**Code:** `include/lattiflow/detail/ibm.hpp` (`make_markers`, `merge_markers`,
`peskin4`, `IbmMoments`, `IbmInterpolate`, `IbmSpread`, `IbmMove`) and
`KokkosSolver::ibm_forcing()`, `ibm_move()`, `ibm_force()` in `solver_impl.hpp`.

## 14. Grid refinement (RefinedSolver)

The `RefinedSolver` uses smaller cells only where they are needed. It is a
separate class from the regular `Solver` (which stays simple for teaching and
2D work), but it calls the **same cell update** (`flow_cell()`), so on a grid
without refinement both give identical results.

### 14.1 Blocks and levels

The level-0 grid is cut into square (2D) or cubic (3D) **blocks** of $B^d$
cells, $B$ = 16 (default), 32 or 64; the grid size must be a multiple of $B$.
A block can be **split** into $2^d$ children on the next level, each with
cells half as large. Level $L$ has cell size $\Delta x_L = 2^{-L}$ (in level-0
cells); at most 8 levels. The blocks that are not split (the leaves of the
tree) hold the data.

Each block is stored with a one-cell **halo** around it, so it has
$(B+2)^d$ cells. Two population arrays per level, indexed
`f(cell, i, block)` (`LayoutLeft`: one block's cells contiguous, x fastest).

- A neighbour block **on the same level** is not copied into the halo: the
  kernel reads its cells directly through a neighbour table
  `nbr(direction, block)` (27 directions in 3D, with periodic wrap).
- Halo cells that face a **coarser or finer** level are filled before every
  step (§14.4–14.5).

### 14.2 Building the tree

`build()` takes the geometry (a function returning cell ids at given points),
refinement **boxes** (region + level) and **near** rules (refine around
boundary id X up to level L). Starting from all level-0 blocks it repeats
until nothing changes:

1. **Boxes:** a level-$L$ leaf that overlaps a box asking for a level $> L$ is split.
2. **Near:** every other level-$L$ leaf is sampled at the resolution of its
   children ($(2B)^d$ points); if any sample has an id that should be refined
   beyond $L$, the leaf is split.
3. **2:1 balance:** neighbouring leaves (across faces, edges and corners,
   periodic) may differ by at most one level; a leaf two or more levels
   coarser than a neighbour is split.

The 2:1 rule means every interface is between level $L$ and $L+1$ only.

Restrictions, checked by `build()`: the $2^d$ fine cells under a coarse halo
cell must have the same id, and porous zones may not touch a level interface
(the interface rebuild has no porous model).

### 14.3 Scaling between levels (acoustic scaling)

All levels use the same lattice velocities, so $\Delta t_L = \Delta x_L = 2^{-L}$:
level $L+1$ makes two steps for every step of level $L$. To keep the physical
viscosity the same on every level:

$$
\tau_L = 2^L\left(\tau_0 - \tfrac12\right) + \tfrac12, \qquad
\tau_{s,L} = 2^L \frac{D}{c_s^2} + \tfrac12 \;\text{(scalars)} .
$$

A body force per unit mass in level-$L$ lattice units is $\mathbf{F}_L = 2^{-L}\mathbf{F}_0$
(this includes buoyancy). Porous zones scale as $K_L = 4^L K_0$ (permeability
is an area) and $F_\varepsilon/\sqrt{K}$ as $2^{-L}$.

Note that $\tau_L$ grows with $L$: fine levels run at larger τ. Keep $\tau_0$
small enough that the finest level is still accurate (§1).

### 14.4 Time stepping

`run()` calls `step_level(0, w = 0)`; `step_level(L, w)` advances level $L$
by one of its own time steps:

1. **Fill halos** of level $L$ that face another level (`HaloFill`), at the
   current time of level $L$.
2. **Stream + collide** all interior cells (`BlockStreamCollide`, which calls
   `flow_cell()` and the scalar update), then swap the two buffers.
3. **Store moments** (`StoreMoments`) of the cells that another level needs:
   the previous record moves to `mom_old`, the new one goes to `mom_new`.
4. If level $L+1$ exists: `step_level(L+1, 0)`, then `step_level(L+1, 1/2)`.

So while the fine level runs, the coarse records `mom_old` / `mom_new` hold
the coarse state at the start and at the end of the coarse step, and the fine
level interpolates between them with weight $w = 0$ (first sub-step) and
$w = 1/2$ (second sub-step).

### 14.5 What is exchanged: moments, not populations

Populations cannot simply be copied between levels, because their
non-equilibrium part depends on τ and Δx. Lattiflow therefore exchanges
**moments** and rebuilds the populations on the receiving level.

A record per cell holds:

- 2D (8 values): $\rho$, $j_x$, $j_y$, $S_{xx}$, $S_{yy}$, $S_{xy}$, $S_{xyy}$, $S_{xxy}$
- 3D (17 values): $\rho$, $\mathbf{j}$, the six $S_{ab}$, the six $S_{abb}$
  ($a \ne b$) and $S_{xyz}$
- per scalar: $C$ and its flux $\mathbf{J} = \sum_i \mathbf{c}_i h_i$

where $S_{ab} = \sum_i c_{ia}c_{ib}\, f_i$ and $S_{abb} = \sum_i c_{ia}c_{ib}^2\, f_i$.
Records are kept only for the cells that feed an interface.

**Rebuild** (`rebuild()`): from a record and the target level's τ,

1. $\mathbf{u} = (\mathbf{j} + \mathbf{F}_s/2)/\rho$ with the force of the source level;
2. non-equilibrium stress $\Pi^{neq}_{ab} = S_{ab} - \rho\, c_s^2\delta_{ab} - \rho u_a u_b$;
3. third-order non-equilibrium coefficients $a_{abb} = S_{abb} - c_s^2 j_a$ (and $a_{xyz}$);
4. post-collision populations

$$
f_i^* = f_i^{eq}(\rho, \mathbf{u}) + w_i\left[(1-\omega_t)\,\sigma\left(\tfrac92\,Q_i\!:\!\Pi^{neq} + H^{(3)}_i\right) - (1-\omega_t)\tfrac32\,\mathbf{c}_i\cdot\mathbf{F}_t\right] + \left(1-\tfrac{\omega_t}{2}\right) w_i\left[3(\mathbf{c}_i - \mathbf{u})\cdot\mathbf{F}_t + 9(\mathbf{c}_i\cdot\mathbf{u})(\mathbf{c}_i\cdot\mathbf{F}_t)\right],
$$

with $Q_{i,ab} = c_{ia}c_{ib} - c_s^2\delta_{ab}$, $\omega_t$ and $\mathbf{F}_t$
of the target level, and $H^{(3)}_i$ the third-order Hermite term built from
the $a_{abb}$ (for D3Q19, whose third-order Hermite polynomials are not all
independent, pairs are combined as $3(a_1+a_2)(h_1+h_2) + (a_1-a_2)(h_1-h_2)$).

**Rescaling.** The non-equilibrium part is proportional to $\tau\,\Delta x$
(Dupuis & Chopard 2003), so it is multiplied by

$$
\sigma = \frac{\tau_t\,\Delta x_t}{\tau_s\,\Delta x_s}:\qquad
\sigma_{c\to f} = \frac{\tau_{L}}{2\,\tau_{L-1}}, \qquad
\sigma_{f\to c} = \frac{2\,\tau_{L}}{\tau_{L+1}} .
$$

Scalars are rebuilt the same way (linear equilibrium + rescaled
non-equilibrium flux, with the scalar τ).

**Coarse → fine halo cell.** The fine halo cell lies a quarter coarse cell
from the centre of its coarse cell in each direction. Its record is

1. interpolated in **time**: $m = (1-w)\,m_{old} + w\,m_{new}$;
2. interpolated in **space** (linear): $m \mathrel{+}= \sum_d \pm\tfrac14\,\partial_d m$,
   with central differences of the coarse cell's face neighbours (one-sided
   next to a wall, zero if both are missing). A face neighbour that is
   itself refined contributes the average of its $2^d$ fine records,
   converted to coarse scaling first (`to_coarse()`: stress and third-order
   parts rescaled, momentum shifted by the force difference);
3. rebuilt with $\sigma_{c\to f}$.

**Fine → coarse halo cell.** The average of the $2^d$ fine records under it
(at the end of the fine sub-steps, so no time interpolation), rebuilt with
$\sigma_{f\to c}$.

### 14.6 Outputs on refined grids

- `density()`, `velocity()`, `scalar()` on a chosen level $M$: cells of finer
  levels are averaged, coarser cells repeated.
- `level_values()` / `level_box()`: raw data of one level on its bounding box
  (used by the VTK writer).
- `total_mass()` $= \sum_L 2^{-dL}\sum_{\text{fluid cells}}\sum_i f_i$ (cell volume weights).
- MLUPS counts $2^L$ updates per level-$L$ cell per level-0 step.

Measured cost: on the GPU a refined run reaches 65–85 % of the regular
solver's speed per cell update (more kernel launches and the interface work).

**Code:** `include/lattiflow/detail/refined_impl.hpp` (`make_leaves`,
`create_levels`, `step_level`, `BlockStreamCollide`, `StoreMoments`,
`HaloFill`, `rebuild`, `to_coarse`), API in `include/lattiflow/refined.hpp`.

## 15. Output: VTK files

Lattiflow writes VTK XML files that ParaView and VisIt open directly.

- **Format:** VTK ImageData (`.vti`), raw binary data appended after the XML
  header (little-endian, 64-bit size headers). This is compact and fast, and
  needs no compression library. Values are Float32 by default
  (`single_precision`), Float64 on request.
- **Regular solver:** one `.vti` per snapshot; cell centres are the points of
  the image (point data). Velocity always has 3 components (z = 0 in 2D) so
  ParaView's vector tools work. Fields: density, velocity, optional pressure
  $p - p_0 = c_s^2(\rho - 1)$ in lattice units, cell id, scalars.
- **Refined solver:** a `.vtm` multiblock file plus one `.vti` per level in a
  folder. Each level covers its bounding box with **cell data** at spacing
  $2^{-L}$; cells of that box that the level does not own get the standard
  `vtkGhostType` flag 32 (hidden), so ParaView shows each region at its finest
  level. A `level` array is added.
- **Time series:** `VtkSeries` writes `prefix_000123.vti` files and rewrites a
  `.pvd` collection after every snapshot (so a half-finished run can be
  opened). Writing the same step again replaces its entry.
- **Safe writes:** every file is written to `name.tmp` and then renamed, so a
  viewer never reads a half-written file. Numbers in XML use the "C" locale
  with 17 digits.

**Code:** `src/vtk.cpp`, API in `include/lattiflow/vtk.hpp`.

## 16. Implementation notes (GPU / CPU)

- **Kokkos** provides one source for CUDA GPUs and OpenMP CPUs. The device is
  chosen at run time; every kernel is compiled for both.
- **Memory layout** follows the device. GPU: `LayoutLeft`, x fastest
  ("structure of arrays"), so neighbouring threads (neighbouring x) read
  neighbouring memory (coalesced). CPU: `LayoutRight`, directions fastest,
  so one thread walks contiguous memory. `cell_coords()` maps a flat thread
  index to (x, y, z) in the matching order.
- **Unrolled loops over directions.** Velocity tables are `constexpr`
  function-local arrays and loops are unrolled (`LATTIFLOW_UNROLL`), so on the GPU
  the velocities become constants in the instructions.
- **Precision.** Double (default) or single, chosen at run time (see §3 for
  the accuracy of each). In single precision
  every constant is cast to `Real` so no FP64 instructions are issued
  (consumer GPUs run FP64 at 1/32–1/64 speed). Reductions (mass, forces) are
  accumulated in double.
- **Read-only cache.** The input buffer is accessed through a `const`,
  `RandomAccess` view, which lets the GPU use its read-only data cache.
- **Cell index type** is `int` (cheaper arithmetic on GPUs); grids are limited
  to $2^{31}-1$ cells per device, which is beyond any device memory anyway.
- **Memory:** two population buffers plus one byte of cell id per cell:
  `2 × cells × Q × bytes + cells`. A grid that does not fit is rejected before
  allocation with a clear message.

## 17. Exact coherent structures (Newton, Arnoldi, continuation)

**State and flow map.** The state $x$ holds the populations entering the next
time step at the active cells (fluid and porous; wall cells never change), the
flow populations first, then those of each scalar. The flow map $F^T(x)$ runs
$T$ time steps from $x$. Stored populations are the textbook $f_i$, so $x$
contains the macroscopic fields and their non-equilibrium parts.

**Steady states** solve $G(x) = x - F^T(x) = 0$. Newton's step $\delta x$
solves $(DF^T - I)\,\delta x = x - F^T(x)$ (Viswanath 2007):

- **Jacobian-vector products** by a forward difference,
  $DF^T(x)\,v \approx [F^T(x + h v) - F^T(x)]/h$ with $h = 10^{-7}/\lVert v\rVert$:
  one flow map per Krylov vector.
- **GMRES** (Saad & Schultz 1986) builds the Krylov basis
  $Q$ with Arnoldi's recurrence $A Q_k = Q_{k+1} H_k$. Each new vector is made
  orthogonal to the basis by classical Gram–Schmidt applied twice.
- **Hookstep.** After every GMRES step the step is
  $\delta x = Q_k w$ with $w$ minimising $\lVert H_k w + \beta e_1\rVert$
  subject to $\lVert w\rVert \le r$ (trust region of radius $r$).
- **Trust region.** If the true residual does not fall, $r$ is halved and the
  hookstep solved again. The next radius follows from
  actual / predicted reduction: doubled above 0.75 (step on the boundary),
  halved below 0.25.

**Periodic orbits** solve $x = F^T(x)$ with the period $T$ unknown. $T$ is a
real number of steps: with $n_0$ odd and $T - n_0 \in [2, 4)$, $F^T(x)$ is the
cubic through $F^{n_0}(x), F^{n_0+2}(x), F^{n_0+4}(x), F^{n_0+6}(x)$ at $T$ (error
$O((2\omega)^4)$ for a frequency $\omega$ per step). The stride of 2 keeps an
odd-even mode at multiplier $-1$. The unknowns are $(x, cT)$ with $c = \lVert
\dot x\rVert$ per step; Newton's system gains the column $\partial F^T/\partial T$
(the derivative of the cubic) and the phase condition
$\langle \dot x, \delta x\rangle = 0$, $\dot x = (-3x + 4F^2(x) - F^4(x))/4$.
Floquet multipliers are the eigenvalues of $DF^T$ at the orbit (Arnoldi as
below); one is 1, the shift along the orbit. With `project_neutral=True`
Arnoldi works on $P\,DF^T P$, $P = I - UU^\top$, $U$ an orthonormal basis of
the neutral directions ($\dot x$ for an orbit, $\partial x/\partial s$ along
each periodic axis), as in DECS. Since $DF^T u = u$ for each of them, $DF^T$ is
block triangular in the basis $(U, U^\perp)$ and $P\,DF^T P$ has exactly the
other eigenvalues (its eigenvectors are the projected ones).

**Travelling waves and relative periodic orbits** solve $x = S(a)\,F^T(x)$ with
the shift $a$ (cells, real) unknown along a periodic axis $s$; $(S(a)x)(s) =
x(s + a)$, so a wave of speed $c$ has $a = cT$. The shift is spectral: every
population component (flow and scalars) is Fourier transformed along the axis,
mode $k$ multiplied by $e^{2\pi i k a/n}$ and transformed back, exact for an
integer $a$. The geometry must be uniform along the axis (each line fluid or
one boundary). The unknowns gain $c_s a$, $c_s = \lVert \partial_s x\rVert$
(spectral derivative, the Nyquist mode dropped), Newton's system the column
$\partial_s (S F^T x)/c_s$ and the phase condition $\langle\partial_s x, \delta
x\rangle = 0$; with an unknown period as well it is a relative periodic orbit.
Stability is that of $D(S(a)F^T)$; the shift gives a multiplier 1.

**Symmetries.** A reflection $R$ about the centre plane of an axis maps cell
$i \to n - 1 - i$ and moves each population to the mirrored direction
($c_{i,\text{axis}} \to -c_{i,\text{axis}}$), for the flow and the scalars;
$R^2 = I$, and $R F^T = F^T R$ when geometry, boundaries and forces are
mirror-symmetric. Newton and Arnoldi can be restricted to the symmetric
subspace $Rx = x$ by projecting $x_0$, the residual and every Krylov vector with
$v \to (v + Rv)/2$ (with $-R$: the antisymmetric subspace). A mode $v$ about a
symmetric state has parity $\operatorname{Re}\langle v, Rv\rangle/\langle v,
v\rangle = \pm 1$. An integer shift ($S(n/2)$, say) is a symmetry of the same
kind.

**Odd-even modes.** The lattice Boltzmann method has modes that change sign
every time step (Floquet multiplier $-1$; the neutral ones are lattice
invariants and persist). With an even $T$ a period-2 oscillation also satisfies
$x = F^T(x)$, so $T$ is chosen odd.

**Mass.** In a closed domain collisions and walls conserve
$M = \sum_{\text{cells}} \sum_i f_i$, so $DF^T$ maps perturbations with
$\sum \delta f = 0$ to perturbations with $\sum \delta f = 0$, and
$\delta M$ is a neutral direction ($DF^T$ has eigenvalue 1 on it). The
residual and every Krylov vector are projected onto $\sum \delta f = 0$; Newton
then keeps the initial mass. With a velocity or pressure boundary mass is not
conserved, the boundaries fix it, and no projection is made.

**Stability.** Arnoldi on $DF^T(x^*)$ (the same finite-difference product)
gives Ritz values $\mu$ of the Hessenberg matrix; the growth rate per time
step is $\lambda = \log\mu / T$. The relative Ritz residual
$|h_{k+1,k}\, y_k| / |\mu|$ ($y_k$ the last entry of the Ritz vector) measures
convergence; Arnoldi stops when the leading modes are below a tolerance.
Ritz values with negative real $\mu$ are odd-even modes ($\operatorname{Im}\lambda
= \pi/T$) and are left out.

**Continuation** follows a steady state in a parameter $p$: a secant predictor
from the last two points in the scaled arclength
$\Delta s^2 = (\lVert\Delta x\rVert/\lVert x\rVert)^2 + (\Delta p/\max(|p|, p_{ref}))^2$,
a step adjusted until the predicted residual lies in a set range, and Newton
at fixed $p$.

**GPU.** For large states the Krylov basis ($k+1$ vectors) is the main memory
cost: with CuPy it is held on the GPU and the Gram–Schmidt products run there;
otherwise numpy on the host.

**Code:** `python/lattiflow/ecs.py` (`FlowMap`, `newton`, `stability`,
`continuation`, `parity`).

## 18. Post-processing

Derived quantities are computed on the device from the solver's fields; they
only read the state, so the time step is unchanged. File by file:
[algorithms/derivatives.md](algorithms/derivatives.md) (operators, vortex
criteria), [algorithms/reductions.md](algorithms/reductions.md) (integrals,
Nusselt numbers, time averages), [algorithms/statistics.md](algorithms/statistics.md)
(spectra, PDFs).

**Derivatives.** Second-order central differences in the fluid, periodic
wrap where the domain is periodic, second-order one-sided differences next
to non-fluid cells (first order where a single fluid cell remains between
walls). Non-fluid cells get 0. The velocity gradient
$G_{ij} = \partial u_i/\partial x_j$ gives $S = (G + G^T)/2$,
$W = (G - G^T)/2$, the dissipation $2\nu S{:}S$, $Q = (|W|^2 - |S|^2)/2$
(Hunt et al. 1988) and $\lambda_2$ (Jeong & Hussain 1995).

**Strain rate from the populations.** Chapman–Enskog gives
$\sum_i c_{i\alpha}c_{i\beta}(f_i - f_i^{eq} + F_i/2) = -2\rho c_s^2\tau S_{\alpha\beta}$
for the pre-collision populations (BGK, TRT and MRT alike); the solver pulls
the pre-collision populations of the next step to evaluate it, so this
strain rate belongs to the state one step after `velocity()`. In a steady
Poiseuille flow it matches the exact value to 1e-10.

**Vortex criteria from the eigenvalues of $G$.** The cubic
$\lambda^3 + P\lambda^2 + Q\lambda + R = 0$ is solved per cell with
Cardano's formula written without cancellation. Its discriminant is the
Δ criterion of Chong, Perry & Cantwell (1990). Where there is a complex pair
$\lambda_{cr} \pm i\lambda_{ci}$ and a real eigenvalue with unit
eigenvector $\mathbf r$ ($\boldsymbol\omega\cdot\mathbf r > 0$), the Liutex
(Rortex) vector of Liu et al. (2018) is $R\,\mathbf r$ with
$R = \boldsymbol\omega\cdot\mathbf r - \sqrt{(\boldsymbol\omega\cdot\mathbf r)^2 - 4\lambda_{ci}^2}$
(Wang et al. 2019), twice the angular speed of the local rigid rotation;
$R = 0$ elsewhere. The normalized criteria are
$\Omega = |W|^2/(|S|^2 + |W|^2 + \varepsilon)$ (Liu et al. 2016) and
$\Omega_R = \beta^2/(\alpha^2 + \beta^2 + \varepsilon)$ with
$\beta = \boldsymbol\omega\cdot\mathbf r/2$,
$\alpha = \sqrt{(\boldsymbol\omega\cdot\mathbf r)^2 - 4\lambda_{ci}^2}/2$
(Dong, Gao & Liu 2019); $\varepsilon$ is 0.001 times the field maximum of
the numerator minus the other term (Dong et al. 2018).

**Reductions** sum over the fluid cells on the device in double precision
(also for single-precision solvers): integrals, means, norms, extrema with
their cell, plane averages and surface integrals, optionally over a box or
a mask.

**Nusselt number.** For a scalar between two walls normal to the gravity
axis, four forms that agree for a statistically steady state (Ahlers,
Grossmann & Lohse 2009): the conductive flux at each wall,
$1 + \langle u_z T\rangle/(\kappa\Delta T/H)$, and the two exact relations
$\mathrm{Nu} = 1 + \langle\varepsilon_u\rangle H^4/(\nu^3\mathrm{Ra}\,\mathrm{Pr}^{-2})$,
$\mathrm{Nu} = \langle\varepsilon_T\rangle H^2/(\kappa\Delta T^2)$. In lattice
units $H$ is the number of fluid cells between the walls (the walls sit
half a cell outside). For 2D Rayleigh–Bénard at Ra = 1e4, Pr = 0.71,
aspect ratio 2 and H = 32 the four forms lie between 2.633 and 2.654;
Clever & Busse (1974) give 2.661.

**Time averages** accumulate on the device in double, as sums of the
deviation from the first sample (so the variance of a field with a large
mean, like the density, keeps its digits), with all second-order products
for Reynolds stresses and fluxes. When averaging is off the time loop is
the unmodified one.

**Spectra and PDFs** use NumPy or CuPy FFTs and histograms over the
periodic axes and fluid cells (Welch 1967 for frequency spectra).

**Not yet on refined grids:** each level needs the operators on its own
spacing plus ghost values at the level interfaces (one-sided differences
there would lose accuracy); reductions need the overlap between levels
excluded.

## 19. References

- Bouzidi M., Firdaouss M., Lallemand P. (2001) Momentum transfer of a
  Boltzmann-lattice fluid with boundaries. *Phys. Fluids* 13, 3452.
- Breugem W.-P. (2012) A second-order accurate immersed boundary method for
  fully resolved simulations of particle-laden flows. *J. Comput. Phys.* 231, 4469.
- Dupuis A., Chopard B. (2003) Theory and applications of an alternative
  lattice Boltzmann grid refinement algorithm. *Phys. Rev. E* 67, 066707.
- d'Humières D., Ginzburg I., Krafczyk M., Lallemand P., Luo L.-S. (2002)
  Multiple-relaxation-time lattice Boltzmann models in three dimensions.
  *Phil. Trans. R. Soc. Lond. A* 360, 437. (Title, year, DOI
  10.1098/rsta.2001.0955 checked; the relaxation rates quoted in §4.1 are
  from memory, unverified.)
- Ginzburg I., Verhaeghe F., d'Humières D. (2008) Two-relaxation-time
  lattice Boltzmann scheme: about parametrization, velocity, pressure and
  mixed boundary conditions. *Commun. Comput. Phys.* 3, 427. (Checked.)
- Guo Z., Zheng C., Shi B. (2002) Discrete lattice effects on the forcing term
  in the lattice Boltzmann method. *Phys. Rev. E* 65, 046308.
- Guo Z., Zhao T. S. (2002) Lattice Boltzmann model for incompressible flows
  through porous media. *Phys. Rev. E* 66, 036304.
- Hou S., Sterling J., Chen S., Doolen G. D. (1996) A lattice Boltzmann
  subgrid model for high Reynolds number flows. *Fields Inst. Commun.* 6, 151.
  (Title and DOI 10.1090/fic/006/12 checked; Crossref lists 1995.)
- Krüger T. et al. (2017) *The Lattice Boltzmann Method: Principles and
  Practice.* Springer. (General reference for §1–§6.)
- Lallemand P., Luo L.-S. (2000) Theory of the lattice Boltzmann method:
  dispersion, dissipation, isotropy, Galilean invariance, and stability.
  *Phys. Rev. E* 61, 6546. (Title, year, DOI 10.1103/PhysRevE.61.6546
  checked; the rates s_e = 1.64, s_eps = 1.54 are from memory, unverified.)
- Ladd A. J. C. (1994) Numerical simulations of particulate suspensions via a
  discretized Boltzmann equation. *J. Fluid Mech.* 271, 285.
- Lehmann M. et al. (2022) Accuracy and performance of the lattice Boltzmann
  method with 64-bit, 32-bit, and customized 16-bit number formats.
  *Phys. Rev. E* 106, 015308.
- Mei R., Yu D., Shyy W., Luo L.-S. (2002) Force evaluation in the lattice
  Boltzmann method involving curved geometry. *Phys. Rev. E* 65, 041203.
- Peskin C. S. (2002) The immersed boundary method. *Acta Numerica* 11, 479.
- Saad Y., Schultz M. H. (1986) GMRES: a generalized minimal residual
  algorithm for solving nonsymmetric linear systems. *SIAM J. Sci. Stat.
  Comput.* 7, 856.
- Schäfer M., Turek S. (1996) Benchmark computations of laminar flow around a
  cylinder. *Notes Numer. Fluid Mech.* 52, 547.
- Skordos P. A. (1993) Initial and boundary conditions for the lattice
  Boltzmann method. *Phys. Rev. E* 48, 4823.
- Smagorinsky J. (1963) General circulation experiments with the primitive
  equations. *Mon. Weather Rev.* 91, 99. (Checked.)
- Uhlmann M. (2005) An immersed boundary method with direct forcing for the
  simulation of particulate flows. *J. Comput. Phys.* 209, 448.
- Viswanath D. (2007) Recurrent motions within plane Couette turbulence.
  *J. Fluid Mech.* 580, 339.
- Wang Z., Fan J., Luo K. (2008) Combined multi-direct forcing and immersed
  boundary method for simulating flows with moving particles.
  *Int. J. Multiphase Flow* 34, 283.

Post-processing (§18):

- Ahlers G., Grossmann S., Lohse D. (2009) Heat transfer and large scale
  dynamics in turbulent Rayleigh-Bénard convection. *Rev. Mod. Phys.* 81, 503.
  (Checked.)
- Chong M. S., Perry A. E., Cantwell B. J. (1990) A general classification of
  three-dimensional flow fields. *Phys. Fluids A* 2, 765. (Checked.)
- Clever R. M., Busse F. H. (1974) Transition to time-dependent convection.
  *J. Fluid Mech.* 65, 625. (Nu = 2.661 as quoted by Fei & Luo,
  arXiv:1610.07114, Table III; journal details from memory.)
- Dong X., Wang Y., Chen X., Dong Y., Zhang Y., Liu C. (2018) Determination
  of epsilon for Omega vortex identification method. *J. Hydrodyn.* 30, 541.
  (The ε rule is confirmed from citing papers only.)
- Dong X., Gao Y., Liu C. (2019) New normalized Rortex/vortex identification
  method. *Phys. Fluids* 31, 011701, doi 10.1063/1.5066016. (Checked.)
- Hunt J. C. R., Wray A. A., Moin P. (1988) Eddies, streams, and convergence
  zones in turbulent flows. Center for Turbulence Research Report CTR-S88, 193.
  (From memory, unverified.)
- Jeong J., Hussain F. (1995) On the identification of a vortex.
  *J. Fluid Mech.* 285, 69. (From memory, unverified.)
- Liu C., Wang Y., Yang Y., Duan Z. (2016) New omega vortex identification
  method. *Sci. China Phys. Mech. Astron.* 59, 684711. (Checked.)
- Liu C., Gao Y., Tian S., Dong X. (2018) Rortex — a new vortex vector
  definition and vorticity tensor and vector decompositions. *Phys. Fluids*
  30, 035103. (From memory, unverified.)
- Liu J., Liu C. (2019) Modified normalized Rortex/vortex identification
  method. *Phys. Fluids* 31, doi 10.1063/1.5109437. (ε of Ω_R; title from
  memory.)
- Smith O. K. (1961) Eigenvalues of a symmetric 3 × 3 matrix. *Commun. ACM*
  4, 168. (From memory, unverified.)
- Wang Y., Gao Y., Liu J., Liu C. (2019) Explicit formula for the Liutex
  vector and physical meaning of vorticity based on the Liutex-Shear
  decomposition. *J. Hydrodyn.* 31, 464. (Checked: eqs. 30-31.)
- Welch P. D. (1967) The use of fast Fourier transform for the estimation of
  power spectra. *IEEE Trans. Audio Electroacoust.* 15, 70. (From memory,
  unverified.)
