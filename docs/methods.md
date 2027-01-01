# Numerical methods

This document explains every algorithm in LattiFlow: what equation it solves, the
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
18. [Two-phase flow (conservative phase field)](#18-two-phase-flow-conservative-phase-field)
19. [Post-processing](#19-post-processing)
20. [References](#20-references)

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

```{image} pictures/cell_moments.png
:alt: Four steps at one cell: nine numbers, one for each direction; their two sums, density and velocity; the equilibrium for this density and velocity; and the collision, which moves every number towards its equilibrium
:width: 100%
:target: _images/cell_moments.png
```

*An example in 2D (D2Q9) without a force: ρ = 1, u = (0.1, 0). The area of a disc is its number.
In 3D a cell has 19 or 27 numbers. Click the picture to enlarge it.*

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
  walls drifts slightly with τ (measured: sphere of radius 8 cells, drag +1.3 % at τ = 0.6,
  −0.7 % at τ = 1; radius 12 cells, +0.6 % and −0.4 %). Use τ ≲ 0.8 for accurate wall forces.

**Code:** `flow_cell()` in `include/lattiflow/detail/cell/flow_cell.hpp`; `feq()` in `equilibrium.hpp`.

Derivation from kinetic theory, Chapman–Enskog and units: [lbm-guide.md §1, §3, §5, §6](lbm-guide.md#1-from-kinetic-theory-to-the-lattice-boltzmann-equation).

### 1.1 Corrected equilibrium of D3Q19 (`equilibrium="corrected"`)

The Navier–Stokes equations need the moments of $f^{eq}$ up to the momentum flux
$\sum_i c_{ia} c_{ib} f_i^{eq}$, and every lattice here has them. The fourth moments enter the
error terms. For two axes $a \ne b$ and the third axis $g$, the equilibrium above gives on D3Q19

$$
\sum_i c_{ia}^2 c_{ib}^2 f_i^{eq} = \rho\left[\tfrac19 + \tfrac13(u_a^2 + u_b^2) - \tfrac16 u_g^2\right],
$$

while the Maxwell distribution gives $\rho(\tfrac13 + u_a^2)(\tfrac13 + u_b^2)$, with no term in
$u_g$; D3Q27 has none either. In a shear flow $U(y)$ along $x$ the term couples a streak
$u'(y, z)$ to the rolls $(v', w')$, which the Navier–Stokes equations do not do: the decay rate of
streaks about plane Couette flow is then wrong on a coarse grid and depends on the frame of
reference.

`equilibrium="corrected"` (`Config::equilibrium = Equilibrium::Corrected`, off by default, D3Q19
only) adds to $f_i^{eq}$

| Population | Added |
|---|---|
| rest | $+\rho\,\mathbf{u}\cdot\mathbf{u}/6$ |
| along axis $k$ (6) | $-\rho\,(\mathbf{u}\cdot\mathbf{u} - u_k^2)/12$ |
| diagonal in the plane normal to axis $g$ (12) | $+\rho\,u_g^2/24$ |

which removes the term in $u_g^2$ and changes neither the mass, the momentum, the momentum flux nor
the third moments, so the equations that are solved stay the same. The same populations are used
in the collision (BGK, TRT, MRT, HRR), the initial state and the pressure boundaries; in a porous
zone the correction is divided by the porosity like the other terms in $u^2$.

It is an option of the regular `Solver` on one device. Other lattices, grid refinement, MPI,
two-phase flow and the adjoint and tangent functions raise an error. The second defect of D3Q19,
$\sum_i c_{ix} c_{iy} c_{iz}^2 f_i = 0$ for every $f$ (the lattice has no velocity with three
non-zero components), cannot be corrected through the equilibrium and stays. With MRT a part of the
coupling of streaks and rolls also stays (2 % of it in the test): it comes from the relaxation
rates, not from the equilibrium; BGK and TRT have none. Measured effect and
limits: see the tests (`tests/test_equilibrium.cpp`, `python/tests/test_equilibrium.py`).

**Code:** `feq()` and `feq_correction()` in `include/lattiflow/detail/cell/equilibrium.hpp`; the
lattice `D3Q19C` in `stencils.hpp`.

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

```{image} pictures/velocity_sets.png
:alt: The five velocity sets drawn as arrows from a cell to its neighbours, with their weights
:width: 100%
:target: _images/velocity_sets.png
```

*The five sets. An arrow is one velocity: in one time step its population moves to that neighbour.
Click the picture to enlarge it.*

The 3D sets share one ordering (rest, faces, edges, corners), so D3Q7 and
D3Q19 are prefixes of D3Q27. A `static_assert` checks at compile time that
each set's weights sum to 1, its first moments vanish, its second moments are
isotropic with the stated $c_s^2$, and `opp` is correct.

**Code:** `include/lattiflow/detail/cell/stencils.hpp`.

Weights, isotropy conditions and the choice of set, step by step: [lbm-guide.md §2](lbm-guide.md#2-velocity-sets-d2q9-d3q19-d3q27).

## 3. Populations and precision

LattiFlow stores the populations $f_i$ themselves, so every formula in this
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
differ from the textbook. LattiFlow chose readable formulas; use double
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

**Code:** `sum_populations()` in `include/lattiflow/detail/uniform/fields.hpp`.

Memory, precision and a single-vs-double test: [lbm-guide.md §8](lbm-guide.md#8-precision-and-memory).

## 4. One time step: pull streaming + BGK collision

LattiFlow uses the **pull** scheme with two population buffers (`f_` and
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

```{image} pictures/time_step.png
:alt: One cell gathers its populations from its neighbours, computes density and velocity, collides, and writes the result to the second buffer
:width: 100%
:target: _images/time_step.png
```

*The five steps at one cell. In the sketch on the left the lower row are boundary cells.
Click the picture to enlarge it.*

There are three compiled variants of the kernel, chosen per `run()` call:

| Variant | When | Extra work |
|---|---|---|
| `General = false` | fully periodic, no force | none (fastest) |
| `General = true` | boundary cells, porous zones, a force, or IBM bodies | reads cell ids, boundary rules, force |
| `Scalars = true` | scalars present | also updates every scalar at the same cell |

**Code:** `flow_cell()` in `flow_cell.hpp`, `StreamCollide` in `time_step.hpp`; the time loop `KokkosSolver::run_steps()` in `solver_impl.hpp`.

The time step explained and checked against a NumPy implementation: [lbm-guide.md §4](lbm-guide.md#4-one-time-step-as-the-code-does-it).

### 4.1 TRT, MRT, HRR and the Smagorinsky LES model

`Config::collision` (Python `collision=`) picks the collision; τ sets the
shear viscosity ν = (τ − ½)/3 in all of them. `Solver` supports all of
them and so does `RefinedSolver` (refined grids: §14.5, "Other collisions").
A detailed user guide (choice, matrices, LES derivation, stability, figures)
is [collision-guide.md](collision-guide.md) (HRR: its §6).

```{image} pictures/collision_models.png
:alt: Five rows: the kind of flow, the collision model to use for it with its call, and what the model relaxes at which rate
:width: 100%
:target: _images/collision_models.png
```

*Which collision for which flow, and what each relaxes at which rate. Click the picture to enlarge it.*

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
solutions of TRT depend on τ only through ν and Λ (with a force that varies in
space: with `forcing="first_order"`, §5.1); with Λ = 3/16 half-way
bounce-back puts the wall of a Poiseuille flow exactly half-way between cells
for every τ, while with BGK (Λ = (τ − ½)², i.e. ω₋ = ω₊) the wall moves with τ.
For stability Λ is at most $s(\tfrac1{10} + 20 s)$ with $s = \tau - ½$, which is below
the default 3/16 for τ < 0.6 (`bounded_lambda()`; two-phase flow on a uniform grid uses Λ as given).

**MRT** (D2Q9: Lallemand & Luo 2000; D3Q19: d'Humières et al. 2002). The
populations are mapped to orthogonal moments $m = Mf$ (density, energy e, ε,
momentum, energy fluxes q, stresses, and in 3D the ghost moments π and m),
each relaxed at its own rate:
$f^* = f - M^{-1}[S(m - m^{eq}) - (I - S/2) M F]$ with $m^{eq} = M f^{eq}$.
Rates in LattiFlow: shear stresses $1/\tau$; odd non-conserved moments (q,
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
molecular ν. A scalar keeps its diffusivity unless it asks for an eddy diffusivity
$\nu_t/Pr_t$ (§7).

**HRR** (hybrid recursive regularized BGK; Jacob, Malaspinas & Sagaut
2018, after the regularization of Latt & Chopard 2006 and the recursive
regularization of Malaspinas 2015 and Coreixas et al. 2017).
`collision="hrr"`, `hrr_sigma` = σ (default 0.995). The non-equilibrium part
is discarded and rebuilt from its second-order Hermite coefficient, a blend
of the projected stress and a finite-difference estimate,

$$
a^{(1)}_{\alpha\beta} = \sigma\,\Pi_{\alpha\beta}
 - (1-\sigma)\,\rho c_s^2\tau\,(\partial_\alpha u_\beta + \partial_\beta u_\alpha),
$$

with Π as for LES. The third-order coefficients follow recursively,
$a^{(1)}_{\alpha\beta\gamma} = u_\alpha a^{(1)}_{\beta\gamma} + u_\beta a^{(1)}_{\alpha\gamma} + u_\gamma a^{(1)}_{\alpha\beta}$,
and the equilibrium gets its third-order term $\rho u_\alpha u_\beta u_\gamma$;
both are kept only for the third-order Hermite polynomials the lattice
supports (D2Q9: $H_{xxy}, H_{xyy}$; D3Q19: $H_{xxy} \pm H_{yzz}$ and the
cyclic pairs, no $H_{xyz}$; D3Q27: all seven). Then
$f_i^* = f_i^{eq} + (1 - 1/\tau) f_i^{(1)} + \tfrac12 F_i$ (BGK is exactly
$f_i^{eq} + (1 - \omega)(f_i - f_i^{eq} + \tfrac12 F_i) + \tfrac12 F_i$, and the
bracket is what gets regularized; hence ½ and not $1 - \omega/2$).
The velocity gradient is taken from the face neighbours' velocities of the
previous time step (central differences; one-sided next to walls), read from
their post-collision populations, so no extra field is stored. Not with LES
or the phase field; not in the MPI solver.

**Default and cost.** With BGK and $C_s = 0$ the kernel is compiled with the
plain `collide()` (tag `BgkOnly`): results are bit-identical to LattiFlow
without these options. Other choices compile a second kernel
(`CollisionModel`).

**Validation** (`tests/test_collision.cpp`): see the [validation table](resources/validation.md).

**Code:** `CollisionModel`, `MrtBasis`, `omega_minus()`,
`smagorinsky_omega()` in `collision.hpp`; `HrrModel`, `HrrCell`, `HrrBasis`,
`velocity_gradient()` in `hrr.hpp`; chosen in `KokkosSolver::advance()`.

## 5. Body force (Guo forcing)

A force density $\mathbf{F}(\mathbf{x})$ (body force, buoyancy, porous drag,
IBM force) enters in two places (Guo, Zheng & Shi 2002):

- the velocity includes half the force:
  $\mathbf{u} = (\sum_i \mathbf{c}_i f_i + \mathbf{F}/2)/\rho$;
- a source term is added in the collision:

$$
S_i = \left(1 - \frac{\omega}{2}\right) w_i\left[3\,\mathbf{c}_i\cdot\mathbf{F} + 9(\mathbf{c}_i\cdot\mathbf{u})(\mathbf{c}_i\cdot\mathbf{F}) - 3\,\mathbf{u}\cdot\mathbf{F}\right].
$$

All velocities that LattiFlow reports include the half-force correction. The
last two terms are right where the force speeds the flow up; in a steady or
slowly changing flow they leave a small false stress, and
`forcing="first_order"` drops them (§5.1).

The force per cell is assembled by `Forcing::at()`:

$$
\mathbf{F}(\mathbf{x}) = \mathbf{F}_{body} + \sum_s \mathbf{b}_s\, C_s(\mathbf{x}) + \mathbf{f}_{field}(\mathbf{x}) + \mathbf{f}_{IBM}(\mathbf{x}),
$$

(the buoyancy terms are explained in §8, the IBM field in §13).

```{image} pictures/force_path.png
:alt: Four boxes, a uniform body force, the buoyancy of each scalar, a force for each cell and immersed bodies, add up to the body force of a cell. A plain cell uses it as it is, a sponge layer and a porous zone add a drag that depends on the velocity. Half of the force goes into the velocity, the other half into the collision
:width: 100%
:target: _images/force_path.png
```

*What adds up to the force of a cell, and the two places where it enters the step. Click the picture to
enlarge it.*

**Code:** `Forcing` and `guo_force()` in `forcing.hpp`; `collide()` in `collision.hpp`.

Why the half force is needed, with a derivation: [lbm-guide.md §7](lbm-guide.md#7-forces-the-guo-scheme).

### 5.1 Steady flow and the time step: `forcing="first_order"`

A steady flow should not depend on the time step. With Guo's term and TRT it
does, a little, where the force differs from place to place. The cause is the
second moment of the term, $M = \sum_i \mathbf c_i\mathbf c_i F_i =
\mathbf u\mathbf F + \mathbf F\mathbf u$. With $\mathbf j = \rho\mathbf u$ and
$S_i = (1 - \omega/2)F_i$, the second-order Chapman–Enskog expansion gives the
second moment of the non-equilibrium part,

$$
\Pi^{neq} = -\tau\left[c_s^2(\nabla\mathbf j + \nabla\mathbf j^T)
 + \partial_t(\rho\mathbf u\mathbf u) - \Big(1 - \frac{1}{2\tau}\Big)M\right],
$$

and the viscous stress in the momentum equation is
$-(1 - \frac{1}{2\tau})(\Pi^{neq} + \frac12 M)$, that is

$$
\sigma = \left(\tau - \tfrac12\right)\left[c_s^2(\nabla\mathbf j + \nabla\mathbf j^T)
 + \partial_t(\rho\mathbf u\mathbf u) - M\right].
$$

The first part is the friction. The other two must cancel. To the order of the
expansion $\partial_t(\rho\mathbf u\mathbf u) = \mathbf u\,\partial_t\mathbf j +
\partial_t\mathbf j\,\mathbf u$, so

- **the force speeds the flow up**, $\partial_t\mathbf j = \mathbf F$: Guo's
  $M = \mathbf u\mathbf F + \mathbf F\mathbf u$ is right;
- **the flow is steady**, $\partial_t\mathbf j = 0$, whether friction, inertia or
  a pressure gradient balances the force: $M = 0$ is right, and Guo's term
  leaves the false stress
  $-(\tau - \frac12)(\mathbf u\mathbf F + \mathbf F\mathbf u)$.

Silva & Semiao (2012) come to the same rule by the same expansion: the force
term to first order in the velocity for steady incompressible flow; for flow
that depends on time they recommend to keep the second order. With $M = 0$ the
source is

$$
S_i = \left(1 - \frac{\omega}{2}\right) 3\, w_i\,\mathbf{c}_i\cdot\mathbf{F},
$$

which is what `forcing="first_order"` sets (`Solver`, `RefinedSolver`,
`Simulation`; C++ `Config::forcing`). The velocity still includes half the
force. The default is `"guo"`.

**Size.** Where friction balances the force, $F \approx \rho\nu k^2U$, the false
stress is about $3\nu Uk$ of the friction (lattice units, U the largest speed,
k the wavenumber of the flow). On a given grid it grows with $\nu^2$, that is with
the square of the time step; on a finer grid with the same U it stays as it is.
A flow without a gradient along itself (a channel driven by a uniform force)
does not feel it, and neither does the linear growth of a disturbance.

**What it changes**, measured with TRT:

| Flow | Grid | ν (lattice) | `"guo"` | `"first_order"` |
|---|---|---|---|---|
| two crossed shear waves held by a steady force, UL/ν = 5: velocity, rms error | 32 cells per wave | 1/2 | 1.85 % | 0.47 % |
| | | 1/6 | 0.38 % | 0.47 % |
| the same, the force oscillates at the rate νk² of the longer wave | 64 cells per wave | 1/2 | 0.67 % | 0.56 % |
| the same, at 10 νk² | | 1/2 | 1.84 % | 1.82 % |
| steady convection rolls, Ra = 10⁴, Pr = 0.71: Nu | 128 cells across | 0.32 | +0.115 % | +0.047 % |
| | | 0.22 | +0.063 % | +0.033 % |
| salt fingers at a diffusivity ratio of 0.01 (a slow oscillation): mean Sh | 64 cells across | 1/2 | −21.0 % | −5.7 % |
| | | 1/6 | −6.8 % | −5.0 % |
| | 128 cells across | 1/2 | −6.1 % | −1.5 % |

In the steady crossed waves what is left with `"first_order"` is the error of
the grid, the same for every time step; in the rolls a part that grows with the
lattice velocity remains. The salt fingers show how much a small false stress
can do: it is 0.1 to 0.5 % of the friction there, but the flow returns to
its cycle so slowly that a small constant error adds up.

**Which one.** Take `"first_order"` with TRT or MRT where the flow is steady
or changes slowly, the force differs from place to place, and τ is above
about 1; the run then needs fewer time steps for the same accuracy
([`lattiflow.check`](user-guide/preflight.md) gives a note in this case). Keep
`"guo"` in the other cases:

- A force that speeds the flow up and slows it down faster than friction acts:
  now the first-order term leaves the false stress. At the high frequencies of
  the waves above the two differ little, because another error is larger with
  both: the friction lags behind the flow by $\tau - \frac12$ time steps.
- τ below 1: the false stress is small, and it can cancel a part of the grid
  error, as in the crossed waves at ν = 1/6.
- BGK and HRR: their own error at a large τ is larger. From ν = 1/18 to 1/2 the
  crossed waves (UL/ν = 2) change by 1.07 % with TRT and `"guo"`, by less than
  0.001 % with TRT and `"first_order"` (MRT: 0.002 %), by 23 % with BGK and by
  7 % with HRR, with either term. HRR refuses the option, and so do two fluids,
  the adjoint and MPI.

**Code:** `CollisionModel::second` in `collision.hpp` (1 or 0, the factor of the
second-order part of `guo_force()`), `rescale_stress()` and
`HaloFill::to_coarse()` in `level_coupling.hpp`.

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
$\rho_w$ the density: the boundary's density (1 by default) for a velocity
inlet, the local fluid density for a moving wall (§6.2). A resting wall is
$\mathbf{u}_w = 0$.

![Half-way bounce-back at a boundary cell, and interpolated bounce-back at a curved wall](algorithms/figures/bounce_back.svg)

*(a) The rule above. (b) The interpolated rule for the curved wall of a body, §11.*

**Pressure outlet** — anti-bounce-back with the local fluid velocity
$\mathbf{u}$ (computed from the cell's own $f^*$):

$$
f_i(\mathbf{x}) = -f^*_{\bar i}(\mathbf{x}) + 2 w_i\,\rho_w\left(1 + \tfrac92(\mathbf{c}_i\cdot\mathbf{u})^2 - \tfrac32 u^2\right).
$$

This imposes the density $\rho_w$ (i.e. the pressure $\rho_w/3$) at the wall
position.

A pressure boundary on an inflow face is a **pressure inlet**: two pressure
faces at different densities drive the flow between them.

**Pressure by extrapolation** (`PressureExtrapolated`) — non-equilibrium
extrapolation (Guo, Zheng & Shi 2002, *Chinese Physics* 11, 366):

$$
f_i(\mathbf{x}) = f_i^{eq}(\rho_w, \mathbf{u}) + f^*_i(\mathbf{x}-\mathbf{t})
- f_i^{eq}(\rho, \mathbf{u}),
$$

with ρ and **u** of the cell $\mathbf{x}-\mathbf{t}$, the fluid neighbour of
the outlet cell along the face normal. The density $\rho_w$ holds at the
centre of the boundary cell, half a cell outside the face where
anti-bounce-back holds it. It stays stable at τ close to ½, where
anti-bounce-back starts a cell-to-cell oscillation at the outlet.

**Free slip** (`FreeSlip`; symmetry plane, shear-free surface) — specular
reflection: $f_i(\mathbf{x}) = f^*_j(\mathbf{x} - \mathbf{t})$, with
$\mathbf{c}_j$ = $\mathbf{c}_i$ with its wall-normal component reversed and
$\mathbf{t}$ its tangential part. This gives $u_n = 0$ and
$\partial u_t/\partial n = 0$; the wall normal is found from the neighbouring
slip boundary cells (walls aligned with the grid; corners fall back to
bounce-back).

**Partial slip** (`PartialSlip`, slip length $l_s$) — a mix of bounce-back
and specular reflection with bounce-back fraction $r$ (Succi 2002),

$$
f_i = r\,f^{bb}_i + (1 - r)\,f^{spec}_i ,\qquad r = \frac{3\nu}{3\nu + l_s},
$$

which imposes the Navier slip $u_t = l_s\,\partial u_t/\partial n$ exactly
for TRT with $\Lambda = 3/16$ (BGK adds the numerical slip of plain
bounce-back). On refined level $L$, $l_s$ and $\nu$ are taken in that
level's units.

```{image} pictures/wall_rules.png
:alt: Three walls side by side: bounce-back with no slip, specular reflection with free slip, and their mix with a slip length; each with the velocity profile at the wall
:width: 100%
:target: _images/wall_rules.png
```

*What comes back from a no-slip wall, a free-slip wall and a wall with partial slip, and the velocity along
the wall that each gives. Click the picture to enlarge it.*

**Inlet profile and amplitude** — a velocity inlet may read a different
$\mathbf{u}_w$ at every boundary cell (`set_boundary_profile`), and its
velocity is multiplied by `amplitude`, which `update_boundary()` can change
between steps (time-varying inflow).

**Zero-gradient outlet** (`ZeroGradient`) — $f_i(\mathbf{x}) = f^*_i(\mathbf{x} - \mathbf{t})$,
$\mathbf{t}$ the part of $\mathbf{c}_i$ parallel to the outlet: the outlet
cell copies its fluid neighbour, $\partial f/\partial n = 0$ to first order;
no density is imposed, so the density level floats. Because it also sets
$\partial\rho/\partial n = 0$ it suits only outflows without a streamwise
pressure gradient; behind no-slip walls mass piles up (use the pressure or
convective outlet there).

Derivations and checks of these conditions: [boundaries/boundary-guide.md](boundaries/boundary-guide.md).

**Periodic** — the default on every domain edge without boundary cells.

**Code:** `apply_boundaries()`, `bounce_back()`, `anti_bounce_back()`, `slip_link()`, `profile_bounce_back()` in `boundary.hpp`; table entries from `make_bc_entry()` in `boundary_table.hpp`.

### 6.1 Convective outflow (`BoundaryType::Outflow`)

A pressure outlet fixes the density, and a fixed pressure reflects sound
(62 % of a pulse in our test), so waves bounce between the inlet and the
outlet. The convective outflow (Python `"outflow"`) instead lets the unknown
populations be carried out of the domain,
$\partial_t \phi + U_c\, \partial_n \phi = 0$ (Orlanski 1976; applied to
the populations as in Lou, Guo & Shi 2013 and compared with other LBM outflow
treatments by Yang 2013). The outflow cell keeps its own value $g_i$ of each
population that streams into the fluid (a ghost node). For a fluid cell
$\mathbf{x}$ and a link $i$ from an outflow cell, one implicit upwind step
along the link, with a weak pull towards the boundary's `density` $\rho_0$,
gives

$$
f_i(\mathbf{x}) = g_i^{\text{new}} = \frac{g_i^{\text{old}} + \lambda_i f^*_i(\mathbf{x})
+ \kappa\,(\rho_0/\rho) f^*_i(\mathbf{x})}{1 + \lambda_i + \kappa},
\qquad \lambda_i = -\mathbf{c}_i\cdot\mathbf{u}, \quad \kappa = 0.03,
$$

with $\rho$, $\mathbf{u}$ the fluid cell's own density and velocity; where
$\mathbf{c}_i\cdot\mathbf{u} \ge 0$ (backflow) the ghost value is kept. It
is stable for every $\lambda_i \ge 0$ and needs only the cell's own data.
The pull ($\kappa$, like the pressure relaxation of partially non-reflecting
characteristic conditions, Rudy & Strikwerda 1980; Poinsot & Lele 1992)
anchors the mean density: without it the density level is free, and since a
velocity inlet fixes $\rho u$ the inflow speed drifted by 1–2 %. Its value
was chosen by measurement (guide §3.3). We chose the convective condition
over second-order extrapolation of the populations because extrapolation
needs two cells along the outlet normal and is less robust at low viscosity.
Supported on D2Q9, D3Q19 and D3Q27, in the `Solver` and the `RefinedSolver`
(any level, also across a level interface), on any face; not in the MPI
solver or with a phase field. The populations next to the outflow are not
part of an ECS `FlowMap` state (on a refined grid `FlowMap` raises an error). Code and data layout:
[algorithms/outflow.md](algorithms/outflow.md); a step-by-step
derivation with a runnable check: [the outflow guide](boundaries/outflow-guide.md).

```{image} pictures/open_outlets.png
:alt: Four rows, one per kind of open outlet: a sketch of the last fluid cell and the outlet cell, the name of the kind, what it holds at the edge and what it suits
:width: 100%
:target: _images/open_outlets.png
```

*The convective outflow beside the three other open outlets. Click the picture to enlarge it.*

Validation (`docs/boundaries/`, scripts and CSV files there):

- *Acoustic pulse* leaving through the outlet (`reflection.py`,
  `test_boundaries.cpp`), reflected / incident amplitude:
  0.617 with the pressure outlet, 0.178 with the outflow (same on D2Q9,
  D3Q19, D3Q27).
- *Vortex* (Gaussian, peak speed 0.01 in a mean flow 0.05) leaving the domain:
  largest difference from a 4 times longer domain while it crosses the outlet
  (`reflection.py`): velocity 0.0062 / 0.0054 and pressure 0.041 / 0.036
  of the vortex's peak speed / pressure dip, pressure outlet / outflow.
  (Without the density pull, $\kappa = 0$: 0.019 / 0.158, worse than the
  pressure outlet; see the guide §3.3.)
- *Cylinder wake* at Re = 100 (D = 30 cells, channel 8 D high, interpolated
  bounce-back), outlet L D behind the cylinder (`cylinder_outflow.py`), error
  of St and of the mean Cd against L = 30 D with a pressure outlet:
  pressure outlet / outflow: $L = 10D$ +0.13 / +0.25 % (St), +0.07 / +0.22 %
  ($C_d$); $L = 6D$ −0.65 / −0.46 %, −0.24 / −0.18 %; $L = 4D$ −1.9 / −2.3 %,
  −0.09 / −0.50 %; $L = 3D$: no shedding with the pressure outlet
  ($C_d$ −14 %), −1.4 % / +0.4 % with the outflow. The outflow at $L = 30D$
  agrees with the reference to 0.02 %.

### 6.2 Moving walls use the local density

With a fixed $\rho_w = 1$ in the moving-wall term, a wall next to fluid of
another density gives that fluid the momentum of the wrong mass: the fluid
next to the wall moves at about $u_w\,\rho_w/\rho$. A moving `Wall` now uses
$\rho_w = \rho(\mathbf{x}) = \sum_j f^*_j(\mathbf{x})$, the density of the
fluid cell next to it (a common choice; Krüger et al. 2017, ch. 5, discuss the wall
density — chapter from memory, unverified). Walls at rest (term zero) give bit-identical results; velocity inlets
keep their `density`; the wall force (§12) uses the same density. On a flat
wall the terms of one cell cancel, so they add no mass. Where they do not
cancel (a cell where a moving wall meets a static one, e.g. the top corners
of a lid-driven cavity) $\rho_w$ stays the boundary's `density`: there the
local density would make the mass added at the two corners differ, and the
cavity's mass drifted by 1.5 % in 64 000 steps; with the rule it is
conserved to round-off as before.

**This changes moving-wall results.** Measured:

- Couette flow with a body force across the gap, density 0.97–1.03
  (`couette_stratified` in `test_boundaries.cpp`): max error of the velocity
  profile 3.0e-2 of $U$ before, 9.4e-4 now.
- Travelling convection rolls between plates moving at $U$
  (`test_ecs.py::test_newton_finds_travelling_wave`,
  `docs/boundaries/moving_plates_drift.py`; density 0.985 next to the plates):
  the rolls drifted 1.59 % faster than the plates, now 0.11 % slower. The
  remaining −0.11 % does not depend on the plate speed (the same at
  $U$ = 0.005 and 0.01, so it is not a Mach-number error) but does depend on
  $\tau$ (−0.42 % at $\tau$ = 0.65) and only weakly on resolution (−0.08 % at
  twice the resolution): a discretization error elsewhere (wall, scalar or
  forcing near the moving plates), not the density term, and not
  investigated further.
- Lid-driven cavity (density 1 near the lid): unchanged within the test
  tolerance.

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
| fixed flux $q$ | $h_i = h^*_{\bar i} + q$ | flux $q$ into the fluid per unit area and step |
| Robin $h$, $C_\infty$ | $h_i = \dfrac{(2w_i - h)\,h^*_{\bar i} + 2 w_i h C_\infty}{2 w_i + h}$ | convective wall: flux $h\,(C_\infty - C_w)$, $C_w = (h_i + h^*_{\bar i})/(2 w_i)$ |

Defaults: velocity inlets impose a value, pressure (both kinds), outflow and
zero-gradient outlets are outflow, walls (slip walls included) are zero flux.
Fixed flux and Robin: [boundaries/boundary-guide.md §6](boundaries/boundary-guide.md#6-scalar-walls-fixed-flux-and-robin).

**Fused update.** The scalars are updated inside the flow kernel, right after
the flow at the same cell, so the advecting flux never leaves registers and
the cell ids are read once.

**Eddy diffusivity** (`turbulent_prandtl` = $Pr_t$, with the Smagorinsky model of §4.1). The scalar
diffuses with $D + \nu_t/Pr_t$, where $\nu_t$ is the eddy viscosity of the flow in the same cell and step.
With $X = 18\sqrt2\,C_s^2\lVert\Pi\rVert/\rho$ it is

$$
\nu_t = \frac{\tau - \tau_0}{3} = \frac{X}{6\left(\tau_0 + \sqrt{\tau_0^2 + X}\right)},
\qquad
\omega_s = \frac{1}{\tau_s + \nu_t/(c_s^2 Pr_t)}
$$

(the last form of $\nu_t$ is not a difference of two nearly equal numbers; $c_s^2$ is that of the scalar
lattice). A finite-volume scalar takes the mean of $\nu_t$ over its window of flow steps.

**Code:** `scalar_feq()`, `scalar_boundary()`, `ScalarSet::update()`, `compute_scalar()` in `scalar.hpp`, `fill_scalar()` in `fields.hpp`; `EddyModel` in `eddy_diffusivity.hpp`.

Derivation, validation and pitfalls: [scalar-porous-guide.md §2–§3](scalar-porous-guide.md#2-passive-scalars).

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

A density that is not a straight line enters through a formula for the body force, $\mathbf F = \mathbf g\,(\rho(T, S) - \rho_0)$,
which each cell evaluates itself: `lattiflow.ocean.buoyancy` for seawater and for fresh water with its largest density
at 4 °C ([example](examples/cold_water.md)). Take $\rho_0$ near the mean density: what is left of the constant part changes the
density on the lattice ([own terms](user-guide/own-terms.md#a-buoyancy-water-that-is-heaviest-at-4-c)).

In the code the reference values are folded into the uniform part:
$\mathbf{F} = \mathbf{f} + \sum_s \mathbf{b}_s C_s(\mathbf{x})$ with
$\mathbf{b}_s = -\mathbf{g}\beta_s$ and $\mathbf{f} = \mathbf{F}_{body} + \sum_s \mathbf{g}\beta_s C_{0,s}$.
$C_s(\mathbf{x})$ is the value stored by the scalar update of the previous
step (one step lag, which is consistent with the first-order coupling).

**Code:** `KokkosSolver::forcing()` in `solver_forcing.hpp`; `Forcing::at()` in `forcing.hpp`.

Choosing τ, τ_s and g from Ra and Pr, and validation: [scalar-porous-guide.md §4](scalar-porous-guide.md#4-boussinesq-buoyancy).

## 9. Porous media (Brinkman–Forchheimer)

Porous zones (ids 128–255) are fluid cells that feel the drag of an
unresolved solid matrix. LattiFlow uses the generalised LBM of Guo & Zhao (2002),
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

**The surface of a zone.** The momentum flux of a cell holds $\varepsilon p$, so without
more $\varepsilon p$ would be continuous at the surface of a zone, and the pressure $p$
would jump. The missing force is $p\,\nabla\varepsilon$, the pressure on the solid part.
It is applied on every link through the surface, after streaming:

$$
f_i(\mathbf{x}) \leftarrow f_i(\mathbf{x}) + E_i\,
\frac{\varepsilon(\mathbf{x}) - \varepsilon(\mathbf{x} - \mathbf{c}_i)}{\varepsilon(\mathbf{x}) + \varepsilon(\mathbf{x} - \mathbf{c}_i)}, \qquad
E_i = f^*_i(\mathbf{x} - \mathbf{c}_i) + f^*_{\bar i}(\mathbf{x}) - 2 w_i - E_i^{other} .
$$

$E_i$ is the pressure in the two populations of the link; in a fluid at rest it is
$3 w_i\,p\,[\varepsilon(\mathbf{x}) + \varepsilon(\mathbf{x} - \mathbf{c}_i)]$. $E_i^{other}$ takes out
what is not pressure: the momentum flux, the viscous stress, the drag and the given force
([formula](scalar-porous-guide.md#55-partial-and-full-porosity-and-the-limits-of-the-model)).
The opposite link gets the same amount with the other sign. So mass is conserved, a
uniform pressure at rest is an exact steady state, and the exchange is stable down to
$\tau = 1/2$. Inside a zone `pressure()` returns $\varepsilon p$.

Known limitation: with BGK, very low permeabilities ($\sqrt{K}$ below about one
cell) give a τ-dependent error in the thin Brinkman layer at walls. A
two-relaxation-time collision is available for this (`collision="trt"`;
see [collision-guide.md](collision-guide.md)).

**Code:** `porous_flow()` in `forcing.hpp`, `make_porous_entry()` in `boundary_table.hpp`, the porous branch of `flow_cell()`, and `porous_side()` and `porous_surface()` in `flow_cell.hpp`, which `porous_jump()` of the solvers calls.

Derivation of the model, exact solutions and validation: [scalar-porous-guide.md §5](scalar-porous-guide.md#5-porous-media).

## 10. Bodies: rasterisation of STL meshes and polygons

`add_geometry()` turns a closed surface (a triangle mesh in 3D, a polygon in
2D) into grid information. First the shape is placed:
$\mathbf{x}_{lattice} = s\,\mathbf{x} + \mathbf{o}$ (scale and offset).
Cell $(i, j, k)$ spans $[i, i+1)\times[j, j+1)\times[k, k+1)$; its centre is
at $(i + \tfrac12, j + \tfrac12, k + \tfrac12)$.

```{image} pictures/body_methods.png
:alt: One circle on a grid three times: as solid cells with a stepped wall, with the wall on the circle itself, and as markers on the circle
:width: 100%
:target: _images/body_methods.png
```

*The three ways a body acts on the fluid: solid cells with plain bounce-back (this section), interpolated
bounce-back (§11) and the immersed boundary method (§13). Click the picture to enlarge it.*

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

```{image} pictures/shape_links.png
:alt: Left: a ray along a row of cells crosses the outline of a body four times; right: one fluid cell enlarged, with the fraction of each link that lies in the fluid
:width: 100%
:target: _images/shape_links.png
```

*The two steps in 2D: the ray finds the cells inside, then each link from the fluid into
the body gets its fraction q. Click the picture to enlarge it.*

**Fluid inside the shape.** With `fluid="inside"` the shape is a vessel: the cells
outside the surface are the solid ones, and the links are found in the same way.
Flat ends where the surface is open are closed first. `mark_opening()` makes the cells
up to 2 cells behind a flat cut an inlet or an outlet (§6), in any direction. 2 cells of
wall close off what lies behind them.

**Code:** `rasterize()`, `close_ends()`, `fill_rows()`, `make_links()`, `load_stl()` in `src/geometry.cpp`.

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
Bodies that use this method are at rest; moving ones use the immersed
boundary method (§13).

Measured: Schäfer–Turek cylinder (D = 20 cells) drag error +0.06 % versus
+1.7 % with staircase bounce-back.

**Storage.** Only fluid cells next to a body have link data: a per-cell row
index (`link_row_`, −1 for most cells) into a small table of $q$ values per
direction (`link_q_`, −1 where a link does not hit a body).

**Code:** `interpolated_bb()` and `apply_boundaries()` in `boundary.hpp`; `KokkosSolver::add_body()` in `solver_bodies.hpp`.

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
$\mathbf{x}_c$. This works for walls (bodies, channel walls, a moving lid) and for velocity and
pressure boundaries. At slip walls, at outflow boundaries and at `"pressure_extrapolated"` the populations come
back by other rules, and `boundary_force()` raises an error.

The wall of a vessel with openings (`mark_opening()`) has holes, so the pressure at rest would not cancel around it.
There the pressure counts from that of density 1: each link gives $\mathbf c_k\,(f^*_k + f_{\bar k} - 2 w_k)$, and a
vessel at rest feels no force.

```{image} pictures/wall_force.png
:alt: A circle on a grid with short lines from the fluid cells next to it into the body, each ending in a dot on the surface. One link is enlarged: one population goes into the wall, one comes back, and the wall receives the momentum of both
:width: 100%
:target: _images/wall_force.png
```

*Every link of a wall carries momentum across it; the sum over the links is the force. Click the picture to enlarge it.*

**Code:** `wall_force()` in `body_force.hpp` for one cell, `MomentumExchange` in `momentum_exchange.hpp`; `KokkosSolver::boundary_force()` in `solver_bodies.hpp`.

## 13. Immersed boundary method (moving bodies)

Bounce-back needs the body to coincide with grid cells, which is awkward when
it moves. The immersed boundary method (IBM) instead represents the surface by
**markers** that move freely, and makes the fluid follow the body through a
force spread near the surface. LattiFlow uses explicit direct forcing with
several iterations (multi-direct forcing, Wang et al. 2008) and Peskin's
4-point regularised delta function.

```{image} pictures/ibm_step.png
:alt: Three drawings of a marker on the surface of a body and the 4 by 4 cells around it: the marker reads the velocity of the fluid, compares it with the velocity of the body, and pushes the same cells with a force
:width: 100%
:target: _images/ibm_step.png
```

*What one marker of a body does, four times in every time step. Click the picture to
enlarge it.*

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

**Code:** `ibm_markers.hpp` (`make_markers`, `merge_markers`) and `ibm.hpp`
(`peskin4`, `IbmMoments`, `IbmInterpolate`, `IbmSpread`, `IbmMove`) in
`include/lattiflow/detail/`, and
`KokkosSolver::ibm_forcing()`, `ibm_move()`, `ibm_force()` in `solver_bodies.hpp`.

### 13.1 Spring-mounted bodies (fluid–structure interaction)

An IBM body can be mounted on springs (`GeometryOptions::spring`, Python
`add_geometry(..., spring=dict(...))`). Along each free axis its centre
moves under the hydrodynamic force,

$$
m\,\ddot x + c\,\dot x + k\,x = F_h, \qquad c = 2\zeta\sqrt{km},
$$

with $x$ the displacement from where the body was added. The other axes and
the rotation keep their prescribed motion, unless the flow turns the body (below). In lattice units (fluid density
1, $\Delta t = 1$; 2D: per unit length) the mass ratio is
$m^* = m/(\rho_f V_b)$ and the natural frequency in vacuum
$f_n = \sqrt{k/m}/2\pi$, so a reduced velocity $U^* = U/(f_n D)$ gives
$k = m\,(2\pi U/(U^* D))^2$.

**Hydrodynamic force and the fluid inside the body.** The markers force
the fluid inside the body as well as outside. So the force of the fluid
around the body is that of the markers plus the change of the momentum of the
fluid inside, which is summed,

$$
F_h = F_{ibm} + S + J, \qquad F_{ibm} = -\sum_m F_m w_m,\quad
S = \sum_{\mathbf x} \chi\, f, \quad
J = \sum_{\mathbf x} \left[\chi\,(j + F_{other}) - \chi^{n-1}\, j^*\right].
$$

$S$ is what the marker forces $f$ give to the fluid inside in this step, $J$ what
streaming and the other forces give it: $j$ is the momentum of a cell after
streaming, $j^*$ that after the collision of the step before.
$\chi(\mathbf x) = \sum_p \delta(\mathbf x - \mathbf X_p)$ is 1 inside and falls to 0
over the surface; the points $\mathbf X_p$ are the centres of the cells inside the
body when it was added, and move with it: $\chi^{n-1}$ is $\chi$ one step before, so $S + J$ is
exactly the change of $\sum \chi\, j$. With $\chi$ in both places the stream through the smooth
edge would count as a force. Without $S + J$ the body would carry the fluid inside as extra mass.

A check that needs no reference: a body released with $v_0$ in a periodic box of fluid at rest,
without a spring, keeps $m v$ plus the momentum of the fluid outside equal to $m v_0$ (better than 1 % for
$m^* = 2$ and 10, `test_ibm.py`).

**The force at the new velocity.** The markers react within the step to the
velocity of the body, and linearly, so with $v$ and $v'$ the velocity before and
after the step

$$
F_h(v') = F_h(v) - r\,(v' - v), \qquad r = R - S_R > 0 ,
$$

where $R$ is the force of the markers on a fluid at rest for a body velocity of 1,
and $S_R$ the part of it that acts inside. $R$ and $S_R$ come from a second pass of
the forcing. The equation of motion is solved for $v'$ with this force, and the
markers then impose $v'$: $(v' - v)$ times the marker forces of the second pass
are added to those of the first. Body and fluid see the same force, with no
iteration.

**Why both parts are needed.** Up to version 0.5 the force was that at the old
velocity, and the fluid inside was taken as rigid, with the acceleration of the step
before, $F_h = F_{ibm}(v) + m_f a^{n-1}$ (after Uhlmann 2005; $m_f = \rho_f V_b$).
Light bodies were unstable for two reasons, which the response of the marker force to
a sudden velocity of the body shows (`F_ibm` for the 3000 steps after it, put into the
equation of motion):

- The marker force of the first step is $g_0 m_f$ per unit of velocity, with
  $g_0 \approx 17/D$ for a cylinder of $D$ cells (2.06, 1.39, 0.73 and 0.37 at
  $D$ = 8, 12, 24 and 48): the forced layer is a few cells thick at any $D$. With the
  force at the old velocity a small body then changes the sign of its acceleration in
  every step, with a growing size.
- The fluid inside does not follow at once: sound must cross the body first. A
  rigid mass $m_f$ gives it momentum that it does not have yet. For $m < m_f$ this is
  unstable with the force at the new velocity as well.

The momentum of the fluid inside alone, with the force at the old velocity, does not
help small bodies. With both parts the coupling is stable at $m^* = 0.5$ and 1 for
$D$ = 8 to 48 and $\tau$ = 0.505 to 1; at $m^* = 0.1$ it is not for $D \le 12$ and
$\tau = 0.505$, and at $D = 24$, $\tau = 0.52$ the sound inside (below) grows slowly. Without flow the old coupling also gave a wrong first swing: a body
released with $v_0$ in fluid at rest moved as if it had the momentum
$(m - m_f)\,v_0$.

**Time integration.** Newmark's average-acceleration method
($\beta = 1/4$, $\gamma = 1/2$; Newmark 1959). For a linear spring this is the
trapezoidal rule:

$$
m\,(v^{n+1} - v^n) = \Delta t\left[F_h(v^{n+1}) - c\,\frac{v^n + v^{n+1}}{2} - k\,\frac{x^n + x^{n+1}}{2}\right],
\qquad
x^{n+1} = x^n + \Delta t\,\frac{v^n + v^{n+1}}{2},
$$

solved for $v^{n+1}$ in closed form,

$$
v^{n+1} = \frac{(m - h + r\Delta t)\,v^n + \Delta t\,(F_h(v^n) - k x^n)}{m + h + r\Delta t}, \qquad h = \tfrac12 c\,\Delta t + \tfrac14 k\,\Delta t^2 .
$$

Without fluid it is second order, unconditionally stable and adds no numerical damping
(a free undamped spring keeps its amplitude exactly); the period is too
long by $(\omega\Delta t)^2/12$ (for $\omega\Delta t \ll 1$). With
$f_n \sim U/(5D)$ and $D \ge 20$ cells, $\omega\Delta t < 10^{-2}$, so the
integrator error is below $10^{-5}$ and the fluid dominates.

**A body that the flow turns** (2D, `inertia`, `torsion`). The angle $\theta$ is one more free axis,

$$
I\,\ddot\theta + c_t\,\dot\theta + k_t\,\theta = T_h, \qquad c_t = 2\zeta\sqrt{k_t I},
$$

with the torque about the centre $\mathbf c$ of the body from the same sums, the moments of
$F_{ibm}$, $S$ and $J$. The terms $\chi^n (j + F)$ and $\chi^{n-1} j^*$ of $J$ take their moments about
one point, the centre of step $n$, so $S + J$ is the change of the angular momentum of the
fluid inside about a fixed point. With $q = (v, \omega)$ the number $r$ becomes a matrix,
$F_h(q') = F_h(q) - A\,(q' - q)$: the forces and the torque for a velocity of 1 and for an angular
velocity of 1 (one more pass of the forcing). The equations of all free axes are solved
together for $q'$. For a shape with a centre of symmetry the entries that join shift and turn are small.

Checks (`test_body_turns.py`). A cylinder ($R = 8$, $\tau = 0.52$) released with a spin
in fluid at rest keeps $I\omega$ plus the angular momentum of the fluid outside to 0.6 % after 2000 steps and 0.1 % after
4000, for $I$ of 0.1, 0.5, 1 and 10 times that of the fluid it displaces; early on the sum is up to 5 % too large, because
it takes the fluid inside as rigid, which lags while the body slows down. An ellipse with half axes $a$ and $a/2$, held at its
centre in shear flow $u = Gy$, turns by half a turn in $\pi (r + 1/r)/G$, $r = 2$, without inertia (Jeffery 1922, whose equation for a
spheroid holds for an elliptic cylinder too). At a Reynolds number $Ga^2/\nu$ of 0.1, in a box 16 $a$ wide and high,
the half turn takes 5.4 % longer than that with $a = 8$ cells and 2.8 % longer with $a = 16$ ($\tau = 1$): the body acts a little larger than
its markers, as every body of this method, and the error halves with the cells. A box of 24 $a$ (5.8 %) and a Reynolds number of 0.02 (4.5 %)
change little at $a = 8$. $\omega$ stays within 0.03 $G$ and 0.017 $G$ of Jeffery's equation.

**A free body** (`density`). With the density ratio $s = \rho_b/\rho$, the volume $V$ and the moment of inertia
$\mathbf I$ about the centre of mass (from the polygon or the triangles, density the same everywhere)

$$
s\rho V\,\dot{\mathbf v} = \mathbf F_h + (s - 1)\rho V\,\mathbf g, \qquad
\frac{d}{dt}(\mathbf I\,\boldsymbol\omega) = \mathbf T_h .
$$

The pressure of the solver holds no hydrostatic part, so $\mathbf F_h$ has no lift and the weight is that less the
weight of the displaced fluid. In 3D $\mathbf I = \mathbf Q\,\mathbf I_0\,\mathbf Q^T$ turns with the rotation
$\mathbf Q$ of the body; $\mathbf I^{n+1}$ and $\boldsymbol\omega^{n+1}$ are found by four repetitions, which keeps
$\mathbf I\boldsymbol\omega$ without a torque. The run stops when the delta function of a marker reaches a boundary cell or a
marker comes within 3 cells of the marker of another body: no contact model.

Checks (`test_free_bodies.py`): in a periodic box the body and the fluid outside keep $(s-1)\rho V\mathbf g\,t$ to 0.2 % along $\mathbf g$ (cylinder,
$s$ of 0.5 and 2). A brick $10^6$ times heavier than the fluid that tumbles about its middle axis follows Euler's equations, the rotation to
0.002 after 12 rad. A sphere of 15 mm and 1120 kg/m³ that starts 120 mm above the bottom of a closed box of
100 × 100 × 160 mm (ten Cate et al. 2002), largest speed in m/s:

| Fluid | measured, end speed | measured, largest | 9 cells per diameter | 12 cells | 18 cells |
|---|---|---|---|---|---|
| 970 kg/m³, 0.373 Pa s, Re 1.4 | 0.038 | 0.036 | 0.0332 | 0.0339 | 0.0344 |
| 960 kg/m³, 0.058 Pa s, Re 30 | 0.128 | 0.120 | 0.1146 | 0.1171 | 0.1197 |

The measured values are those of Table 1 of arXiv:2601.19804, which cites the paper: $u_t$, and $u_t$ times its $u_{max}/u_t$ (0.95 and
0.94). The speed rises with the cells, about in first order: a coarse body acts larger than it is.

**Sound inside the body.** The fluid inside can slosh: sound runs to and fro in it, with
a period of about $2\pi R / (1.84\,c_s)$ for a cylinder of radius $R$ (71 steps at
$R = 12$). Through the smooth edge of $\chi$ the body feels a little of it, and a light body
answers: such an oscillation grew by $2\cdot10^{-4}$ per step at $m^* = 0.5$, $D = 24$,
$\tau = 0.52$ until the run was useless after 15 000 steps. So a spring-mounted body also has
markers inside it (`add_inner_markers()`), one per $2^d$ cells in the middle of the body (about a
quarter of its size away from the surface), with the small weight 0.0125 per cell. They hold the
fluid there to the body. Their force is in
$F_{ibm}$ and with the other sign in $S$, so it is not part of $F_h$.
The damping is weak. After a release at $m^* = 0.5$ the oscillation decays for $\tau = 0.52$, but at
$\tau = 0.505$ it stays at 10 to 20 % of the release velocity (runs of 10 000 to 18 000 steps, $D$ = 8 to 24).

**One time step** (`spring_coupling()` in `spring_coupling.hpp`, at the end of the
forcing, before stream–collide):

1. sum $F_{ibm}$, $S$ and $J$ for the velocity $v^n$ (`IbmBodyForce`, `IbmInnerSum`);
2. a second pass of the forcing for the velocity 1 in a fluid at rest, which gives $R$
   and $S_R$ (one more for a body that turns);
3. advance $x, v$ (`SpringBody::step()` in `spring.hpp`; host code that
   does not know the grid);
4. add $(v^{n+1} - v^n)$ (and $\omega^{n+1} - \omega^n$) times the forces of the second pass to the markers and the
   force field;
5. after stream–collide, move the markers rigidly by $x^{n+1} - x^n$.

The second pass and the sums run only when there is a spring-mounted body.
`boundary_force()` and `body_history()` report $F_h$.

**Validation.** `tests/test_ibm.cpp` (5) checks the integrator alone against
the exact damped oscillator: frequency, logarithmic decrement, energy and
second order. Test 6 releases a cylinder ($D = 24$, $m^* = 2$) in fluid at
rest inside a circular wall of radius $R_2 = 5R_1$ and measures the added
mass from the period, $C_A = ((T/T_n)^2 - 1)\,m^*$: 1.754. The exact linear flow between
the two cylinders, with the same start and the period taken in the same way, gives 1.669.
The usual estimate is potential flow in the annulus, $(R_2^2 + R_1^2)/(R_2^2 - R_1^2)$,
plus the Stokes–Wang viscous term $4/\sqrt{\pi\beta}$ (Wang 1968), $\beta = D^2/(\nu T)$:
1.576. It is only rough here, because that term is for an unbounded fluid and
$\beta \gg 1$, and $\beta \approx 20$. The vortex-induced vibration sweep is in the
[validation table](resources/validation.md).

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

![Blocks of two levels and the halo of a block](algorithms/figures/refinement_blocks.svg)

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

```{image} pictures/level_steps.png
:alt: Three levels over one time step of level 0: one step of level 0, two of level 1 and four of level 2, numbered in the order in which they are done
:width: 100%
:target: _images/level_steps.png
```

*The calls of `step_level` for three levels, in their order. Click the picture to enlarge it.*

### 14.5 What is exchanged: moments, not populations

Populations cannot simply be copied between levels, because their
non-equilibrium part depends on τ and Δx. LattiFlow therefore exchanges
**moments** and rebuilds the populations on the receiving level.

```{image} pictures/level_edge.png
:alt: Two rows of three steps: from coarse to fine cells (moments, interpolate, build populations) and from fine to coarse cells (moments, average, build populations), each with a sketch of the halo cells
:width: 100%
:target: _images/level_edge.png
```

*The two directions at a glance, for BGK without a force; with a force the stress is converted as under
**Rescaling** below. Click the picture to enlarge it.*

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
f_i^* = f_i^{eq}(\rho, \mathbf{u}) + w_i\left[(1-\omega_t)\tfrac92\left(Q_i\!:\!\Pi^{neq,t} + \sigma H^{(3)}_i\right) - (1-\omega_t)\tfrac32\,\mathbf{c}_i\cdot\mathbf{F}_t\right] + \left(1-\tfrac{\omega_t}{2}\right) w_i\left[3(\mathbf{c}_i - \mathbf{u})\cdot\mathbf{F}_t + 9(\mathbf{c}_i\cdot\mathbf{u})(\mathbf{c}_i\cdot\mathbf{F}_t)\right],
$$

with $Q_{i,ab} = c_{ia}c_{ib} - c_s^2\delta_{ab}$, $\omega_t$ and $\mathbf{F}_t$
of the target level, and $H^{(3)}_i$ the third-order Hermite term built from
the $a_{abb}$ (for D3Q19, whose third-order Hermite polynomials are not all
independent, pairs are combined as $3(a_1+a_2)(h_1+h_2) + (a_1-a_2)(h_1-h_2)$).

**Rescaling.** The part of the non-equilibrium that comes from velocity
gradients is proportional to $\tau\,\Delta x$ (Dupuis & Chopard 2003). A force
adds $-\tfrac12(\mathbf u\mathbf F + \mathbf F\mathbf u)$ to the stress
whatever τ is, so `rescale_stress()` converts

$$
\Pi^{neq,t} = \sigma\left[\Pi^{neq} + \tfrac12(\mathbf u\mathbf F_s + \mathbf F_s\mathbf u)\right] - \tfrac12(\mathbf u\mathbf F_t + \mathbf F_t\mathbf u) ;
$$

the third-order part is multiplied by σ, with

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

**Other collisions (TRT, MRT, Smagorinsky).** Every level runs the same
`CollisionModel` as the regular solver (§4.1) with its own $\tau_L$:

- **TRT / MRT:** Λ is the same on every level, so $\tau_{-,L} = ½ + Λ/(\tau_L - ½)$
  and the wall position does not depend on the level. With
  $s = \tau_L - ½$ it is at most $s(\tfrac1{10} + 20 s)$, which changes the default
  3/16 for $\tau_L < 0.6$: a larger $\tau_-$ makes shear flow through an
  interface unstable ([level coupling](algorithms/level_coupling.md)). At an interface the
  even (stress) and odd (third-order) non-equilibrium parts are rescaled
  separately, with $\sigma_+$ (from $\tau_+$, as above) and
  $\sigma_- = \tau_{-,t}\Delta x_t/(\tau_{-,s}\Delta x_s)$; `to_coarse()` does
  the same. The rebuilt pre-collision populations
  $f_i = f_i^{eq} + w_i[\tfrac92(Q_i\!:\!\Pi^{neq,t} + \sigma_- H^{(3)}_i) - \tfrac32\mathbf c_i\cdot\mathbf F_t]$
  ($\Pi^{neq,t}$ as above with $\sigma_+$)
  are then collided by the target level's model (`rebuild_model()`); with
  BGK and $\sigma_+ = \sigma_- = \sigma$ this is exactly `rebuild()`.
  MRT's fixed-rate moments (energy, …) are relaxed at their rates but not
  rescaled between levels.
- **HRR:** the stress $a_1$ is rescaled with $\sigma$ like BGK's
  $\Pi^{neq}$, and the third-order part of the record is dropped, because HRR
  rebuilds that part from the stress (`rebuild_hrr()`). The strain rate next
  to an interface takes the neighbour velocity from the halo cell.
- **Smagorinsky:** the filter width is each level's own cell size, as in
  most refined LBM-LES (e.g. Touil, Ricot & Lévêque 2014, J. Comput. Phys.
  256): the formula of §4.1 is applied in each level's lattice units. In
  physical units the eddy viscosity $(C_s\Delta x_L)^2|S|$ is 4× smaller per
  level. At an interface τ is local: $\tau_s$ follows from the record's
  $|\Pi^{neq}|$ with the closed form of §4.1, and since the eddy viscosity in
  level units scales like $\Delta t$, $\tau_t = \tau_{0,t} + r(\tau_s - \tau_{0,s})$,
  $r = \Delta x_t/\Delta x_s$; $\sigma_\pm$ use these local τ. Without a force
  the target's collision recomputes exactly this $\tau_t$ from the rebuilt stress. (The
  force term $(\mathbf u\mathbf F + \mathbf F\mathbf u)/2$ of the interior
  estimate of $\Pi$ is left out at the interface.) A scalar with an eddy diffusivity (§7) has a local $\tau_s$ on
  each side too; its diffusivity jumps at the interface, and the flux is made the same on both sides
  ([level coupling](algorithms/level_coupling.md#scalars-with-an-eddy-diffusivity)).
- The default (BGK, $C_s = 0$) runs the unchanged code (`BgkOnly`,
  `rebuild()`): bit-identical to before.

### 14.6 Outputs on refined grids

- `density()`, `velocity()`, `scalar()` on a chosen level $M$: cells of finer
  levels are averaged, coarser cells repeated.
- `level_values()` / `level_box()`: raw data of one level on its bounding box
  (used by the VTK writer).
- `total_mass()` $= \sum_L 2^{-dL}\sum_{\text{fluid cells}}\sum_i f_i$ (cell volume weights).
- `device_populations/density/velocity/scalar(level)`: zero-copy views of one
  level, blocks as the leading axis (a level is not one rectangular array).
- `probe(cells, level)`: the value of the leaf cell containing each cell
  centre, so on the finest level it equals `density()` etc.
- MLUPS counts $2^L$ updates per level-$L$ cell per level-0 step.

Measured cost: on a GPU a refined run of version 0.4.0 reaches 62–71 % of the regular solver's
speed per cell update in 2D and 41–62 % in 3D (NVIDIA A30,
[performance](resources/performance-details.md)): more kernel launches and the interface
work. Later versions store the blocks in another way and are faster.

**Code:** `include/lattiflow/detail/`: `refined_layout.hpp` (`make_leaves`,
`make_tables`), `refined_step.hpp` (`BlockStreamCollide`),
`refined_moments.hpp` (`StoreMoments`), `level_coupling.hpp` (`HaloFill`,
`rebuild`, `to_coarse`), `refined_setup.hpp` (`create_levels`), `refined_impl.hpp` (`step_level`);
see [algorithms/refinement.md](algorithms/refinement.md). API in
`include/lattiflow/refined.hpp`.

### 14.7 Immersed bodies on refined grids

IBM bodies (§13, prescribed or spring-mounted motion) can be added to a `RefinedSolver` with
`add_geometry()` (2D polygons, 3D meshes). Tutorial with every formula and the
validation: [refined-ibm-guide.md](refined-ibm-guide.md).

- **One body, one level.** A body lives on the level of the leaf block that
  contains its centre; its markers are made at that level's resolution
  (spacing 0.7 and retraction 0.5 in that level's cells). Every block within
  3 cells of the body's bounding box (delta support 2 + 1) must belong to that
  level, so no marker touches an interface; this is checked at placement
  (`ValueError` / `std::invalid_argument`) and before every substep
  (`RuntimeError` when a moving body leaves its region).
  `Refinement::near {id, level}` with the body's id refines the blocks within
  $R_0 + 4\cdot 2^{-L} + \tfrac12$ level-0 cells of its centre.
- **Time stepping.** The multi-direct forcing of §13 runs inside
  `step_level(L)` after the halo fill and before stream-collide, the markers
  move after it: $2^L$ times per level-0 step, in level-$L$ units
  ($\Omega_L = 2^{-L}\Omega_0$; velocities are the same on every level).
  Only the field access changes: a block lookup replaces the dense array.
- **Units.** The API uses level-0 units. Force
  $\mathbf F_0 = 2^{-L(d-1)}\mathbf F_L$, torque $\mathbf T_0 = 2^{-Ld}\mathbf T_L$,
  averaged over the $2^L$ substeps of the last level-0 step, including the
  internal-mass term $2^{-L(d-1)}V_{b,L}\Delta\mathbf V$
  ($V_{b,L}$: number of level-$L$ cells inside the body, as `Solver`).
- **Spring-mounted bodies** (§13.1): the equation of motion is advanced with
  the step of level $L$, with $m_L = 2^{dL}m$, $k_L = 2^{(d-2)L}k$ and the same
  damping ratio. `body_history()` has one record per level-0 step.
- **Validation.** Without refinement the refined solver reproduces `Solver`
  to round-off; a cylinder at Re 100 and an oscillating cylinder on level 1
  agree with the uniform fine grid (numbers in the guide, §5).
- **Not supported:** the staircase method in `add_geometry()` (put such a
  body in the `build()` geometry), bodies across an interface, MPI. A body at
  rest can also be an interpolated bounce-back wall
  (`WallMethod::Interpolated`, added before `build()`).

**Code:** `include/lattiflow/detail/refined/refined_ibm.hpp` (`RefinedIbm`,
`BlockLocator`, `BlockIbmMoments`, `IbmAccumulate`), hooks in
`refined_impl.hpp` (`step_level`), `refined_bodies.hpp` (`ibm_forcing`) and `refined_step.hpp`
(`RefinedIbmField`); see [algorithms/refined_ibm.md](algorithms/refined_ibm.md).

## 15. Output: VTK files

LattiFlow writes VTK XML files that ParaView and VisIt open directly.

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
- **MPI** (optional build): slabs along x with one ghost plane per side, results bit-identical to one device; see [mpi-guide.md](mpi-guide.md) and [algorithms/mpi.md](algorithms/mpi.md).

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

```{image} pictures/newton_step.png
:alt: A plane of states. A run of T steps from the state x ends at another point, and the gap between them is b. Small changes of x, each with its own run, show how the gap changes. The step goes to a new x closer to the steady state and is not longer than the radius r
:width: 100%
:target: _images/newton_step.png
```

*One Newton step in the space of states: the residual, the Krylov vectors, and the step inside the trust
region. Click the picture to enlarge it.*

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
at fixed $p$. For travelling waves and (relative) periodic orbits the searched
period $T$ and shift $a$ are predicted along the same secant and add
$(\Delta T/T)^2 + (\Delta a/\max(|a|, 1))^2$ to $\Delta s^2$, as in DECS; a
symmetry constraint is passed to every Newton solve, and the stability of each
point can be computed on the way.

**GPU.** For large states the Krylov basis ($k+1$ vectors) is the main memory
cost: with CuPy it is held on the GPU and the Gram–Schmidt products run there;
otherwise numpy on the host.

**Code:** `python/lattiflow/ecs.py` (`FlowMap`, `newton`, `stability`,
`continuation`, `parity`).

Guide with derivations, runnable checks and pitfalls: [ecs-guide.md](ecs-guide.md).

## 18. Two-phase flow (conservative phase field)

Two immiscible, incompressible fluids, light (L) and heavy (H), on the
regular `Solver` (`add_phase_field()`). An order parameter $\phi$ is 0 in the
light and 1 in the heavy fluid and changes smoothly across an interface of
width $W$ (a few cells). The model follows Fakhari, Mitchell, Leonardi &
Bolster (2017), whose interface equation is the conservative Allen–Cahn
equation of the lattice Boltzmann form of Geier, Fakhari & Lee (2015)
("model A" in the comparison of Begmohammadi et al. 2020); the equations below
were checked against Begmohammadi et al. (2020, §II A) and the summary of
"Fakhari2017" in Li et al. (2025, eqs. 18–21). The velocity-based
idea (pressure instead of density as the zeroth moment) is shared with
Liang et al. (2018), who use a conservative form of the momentum equation
and extra time-derivative terms; LattiFlow uses the Fakhari et al. (2017)
form. Derivations, parameter choice and runnable checks:
[multiphase-guide.md](multiphase-guide.md).

```{image} pictures/phase_interface.png
:alt: Left, a heavy drop on a grid of cells with a blurred edge. Right, the phase field along a cut through the edge: it rises from 0 in the light fluid to 1 in the heavy fluid, and from 0.12 to 0.88 over the width W of 4 cells
:width: 100%
:target: _images/phase_interface.png
```

*The layer between the two fluids on the grid, and $\phi$ along a cut through it. Click the picture to enlarge
it.*

**Interface (conservative Allen–Cahn).**

$$
\partial_t\phi + \nabla\cdot(\phi\mathbf u) = \nabla\cdot\left[M\left(\nabla\phi - \frac{4\phi(1-\phi)}{W}\,\mathbf n\right)\right],\qquad \mathbf n = \frac{\nabla\phi}{|\nabla\phi|}.
$$

The counter term keeps the profile $\phi = ½ + ½\tanh(2d/W)$ ($d$: signed
distance to the interface) against diffusion, and the equation conserves
$\int\phi$ exactly.

```{image} pictures/interface_balance.png
:alt: Three plots of the phase across the interface, from 0 to 1. With diffusion alone the layer gets wider. With the second flux alone it becomes a sharp step. With both it stays as it was, with the width W
:width: 100%
:target: _images/interface_balance.png
```

*Solutions of this equation in one dimension, without a flow: the start (dashed), and the layer after 0.05 and
0.25 of the time $W^2/M$. Click the picture to enlarge it.*

Lattice Boltzmann form, on the flow lattice (D2Q9, D3Q19, D3Q27):

$$
h_i^* = h_i - \omega_\phi(h_i - h_i^{eq}) + \left(1 - \tfrac{\omega_\phi}{2}\right)R_i,\qquad
h_i^{eq} = \phi\,\Gamma_i(\mathbf u),\qquad
R_i = w_i\,\mathbf c_i\cdot\mathbf n\,\frac{4\phi(1-\phi)}{W},
$$

with $\Gamma_i(\mathbf u) = w_i[1 + 3\mathbf c_i\cdot\mathbf u + 4.5(\mathbf c_i\cdot\mathbf u)^2 - 1.5u^2]$,
$\phi = \sum_i h_i$ and the mobility $M = c_s^2(1/\omega_\phi - ½)$.

**Hydrodynamics (velocity-based).** Incompressible Navier–Stokes with
variable density and viscosity,

$$
\rho(\partial_t\mathbf u + \mathbf u\cdot\nabla\mathbf u) = -\nabla p + \nabla\cdot[\mu(\nabla\mathbf u + \nabla\mathbf u^T)] + \mathbf F_s + \mathbf F_b,\qquad \nabla\cdot\mathbf u = 0,
$$

solved for $g_i$ whose zeroth moment is the normalised pressure
$p^* = p/(\rho c_s^2)$ instead of the density:

$$
g_i^* = g_i - \omega(g_i - g_i^{eq}) + \left(1 - \tfrac{\omega}{2}\right)F_i,\qquad
g_i^{eq} = p^* w_i + \Gamma_i(\mathbf u) - w_i,\qquad
F_i = w_i\frac{\mathbf c_i\cdot\mathbf F}{\rho_m c_s^2},
$$

$$
p^* = \sum_i g_i,\qquad \mathbf u = \sum_i \mathbf c_i g_i + \frac{\mathbf F}{2\rho_m},\qquad p = p^*\rho c_s^2 .
$$

Because the density never enters the populations, the populations stay
$O(1)$ in both fluids, which is what keeps the scheme stable at large
density ratios. The total force is

$$
\mathbf F = \underbrace{\mu_\phi\nabla\phi}_{\text{surface tension}} + \underbrace{\rho_m\mathbf g + \mathbf F_b}_{\text{gravity, body force}}
\underbrace{- p^* c_s^2\nabla\rho}_{\text{pressure}} + \underbrace{\nu(\nabla\mathbf u + \nabla\mathbf u^T)\cdot\nabla\rho}_{\text{viscous}},
$$

$$
\mu_\phi = 4\beta\phi(\phi-1)(\phi-½) - \kappa\nabla^2\phi,\qquad \beta = \frac{12\sigma'}{W},\quad \kappa = \frac{3\sigma' W}{2},\quad
\sigma' = \frac{\sigma}{1 - 4/(3W^2) + 3/W^4}.
$$

In the continuous equations $\sigma' = \sigma$. On the grid an interface of $W$ cells carries only the
part in the denominator (0.928 at $W = 4$), so the code divides $\sigma$ by it
([multiphase guide §6.2](multiphase-guide.md#62-a-drop-at-rest-the-laplace-law-and-spurious-currents)).

The pressure and viscous terms convert the velocity-based equation (whose
pressure and stress terms come out divided by $\rho$) into the momentum
equation above. The viscous force uses the local non-equilibrium stress
instead of finite differences of $\mathbf u$ ("improved locality"):
$\nu(\nabla\mathbf u + \nabla\mathbf u^T) = -3\nu\omega\,\Pi$,
$\Pi = \sum_i\mathbf c_i\mathbf c_i(g_i - g_i^{eq})$. Since $\mathbf F$ depends on
$\mathbf u$ through $\Pi$, the code first forms $\mathbf u$ without the viscous
force, evaluates $\Pi$ with it and then adds $\mathbf F_\mu/(2\rho_m)$.

**The density that divides the force.** $\rho_m = \rho(\phi + \nabla^2\phi/4)$, with
the discrete $\nabla^2$ below, is the mean density of the cell and its neighbours:
$[\rho(x-1) + 2\rho(x) + \rho(x+1)]/4$ along a line, and $\rho$ away from the interface.
With it the discrete pressure terms balance across a flat interface. At rest,
two neighbouring cells are in balance if, for every relaxation rate,

$$
p^*(x+1)\,\frac{\rho(x+1) + \rho(x+2)}{\rho_m(x+1)} = p^*(x)\,\frac{\rho(x-1) + \rho(x)}{\rho_m(x)} .
$$

Multiplied over the interface, this gives the same $p = p^*\rho c_s^2$ on both
sides. With the density $\rho$ of the cell in place of $\rho_m$, as in versions 0.2.0
to 0.3.2, a uniform pressure changed across the interface: with $W = 4$ the heavy
fluid kept 92 % of the pressure of the light one at a density ratio of 10, 60 % at
100 and 30 % at 1000, and the light fluid pushed the heavy one too weakly.

**Properties.** Density and dynamic viscosity are linear in $\phi$ clipped
to $\bar\phi \in [0, 1]$: $\rho = \rho_L + \bar\phi(\rho_H - \rho_L)$,
$\mu = \mu_L + \bar\phi(\mu_H - \mu_L)$ (eq. 17b of Li et al. 2025),
$\nu = \mu/\rho$, $\omega = 1/(3\nu + ½)$ local. (Linear $\nu$ instead
would give $\mu$ up to $\approx\rho_H\nu_L/4$ inside the interface: in the
rising-bubble benchmark with $\nu_L = 10\nu_H$ an over-viscous shell that
halved the rise velocity.) TRT / MRT
(`Config::collision`) apply to $g$ with the same local $\omega$ as the
shear rate; $h$ always uses BGK.

**Gradients.** Isotropic central differences on the flow stencil:
$\nabla\phi = c_s^{-2}\sum_i w_i\mathbf c_i\phi(\mathbf x + \mathbf c_i)$,
$\nabla^2\phi = 2c_s^{-2}\sum_i w_i[\phi(\mathbf x + \mathbf c_i) - \phi(\mathbf x)]$,
$\nabla\rho = (\rho_H - \rho_L)\nabla\phi$. A wall neighbour counts with the
value behind the wall (below). $\phi$ is the
only non-local quantity; one extra kernel computes it per step before the
fused stream–collide kernel ([algorithms/phase_step.md](algorithms/phase_step.md)).

```{image} pictures/phase_order.png
:alt: Three steps on the same cells above a wall. PhaseSum: the phase of every fluid cell is the sum of its populations h after streaming. wall_phase: the phase behind the wall from the contact angle, only for cells beside a wall. PhaseStreamCollide: the gradients of the phase from the eight neighbours, surface tension, and the collision of g and h
:width: 100%
:target: _images/phase_order.png
```

*The kernels of one step. The one in the middle runs only if there are walls. Click the picture to enlarge it.*

**Walls.** Half-way bounce-back: $g_i = g^*_{\bar i} + 6w_i\mathbf c_i\cdot\mathbf u_w$,
$h_i = h^*_{\bar i}$ (no flux of $\phi$).

**Contact angle** $\theta_c$ of a wall, measured in the heavy fluid. With the normal $\mathbf e$ into the
fluid, $\mathbf e\cdot\nabla\phi = -(4/W)\cos\theta_c\,\phi(1-\phi)$ at the wall
(Fakhari & Bolster 2017; Liang et al. 2019). So $\ln(\phi/(1-\phi))$ rises by $k = 4\cos\theta_c/W$ from the fluid
cell to the wall cell, and the value behind the wall is $\phi/(\phi + (1-\phi)\,e^{-k})$: $\phi$ itself at 90°, the
default. A diagonal link starts from the fluid cell in front of the wall cell that it meets
([derivation](multiphase-guide.md#26-walls-the-contact-angle)).

**The interface by finite volumes** (`scheme="weno5"`). The same equation without $h_i$: with
$\mathbf s = 4\phi(1-\phi)\,\mathbf n/W$,

$$
\phi^{t+1} = \phi - \sum_{\text{faces}} (\mathbf u\cdot\mathbf e_f)\,\phi_f + \sum_i 6 w_i M J_i , \qquad
J_i = \phi(\mathbf x + \mathbf c_i) - \phi - ½\,\mathbf c_i\cdot\bigl(\mathbf s + \mathbf s(\mathbf x + \mathbf c_i)\bigr),
$$

where $\phi_f$ is the WENO-5 value at the face minus $½\,\mathbf u\cdot\mathbf s$, which makes the step
second order in time. $\sum\phi$ stays to round-off
([details](multiphase-guide.md#27-the-same-equation-by-finite-volumes)).

**Parameters in practice.** $W = 4$–5, $M \approx 0.01$–$0.05$ (or set from a
Péclet number $UL/M$), $\nu \ge 0.005$ in both fluids, velocities well below
$0.1$.

**Gravity and the pressure level.** A constant added to $p$ changes nothing in
the equations, and nothing across a flat interface either: two layers at rest
under gravity keep the pressure of their weight to 2·10⁻⁴ at density ratios of 10,
100 and 1000, with $p = 0$ at the interface or at the bottom. At a curved
interface a small part of the constant is left: at a density ratio of 1000 the pressure
jump of a bubble changes by 8 % of it and that of a drop by 4 %, at 10 both by 1 %
($R = 16$, $W = 4$). A light region that moves through a pressure gradient also sees
$\partial_t p^* = -\nabla\cdot\mathbf u \ne 0$. Two rules follow:

- start from the pressure of the fluids at rest (`set_phase(phi, pressure)`);
  from $p = 0$ the column sloshes in sound waves that the fluids hardly damp;
- keep $p$ small at the interface.

A direction along gravity that is periodic has no wall to carry the weight:
take it out with the body force $-\rho_{ref}\mathbf g$ (`set_body_force`), so
that gravity acts as $(\rho - \rho_{ref})\mathbf g$.

**Start pressure of `Simulation`.** `Simulation.set_phase` solves

$$
\nabla\cdot\Bigl(\frac{1}{\rho}\nabla p\Bigr) = \nabla\cdot\Bigl(\frac{\rho\mathbf g + \mu_\phi\nabla\phi}{\rho}\Bigr)
$$

with no flow through walls: with this $p$ the first acceleration of the fluid
at rest has no divergence and sets off hardly any sound. It is the pressure
that an incompressible fluid takes at once, with the jump of the surface
tension in it. The constant is chosen such that $p$ is zero on average at the
interface (weight $\phi(1-\phi)$). In case 2 of the rising-bubble benchmark below
(density ratio 1000, 64 cells) the waves in the rise velocity are 8 times weaker than
from the hydrostatic pressure of each column of cells, and the first
peak of that velocity comes out right (0.251, reference 0.250 to 0.252)
instead of 0.29.

**On a refined grid** the finest level holds the interface and can follow it.
Every block of a coarser level holds one fluid: it has no $h_i$, and $\rho$ and
$\nu$ are constant there. $W$ and $M$ count in cells and time steps of the finest
level ([algorithms/refined_phase.md](algorithms/refined_phase.md)).

**Validation** (`docs/multiphase/`, `python/tests/test_multiphase.py`):

| Case | Reference | Result |
|---|---|---|
| Static droplet, 128², $R$ = 12–32, $W = 4$, $\sigma = 10^{-3}$, $\nu = 0.1$ (`laplace.py`) | $\Delta p = \sigma/R$ | ratio 1: +1.1 … 0.0 %; ratios 10, 100 and 1000: +1.4 … +0.2 %, about $0.1\,(W/R)^2$ ([multiphase guide §6.2](multiphase-guide.md#62-a-drop-at-rest-the-laplace-law-and-spurious-currents)) |
| same, spurious currents | 0 | $\max\vert\mathbf u\vert$ = 1.8–2.1·10⁻⁶ (ratio 1), 5–9·10⁻⁹ (ratio 1000); $\int\phi$ conserved to 2·10⁻¹² |
| Drop at rest on a wall, as large as half a disc of $R$ = 24, $W = 4$ (`test_contact_angle.py`) | the angle that was given | within 1° from 45° to 150° at ratio 1 and from 60° to 150° at 1000; 30° gives 28.6° at both |
| Drop that oscillates, $R$ = 32 / 48 / 64, $W = 4$, ratio 1, $\nu = 0.01$; ratios 10 and 100, $R = 32$, $\nu = 0.02$ (`oscillation.py`) | exact linear theory of two viscous fluids ([multiphase guide §6.3](multiphase-guide.md#63-an-oscillating-drop-the-capillary-frequency)) | period +3.5 / +1.7 / +1.1 %; +1.4 % and +0.4 % |
| Layered Poiseuille, ratio 1, $\mu_A/\mu_B = 10$, $h$ = 32 / 64 (`poiseuille.py`) | sharp interface; diffuse-interface solution $\mu(y)u' = C - Gy$ | sharp: 7.6 % / 4.2 % (first order in $W/h$); diffuse: 0.10 % (TRT 0.08 %) |
| Layered Poiseuille, ratio 1000, $\mu_A/\mu_B = 1000$, $h$ = 32 / 64 | as above | sharp: 51 % / 29 %; diffuse: 2.1 % / 1.1 % (0.5 % at $W = 8$, $h = 64$); the heavy layer runs at 0.998 of the diffuse solution (0.73–0.76 in versions up to 0.3.2, which lost shear stress in the interface) |
| Layered Poiseuille, ratio 1000, $\nu_A/\nu_B = 0.1$ ($\mu_A/\mu_B = 100$), $h = 32$ | as above | sharp: 34 %; diffuse: 0.57 % |
| Rayleigh–Taylor, At = 0.5, Re = 3000, $a_0 = 0.01L$ (`rayleigh_taylor.py`) | linear theory for an interface of 4 cells (`rt_linear.py`); it is 5.1 % ($L = 128$) and 3.8 % ($L = 256$) below $n = \sqrt{\mathrm{At}\,gk + \nu^2k^4} - \nu k^2$ | growth rate 0.0 % ($L = 128$), +0.4 % ($L = 256$) |
| Rayleigh–Taylor, At = 0.5, $L = 128$, $a_0 = 0.1L$, Re = 256 / 3000 | terminal bubble velocity $\sqrt{2\mathrm{At}\,g/((1+\mathrm{At})3k)}$ (Goncharov 2002, as quoted by Bian et al. 2020) | at $t^*$ = 2, 3, 4: 1.02, 0.97, 0.99 / 1.00, 0.99, 1.08 times |
| Rising bubble, Hysing et al. (2009) case 1 (ratio 10, Re 35, Eo 10), $D$ = 64 / 128 / 256 cells ([`examples/rising_bubble.py`](examples/rising_bubble.md)) | $V_{c,max}$ = 0.2419 ± 0.0002 at $t$ = 0.921–0.932, $y_c(3)$ = 1.081 ± 0.001 | 0.2397 at 0.907, 1.0727 / 0.2402 at 0.907, 1.0767 / 0.2405 at 0.921, 1.0788 |
| Rising bubble, Hysing case 2 (ratio 1000, $\nu_L = 10\nu_H$, Eo 125), the same grids | first peak of $V_c$ 0.250–0.252 at 0.73, second 0.239–0.244 at 1.98–2.07, $y_c(3)$ = 1.125–1.138 | 0.2515 at 0.707, 0.2203, 1.1026 / 0.2508 at 0.721, 0.2264, 1.1141 / 0.2496 at 0.743, 0.2301, 1.1237 |
| Rising bubble, ratio 1000, periodic, $D = 100$, Bo 32.2 (case A1 of Begmohammadi et al. 2020; `bubble1000.py`) | stability | stable over 37 750 steps; centroid speed and mean bubble velocity agree to 5 %; bubble area kept to 0.5 % |
| Rayleigh–Taylor at At = 0.9 / 0.98 / 0.998 (ratio 19 / 99 / 999), $L = 128$, Re = 256, to $t^* = 5$ | stability | BGK and MRT run to the end at ratio 19 and 99, on after the spike has reached the bottom at $t^*$ = 2.95 / 2.45; at 999 MRT runs to $t^* = 4.95$ and BGK blows up at 2.3, when the spike comes to the bottom at 0.07 cells per step |

**Code:** `include/lattiflow/detail/cell/phase_field.hpp` (one cell),
`cell/phase_volumes.hpp` (the step of $\phi$ by finite volumes),
`phase_step.hpp` (kernels of the regular solver).

## 19. Post-processing

Derived quantities are computed on the device from the solver's fields; they
only read the state, so the time step is unchanged. File by file:
[algorithms/derivatives.md](algorithms/derivatives.md) (operators, vortex
criteria), [algorithms/reductions.md](algorithms/reductions.md) (integrals,
Nusselt numbers, time averages), [algorithms/statistics.md](algorithms/statistics.md)
(spectra, PDFs). Derivations, validations and pitfalls:
[post-guide.md](post-guide.md).

**Derivatives.** Second-order central differences in the fluid, periodic
wrap where the domain is periodic, second-order one-sided differences next
to non-fluid cells (first order where a single fluid cell remains between
walls). Non-fluid cells get 0. The velocity gradient
$G_{ij} = \partial u_i/\partial x_j$ gives $S = (G + G^T)/2$,
$W = (G - G^T)/2$, the dissipation $2\nu S{:}S$, $Q = (|W|^2 - |S|^2)/2$
(Hunt et al. 1988) and $\lambda_2$ (Jeong & Hussain 1995).

**Strain rate from the populations.** Chapman–Enskog gives
$\sum_i c_{i\alpha}c_{i\beta}(f_i - f_i^{eq} + F_i/2) = -2\rho c_s^2\tau S_{\alpha\beta}$
for the pre-collision populations (BGK and TRT; with MRT for the trace-free part,
since the trace relaxes at the rate of the bulk viscosity); the solver pulls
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

**On refined grids** `RefinedSolver` has `derived`, `reduce`, `nusselt` and
running averages on the uniform grid of one level; finer cells are averaged and
coarser ones interpolated onto it
([algorithms/refined_output.md](algorithms/refined_output.md)). Not available
there: the strain rate with `method="moments"` and averages of derived
quantities.

## 20. References

- Begmohammadi A., Haghani-Hassan-Abadi R., Fakhari A., Bolster D. (2020)
  Study of phase-field lattice Boltzmann models based on the conservative
  Allen-Cahn equation. *Phys. Rev. E* 102, 023305.
- Bian X., Aluie H., Zhao D., Zhang H., Livescu D. (2020) Revisiting the
  late-time growth of single-mode Rayleigh-Taylor instability and the role of
  vorticity. *Physica D*, doi 10.1016/j.physd.2019.132250 (eq. 1 quotes
  Goncharov's terminal bubble velocity, $C = 3$ in 2D).
- Bouzidi M., Firdaouss M., Lallemand P. (2001) Momentum transfer of a
  Boltzmann-lattice fluid with boundaries. *Phys. Fluids* 13, 3452.
- Breugem W.-P. (2012) A second-order accurate immersed boundary method for
  fully resolved simulations of particle-laden flows. *J. Comput. Phys.* 231, 4469.
- Coreixas C., Wissocq G., Puigt G., Boussuge J.-F., Sagaut P. (2017)
  Recursive regularization step for high-order lattice Boltzmann methods.
  *Phys. Rev. E* 96, 033306. doi:10.1103/PhysRevE.96.033306 (title, authors,
  DOI checked).
- Dupuis A., Chopard B. (2003) Theory and applications of an alternative
  lattice Boltzmann grid refinement algorithm. *Phys. Rev. E* 67, 066707.
- d'Humières D., Ginzburg I., Krafczyk M., Lallemand P., Luo L.-S. (2002)
  Multiple-relaxation-time lattice Boltzmann models in three dimensions.
  *Phil. Trans. R. Soc. Lond. A* 360, 437. (Title, year, DOI
  10.1098/rsta.2001.0955 checked; the relaxation rates quoted in §4.1 are
  from memory, unverified.)
- Fakhari A., Bolster D. (2017) Diffuse interface modeling of three-phase contact line
  dynamics on curved boundaries: A lattice Boltzmann model for large density and
  viscosity ratios. *J. Comput. Phys.* 334, 620–638. doi:10.1016/j.jcp.2017.01.025
- Fakhari A., Mitchell T., Leonardi C., Bolster D. (2017) Improved locality of
  the phase-field lattice-Boltzmann model for immiscible fluids at high
  density ratios. *Phys. Rev. E* 96, 053301.
- Geier M., Fakhari A., Lee T. (2015) Conservative phase-field lattice
  Boltzmann model for interface tracking equation. *Phys. Rev. E* 91, 063309.
- Ginzburg I., Verhaeghe F., d'Humières D. (2008) Two-relaxation-time
  lattice Boltzmann scheme: about parametrization, velocity, pressure and
  mixed boundary conditions. *Commun. Comput. Phys.* 3, 427. (Checked.)
- Guo Z., Zheng C., Shi B. (2002) Discrete lattice effects on the forcing term
  in the lattice Boltzmann method. *Phys. Rev. E* 65, 046308.
- Guo Z., Zhao T. S. (2002) Lattice Boltzmann model for incompressible flows
  through porous media. *Phys. Rev. E* 66, 036304.
- Goncharov V. N. (2002) Analytical model of nonlinear, single-mode, classical
  Rayleigh-Taylor instability at arbitrary Atwood numbers. *Phys. Rev. Lett.*
  88, 134502.
- He X., Chen S., Zhang R. (1999) A lattice Boltzmann scheme for incompressible
  multiphase flow and its application in simulation of Rayleigh-Taylor
  instability. *J. Comput. Phys.* 152, 642.
- Hysing S., Turek S., Kuzmin D., Parolini N., Burman E., Ganesan S., Tobiska L.
  (2009) Quantitative benchmark computations of two-dimensional bubble
  dynamics. *Int. J. Numer. Meth. Fluids* 60, 1259. (Reference values from
  its Tables V and XVI.)
- Hou S., Sterling J., Chen S., Doolen G. D. (1996) A lattice Boltzmann
  subgrid model for high Reynolds number flows. *Fields Inst. Commun.* 6, 151.
  (Title and DOI 10.1090/fic/006/12 checked; Crossref lists 1995.)
- Jacob J., Malaspinas O., Sagaut P. (2018) A new hybrid recursive
  regularised Bhatnagar–Gross–Krook collision model for lattice Boltzmann
  method-based large eddy simulation. *J. Turbulence* 19, 1051–1076.
  doi:10.1080/14685248.2018.1540879 (title, authors, year, DOI checked;
  volume and pages unverified).
- Jeffery G. B. (1922) The motion of ellipsoidal particles immersed in a viscous
  fluid. *Proc. R. Soc. Lond. A* 102, 161. (Title, year, DOI
  10.1098/rspa.1922.0078 checked; the equation of an elliptic cylinder from memory.)
- Krüger T. et al. (2017) *The Lattice Boltzmann Method: Principles and
  Practice.* Springer. (General reference for §1–§6.)
- Lallemand P., Luo L.-S. (2000) Theory of the lattice Boltzmann method:
  dispersion, dissipation, isotropy, Galilean invariance, and stability.
  *Phys. Rev. E* 61, 6546. (Title, year, DOI 10.1103/PhysRevE.61.6546
  checked; the rates s_e = 1.64, s_eps = 1.54 are from memory, unverified.)
- Ladd A. J. C. (1994) Numerical simulations of particulate suspensions via a
  discretized Boltzmann equation. *J. Fluid Mech.* 271, 285.
- Lou Q., Guo Z., Shi B. (2013) Evaluation of outflow boundary conditions for
  two-phase lattice Boltzmann equation. *Phys. Rev. E* 87, 063301. (Title,
  authors, year, DOI 10.1103/PhysRevE.87.063301 checked; the form of the
  convective condition in §6.1 is from memory of the paper, unverified.)
- Li X., Peng C., Zhang C. et al. (2025) Comparative study and critical assessment
  of phase-field lattice Boltzmann models for laminar and turbulent two-phase
  flow simulations. arXiv:2511.11360.
- Latt J., Chopard B. (2006) Lattice Boltzmann method with regularized
  pre-collision distribution functions. *Math. Comput. Simul.* 72, 165–168.
  doi:10.1016/j.matcom.2006.05.017 (title, authors, year, DOI checked;
  volume and pages unverified).
- Liang H., Liu H., Chai Z., Shi B. (2019) Lattice Boltzmann method for contact-line motion of
  binary fluids with high density ratio. *Phys. Rev. E* 99, 063306. doi:10.1103/PhysRevE.99.063306
- Liang H., Xu J., Chen J., Wang H., Chai Z., Shi B. (2018) Phase-field-based
  lattice Boltzmann modeling of large-density-ratio two-phase flows.
  *Phys. Rev. E* 97, 033309.
- Lehmann M. et al. (2022) Accuracy and performance of the lattice Boltzmann
  method with 64-bit, 32-bit, and customized 16-bit number formats.
  *Phys. Rev. E* 106, 015308.
- Malaspinas O. (2015) Increasing stability and accuracy of the lattice
  Boltzmann scheme: recursivity and regularization. arXiv:1505.06900
  (title, author, year checked).
- Mei R., Yu D., Shyy W., Luo L.-S. (2002) Force evaluation in the lattice
  Boltzmann method involving curved geometry. *Phys. Rev. E* 65, 041203.
- Newmark N. M. (1959) A method of computation for structural dynamics.
  *J. Eng. Mech. Div. ASCE* 85(EM3), 67–94. (Title, year, DOI
  10.1061/JMCEA3.0000098 checked.)
- Orlanski I. (1976) A simple boundary condition for unbounded hyperbolic
  flows. *J. Comput. Phys.* 21, 251. (Title, author, year, DOI checked;
  content from memory, unverified.)
- Peskin C. S. (2002) The immersed boundary method. *Acta Numerica* 11, 479.
- Poinsot T. J., Lele S. K. (1992) Boundary conditions for direct
  simulations of compressible viscous flows. *J. Comput. Phys.* 101, 104.
  (Title, authors, year, DOI checked; content from memory, unverified.)
- Rudy D. H., Strikwerda J. C. (1980) A nonreflecting outflow boundary
  condition for subsonic Navier–Stokes calculations. *J. Comput. Phys.* 36,
  55. (Title, authors, year, DOI checked; content from memory, unverified.)
- Saad Y., Schultz M. H. (1986) GMRES: a generalized minimal residual
  algorithm for solving nonsymmetric linear systems. *SIAM J. Sci. Stat.
  Comput.* 7, 856.
- Schäfer M., Turek S. (1996) Benchmark computations of laminar flow around a
  cylinder. *Notes Numer. Fluid Mech.* 52, 547.
- Silva G., Semiao V. (2012) First- and second-order forcing expansions in a
  lattice Boltzmann method reproducing isothermal hydrodynamics in artificial
  compressibility form. *J. Fluid Mech.* 698, 282–303. (Abstract read.)
- Skordos P. A. (1993) Initial and boundary conditions for the lattice
  Boltzmann method. *Phys. Rev. E* 48, 4823.
- Smagorinsky J. (1963) General circulation experiments with the primitive
  equations. *Mon. Weather Rev.* 91, 99. (Checked.)
- ten Cate A., Nieuwstad C. H., Derksen J. J., Van den Akker H. E. A. (2002) Particle
  imaging velocimetry experiments and lattice-Boltzmann simulations on a single sphere
  settling under gravity. *Phys. Fluids* 14, 4012. (DOI 10.1063/1.1512918; measured
  speeds read in Table 1 of arXiv:2601.19804.)
- Uhlmann M. (2005) An immersed boundary method with direct forcing for the
  simulation of particulate flows. *J. Comput. Phys.* 209, 448. (DOI
  10.1016/j.jcp.2005.03.017; eq. 13 and the density-ratio limits of §4 read
  in arXiv:1809.08170.)
- Viswanath D. (2007) Recurrent motions within plane Couette turbulence.
  *J. Fluid Mech.* 580, 339.
- Wang C.-Y. (1968) On high-frequency oscillatory viscous flows. *J. Fluid
  Mech.* 32, 55. (Title, year, DOI 10.1017/S0022112068000583 checked; the
  added-mass term $4/\sqrt{\pi\beta}$ used in §13.1 is quoted from memory,
  not read in the paper.)
- Wang Z., Fan J., Luo K. (2008) Combined multi-direct forcing and immersed
  boundary method for simulating flows with moving particles.
  *Int. J. Multiphase Flow* 34, 283.
- Yang Z. (2013) Lattice Boltzmann outflow treatments: convective conditions
  and others. *Comput. Math. Appl.* 65, 160. (Title, author, year, DOI
  10.1016/j.camwa.2012.11.012 checked; content unverified.)

Post-processing (§19):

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
