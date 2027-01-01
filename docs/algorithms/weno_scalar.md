# Finite-volume scalars

Source: `include/lattiflow/detail/cell/weno_scalar.hpp` (the face fluxes and one
Runge-Kutta stage), `include/lattiflow/detail/cell/link_flux.hpp` (the mass flux),
`include/lattiflow/detail/cell/scalar_bounds.hpp` (the limiter of `bounds`)
and `include/lattiflow/detail/uniform/solver_fv_scalars.hpp` (`advance_fv()`, the windows of
flow steps). Selected with
`add_scalar(diffusivity, scheme="fv")` or `scheme="weno5"` (Python),
`add_scalar(diffusivity, ScalarScheme::Muscl)` or `ScalarScheme::Weno5` (C++). How to use it:
[../scalar-porous-guide.md](../scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes).

## What it solves

The same equation as the lattice scalars ([scalar.md](scalar.md)), in lattice
units,

$$
\frac{\partial (\rho C)}{\partial t} + \nabla\cdot(\mathbf{j}\,C) = D\,\nabla^2 C + Q,
\qquad \mathbf{j} = \rho\mathbf{u},
\qquad Q = \text{rate} + \mathbf{g}\cdot\mathbf{j} + q(\mathbf{x}),
$$

with the mass flux $\mathbf{j}$ of the flow and the source of
`set_scalar_source`. The scalar is one value $C$ per cell
(`ScalarField::c`); it has no populations. What moves between the cells is
$\rho C$: the total that the scheme keeps, and that `total_scalar` returns for
such a scalar, is $\sum \rho C$.

```{image} ../pictures/fv_scalar.png
:alt: A row of cells with one value each, the flux through one face with the value at the face, the cells that two schemes use, and a window of flow steps followed by one scalar step
:width: 100%
:target: ../_images/fv_scalar.png
```

*The parts of the method, in the order of this page: the mass flux $J$, the value $C_f$ at a face, and the
window of flow steps between two updates. Click the picture to enlarge it.*

## Mass flux

The density of a lattice Boltzmann flow is moved by the populations. In one step
the pair of cells $P$ and $P + \mathbf{c}_i$ exchanges
$f_i^*(P) - f_{\bar i}^*(P + \mathbf{c}_i)$ (post-collision populations; $\bar i$ is
opposite to $i$). `link_flux()` adds these exchanges to the faces between the two
cells. An axis link crosses one face. A diagonal link goes through the cells
between $P$ and $P + \mathbf{c}_i$, by every order of its components in equal
parts; orders that would cross a solid cell are left out. The sum $J$ over the
faces is then the flux that changed the density:

$$
\rho_i(t+1) - \rho_i(t) = -\sum_{\text{axes}} \left(J_{i+1/2} - J_{i-1/2}\right) - E_i
$$

to round-off. $E_i$ is the mass that left the cell through its boundaries. It is
computed as the rest of this equation, in the cells with a boundary cell among
their neighbours, so no boundary rule of the flow is repeated. It is zero at
walls at rest. Two boundaries move mass along the wall, through a face between
two fluid cells, and are added to $J$: the mirrored populations of a free-slip or
partial-slip wall, and the exchange $6 w_i \rho_w\,\mathbf{c}_i\cdot\mathbf{u}_w$ of a
wall that moves along itself. The stress $\mathbf{s}$ (lattice units) of a
free-slip face is not: in the row next to the face the scalar moves with
$\mathbf{u} - \mathbf{s}/2$, an error of first order in the cell size.

With $\mathbf{j} = \rho\mathbf{u}$ of the cells in place of $J$, a constant $C$ would
not stay constant where the flow is not divergence-free cell by cell, above all
beside a body: 5 to 10 % off beside a cylinder. With $J$ it stays to round-off.

## Face fluxes

The update of a cell is conservative:

$$
\frac{d(\rho C)_i}{dt} = Q_i - \sum_{\text{axes}} \left(F_{i+1/2} - F_{i-1/2}\right),
\qquad
F_{i+1/2} = J_{i+1/2}\,C_f - D\,(C_{i+1} - C_i).
$$

The diffusive flux is central (second order). $C_f$ is the value at the face from the upwind side (the
sign of $J$), by one of the schemes below, with $c$ the upwind cell, $b$ the cell behind it, $d$ the cell
on the other side of the face, $p = c - b$ and $q = d - c$.

| `scheme=` | The same as an object | $C_f$ | Stages |
| --- | --- | --- | --- |
| `"fv"` | `FiniteVolume()`, that is `FiniteVolume(advection=MUSCL(limiter="van_albada"))` | $c + \frac{s}{4}\left[(1 - \frac{s}{3})\,p + (1 + \frac{s}{3})\,q\right]$, $s = \dfrac{2pq}{p^2 + q^2}$, and 0 if $pq \le 0$ | 2 |
| `"weno5"` | `FiniteVolume(advection=WENO(order=5))` | fifth-order WENO-Z, from two cells behind $c$ to two in front | 3 |
| `"fv-minmod"` | `FiniteVolume(advection=MUSCL(limiter="minmod"))` | $c + \frac12 \operatorname{minmod}(p, q)$ | 2 |
| `"fv-upwind3"` | `FiniteVolume(advection=UpwindBiased(order=3))` | $c + \frac16 p + \frac13 q$ | 2 |
| `"fv-upwind1"` | `FiniteVolume(advection=UpwindBiased(order=1))` | $c$ | 2 |
| `"fv-centered2"` | `FiniteVolume(advection=Centered(order=2))` | $\frac12 (c + d)$ | 3 |

`Solver.scalar_scheme(i)` returns the name in the first column.

- **MUSCL** (`muscl_face()`; van Leer 1979, with $\kappa = 1/3$ and the limiter of van Albada,
  van Leer & Roberts 1982). Where the scalar is smooth $s \to 1$ and the value is that of
  `"fv-upwind3"`. At a maximum or minimum $s = 0$ and the value is that of the cell. $s$ is
  computed from the ratio of the two differences, so no small number has to be added to
  $p^2 + q^2$: the result for $aC + b$ is $a$ times the result for $C$ plus $b$, whatever the
  unit of the scalar.
- **WENO5-Z** (`weno5z_face(a, b, c, d, e)`; Borges et al. 2008): smoothness indicators
  $\beta_k$, $\tau_5 = |\beta_0 - \beta_2|$, weights
  $d_k\,(1 + (\tau_5/(\beta_k + 10^{-20}))^2)$ with $d = (0.1, 0.6, 0.3)$. In single precision
  the ratio is capped at $10^{15}$ so that its square cannot overflow beside a flat region.
- `"weno5"` has a kernel of its own; the others share one, which is chosen by a `switch` in
  every cell (`MusclFaces`).

Every face flux is computed once for each of its two cells from the same
values, so what leaves one cell enters the next: the total of $\rho C$ changes only
by the sources and the fluxes through walls.

### Which scheme

A slotted disc of 1 in 0 (Zalesak's disc) after one turn of a solid rotation, without diffusion:
$\sum|C - C(0)| / \sum C(0)$, and how far the values left $[0, 1]$ on the way (`python
docs/scalar_porous/compare_schemes.py`, about a minute on the CPU).

| `scheme=` | Error, 50 × 50 cells | Error, 100 × 100 cells | Outside $[0, 1]$, 100 × 100 cells |
| --- | --- | --- | --- |
| `"fv"` | 0.81 | 0.61 | no |
| `"weno5"` | 0.52 | 0.30 | 0.08 |
| `"fv-minmod"` | 0.91 | 0.74 | no |
| `"fv-upwind3"` | 0.63 | 0.41 | 0.2 |
| `"fv-upwind1"` | 1.42 | 1.25 | no |
| `"fv-centered2"` | 1.95 | 1.36 | 0.9 |
| `"weno5"`, `bounds=(0, 1)` | 0.53 | 0.30 | no |
| `"fv-upwind3"`, `bounds=(0, 1)` | 0.60 | 0.37 | no |
| `"fv-centered2"`, `bounds=(0, 1)` | 0.76 | 0.51 | no |

`"weno5"` is the choice for salt beside heat and for dye. Where a value outside the bounds does harm (a concentration
below 0, a density that turns unstable), give it limits with `bounds` ([below](#bounds-for-the-other-schemes)). `"fv"`
keeps the bounds by itself, but its limiter also cuts the crests of small waves that the flow carries through the grid,
and so slows the growth of a disturbance (salt fingers in a stream, under [Validation](#validation)). Numbers for six
diffusivities, with the lattice scalar: [guide §2.8](../scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes).
The others are there for comparisons with other codes: `"fv-centered2"` without `bounds` needs a grid that resolves the
scalar.

## Walls, bodies, inlets and outlets

Along each axis a cell looks up to three cells away (`"weno5"`) or two (the others). The first boundary cell
there closes the fluid at the face before it: a domain wall, or a step of the
staircase of cells of a body. `fv_wall()`, `fv_divergence()` and `fv_cell_fluxes()`
hold the rules, for both solvers. $C$ is the value of the cell beside the face.

| Scalar boundary | Mass flux $J_w$ of the face | Flux through the face, along the axis (boundary on the high side) | Ghost values |
| --- | --- | --- | --- |
| zero flux | 0 | 0 | $C_\text{mirror}$ |
| fixed value $C_w$, wall | 0 | $-2D\,(C_w - C)$ | $2C_w - C_\text{mirror}$, or $C_w$ for the schemes that keep the [bounds](#bounds) |
| fixed value $C_w$, velocity inlet | $\rho_w u_w$, as the flow gets it | $J_w C_w$ (inwards) or $J_w C$ (outwards), $-2D\,(C_w - C)$ | $C_w$ |
| fixed value $C_w$, pressure boundary or outlet | from $E$ | as for a velocity inlet | $C_w$ |
| outflow | from $E$ | $J_w C$ | $C_\text{mirror}$ |
| flux $q$ into the fluid, wall | 0 | $-q$ | $C_\text{mirror} + n\,q/D$, $n = 1, 3, 5$ |
| flux $q$ into the fluid, inlet or outlet | $\rho_w u_w$ or from $E$ | $-q$ | $C_\text{mirror}$ |
| exchange with $C_\infty$ (`"robin"`) | as for a flux | $-q$, with $q = h\,(C_\infty - C_w)$ (below) | as for a flux |

- Ghost values are mirrored about the face; only the faces near a boundary
  read them. Every value that a flux needs is set also where the fluid is one
  or two cells wide, for example in a notch of a staircase.
- Backflow at an outflow carries the value $C$ of the last cell, as for the
  lattice scalars: it brings no new value into the domain.
- A velocity inlet with zero flux of the scalar lets nothing through.
- **Flux** (`scalar_bc="flux"`): $q$ is all that crosses the face, per area and step, at an inlet also what the
  stream carries, as for a lattice scalar. At a wall the ghost values continue the profile, which rises by $q/D$
  per cell towards the wall; $n$ is the distance in cells between a ghost cell and its mirror image. A linear
  profile is therefore exact for every scheme. At a very low $D$ the layer that the flux makes is thinner than a cell and
  $q/D$ may be a thousand times the values of the scalar. The rise per cell is therefore at most twice
  the difference between the two cells at the wall (`FvWall::rise()`); what crosses the face stays $q$. A layer
  $e^{-y/\delta}$ is not changed by this if $\delta$ is above 1.4 cells.
- **Exchange** (`scalar_bc="robin"`): $C_w$ is the value on the face. What crosses the face also crosses the
  half cell behind it, $q = 2D\,(C_w - C) + J^+ C_w - J^- C$, with $J^+$ the mass that comes in through the face
  and $J^-$ the mass that leaves. This gives $C_w$, and

  $$ q = h\,\frac{(2D + J^+)\,C_\infty - (2D + J^-)\,C}{h + 2D + J^+}, \qquad
     \text{at a wall } q = K\,(C_\infty - C), \quad \frac1K = \frac1h + \frac1{2D} . $$

  $h = 0$ is an insulated wall, a very large $h$ holds $C_w = C_\infty$. The ghost values follow from this $q$ as
  for a given flux, but with the schemes that keep the [bounds](#bounds) none lies beyond $C_\infty$
  (as none lies beyond a fixed value). That changes something only for $h > 2D$.
- Neither makes the window of flow steps (below) shorter: $q$ does not depend on $C$, and $K < 2D$, the
  coefficient of a face with a fixed value, however large $h$ is.

`fv_divergence()` gives the mass $E$ to the wall faces of the cell: velocity
boundaries take $\rho_w u_w$, pressure boundaries and outlets share the rest.

**Bodies with an interpolated wall** (`add_geometry`, resting). The wall of the
flow lies between the cells, the wall of the scalar on their faces, and the
interpolation does not keep the mass of the flow exactly. There $E \ne 0$ without a
face to carry it, and it takes the value $C$ of its cell. A constant stays
constant to round-off; in exchange these cells do not keep the total exactly.
The same holds for two bodies that touch only at an edge, where the flow passes
diagonally between them.

## Time: one Runge-Kutta step per window of flow steps

```{image} ../pictures/scalar_window.png
:alt: A time line: ten steps of the flow, the mass that crossed each face added up over them, and one Runge-Kutta step of the scalar over the whole window, with the density at its start and at its end. Below, the four numbers of which the smallest is the length of a window: 16, half of the mass of the fastest cell, the limit of the diffusion, the steps left
:width: 100%
:target: ../_images/scalar_window.png
```

*A window of ten steps, and what sets its length (a sponge layer adds [one more limit](#sponge-layers)). Click the picture to enlarge it.*

`advance_fv(steps)` replaces the flow loop when a solver has a finite-volume
scalar:

1. `fv_start()`: one pass over the cells (`density_and_flux()`) gives the density $\rho_0$, and from the fastest cell,
   $s = \max_\text{cells} \sum_a |j_a|$ with $\mathbf{j} = \rho\mathbf{u}$, the window
   $m = \min\left(16, \max\left(1, \lfloor 0.5 / s \rfloor\right)\right)$, also at most
   $\lfloor 1/(4\,d\,D) \rfloor$ ($d$ the dimension) and at most the steps
   left in this `run()`. The mass that crosses a cell in a window is then at most half of what it
   holds (a Courant number of 0.5).
   For all schemes but `"weno5"`, and for every scalar with `bounds`, also
   $m\,(2 s + 4 d D + \max\sigma) \le 1$ ([Bounds](#bounds)). With a reaction also at most 0.1 of the time in
   which it changes a value ([below](#a-reaction-in-a-window)).
2. `fv_midpoint()`: the flow feels the buoyancy at the middle of the window
   (`ScalarField::c_mid`), extrapolated from the values now and one window ago,
   $C + \frac{m}{2 m_\text{prev}}(C - C_\text{prev})$; after `set_scalar`, $C$. A force from a
   formula reads `c_force` instead, the value at $(m + 1)/2$ steps: a step uses the force of its end, so
   this is the mean time of the forces of the window, and the force is second order in time.
3. The $m$ flow steps run, with the lattice scalars as usual
   (`LatticeScalarsOnly` leaves the finite-volume scalars out of the kernel).
   The mass that the links of each step carried is added to $J$, in two parts:
   the cells without a boundary cell among their neighbours take a short form, a list of the
   others the rules for walls (`fv_add_links()`). `find_near()` makes the list, once after every
   change of the cell ids; the time step uses it too ([time_step.md](time_step.md)). On a GPU the
   first part is done by the kernel of the flow step
   ([`FlowAndFlux`](time_step.md#flowandflux-the-mass-flux-in-the-same-kernel-gpu)).
4. `fv_exchange()`: $E$ and the density $\rho_1$ at the end of the window.
5. `fv_update()`: SSP-RK2 or SSP-RK3 (Shu & Osher) over the window, one kernel (`ScalarStage`)
   per stage. With $R$ the sources and fluxes of the whole window and
   $\rho_{1/2} = (\rho_0 + \rho_1)/2$, three stages are

   $$
   \begin{aligned}
   \rho_1 C^{(1)} &= \rho_0 C^n + R(C^n), \\
   \rho_{1/2} C^{(2)} &= \tfrac34 \rho_0 C^n + \tfrac14 (\rho_1 C^{(1)} + R(C^{(1)})), \\
   \rho_1 C^{n+1} &= \tfrac13 \rho_0 C^n + \tfrac23 (\rho_{1/2} C^{(2)} + R(C^{(2)})),
   \end{aligned}
   $$

   and two stages

   $$
   \rho_1 C^{(1)} = \rho_0 C^n + R(C^n), \qquad
   \rho_1 C^{n+1} = \tfrac12 \rho_0 C^n + \tfrac12 (\rho_1 C^{(1)} + R(C^{(1)})).
   $$

A window never crosses the end of a `run(steps)` call: the last one is
shortened, so the values after `run(n)` are at step $n$.

**A short form for most cells (GPU).** `ScalarStage` finds neighbours, walls and ghost values with
indices that are known only while it runs (axis, side, distance). A thread of a GPU keeps such
arrays in its local memory, which lies in the memory of the card
([gpu-guide §6.2](../gpu-guide.md#62-scalars-and-buoyancy)). On the uniform grid a stage therefore runs
as two kernels (`weno_inner.hpp`): `InnerStage`, where every index is a constant, on the fluid
cells that no rule for boundaries concerns, and `ScalarStage` on a list of the others.

| Fluid cell | Kernel |
| --- | --- |
| no boundary cell within 3 cells along an axis, and none among its $3^d - 1$ neighbours | `InnerStage` |
| the others | `ScalarStage`, from the list of `fv_rule_cells()` |

Both forms hold for all face values, with sources, a sponge layer, a window in parts,
[`bounds=`](#bounds-for-the-other-schemes) and an [eddy diffusivity](#eddy-diffusivity), and do the same
sums in the same order: the results are the same to round-off (`tests/test_weno_inner.cpp`).
`fv_short_form()` decides. It gives the full form for all cells on a CPU, in a box with fewer than 3
cells along an axis, and for a stage
with an option that `InnerStage` does not know: it counts the members of `ScalarStage`, so a new one
makes a run slower until `InnerStage` has it, never wrong.

On a refined grid one kernel holds both forms: `FvStage` (`refined_weno_advance.hpp`) takes the short one
in the blocks without a boundary cell, and the full one in the other blocks and on a CPU. A list of blocks for
each form was not faster.

**Two or three stages.** Without diffusion a wave must not grow. The table gives the largest
growth of a wave per window at the Courant number $m \sum_a |u_a| = 1/2$ of the window rule, and the
largest Courant number without growth, also with the largest diffusivity that the window allows
($4 d D m = 1$) (von Neumann analysis; WENO5 with its weights for smooth data,
MUSCL without its limiter is `"fv-upwind3"`). The chosen number of stages is in bold.

| Face value | 2 stages: growth | 2 stages: Courant number (with diffusion) | 3 stages: growth | 3 stages: Courant number (with diffusion) |
| --- | --- | --- | --- | --- |
| `"fv-upwind1"` | **0** | **1.00 (0.50)** | 0 | 1.26 (0.76) |
| `"fv-upwind3"`, MUSCL | **0** | **0.87 (0.75)** | 0 | 1.63 (1.08) |
| `"fv-centered2"` | $7.8\cdot10^{-3}$ | none | **0** | **1.73 (2.08)** |
| WENO5 | $1.2\cdot10^{-3}$ | 0.06 | **0** | **1.43 (1.15)** |

Centred values with two stages would grow by a factor of 2300 in 1000 windows.

**Why the window of `"weno5"` is not longer.** The table is for single waves and fixed weights. The
weights of WENO5 follow the data, and a front that moves with the stream then amplifies small
differences long before a wave grows. Two runs that start with differences of $10^{-15}$ and carry a
blob or a square through a periodic box, over 640 cells along an axis or a diagonal in 2D and over 400
along the space diagonal in 3D, differ at the worst moment by

| $m s$ | 0.5 | 0.6 | 0.7 | 0.8 | 1.0 |
| --- | --- | --- | --- | --- | --- |
| largest difference | $6\cdot10^{-14}$ | $8\cdot10^{-14}$ | $3\cdot10^{-6}$ | $3\cdot10^{-3}$ | $0.3$ |

Fronts get wider too: after 100 cells along a diagonal the error of a square is 0.26 at 0.5, 0.27 at
0.8 and 0.34 at 1.0. In a turbulent flow few cells come near the limit, and only for a short time:
in Langmuir turbulence the mean profiles with $m s \le 1$ differed from those of version 0.3 by about
twice as much as two starts do, at most. Who has checked a flow in this way can fix a longer window
(`fv_window`, below).

The diffusion limit: on the negative real axis RK3 is stable up to 2.51 and RK2 up to 2, and the
central Laplacian reaches $4dD$ per unit time, so
$m \cdot 4dD \le 1$ keeps a margin. `add_scalar` refuses $D > 1/(4d)$.

### Bounds

`"fv"`, `"fv-minmod"` and `"fv-upwind1"` make no new maximum or minimum: a scalar that starts in
$[0, 1]$, with walls and inlets in $[0, 1]$ and no source, stays there up to round-off. $C_f$ lies
between $c$ and $d$, and $|C_f - c| \le 0.663\,|p|$ for the limiter of van Albada (0.5 for minmod).
Behind a wall with a fixed value $b = C_w$, so that this holds for the distance of $c$ to $C_w$; with exchange
$b$ lies between $c$ and $C_\infty$. (With the
mirrored value $2C_w - c$ the slope is twice as large, 1.663 below becomes 2.33, and one stage of a cell that
gives half of its mass away from the wall can leave $[0, 1]$ by 0.06.) One
stage is then an average of the values around the cell, with the weight

$$ \rho - 1.663 \, (\text{mass that leaves the cell in the window}) - 2 d D m - \sigma m $$

for the cell itself (at a wall with a fixed value a face counts $2D$ instead of $D$, so at most $4 d D m$;
at a wall with exchange it counts $K < 2D$, and $C_\infty$ is one of the values of the average).
The bounds hold as long as this weight is not negative, and so do those of the whole step, because
SSP-RK2 is a mean of two such stages. Two rules see to it:

- the window: $m\,(2 s + 4 d D + \max\sigma) \le 1$, with $s$ of step 1. Separate limits for
  the flow and for the diffusion are not enough: with both at their limit random data in 3D left
  $[0, 1]$ by $2\cdot10^{-3}$;
- the parts: the flow can speed up inside a window (an inlet that starts). `fv_outflow()` finds the
  largest part of its mass that a cell gave away in the window, and `fv_parts()` splits the window for the
  scalar into equal parts, 1 in nearly all cases, so that the weight above stays positive.

A window that `fv_window` fixes is split in the same way, except in `lattiflow.ecs`, which raises an error
([ECS guide §2.2](../ecs-guide.md#22-the-flow-map)).

A wall with a given flux adds $m q$ to the average, whatever the values are, so that they can leave the
bounds, but only to one side: $q > 0$ makes no value smaller than the smallest, $q < 0$ none larger than the
largest. New maxima at a wall that heats the fluid are therefore right, not an error. At an inlet or an
outlet the two rules set all that crosses the face, and the stream does not carry the value of its cell there: with
a flux $q$ the fluid comes in with the value $q/J_w$, which can lie anywhere.

### Bounds for the other schemes

`"weno5"`, `"fv-upwind3"` and `"fv-centered2"` leave the bounds beside a front that the grid does not resolve.
`add_scalar(D, scheme="weno5", bounds=(0, 1))` holds them there; `None` on one side means no bound on that side,
and without `bounds` nothing changes. The method, in `scalar_bounds.hpp`, is flux-corrected transport over the
whole window of flow steps (the idea of Boris & Book 1973, doi:10.1016/0021-9991(73)90147-2, and Zalesak 1979,
doi:10.1016/0021-9991(79)90051-2; for Runge-Kutta steps of WENO schemes Xiong, Qiu & Xu 2013,
doi:10.1016/j.jcp.2013.06.026; cited from memory):

1. The stages run as they do without bounds and give $H$. On the way they add up, for every face,

   $$ A = \sum_k w_k\, F(C^{(k)}) - F_\text{up}(C^n) , $$

   what the scheme carries through the face in the window beyond the flux of the first-order upwind values
   at the start. $w_k$ is the weight of stage $k$ in the whole step: $\frac16, \frac16, \frac23$ with three
   stages, $\frac12, \frac12$ with two.
2. Without the $A$ the window would be one upwind step, which ends at
   $\rho_1 C_\text{up} = \rho_1 H + \sum_\text{axes} (A_{i+1/2} - A_{i-1/2})$. That is an average of the values around
   the cell at the start, within the bounds. The $A$ take $A^-$ out of the cell and bring $A^+$ to it. There is
   room for these shares of them (first pass of `FvBounds`):

   $$ r^- = \min\left(1, \frac{\rho_1\,(C_\text{up} - C_\text{lo})}{A^-}\right), \qquad
      r^+ = \min\left(1, \frac{\rho_1\,(C_\text{hi} - C_\text{up})}{A^+}\right) . $$

3. Of every $A$ goes through the smaller one of two shares, $r^-$ of the cell that it leaves and $r^+$ of the cell that
   it enters (second pass). Both cells use the same number, so the total stays. Where both shares are 1, $C$ is
   $H$, bit for bit.

- **Order.** A limit on the values at the faces in every stage would be simpler, but it costs order where a smooth
  wave touches a bound: 2.6 in the mean and 1.7 in the largest error, against 3.0 for both without a limit (one
  dimension, Courant number 0.5). Limited over the window, the wave has the errors that it has without bounds.
- **Nothing is cut off.** The limiter only moves the scalar; it makes or destroys none. A value outside the bounds
  at the start, or one that a source, a background gradient, a wall with a given flux or a value outside at a boundary
  brings there, stays until it mixes with the cells around it. Such a cell passes on the first-order flux alone, in the
  direction that would take it further out.
- **Walls.** A given flux is the same in every stage: $A = 0$ there, and the limiter cannot hold it back. The flux of a
  wall with a fixed value or with exchange follows the value of the cell in each stage. The upwind step takes the one of
  the start, $2D(C_w - C^n)$ or $K(C_\infty - C^n)$ with $K < 2D$, which are averages with $C_w$ and $C_\infty$ (the
  section above), so that both walls keep the bounds.
- **Windows.** One upwind step needs $m\,(s + 2 d D + \max\sigma) \le 1$, with up to $4 d D$ between walls. The window
  follows the rule of `"fv"` above, which is a little shorter with a large diffusivity. When the flow speeds up in a window so much
  that `fv_parts()` splits it, this window is made in parts with the values of `"fv"`.
- **Memory.** $d + 1$ values per cell, once for all scalars of a solver; on a refined grid once per scalar with `bounds`.

### Eddy diffusivity

With `turbulent_prandtl` ([scalar guide §2.9](../scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model))
the diffusivity is $D + \bar\nu_t/Pr_t$, with $\bar\nu_t$ the mean of the eddy viscosity over the $m$ flow
steps of the window. The flow kernel adds it up for every cell (`fv_nut_`). A face takes the mean of its two
cells, a face at a wall the value of its cell. The slope $q/D$ beyond a wall with a given flux or with exchange
([Walls](#walls-bodies-inlets-and-outlets)) takes the diffusivity of the cell at the wall in every face value that
reads it, so the two cells of a face compute the same flux. The kernels of the stages are compiled apart for this
case (`FvEddy`; all others have `FvNoEddy`).

$\nu_t$ is known at the end of the window only. So the rule of step 1 takes $D$ alone, and `fv_parts()` then
splits the window for every scheme, `"weno5"` too, into so many equal parts that
$4 d m\,(D + \max\bar\nu_t/Pr_t) \le 1$ holds in each. (For a scheme that keeps the bounds the largest
diffusivity takes the place of $D$ in the whole rule for the parts.) With the small eddy viscosities of a
large-eddy simulation that is one part.

A scalar with `bounds` should not need parts, because its window is then made with the values of `"fv"`
([Bounds for the other schemes](#bounds-for-the-other-schemes)). For it the rule of step 1 takes $D + 2\max\bar\nu_t/Pr_t$, with the
largest value of the window before, and the first window of every `run()` has one step. The window for a flow map,
`fv_adaptive_window(margin=True)`, follows the same rule with the last window of the run before. The limiter takes the
diffusivity of the face, $D + \bar\nu_t/Pr_t$, in the upwind flux too.

### A reaction in a window

A [reaction](formula.md) $R(C)$ changes with the scalar during the window. `fv_react()` gives the update one number
per cell for it, the mean rate of the window, which goes in like a source ($Q$ above, stored in `q_react`). It comes from one
step of the classical Runge-Kutta method in the cell (`window_rates()`, `formula.hpp`), over the $m$ steps of the window, for

$$
\frac{dC}{dt} = R(C) + T, \qquad
T = \frac{C - C_\text{prev}}{m_\text{prev}} - R\!\left(\frac{C + C_\text{prev}}{2}\right) .
$$

$T$ is what else changed the cell in the window before: the stream, diffusion and sources. After `set_scalar` it is not
known, and $T = 0$.

- **Order.** Second order in the window. A decay of 0.01 per step beside a source, after 96 steps, has the errors
  $1.2\cdot10^{-4}$, $3.0\cdot10^{-5}$, $7.6\cdot10^{-6}$ and $1.9\cdot10^{-6}$ with windows of 8, 4, 2 and 1 steps. With the rate at the start of the
  window it would be first order.
- **Totals.** All rates of a cell belong to the same values. What one scalar loses the other gets, to round-off.
- **The window.** It holds at most `kFvReaction` = 0.1 of the time in which the reaction changes a value:
  $m \le 0.1 / \max_s\sum_j |\partial R_s/\partial C_j|$, with the fastest cell (`reaction_speed_at()`). On a refined grid every
  level has its own (`fv_windows()`). A window that `fv_window` fixes too long for this raises an error.
- **One kind.** A lattice scalar has a new value after every step, a finite-volume scalar only after a window. A reaction between
  the two would lose or make mass, so `set_reaction` raises an error.

### A fixed window, and the state between two runs

The window of step 1 follows the flow, so `run(n)` from the same fields can
take other windows when the solver did something else before. Two additions
make a run repeatable (`Solver` only; `lattiflow.ecs` uses them, [ECS guide
§2.1 and §2.2](../ecs-guide.md)):

- `Solver.fv_window = m` (C++ `set_fv_window(m)`) fixes the window: `run(n)` is
  $\lfloor n/m \rfloor$ windows of $m$ steps and one shorter window for the
  steps left. 0, the default, is the rule of step 1, and
  `Solver.fv_adaptive_window()` returns what that rule gives for the present
  flow. A fixed $m$ is not adapted to the flow: `Solver.fv_adaptive_window(margin=True)`
  gives a shorter one for this purpose, with $\sum_a \max_\text{cells} |j_a|$ in place of
  $s$ (the largest component of each axis, wherever it occurs); `lattiflow.ecs` takes it. `run()` raises
  if $m$ is above $\lfloor 1/(4\,d\,D) \rfloor$ or the limit of a sponge layer.
- `Solver.fv_state(i)` returns what the solver carries of scalar `i` from one
  `run()` to the next: $C$ and $C_\text{prev}$ of step 2, shape `(2, *shape)`
  (the same twice after `set_scalar`), and `Solver.fv_last_window` is
  $m_\text{prev}$, one number for all finite-volume scalars.
  `Solver.set_fv_state(values, i)` and `Solver.fv_last_window = m` write them
  back.

```python
import numpy as np
import lattiflow as lf

s = lf.Solver((32, 32), tau=0.8, device="cpu", precision="double")
i = s.add_scalar(0.01, expansion=1.0, scheme="weno5")
s.gravity = (0.0, -1e-3)
s.set_scalar(np.random.default_rng(0).random(s.shape), i)
s.fv_window = 3                      # windows of 3 steps
s.run(8)                             # 3, 3 and 2 steps
f, c, last = s.populations(), s.fv_state(i), s.fv_last_window    # last == 2
s.run(11)
first = s.scalar(i)
s.set_populations(f)                 # back to the state after 8 steps
s.set_fv_state(c, i)
s.fv_last_window = last
s.run(11)
print(np.array_equal(s.scalar(i), first))    # True: the same run, bit for bit
```

With a fixed window, a run of whole windows can be split: `run(6)` and then
`run(5)` is `run(11)` for $m = 3$
(`test_weno_scalar.py::test_state_and_fixed_window`).

## Sponge layers

In a sponge layer the source is $Q + \sigma\,(C_t - C)$, with the rate
$\sigma$ per flow step and the target $C_t$ of `set_sponge`, in every
Runge-Kutta stage. The window is then at most $1 / (4 \max \sigma)$ steps.

## Refined grids

```{image} ../pictures/scalar_levels.png
:alt: Three steps at the edge between a coarse cell and fine cells: the coarse cell gives 10, estimated; the fine cells take 2, 3, 3 and 1, together 9; the coarse cell gets 1 back
:width: 100%
:target: ../_images/scalar_levels.png
```

*The balance at the edge between two levels, with amounts as an example. Without the third step the scalar would gain
or lose a little there in every window. A scheme that keeps the bounds has the same balance, but another order of the
steps (below). Click the picture to enlarge it.*

Source: `include/lattiflow/detail/refined/refined_weno.hpp` (arrays and tables) and
`refined_weno_advance.hpp` (kernels, compiled once per lattice and block size). Every level takes one
Runge-Kutta step per window of $m_L$ of its own flow steps. `fv_windows()` chooses them at the start of each
window of level 0: $m_L$ is a power of two, at most 4 and at most $2\,m_{L-1}$, on level 0 at most the steps
left in `run()`, and

$$ m_L \max_\text{cells} \sum_a |\rho u_a| \le \tfrac12, \qquad 4\,d\,m_L\,2^L D \le 1,
   \qquad m_L \max\sigma_L \le \tfrac14 , $$

for all schemes but `"weno5"`, and with `bounds`, also the rule of [Bounds](#bounds) with $2^L D$. If all finite-volume scalars
have a scheme that keeps the bounds, $m_L$ can be $4 \cdot 2^L$, four steps of level 0 on every level: no
window of theirs ends inside one of the coarser level (below), so that a limit of 4 for the finest of three
levels would hold the others at 2 and 1.

With an [eddy diffusivity](#eddy-diffusivity) $2^L D$ becomes $2^L D + 2 \max\bar\nu_t/Pr_t$ in these rules, with
the largest value on level $L$ in the windows before; the factor 2 leaves room for an eddy viscosity that
grows. When `run()` starts, nothing is known yet, and the first window of every level has one step. The run
then depends on the state at its start only: continued from a checkpoint it is the same bit for bit. It
would not be enough to split long windows into parts, as on a regular grid, because the levels exchange values that are
extrapolated in time over a window. Beside a finer level, with windows of four steps, `"weno5"` was
unstable for $\nu_t/Pr_t$ above 0.2 cells² per step; with this rule it is stable up to the largest values tried, 2 in 2D and 0.6 in 3D.

A window therefore ends with, or inside, one of the coarser level, and all are closed at the end of
`run()`. As on a regular grid, the result depends slightly on how the steps are split over calls of
`run()`, but not on reading fields between them. In a window:

1. the flow steps of the level, with the buoyancy at the middle of the window in its force per cell,
   $C + \frac{m}{2 m_\text{prev}}(C - C_\text{old})$; `fv_links()` adds up $J$ and takes
   $\rho_0$ in the first, $E$ and $\rho_1$ in the last;
2. after the last one, before the finer level goes on, two or three stages; before each one the halo of three cells is filled: from
   neighbours of the same level, from the coarser level (a conservative
   parabola in space, linear in time through its last two values, extrapolated while
   its own window is still open), and from the finer level (mean of the $2^d$
   cells, extrapolated in time from its last two values, because the finer level
   moves after the coarser one);
3. when the finer level has reached the end of the window, the coarse cells beside it are
   corrected (refluxing): the mass and the scalar that they gave through the shared
   face are replaced by the means of what the fine cells took,
   $C = (\rho_1 C + \sum\Delta F) / (\rho_1 + \sum\Delta J)$.

**Bounds across the levels.** The steps above can give a coarse cell more, or less, than it can give to
the finer level, by the difference between the flux from the extrapolated means and the one that the
fine cells then take. With a scheme that keeps the bounds the order is therefore another one:

- a coarser level makes only its first stage in step 2. In the cells beside the finer level it uses the
  flux of the fine cells at the start of the window (`FvFirstFlux`), and the finer level interpolates
  between the start and these values;
- its second stage follows in step 3, when the finer level has reached the end of the window: what went
  through the shared faces is then known, and both stages are corrected to take exactly that;
- a fine cell in the halo takes the parabola of the coarser level, but differs from the coarse cell that
  covers it by at most 0.3 times the distance of that cell to the nearest bound of the $3^d$ cells around
  it. In a linear field the parabola differs by 1/4 of that distance, so nothing is cut there. The fine
  cells can then take no more out of the coarse cell than its own scheme:
  $0.3 + 0.663 \cdot 2 \cdot 0.3 = 0.698$ of that distance in place of 0.663 above
  (`kFvSlope` $= 0.703$ covers both). Beside a wall with a given flux the ghost value beyond it
  counts as one of the values around, or a steep profile at the wall would be cut. The value $C_w$ of a wall that
  holds it is only half a cell away and counts as $2 C_w - C$, or a straight line between two walls would be bent where
  a level face meets them, by up to $3\cdot10^{-3}$ of the difference between the walls;
- the coarse cell must also hold what the finer level takes in all of the coarse window. Its value moves in
  between, with the flux through the shared faces that the coarser level expects, and the finer level can find
  another one there, even of the other sign. So the value that the fine cells take from it is measured by
  $C_0$, its value at the start of the window, too, with the distance $d_0$ of $C_0$ to the nearest bound
  around it and $O$, the largest part of its mass that a cell of the level gave away (`fv_outflow()`): the halo
  cell at the face is within $(\tfrac14 + O)\,d_0$ of $C_0$ (beside a wall twice that, as above), and the largest
  value at the face within $0.703\,d_0$ (`FvBoundCoarse`). In a linear field the first moves by no more than that and
  the second
  by $0.58\,d_0$, so nothing is cut there either. Without this limit a stream of 0.124 per step that
  starts against a wall left $[0, 1]$ by $1.7\cdot10^{-4}$, in a coarse cell beside the level face and the wall;
- no window ends inside a window of the coarser level ($m_L \le \max(1, m_{L+1}/2)$), so that a coarse
  value is interpolated in time, not extrapolated;
- a coarse window that has to be split into parts (a flow that speeds up suddenly) is made twice: at once, for
  the interpolation, and again in step 3 with the flux of the fine cells, shared out evenly over the parts. In
  the third point 0.703 is then replaced by what a cell can give away in the whole window, about $1/O - 1$.

**`bounds` on a refined grid** (`refined_weno_bounds.hpp`). A scalar of another scheme with `bounds` moves in steps 1
to 3 as without them. Its limit comes last, level by level: on the finest level at the end of its window, on the
others after step 3.

- Through a face to the finer level has gone what the fine cells took: $A = 0$ there.
- At a face to the coarser level the coarse cell cannot say yet what it has room for. So the scalar $G$ that the
  window carries from it to the fine cell is held in what it can give for certain, with its value $C_0$ at the start
  of its window:

  $$ G - C_\text{lo} J \le \left[(1 + g)\,J^+ + (1 + n)\,D m\right] (C_0 - C_\text{lo}) , $$

  and the same with the distance to $C_\text{hi}$ for what it can take. $J$ is the mass that crosses the face to the fine
  cell, $J^+$ the same and 0 if it goes the other way, $D m$ the one of the fine cell. $n$ and $g$ are for the whole
  coarse window, with $O$, $m$ and $D$ of the coarser level:
  $n = \min(\frac14 + O, 0.703)$ and $g = (1 - m\,(\max\sigma + d D\,(3 + 2 n)))/O - 1$, at least 0; then $n$ at most $g$.
- What the limit of the fine cells holds back at such a face is taken out of the sum that the coarse cell gets in its
  step 3, so that both sides agree and the total stays. The limit of the coarser level follows.
- No window ends inside one of the coarser level, as above; a window is at most 4 steps of its level, as for `"weno5"`.

A face between two levels takes the eddy viscosity of the coarse cell on both sides (`close_eddy()`), so that the
coarse cell gives no more than its own rule allows, and the largest $D + \bar\nu_t/Pr_t$ of the window takes the
place of $D$ in the limits above. The price is an error of first order at the edge, because the eddy viscosity of the finer
level is another one. With the diffusivities $D_c$ and $D_f$ of the two sides, the profile of a steady flux $q$ jumps there by about
$\tfrac14 q\,\Delta x_c\,(1/D_f - 1/D_c)$; the measured jump is 0.86 of that with `"weno5"` and 0.95 with `"fv"`. In uniform shear
along the edge, with $D_c = 2.5 D_f$ and 32 cells of the coarser level between two walls, the steady profile is off by
$5\cdot10^{-3}$ of their difference (`"lattice"`: less than $10^{-5}$).

A constant stays constant to round-off across the edges. The total $\sum\rho C$
follows the mass of the flow, which the interpolation between the levels does not
keep exactly: in closed boxes with a buoyant blob and two or three levels the total
changed by $2\cdot10^{-6}$ to $5\cdot10^{-5}$ of its value, and with a box of fine cells across strong convection
under ice by $1.1\cdot10^{-4}$, the same as the mass to $10^{-9}$. In a uniform flow, which has
no such error, it is kept to round-off.

The diffusivity of level $L$ is $2^L D$ in its own units, so the limit is
$D \le 1/(4\,d\,2^L)$ with the finest level $L$. The flux $q$ and the coefficient $h$ of a wall are the same
numbers on every level, because a finer level halves the cell and the step. The populations of the flow
keep their layout; a grid without a finite-volume scalar does the same work as
before.

## What it does not support (yet)

There is an error with a source written with `lattiflow.formula` (the plain function works), immersed (IBM) bodies, porous zones, a viscosity per cell (`set_viscosity`), two-phase flow, the adjoint and the exact tangent steps
(`ecs.tangent`, `ecs.vector_jacobian`, `ecs.optimal_perturbation`). A
finite-volume scalar has no populations (`populations(s)` raises; its state is
`fv_state(s)`, above). `Solver` cannot save it in a checkpoint; `RefinedSolver`
can. `lattiflow.ecs` takes them on a uniform grid, with a fixed window, and refuses them on a refined
grid. MPI refuses finite-volume scalars.

## Validation

`tests/test_weno.cpp`: the error on a smooth wave carried across the box
falls by more than $2^4$ per grid doubling; the density changes by
$-\nabla\cdot J$ to round-off beside walls, slip walls, moving walls and inlets (D2Q9, D3Q19, D3Q27); the total is kept to round-off
(periodic and zero-flux walls, 2D and 3D; in single precision per mass of fluid, because
rounding changes the mass of the flow by 1e-5 to 2e-5 in these tests and the total follows it); a uniform value
stays uniform; conduction between fixed-value walls is linear; case A of the
prototype (blob with a sharp edge in a uniform flow, $\kappa = 1/70000$,
$N = 128$) gives the prototype's error, with no value outside $[0, 1]$; a
lattice scalar beside a finite-volume one is unchanged bit for bit; the state
between two runs (`fv_state`, `fv_last_window`) restarts a run bit for bit, and
a run of whole fixed windows can be split.
`python/tests/test_weno_scalar.py`: the API, the errors, a constant past a
cylinder, and a short salt finger run. `python/tests/test_refined_parity.py`: one
level against `Solver`, the total and a constant across level edges, walls on a
level edge, and the restart from a checkpoint.

`python/tests/test_fv_scalar.py` checks `"fv"` in 2D and 3D, on a regular grid and on one with
two or three levels, on the CPU and the GPU. The largest values measured, in steps eps of the precision
($2^{-52}$ and $2^{-23}$):

- a constant in an unsteady flow with density waves, insulated walls and a block, 500 steps (3D: 80): changes
  by 14 eps (double) and 11 eps (single);
- the total $\sum\rho C$ in 1000 steps (3D: 200 and 60): $1.0\cdot10^{-13}$ of its value, and $1\cdot10^{-14}$ across level
  faces in a uniform stream (double); in single precision $1.3\cdot10^{-8}$ per mass of fluid, whose own mass
  changes by up to $3\cdot10^{-5}$;
- $[0, 1]$: a square wave, random squares and cubes, Zalesak's disc, random cells between walls at 0 and 1, an
  inlet that starts and a stream that meets a body, with $D$ from $10^{-9}$ to its limit: outside by
  9 eps (double) and 13 eps (single);
- order: a smooth rise and fall between two values, carried once through the box in the windows of `run()`: 2.0 to 2.2
  on the regular grid in 2D and 2.1 to 2.5 in 3D, 2.1 to 2.6 across level faces (largest error to mean error). The time
  step makes most of this error: in windows of one step the largest error is a quarter of that and the order 2.7 to
  2.8. A sine wave, whose crests the limiter flattens:
  2.1 in the mean, but 1.8 in the root mean square and 1.4 in the largest error;
- $aC + b$ at the start gives $a$ times the result plus $b$, to 9 eps for $a$ from $10^{-9}$ to $-3\cdot10^4$;
- diffusion between walls at 0 and 1: order 2.0.

`python/tests/test_scalar_schemes.py` compares one stage of every scheme with the formulas above and
checks the names, the objects and the checkpoints.

`python/tests/test_fv_walls.py` checks walls with a given flux and walls with exchange, in 2D and 3D, on the regular
grid and with two levels, on the CPU and the GPU (the order on the CPU only). The largest values measured, in
double precision where nothing else is said:

- a linear field between such walls, in a flow towards them and along them: changes by $5\cdot10^{-15}$ with every
  scheme ($3\cdot10^{-6}$ in single precision); across level faces, with the fluid at rest, by $4\cdot10^{-15}$;
- the total $\sum\rho C$ changes by the flux of the walls, to $5\cdot10^{-14}$ of its value in 400 steps;
- order 1.9 to 2.0: profiles that decay between two such walls (14 to 126 cells, and 30 and 62 with a level face in the
  middle), and a flux that follows a cosine in time. At an inlet and an outlet with a given flux or with exchange it
  is 1.8 to 2.0 from 16 to 32 cells;
- laminar flow between two plates that give the same flux: the Nusselt number is 8.2287 with 8 cells across the
  channel and 8.2337 with 16, exact $140/17 = 8.2353$;
- random cells of 0 and 1 beside a sliding wall and a block, with $D = 10^{-6}$ and 0.03: with exchange no value leaves
  $[0, 1]$ at all, with a flux into the fluid none falls below 0, with one out of it none rises above 1 (in single
  precision too);
- $h = 0$ is an insulated wall bit for bit. $h = 10^{12}$ is a wall with a fixed value to $4\cdot10^{-15}$, but not for
  `"weno5"`, which reads a second value beyond the wall ($9\cdot10^{-3}$ on random cells).

`python/tests/test_scalar_bounds.py` checks `bounds=(0, 1)` with `"weno5"`, `"fv-upwind3"` and `"fv-centered2"` in the
same cases, on the regular grid and on refined ones. Largest values measured, double precision:

- $[0, 1]$: a square, random squares and cubes, walls, a sponge, a stream that starts against a wall or a body: outside by
  9 eps, and by 16 eps in runs with random patches, streams and vortices. A channel that fills with the value 1 through its
  inlet: by 30 eps, because round-off moves a constant there (by up to 109 eps in 3200 steps; without `bounds` by up to 735);
- the total $\sum\rho C$ in 1000 steps: $1.1\cdot10^{-13}$ of its value, and $4\cdot10^{-14}$ across level faces in a
  uniform stream;
- a sine squared that touches 0 and 1, carried along the diagonal with `"weno5"`: on the regular grid the errors are those without
  `bounds`, on the CPU bit for bit, and their order is 3.1 to 3.2. Across the faces of a finer box the mean error is 1 to 2 % larger than
  without `bounds` and the largest 14 to 27 %; the orders are 2.0 and 1.9. The interpolation between the levels takes the
  free scalar out of $[0, 1]$ there, by about its error, and the limiter takes that back;
- where no share is below 1, `bounds` change no bit. One exception: on a GPU `"weno5"` with and without them differed
  by up to 4.5 eps in 40 steps, measured when only the scalar without `bounds` ran in the
  [short form](#time-one-runge-kutta-step-per-window-of-flow-steps);
- walls with exchange keep $[0, 1]$; with a given flux into the fluid nothing falls below 0, with one out of it nothing
  rises above 1, but for at most 7 eps in runs with random walls, inlets, outlets and blocks in 2D and 3D;
- single precision: outside by up to 30 eps (of $1.2\cdot10^{-7}$) in 480 steps on a refined grid. That is round-off:
  a constant drifts there by 78 to 128 eps without `bounds`.

`python/tests/test_eddy_diffusivity.py` checks the eddy diffusivity against
[exact solutions](../scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model). In flows that start
at once from random patches of walls, inlets and outlets, with $\nu_t/Pr_t$ up to 0.35 cells² per step and up to three
levels, `"fv"` stays in $[0, 1]$ to 10 eps.

**Growth of salt fingers** in uniform gradients of temperature and salt (Ra = $10^5$, density ratio 2, no walls,
temperature on the lattice, BGK), started from the fastest mode, five pairs of fingers in a box of $2H \times 2H$.
Error of the growth rate against the root of the cubic of linear theory, for three viscosities in lattice units,
that is for three time steps:

| Pr | Le | Cells per $H$ | $\nu$ = 1/2 | $\nu$ = 1/6 | $\nu$ = 1/18 |
| --- | --- | --- | --- | --- | --- |
| 1 | 100 | 32 | −9.4 % | −1.1 % | −0.22 % |
| | | 64 | −0.74 % | −0.07 % | −0.02 % |
| | | 128 | −0.02 % | −0.002 % | −0.002 % |
| 1 | 2230 | 32 | −9.3 % | −1.2 % | −0.30 % |
| | | 64 | −0.72 % | −0.09 % | −0.04 % |
| | | 128 | −0.01 % | −0.007 % | −0.007 % |
| 7 | 100 | 32 | +16.6 % | +2.2 % | +0.30 % |
| | | 64 | +4.6 % | +0.55 % | +0.09 % |
| | | 128 | +1.2 % | +0.14 % | +0.02 % |
| 7 | 2230 | 32 | +16.1 % | +2.1 % | +0.21 % |
| | | 64 | +4.4 % | +0.52 % | +0.06 % |
| | | 128 | +1.1 % | +0.13 % | +0.02 % |

- `"fv"` and `"weno5"` give the same numbers to 0.006 % of the rate: fingers that do not change with height carry nothing along the
  gradient, so the values at the faces do not enter. The salt diffusivity, $\nu$ / (Pr Le), was between $3.6\cdot10^{-6}$ and
  $5\cdot10^{-3}$ in lattice units.
- The time step makes most of the error, and it comes from the flow on its lattice: at $\nu$ = 1/2 and 64 cells per $H$ (26 per
  pair) the viscosity acts 4.4 % too weakly at this wavelength. At Pr = 1 the diffusivity of the heat does the same and the two
  errors cancel in the growth rate; at Pr = 7 it is 7 times smaller and has no such error, and they do not. The growth rate
  worked out from the update rules of the scheme agrees with every run in the table to 0.0001 % of the rate.
- On a refined grid, with a refined band across the fingers or a refined column along them and twice the cell size in the
  other half of the box, the error is that of the uniform grid of the fine cells to 0.1 % of the rate at 64 cells per $H$ and to 0.04 %
  at 128 (Pr 1 and 7, Le 100 and 2230).
- In a stream across the fingers the values at the faces do enter. `"weno5"` stays within 0.6 % with 13 cells per pair and more, and
  `"fv"` needs 51 for 1.1 %: 26 cells give −15 % and 13 give −96 % (lattice velocity 0.025,
  [table in the guide](../scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes)). The limiter makes this loss: with the same
  scheme without it (`"fv-upwind3"`) the errors are −1.1 % and −12.7 %, with the stricter limiter (`"fv-minmod"`) −33 % and −133 %: there
  the fingers decay.

## What to check when it goes wrong

- Values outside the expected range near a front: WENO-Z alone is not bounded. A jump of 0 to 1 along a grid
  line overshoots by up to 6 %, and by 13 to 14 % for a short time where it crosses into a finer level.
  `bounds=(0, 1)` prevents it, or `scheme="fv"`.
- Values outside `bounds`: they were there at the start, or a source, a wall or an inlet brought them.
- Narrow maxima get lower and fronts wider with `"fv"`: that is its limiter, which takes the value of
  the cell at every maximum and minimum. More cells across the front, or `"weno5"`.
- The total drifts: compare $\sum\rho C$ (`total_scalar`), not $\sum C$. A source
  term, an interpolated body wall or a level edge changes it, and so does a
  moving lid that has the corner cells: it pushes mass in at one corner and out
  at the other. With zero-flux walls at rest on a regular grid and no source it
  is constant to round-off.
- Slow: each window costs two or three stage kernels; with $m = 16$ this is small
  next to the flow steps, at $m = 1$ (fast flow, large $D$) it is not. On refined
  grids $m$ is at most 4 steps of the level, and 4 steps of level 0 if all finite-volume scalars have a scheme that
  keeps the bounds. Time in ms per step of level 0 (NVIDIA A30, double precision, a stream of 0.05 per step,
  $D = 10^{-4}$; 2D: 512 × 256 cells of level 0, 3D: 96 × 32 × 96, the lower half refined, on three levels a part of it
  once more):

  | Grid | flow alone | with one `"fv"` scalar | with one `"weno5"` scalar |
  | --- | --- | --- | --- |
  | 2D, two levels | 0.31 | 0.68 | 0.76 |
  | 2D, three levels | 0.73 | 1.85 | 1.90 |
  | 3D, two levels | 2.00 | 4.66 | 5.26 |
  | 3D, three levels | 6.3 | 14.4 | 15.5 |

- Slower with `bounds`: two more passes over the cells per window (on every level of a refined grid). Time in ms per step
  in the same stream, with sharp fronts (NVIDIA A30, double precision; regular grids of 1024 × 512 and 128 × 128 × 96 cells,
  the two levels as in the table above), measured before the
  [short form of the stages](#time-one-runge-kutta-step-per-window-of-flow-steps) held `bounds`:

  | Grid | `"weno5"` | `"weno5"` with `bounds` | `"fv"` |
  | --- | --- | --- | --- |
  | 2D, regular | 0.20 | 0.42 | 0.18 |
  | 3D, regular | 1.08 | 1.71 | 0.97 |
  | 2D, two levels | 0.73 | 1.45 | 0.63 |
  | 3D, two levels | 5.2 | 8.0 | 4.6 |

  With the short form these regular grids run faster on an NVIDIA RTX 2000 Ada. In single precision: with `bounds` 1.9 times
  as fast in 2D and 1.3 times in 3D, with an eddy diffusivity 1.8 and 1.5 times. In double precision at most 1.1 times.
