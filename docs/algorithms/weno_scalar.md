# Finite-volume scalars with WENO5-Z

Source: `include/lattiflow/detail/weno_scalar.hpp` (the face fluxes and one
Runge-Kutta stage), `include/lattiflow/detail/link_flux.hpp` (the mass flux)
and `include/lattiflow/detail/solver_impl.hpp` (`advance_fv()`, the windows of
flow steps). Selected with
`add_scalar(diffusivity, scheme="weno5")` (Python) or
`add_scalar(diffusivity, ScalarScheme::Weno5)` (C++). How to use it:
[../scalar-porous-guide.md](../scalar-porous-guide.md#28-sharp-scalars-the-weno5-scheme).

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

- $C_f$ is the fifth-order WENO-Z value at the face (Borges et al. 2008) from
  the upwind side (the sign of $J$): `weno5z_face(a, b, c, d, e)` with the
  upwind cell `c`, smoothness indicators $\beta_k$, $\tau_5 = |\beta_0 -
  \beta_2|$, weights $d_k\,(1 + (\tau_5/(\beta_k + 10^{-20}))^2)$ with
  $d = (0.1, 0.6, 0.3)$. In single precision the ratio is capped at $10^{15}$
  so that its square cannot overflow beside a flat region.
- The diffusive flux is central (second order).

Every face flux is computed once for each of its two cells from the same
values, so what leaves one cell enters the next: the total of $\rho C$ changes only
by the sources and the fluxes through walls.

## Walls, bodies, inlets and outlets

Along each axis a cell looks up to three cells away. The first boundary cell
there closes the fluid at the face before it: a domain wall, or a step of the
staircase of cells of a body. `fv_wall()`, `fv_divergence()` and `fv_cell_fluxes()`
hold the rules, for both solvers. $C$ is the value of the cell beside the face.

| Scalar boundary | Mass flux $J_w$ of the face | Flux through the face, along the axis (boundary on the high side) | Ghost values |
| --- | --- | --- | --- |
| zero flux | 0 | 0 | $C_\text{mirror}$ |
| fixed value $C_w$, wall | 0 | $-2D\,(C_w - C)$ | $2C_w - C_\text{mirror}$ |
| fixed value $C_w$, velocity inlet | $\rho_w u_w$, as the flow gets it | $J_w C_w$ (inwards) or $J_w C$ (outwards), $-2D\,(C_w - C)$ | $C_w$ |
| fixed value $C_w$, pressure boundary or outlet | from $E$ | as for a velocity inlet | $C_w$ |
| outflow | from $E$ | $J_w C$ | $C_\text{mirror}$ |

- Ghost values are mirrored about the face; only the faces near a boundary
  read them. Every value that a flux needs is set also where the fluid is one
  or two cells wide, for example in a notch of a staircase.
- Backflow at an outflow carries the value $C$ of the last cell, as for the
  lattice scalars: it brings no new value into the domain.
- A velocity inlet with zero flux of the scalar lets nothing through.

`fv_divergence()` gives the mass $E$ to the wall faces of the cell: velocity
boundaries take $\rho_w u_w$, pressure boundaries and outlets share the rest.

**Bodies with an interpolated wall** (`add_geometry`, resting). The wall of the
flow lies between the cells, the wall of the scalar on their faces, and the
interpolation does not keep the mass of the flow exactly. There $E \ne 0$ without a
face to carry it, and it takes the value $C$ of its cell. A constant stays
constant to round-off; in exchange these cells do not keep the total exactly.
The same holds for two bodies that touch only at an edge, where the flow passes
diagonally between them.

## Time: one SSP-RK3 step per window of flow steps

`advance_fv(steps)` replaces the flow loop when a solver has a finite-volume
scalar:

1. `fv_window()`: the density $\rho_0$, and from the largest components of
   $\mathbf{j} = \rho\mathbf{u}$ the window
   $m = \min\left(16, \max\left(1, \lfloor 0.5 / \textstyle\sum_\text{axes}
   \max|j_\text{axis}| \rfloor\right)\right)$, also at most
   $\lfloor 1/(4\,d\,D) \rfloor$ ($d$ the dimension) and at most the steps
   left in this `run()`. The CFL number of one window is then about 0.5 at most.
2. `fv_midpoint()`: the flow feels the buoyancy at the middle of the window
   (`ScalarField::c_mid`), extrapolated from the values now and one window ago,
   $C + \frac{m}{2 m_\text{prev}}(C - C_\text{prev})$; after `set_scalar`, $C$.
3. The $m$ flow steps run, with the lattice scalars as usual
   (`LatticeScalarsOnly` leaves the finite-volume scalars out of the kernel).
   After each one `fv_add_links()` adds the mass that its links carried to $J$.
   It runs two kernels: one with the short form for the cells without a boundary
   cell among their neighbours, one with the rules for walls for a list of the
   others. `fv_find_near()` makes the list, once after every change of the cell ids.
4. `fv_exchange()`: $E$ and the density $\rho_1$ at the end of the window.
5. `fv_rk3()`: SSP-RK3 (Shu & Osher) over the window, one kernel (`WenoStage`)
   per stage. With $R$ the sources and fluxes of the whole window and
   $\rho_{1/2} = (\rho_0 + \rho_1)/2$:
   $\rho_1 C^{(1)} = \rho_0 C^n + R(C^n)$,
   $\rho_{1/2} C^{(2)} = \tfrac34 \rho_0 C^n + \tfrac14 (\rho_1 C^{(1)} + R(C^{(1)}))$,
   $\rho_1 C^{n+1} = \tfrac13 \rho_0 C^n + \tfrac23 (\rho_{1/2} C^{(2)} + R(C^{(2)}))$.

A window never crosses the end of a `run(steps)` call: the last one is
shortened, so the values after `run(n)` are at step $n$.

The diffusion limit: RK3 is stable on the negative real axis up to about
2.51, and the central Laplacian reaches $4dD$ per unit time, so
$m \cdot 4dD \le 1$ keeps a margin. `add_scalar` refuses $D > 1/(4d)$.

## Sponge layers

In a sponge layer the source is $Q + \sigma\,(C_t - C)$, with the rate
$\sigma$ per flow step and the target $C_t$ of `set_sponge`, in every
Runge-Kutta stage. The window is then at most $1 / (4 \max \sigma)$ steps.

## Refined grids

Source: `include/lattiflow/detail/refined_weno.hpp` (arrays and tables) and
`refined_weno_advance.hpp` (kernels, compiled once per lattice and block size). Every level takes one
SSP-RK3 step per window of $m_L$ of its own flow steps. `fv_windows()` chooses them at the start of each
window of level 0: $m_L$ is 4, 2 or 1, at most $2\,m_{L-1}$, on level 0 at most the steps left in
`run()`, and

$$ m_L \max_\text{cells} \sum_a |\rho u_a| \le \tfrac12, \qquad 4\,d\,m_L\,2^L D \le 1,
   \qquad m_L \max\sigma_L \le \tfrac14 . $$

A window therefore ends with, or inside, one of the coarser level, and all are closed at the end of
`run()`. As on a regular grid, the result depends slightly on how the steps are split over calls of
`run()`, but not on reading fields between them. In a window:

1. the flow steps of the level, with the buoyancy at the middle of the window in its force per cell,
   $C + \frac{m}{2 m_\text{prev}}(C - C_\text{old})$; `fv_links()` adds up $J$ and takes
   $\rho_0$ in the first, $E$ and $\rho_1$ in the last;
2. after the last one, before the finer level goes on, three stages; before each one the halo of three cells is filled: from
   neighbours of the same level, from the coarser level (a conservative
   parabola in space, linear in time through its last two values, extrapolated while
   its own window is still open), and from the finer level (mean of the $2^d$
   cells, extrapolated in time from its last two values, because the finer level
   moves after the coarser one);
3. when the finer level has reached the end of the window, the coarse cells beside it are
   corrected (refluxing): the mass and the scalar that they gave through the shared
   face are replaced by the means of what the fine cells took,
   $C = (\rho_1 C + \sum\Delta F) / (\rho_1 + \sum\Delta J)$.

A constant stays constant to round-off across the edges. The total $\sum\rho C$
follows the mass of the flow, which the interpolation between the levels does not
keep exactly: in closed boxes with a buoyant blob and two or three levels the total
changed by $2\cdot10^{-6}$ to $5\cdot10^{-5}$ of its value. In a uniform flow, which has
no such error, it is kept to round-off.

The diffusivity of level $L$ is $2^L D$ in its own units, so the limit is
$D \le 1/(4\,d\,2^L)$ with the finest level $L$. The populations of the flow
keep their layout; a grid without a finite-volume scalar does the same work as
before.

## What it does not support (yet)

`run()` raises for immersed (IBM) bodies, porous zones, Flux and Robin scalar
boundaries, two-phase flow, the adjoint and ECS steps. A finite-volume scalar
has no populations (`populations(s)` raises). `Solver` cannot save it in a
checkpoint; `RefinedSolver` can. MPI refuses `scheme="weno5"`.

## Validation

`tests/test_weno.cpp`: the error on a smooth wave carried across the box
falls by more than $2^4$ per grid doubling; the density changes by
$-\nabla\cdot J$ to round-off beside walls, slip walls, moving walls and inlets (D2Q9, D3Q19, D3Q27); the total is kept to round-off
(periodic and zero-flux walls, 2D and 3D; in single precision per mass of fluid, because
rounding changes the mass of the flow by 1e-5 to 2e-5 in these tests and the total follows it); a uniform value
stays uniform; conduction between fixed-value walls is linear; case A of the
prototype (blob with a sharp edge in a uniform flow, $\kappa = 1/70000$,
$N = 128$) gives the prototype's error, with no value outside $[0, 1]$; a
lattice scalar beside a finite-volume one is unchanged bit for bit.
`python/tests/test_weno_scalar.py`: the API, the errors, a constant past a
cylinder, and a short salt finger run. `python/tests/test_refined_parity.py`: one
level against `Solver`, the total and a constant across level edges, walls on a
level edge, and the restart from a checkpoint.

Salt fingers in uniform gradients at Le = 100 (64 cells per unit length, temperature on
the lattice): the growth rate is 0.01 % below linear theory on the regular grid and
0.06 % below with a refined band.

## What to check when it goes wrong

- Values outside the expected range near a front: WENO-Z is not bounded;
  there is no limiter. A jump of 0 to 1 along a grid line overshoots by up to
  6 %, and by 13 to 14 % for a short time where it crosses into a finer level.
- The total drifts: compare $\sum\rho C$ (`total_scalar`), not $\sum C$. A source
  term, an interpolated body wall or a level edge changes it, and so does a
  moving lid that has the corner cells: it pushes mass in at one corner and out
  at the other. With zero-flux walls at rest on a regular grid and no source it
  is constant to round-off.
- Slow: each window costs three stage kernels; with $m = 16$ this is small
  next to the flow steps, at $m = 1$ (fast flow, large $D$) it is not. On refined
  grids $m$ is at most 4.
