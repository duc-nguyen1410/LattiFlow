# Two-phase time step

Source: `include/lattiflow/detail/uniform/phase_step.hpp`, `detail/cell/phase_volumes.hpp`

[← index](README.md) · physics: [methods §18](../methods.md#18-two-phase-flow-conservative-phase-field)

Tutorial: [multiphase-guide.md §4](../multiphase-guide.md#4-one-time-step-as-the-code-does-it), the two-phase time step explained and checked against NumPy.

The regular solver's time step after `add_phase_field()`. The flow buffers
`f_` / `f_next_` hold the hydrodynamic populations $g_i$; the phase field has
its own pair `ph_h_` / `ph_h_next_` on the same lattice. One step is two
kernels, and a third, small one if there are walls:

```{image} ../pictures/phase_order.png
:alt: Three steps on the same cells above a wall. PhaseSum: the phase of every fluid cell is the sum of its populations h after streaming. wall_phase: the phase behind the wall from the contact angle, only for cells beside a wall. PhaseStreamCollide: the gradients of the phase from the eight neighbours, surface tension, and the collision of g and h
:width: 100%
:target: ../_images/phase_order.png
```

*One step. At its end the buffers of $g$ and of $h$ are swapped. Click the picture to enlarge it.*

The first kernel is needed because the gradients at a cell use $\phi$ of the
neighbours *at the same time level*; with one kernel they would be one step
old on some neighbours and new on others.

With `scheme="weno5"` there are no $h_i$. `PhaseMove` takes the place of `PhaseSum` and moves $\phi$ by finite
volumes, and `PhaseStreamCollide` works on $g$ alone.

## Functions

### `phase_nbr<S>(i, sign, x, y, z, nx, ny, nz, xs, ys, zs)`
Neighbour $\mathbf{x} - \mathbf{c}_i$ (`sign = -1`, upstream, for streaming)
or $\mathbf{x} + \mathbf{c}_i$ (`sign = +1`, for gradients), periodic wrap.

### `PhaseSum<S, Real, FView, CView, FlagView>`
$\phi(\mathbf{x}) = \sum_i h_i$ with $h_i$ pulled from $\mathbf{x} - \mathbf{c}_i$
(bounce-back $h^*_{\bar i}(\mathbf{x})$ when that cell is a wall), stored in
`phi`. Boundary cells are skipped.

### `PhaseMove<S, Real, CView, FlagView>`
$\phi$ one step later by finite volumes, from $\phi$, $\mathbf u$ and $\mathbf s$ of the last step:
`phase_volume_step()` on every fluid cell.

### `phase_volume_step<S>(M, phi, s, u, wall)` (`detail/cell/phase_volumes.hpp`)
Formula (2.8) of the [multiphase guide](../multiphase-guide.md#27-the-same-equation-by-finite-volumes) for one cell:
the transport through its faces with the WENO-5 value (`WenoFaces`, [weno_scalar.md](weno_scalar.md)), and the flux
of the mobility along the links. The four functions return the values at a distance `(dx, dy, dz)`; the step reads
3 cells to each side along the axes (`kPhaseReach`).

### `wall_phase()` (`solver_phase.hpp`)
For the fluid cells beside a wall: $\phi$ behind the wall on each link that ends in it, by `phase_in_wall()`
([phase_field.md](phase_field.md)). The list of these cells is made once for a geometry (`CellValues`,
`detail/cell/cell_values.hpp`). It is a kernel of its own because the same rule inside `PhaseStreamCollide` slowed
down all cells: on an A100 the speed fell by 21 % in 2D and by 30 % in 3D.

### `PhaseStreamCollide<S, Real, FView, CView, FlagView, TableView, Model, OwnIds, Walls, Volumes>`
For every fluid cell: pulls $g_i$ and $h_i$, applies `phase_boundaries()`,
then `phase_cell()` with `phi_nb(i)` = $\phi(\mathbf{x} + \mathbf{c}_i)$ (at walls the
value of `wall_phase()`), writes $g^*$, $h^*$ to the second buffers and $p$,
$\mathbf{u}$ to `p_out`, `ux_out`, `uy_out`, `uz_out`. `Model` is `BgkOnly` or
`CollisionModel` (Config::collision). `Walls` is set when there are boundary cells. With `wall_phase()` and the
read of its values a step takes 2 % longer in 2D and 6 % longer in 3D (A30), so runs without walls have a kernel
without that read. `OwnIds` is the id of the cell itself, as in
[`step_cells()`](time_step.md#step_cells-a-short-form-for-most-cells). With `Volumes` there is no $h$, and the
vector $\mathbf s$ of each cell goes to `s_out` for the next `PhaseMove`.

### `fill_phase<S, Exec>(g, g2, h, h2, phi, p, u, flags, values, pres, pp)`
Initial state from $\phi$ and $p$ (`pres`; an empty view means $p = 0$),
fluid at rest: $h_i = w_i\phi$, $g_i = w_i p^*$ with $p^* = 3p/\rho(\phi)$,
in both buffers. Boundary cells get $\phi = p = 0$. With gravity, start
from the hydrostatic pressure: from $p = 0$ the column sloshes in sound
waves that the fluids hardly damp (in the rising-bubble benchmark they made
the bubble velocity oscillate by ±30 %). `Simulation.set_phase` computes a
start pressure that holds for any arrangement of the two fluids
([methods, section 18](../methods.md#18-two-phase-flow-conservative-phase-field)).

### `compute_phase_outputs<S, Exec>(phi, p, u, flags, table, pp, phi_out, rho_out, p_out, u_out)`
Outputs in double, C order: $\phi$, $\rho(\phi)$, $p$ and $\mathbf{u}$ of the
last step (empty view = skip). Boundary cells report $\phi = 0$,
$\rho = \rho_L$, $p = 0$ and the wall velocity.

## In the solver (`solver_phase.hpp`)

`add_phase_field()` allocates `ph_h_`, `ph_h_next_`, `ph_phi_`, `ph_p_`,
`ph_u_[3]` and sets $\phi = 0$; `set_phase()` calls `fill_phase()`;
`run_phase_steps()` (`solver_advance.hpp`) runs the kernels and swaps; `density()`,
`velocity()`, `pressure()`, `phase()` and `device_density()` /
`device_velocity()` read `compute_phase_outputs()`. `phase_check_support()`
refuses, before a run, what the two-phase step does not handle (scalars,
porous zones, pressure boundaries, IBM or interpolated bodies, LES).

With `scheme="weno5"` the arrays `ph_phi_next_` and `ph_s_[3]` take the place of `ph_h_` and `ph_h_next_`: 26 values
per cell in all instead of 41 with D2Q9, and 47 instead of 81 with D3Q19. `ph_wall_` holds the values behind the
walls.
