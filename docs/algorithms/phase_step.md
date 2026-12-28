# Two-phase time step — `include/lattiflow/detail/uniform/phase_step.hpp`

[← index](README.md) · physics: [methods §18](../methods.md#18-two-phase-flow-conservative-phase-field)

Tutorial: [multiphase-guide.md §4](../multiphase-guide.md#4-one-time-step-as-the-code-does-it), the two-phase time step explained and checked against NumPy.

The regular solver's time step after `add_phase_field()`. The flow buffers
`f_` / `f_next_` hold the hydrodynamic populations $g_i$; the phase field has
its own pair `ph_h_` / `ph_h_next_` on the same lattice. One step is two
kernels:

```mermaid
flowchart LR
    A["PhaseSum<br/>φ = Σ h_i after streaming<br/>(every fluid cell)"] --> B["PhaseStreamCollide<br/>stream g, h · walls ·<br/>phase_cell()<br/>(phase_field.md)"]
    B --> C["swap g and h buffers"]
```

The first kernel is needed because the gradients at a cell use $\phi$ of the
neighbours *at the same time level*; with one kernel they would be one step
old on some neighbours and new on others.

## Functions

### `phase_nbr<S>(i, sign, x, y, z, nx, ny, nz, xs, ys, zs)`
Neighbour $\mathbf{x} - \mathbf{c}_i$ (`sign = -1`, upstream, for streaming)
or $\mathbf{x} + \mathbf{c}_i$ (`sign = +1`, for gradients), periodic wrap.

### `PhaseSum<S, Real, FView, CView, FlagView>`
$\phi(\mathbf{x}) = \sum_i h_i$ with $h_i$ pulled from $\mathbf{x} - \mathbf{c}_i$
(bounce-back $h^*_{\bar i}(\mathbf{x})$ when that cell is a wall), stored in
`phi`. Boundary cells are skipped.

### `PhaseStreamCollide<S, Real, FView, CView, FlagView, TableView, Model, OwnIds>`
For every fluid cell: pulls $g_i$ and $h_i$, applies `phase_boundaries()`,
then `phase_cell()` with `phi_nb(i)` = $\phi(\mathbf{x} + \mathbf{c}_i)$ (own
$\phi$ at walls), writes $g^*$, $h^*$ to the second buffers and $p$,
$\mathbf{u}$ to `p_out`, `ux_out`, `uy_out`, `uz_out`. `Model` is `BgkOnly` or
`CollisionModel` (Config::collision). `OwnIds` is the id of the cell itself, as in
[`step_cells()`](time_step.md#step_cells-a-short-form-for-most-cells).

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
`run_phase_steps()` (`solver_advance.hpp`) runs the two kernels and swaps; `density()`,
`velocity()`, `pressure()`, `phase()` and `device_density()` /
`device_velocity()` read `compute_phase_outputs()`. `phase_check_support()`
refuses, before a run, what the two-phase step does not handle (scalars,
porous zones, pressure boundaries, IBM or interpolated bodies, LES).
