# Initial fields and outputs

Source: `include/lattiflow/detail/uniform/fields.hpp`

[← index](README.md) · physics: [methods §3](../methods.md#3-populations-and-precision)

Tutorial: [lbm-guide.md §4.3](../lbm-guide.md#43-what-is-stored-and-what-time-step-n-means), what is stored, and what the outputs mean.

Conversions between the populations $f_i$ (what the solver stores) and the
fields the user sets and reads (ρ, **u**).

```{image} ../pictures/fields_path.png
:alt: Left: density and velocity of a cell, set with set_fields. The equilibrium turns them into populations. Middle: the nine populations that the solver stores after the collision. Right: density and velocity read back as sums; half of the force is taken off the momentum
:width: 100%
:target: ../_images/fields_path.png
```

*What you set, what is stored and what you read. Click the picture to enlarge it.*

## Setting the initial state

### `fill_uniform<S, Exec>(f, f2, rho, ux, uy, uz)`
Sets every cell of both buffers to $f_i = f_i^{eq}(\rho, \mathbf{u})$
([equilibrium.md](equilibrium.md)). Used by `set_uniform()` and at
construction (ρ = 1, **u** = 0, so $f_i = w_i$).

### `fill_from_fields<S, Exec>(f, f2, rho, u)`
Per-cell initial state from user arrays: `rho` is (nx, ny, nz), `u` is
(dim, nx, ny, nz), both double. The equilibrium is evaluated in double and
rounded once to the storage type. Used by `set_fields()`.

Note: starting from the equilibrium sets the non-equilibrium (viscous stress)
part to zero. For flows where the initial stress matters (for example a
Taylor–Green vortex compared with an exact solution at early times), expect
a short transient.

## Reading results

### `cell_moments<S>(f, flags, table, forcing, nu, x, y, z, rho, ux, uy, uz)`
ρ and **u** of one cell, in double. `compute_moments` and `probe_cells`
both call it, so a probe returns exactly what `density()` / `velocity()`
give at that cell.

### `compute_moments<S, Exec>(f, flags, table, forcing, rho, u, nu)`
Fills ρ and/or **u** per cell (`cell_moments`), in double, in C order (pass
an empty view to skip one). The stored `f` are post-collision populations $f^*$, whose
momentum already contains the force, $\mathbf{j}^* = \mathbf{j} + \mathbf{F}$
(Guo forcing). The kernel's velocity is $\rho\mathbf{u} = \mathbf{j} + \mathbf{F}/2$
([moments.md](moments.md)), so from $f^*$ it is
$\rho\mathbf{u} = \mathbf{j}^* - \mathbf{F}/2$ (`velocity_post()` in
`forcing.hpp`). The output equals the velocity the last collision used:

- fluid cells: $\rho = \sum_i f^*_i$, $\mathbf{u} = (\mathbf{j}^* - \mathbf{F}/2)/\rho$;
- porous cells: the superficial (Darcy) velocity; $\mathbf{F}$ then includes
  the drag, so `velocity_post()` solves the same kind of quadratic as
  `porous_flow()`, with $\mathbf{j}^* - \varepsilon\mathbf{F}_b/2$ in place of
  $\mathbf{j} + \varepsilon\mathbf{F}_b/2$;
- cells of a sponge layer: $\mathbf{F}$ includes the sponge force, which
  depends on $\mathbf{u}$: `sponge_force(..., half = -1/2)` solves the
  relation ([forcing.md](forcing.md));
- boundary cells: their boundary's density and velocity from the table.

### `probe_cells<S, SS, Exec>(f, h, ns, flags, table, forcing, nu, cells, out, stored)`
Point probes: for each listed cell `cells(p, :) = (x, y, z)` writes
`out(p, :) = ρ, u_0 … u_{dim-1}, C_0 … C_{ns-1}`, with `cell_moments` and
`cell_scalar` (scalar.hpp), the per-cell code of the full outputs (`stored`:
the per-cell values of the scalars with a source term). One thread
per probe; only `out` is copied to the host. The solver uses it for
`probe()` and for `run_probes()`, which writes sample k into row k of a
(samples, cells, values) device buffer after every `every` steps and copies
the whole series back once at the end.

### `sum_populations<S, Exec>(f, flags)`
$\sum_{\text{fluid cells}} \sum_i f_i$, accumulated in double. For the flow
populations it is `total_mass()`; for scalar populations it is
`total_scalar(s)`.

### `sum_cells<Exec>(c, flags)`
$\sum_{\text{fluid cells}} c$: `total_scalar(s)` of a scalar with a source
term, whose populations sum to $C + Q/2$ ([scalar.md](scalar.md)).

### `cells_from<Real, CView, Exec>(values, nx, ny, nz, label)`
A per-cell view of the kernels (`Real`) from a device view of doubles: the
source field, the sponge rate and the target profiles.

### `shift_scalar_source<S, SS, Exec>(h, c, f, flags, table, forcing, nu, before, after, s)`
Called when the source of scalar `s` changes (`set_scalar_source`,
`set_sponge`): adds $h_i^{eq}((Q_{after} - Q_{before})/2, \mathbf{j})$ to the
stored populations of every fluid cell, with $Q$ evaluated at the stored
value `c` and the flux $\mathbf{j} = \rho\mathbf{u}$ of `cell_moments`, so
that $\sum_i h_i^* = C + Q/2$ holds for the new source and $C$ is unchanged.

### `scalar_from_populations<S, SS, Exec>(h, c, f, flags, table, forcing, nu, src, s)`
After `set_populations` of a scalar with a source: $C$ per fluid cell from
$\sum_i h_i^* = C + Q/2$ (`ScalarSources::value_post`), into `c`.

## Zero-copy views (`device_populations()`, `device_density()`, …)

These live in `solver_results.hpp` (`view_of()`); they hand out a pointer,
shape and element strides of solver memory (`DeviceArray`), which the Python
module wraps as a DLPack array (`Solver.device_array()`).

- Populations: the current buffer `f_` (or a scalar's `h`), in the storage
  precision and the backend's layout: LayoutLeft on GPUs (x fastest, stride
  1), LayoutRight on CPUs (direction i fastest). The axes are always
  (x, y, z, i); only the strides differ. `f_` and `f_next_` are swapped
  every step, so a view shows the current state only until the next `run()`
  or `set_*()`: after an odd number of steps it shows the other buffer (the
  state one step earlier). Ask for a new view after every run.
- Density / velocity / scalar: `compute_moments` / `compute_scalar` into a
  float64, C-order buffer the solver allocates on first use (one per
  quantity) and fills again on every call.

## Debugging tips

- `total_mass()` must be constant to round-off in a periodic box or one
  closed by resting walls (double precision). A drift points to a boundary
  rule or a pressure/velocity boundary (which exchange mass on purpose).
- The output velocity includes $\mathbf{F}/2$; when comparing with an
  analytical solution this is the right velocity to use.
