# Initial fields and outputs — `include/lattiflow/detail/fields.hpp`

[← index](README.md) · physics: [methods §3](../methods.md#3-populations-and-precision)

Conversions between the populations $f_i$ (what the solver stores) and the
fields the user sets and reads (ρ, **u**).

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

### `compute_moments<S, Exec>(f, flags, table, forcing, rho, u, nu)`
Fills ρ and/or **u** per cell, in double, in C order (pass an empty view to
skip one). The formulas are those of the kernel ([moments.md](moments.md)),
including the half force, so the output equals the velocity the collision
used:

- fluid cells: $\rho = \sum_i f_i$, $\mathbf{u} = (\mathbf{j} + \mathbf{F}/2)/\rho$;
- porous cells: the superficial (Darcy) velocity from `porous_flow()`;
- boundary cells: their boundary's density and velocity from the table.

### `sum_populations<S, Exec>(f, flags)`
$\sum_{\text{fluid cells}} \sum_i f_i$, accumulated in double. For the flow
populations it is `total_mass()`; for scalar populations it is
`total_scalar(s)`.

## Debugging tips

- `total_mass()` must be constant to round-off in a periodic box or one
  closed by resting walls (double precision). A drift points to a boundary
  rule or a pressure/velocity boundary (which exchange mass on purpose).
- The output velocity includes $\mathbf{F}/2$; when comparing with an
  analytical solution this is the right velocity to use.
