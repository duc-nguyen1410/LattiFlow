# Force and torque on walls — `include/lattiflow/detail/momentum_exchange.hpp`

[← index](README.md) · physics: [methods §12](../methods.md#12-force-and-torque-by-momentum-exchange)

## Idea

Every time step, populations cross the wall along the links between fluid
cells and wall cells. Each crossing carries momentum. Summing it gives the
force of the fluid on the wall (Ladd 1994; Mei et al. 2002 for curved walls).

For a link from fluid cell $\mathbf{x}$ along $\mathbf{c}_k$ into a wall cell,
$f^*_k(\mathbf{x})$ goes into the wall and $f_i(\mathbf{x})$ ($i = \bar k$)
comes back, so the wall receives

$$
\Delta\mathbf{P} = \mathbf{c}_k \left[ f^*_k(\mathbf{x}) + f_i(\mathbf{x}) \right],
\qquad
\mathbf{F} = \sum_{\text{links}} \Delta\mathbf{P},
\qquad
\mathbf{T} = \sum_{\text{links}} \mathbf{r} \times \Delta\mathbf{P},
$$

with the torque arm $\mathbf{r} = \mathbf{x}_w - \mathbf{x}_c$ from the chosen
centre $\mathbf{x}_c$ to the wall point $\mathbf{x}_w = \mathbf{x} + q\,\mathbf{c}_k$
($q = ½$ without link data).

The returning $f_i$ is computed by the **same** rule as in the time step
(`bounce_back()`, then `interpolated_bb()` where link fractions exist,
[boundary.md](boundary.md)), so the force is consistent with the boundary
condition the fluid actually feels.

## `MomentumExchange<S, Real, ...>`

A Kokkos `parallel_reduce` functor over all cells; the result is 6 doubles
$(F_x, F_y, F_z, T_x, T_y, T_z)$.

| Member | Meaning |
|---|---|
| `f` | post-collision populations $f^*$ (the current buffer after a step) |
| `flags`, `table` | cell ids and boundary table |
| `link_row`, `link_q` | link fractions (empty if none) |
| `id` | the wall whose force is wanted (any boundary id) |
| `nx, ny, nz`, `centre[3]` | grid size and torque centre |

For each fluid cell, it loops over directions k ≥ 1; if the downstream cell
$\mathbf{x} + \mathbf{c}_k$ has the wall's id, it adds that link's
$\Delta\mathbf{P}$ and torque. Sums are in double whatever the storage
precision.

Called by `KokkosSolver::boundary_force(id, centre)` ([solver.md](solver.md)).
Works for any boundary id: a body, a channel wall, a moving lid. IBM bodies
use `ibm_force()` instead ([ibm.md](ibm.md)).

## Debugging tips

- Steady Poiseuille channel with force density $G$: the total wall force
  balance the body force on the fluid: $F_x = G \times$ (number of fluid
  cells), pointing downstream (the fluid drags the walls along).
- The force is instantaneous; for unsteady flows (vortex shedding) average it
  over periods.
