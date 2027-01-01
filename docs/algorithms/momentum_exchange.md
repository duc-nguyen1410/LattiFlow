# Force and torque on walls

Source: `include/lattiflow/detail/uniform/momentum_exchange.hpp`

[← index](README.md) · physics: [methods §12](../methods.md#12-force-and-torque-by-momentum-exchange)

## Idea

Every time step, populations cross the wall along the links between fluid
cells and wall cells. Each crossing carries momentum. Summing it gives the
force of the fluid on the wall (Ladd 1994; Mei et al. 2002 for curved walls).

```{image} ../pictures/wall_force.png
:alt: A circle on a grid with short lines from the fluid cells next to it into the body, each ending in a dot on the surface. One link is enlarged: one population goes into the wall, one comes back, and the wall receives the momentum of both
:width: 100%
:target: ../_images/wall_force.png
```

*The links of a body and what one of them carries. Click the picture to enlarge it.*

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

## A vessel with openings

At rest a link carries $2 w_k \rho\,\mathbf c_k$, together the pressure $\rho/3$ on the wall. Around a closed body
these pushes cancel. The wall of a vessel has holes, so at rest it would be pushed away from them. With openings
(`mark_opening()`) the pressure therefore counts from that of density 1, and a link gives

$$
\Delta\mathbf{P} = \mathbf{c}_k \left[ f^*_k(\mathbf{x}) + f_i(\mathbf{x}) - 2 w_k \right] .
$$

This is the pressure that `Simulation.pressure()` shows, 0 at rest (test `test_force_on_a_vessel_at_rest`). Without
openings nothing is taken off.

## `MomentumExchange<S, Real, ...>`

What one cell gives is `wall_force()` in `detail/cell/body_force.hpp`, the same function on both kinds of grid.
`MomentumExchange` is a Kokkos `parallel_reduce` functor that sums it over all cells; the result is 7 doubles:
$(F_x, F_y, F_z, T_x, T_y, T_z)$ and the mass that the links bring into the
fluid in one step, $\sum_{\text{links}} [f_i(\mathbf{x}) - f^*_k(\mathbf{x})]$.

| Member | Meaning |
|---|---|
| `f` | post-collision populations $f^*$ (the current buffer after a step) |
| `flags`, `table` | cell ids and boundary table |
| `link_row`, `link_q` | link fractions (empty if none) |
| `id` | the wall whose force is wanted (any boundary id) |
| `nx, ny, nz`, `centre[3]` | grid size and torque centre |
| `rest` | the density whose pressure does not count: 1 with openings, else 0 |

For each fluid cell, it loops over directions k ≥ 1; if the downstream cell
$\mathbf{x} + \mathbf{c}_k$ has the wall's id, it adds that link's
$\Delta\mathbf{P}$ and torque. Sums are in double whatever the storage
precision.

Called by `KokkosSolver::boundary_force(id, centre)` ([solver.md](solver.md)) and,
for the flow through an inlet, an outlet or an opening, by `boundary_flow(id)`.
Works for walls (a body, a channel wall, a moving lid) and for velocity and
pressure boundaries; at the other kinds `require_flow()` (`boundary_table.hpp`)
raises an error. IBM bodies use `ibm_force()` instead ([ibm.md](ibm.md)).

## Refined grids: `BlockMomentumExchange` (`detail/refined/refined_force.hpp`)

`RefinedKokkosSolver::boundary_force(id, centre)` uses the same link formula
on every level. `BlockMomentumExchange` sums `wall_force()` over the blocks of
one level: a `parallel_reduce` over the interior cells of every block, with
`interpolated_bb()` for the returning population where the cell has link
fractions ([refined_step.md](refined_step.md#curved-walls)) and `bounce_back()`
($q = ½$) elsewhere.

- **Each link once.** A link belongs to its fluid cell, and every fluid cell
  is an interior cell of exactly one block. The wall cell at the other end
  may lie in the block's halo: the halo holds the ids of the neighbours, of
  the same level or of another one, so links across block faces and level
  interfaces are found and none is counted twice.
- **Units.** A level-$L$ link carries $2^{-dL}$ of the mass of a level-0 link
  and is crossed $2^{L}$ times per level-0 step, so the link sum of level
  $L$ is multiplied by $2^{-(d-1)L}$ and the levels are added. The result is
  in level-0 lattice units (2D: per level-0 cell of depth). The torque arm
  $\mathbf{r} = \mathbf{x} + q\,\mathbf{c}_k\,2^{-L} - \mathbf{x}_c$ is in
  level-0 cells and the torque gets the same factor.
- **Time.** The populations are those at the end of the last level-0 step,
  when all levels are at the same time: an instantaneous value, as on the
  regular solver.
- **Walls at level interfaces.** A wall may lie on several levels. `build()`
  refuses only a wall whose edge cuts through a coarse cell at an interface
  (the fine cells under one coarse halo cell must have the same id,
  [refined_blocks.md](refined_blocks.md)). Every link is summed with the
  factor of its fluid cell's level, which is the bounce-back that this cell
  does in the time step.

Checks (`tests/test_refined_force.cpp`): one level equals the regular solver;
fluid at rest gives $\rho/3$ per unit area and the exact torque on walls of
level 0, 1 and 2, in 2D and 3D, also where a wall crosses an interface;
Poiseuille flow with one wall per level gives half the body force on each
wall.

## Debugging tips

- Steady Poiseuille channel with force density $G$: the total wall force
  balance the body force on the fluid: $F_x = G \times$ (number of fluid
  cells), pointing downstream (the fluid drags the walls along).
- The force is instantaneous; for unsteady flows (vortex shedding) average it
  over periods.
