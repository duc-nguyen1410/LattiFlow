# Level coupling — `detail/refined_moments.hpp`, `detail/level_coupling.hpp`

[← index](README.md) · overview: [refinement.md](refinement.md) · physics: [methods §14](../methods.md#14-grid-refinement-refinedsolver)

Populations cannot be copied between levels: their non-equilibrium part
scales with τΔx, which differs by a factor of about 2 between levels. The
refined solver sends **moments** across an interface and rebuilds the
populations on the other side.

## Moment records: `refined_moments.hpp`

| Name | What it does |
|---|---|
| `raw_moments<S>(f, m)` | record of one cell: ρ, **j**, second moments $S_{ab} = \sum_i c_{ia}c_{ib}f_i$, third moments $S_{abb}$ (+ $S_{xyz}$ in 3D); `kMoments` = 8 (2D) or 17 (3D). All linear in f, so records can be averaged and interpolated |
| `kRecord<D>` | record length: the flow moments, then per scalar $C$ and $\mathbf{J} = \sum_i \mathbf{c}_i h_i$ |
| `Buoyancy` | force of a level: $\mathbf F = 2^{-L}(\mathbf f_0 + \sum_s \mathbf b_s C_s)$, from a record or a cell |
| `StoreMoments` | kernel: pulls the pre-collision state of every interface cell (`mom_cells`) from the post-collision populations and writes its record into `mom_new`; boundary cells get rest-state records |

Each level keeps two record arrays, `mom_old` (time t) and `mom_new`
(t + Δt), so a finer level can interpolate in time.

## Rebuilding populations: `rebuild()`

$$f^*_i = f^{eq}_i(\rho, \mathbf u) + (1-\omega_t)\,\sigma\,f^{neq}_i + \text{Guo source}(\mathbf F_t)$$

with the regularised non-equilibrium part

$$\Pi^{neq}_{ab} = S_{ab} - \rho c_s^2\delta_{ab} - \rho u_a u_b,\qquad
f^{neq}_i = \frac{w_i}{2c_s^4}\,Q_{iab}\Pi^{neq}_{ab} + \text{third-order Hermite part},$$

and $\sigma = \tau_t\Delta x_t / (\tau_s\Delta x_s)$ (source s, target t;
Dupuis & Chopard 2003). $\mathbf u$ includes the source level's half force.
`third_order()` gives the third-order Hermite part (on D3Q19, which has no
corner velocities, the orthogonal combinations $H_{abb}\pm H_{acc}$ are used).
It matters with a body force: it carries momentum across an interface
parallel to the flow.

## Filling the halo: `HaloFill`

| Direction | Steps |
|---|---|
| coarse → fine | time interpolation $(1-w)\,m_{old} + w\,m_{new}$ ($w$ = 0 for the first fine sub-step, ½ for the second); linear space interpolation with gradients from the coarse cell's face neighbours (`stencil`; one-sided next to walls; a neighbour inside the refined region is the average of its fine cells, converted to coarse scaling by `to_coarse()`: stress and third-order parts rescaled, momentum shifted by the force difference); `rebuild` with $\sigma_{c\to f} = \tau_L/(2\tau_{L-1})$ |
| fine → coarse | average of the $2^d$ fine records; `rebuild` with $\sigma_{f\to c} = 2\tau_L/\tau_{L+1}$ |

Scalars go the same way: `rebuild_scalars()` rebuilds $h_i$ from $C$,
$\mathbf J$ and the rescaled non-equilibrium flux $\mathbf J - C\mathbf u$.

## A force that changes during a run

The stored populations hold half a step of the force, $\mathbf F_L/2$ with
$\mathbf F_L = 2^{-L}\mathbf F$, so on one level a force changed by
$\mathbf D$ starts half a step after the last one: the next step gains
$(\mathbf F_{old} + \mathbf F_{new})/2$. On a finer level half a step is
shorter and the new force would start earlier than on level 0.
`start_changed_force()` (`refined_impl.hpp`) writes the state at the change as
that of the velocity $\mathbf u - \mathbf D/2\rho$ with the new force. The
populations of level 0 are then unchanged, and

$$\mathbf j^*_L \mathrel{-}= \tfrac12(1 - 2^{-L})\,\mathbf D,\qquad
\mathbf j_{record} \mathrel{-}= \tfrac12(1 + 2^{-L})\,\mathbf D ,$$

with the second moments of the new momentum and the scalar fluxes
$\mathbf J \mathrel{-}= C\mathbf D/2\rho$. The next level-0 step then gains the
same on every level.

## A given force per cell

`set_body_force_field` goes the same way as the sponge, through `BlockSources`
(member `sponge.ff`, the level-0 force times $2^{-L}$). `StoreMoments` and
`HaloFill` know a force $\mathbf f_0$ that is uniform apart from buoyancy, so
`StoreMomentsForce` and `HaloFillForce` (`refined_step.hpp`) run them cell by
cell with the force of that cell added to $\mathbf f_0$: the force of the
record's own cell when it is written, that of the halo cell when it is read.
For a uniform field this is the uniform force exactly. For a smooth one the
difference between the two is a linear interpolation error, second order like
the interpolation of the moments. Where the force jumps within one coarse cell
of an interface, the velocity read there is off by half the jump times the
coarse time step.

## Sponge layers and scalar sources

With `set_sponge` or `set_scalar_source` the kernels take the level's
`BlockSources` (`refined_moments.hpp`): the regular solver's `Forcing` (sponge
part) and `ScalarSources` on per-cell fields of the level, with the rates of
the level ($2^{-L}$ × the level-0 values).

A cell in a sponge has $\rho\mathbf u = \mathbf j + \mathbf F/2$ with
$\mathbf F = \mathbf F_b - \sigma\rho(\mathbf u - \mathbf u_t)$, and a scalar
with a source has $C = \sum_i h_i + Q/2$. `StoreMoments` writes the record in
the form a cell without them has, so that everything above reads it unchanged:

$$\mathbf j' = \rho\mathbf u - \mathbf F_b/2,\qquad
S'_{abb} = S_{abb} + c_s^2 (j'_a - j_a),\qquad
C,\qquad \mathbf J' = \mathbf J + \tfrac{Q}{2}\,\rho\mathbf u .$$

($\mathbf F_b$: body force and buoyancy, the force `Buoyancy::from_record`
gives.) The record then holds the velocity and the scalar value themselves,
which are the same on every level, and it does not depend on the rates.
`HaloFill` adds what belongs to the target cell: `add_sponge()` adds
$-\sigma_t\rho(\mathbf u - \mathbf u_t)$ with the rate and target at the halo
cell to the target force of `rebuild()`, and `rebuild_scalars()` builds the
equilibrium part from $C + Q_t/2$. The rates and targets are stored for every
padded cell, so a layer or a source region may cross an interface.

Halo cells with a boundary id get no `HaloFill` entry (`make_tables()` in
`refined_layout.hpp`): only their id is read, except for a convective
outflow cell, whose ghost populations the block keeps itself
([outflow.md](outflow.md)).

## Debugging tips

- Spurious waves at an interface: check the scale factors (`scale_c`,
  `scale_f`, set in `fill_halos()`), and the time weight `w`.
- A mass leak at an interface: compare `total_mass()` over many steps
  (`test_refined`, "Mass").
- A Poiseuille channel refined along the flow must keep the parabola across
  the interface (`test_refined`, the along-flow case).
