# Level coupling

Source: `detail/refined/refined_moments.hpp`, `detail/refined/level_coupling.hpp`

[← index](README.md) · overview: [refinement.md](refinement.md) · physics: [methods §14](../methods.md#14-grid-refinement-refinedsolver)

Populations cannot be copied between levels: their non-equilibrium part
scales with τΔx, which differs by a factor of about 2 between levels. The
refined solver sends **moments** across an interface and rebuilds the
populations on the other side.

```{image} ../pictures/level_edge.png
:alt: Two rows of three steps: from coarse to fine cells (moments, interpolate, build populations) and from fine to coarse cells (moments, average, build populations), each with a sketch of the halo cells
:width: 100%
:target: ../_images/level_edge.png
```

*The two directions at a glance, for BGK without a force. The sections below give the rule with a force and
for the other collision models. Click the picture to enlarge it.*

## Moment records: `refined_moments.hpp`

| Name | What it does |
|---|---|
| `raw_moments<S>(f, m)` | record of one cell: ρ, **j**, second moments $S_{ab} = \sum_i c_{ia}c_{ib}f_i$, third moments $S_{abb}$ (+ $S_{xyz}$ in 3D); `kMoments` = 8 (2D) or 17 (3D). All linear in f, so records can be averaged and interpolated |
| `kRecord<D>` | record length: the flow moments, then per scalar $C$ and $\mathbf{J} = \sum_i \mathbf{c}_i h_i$ |
| `Buoyancy` | force of a level: $\mathbf F = 2^{-L}(\mathbf f_0 + \sum_s \mathbf b_s C_s)$, from a record or a cell |
| `StoreMoments` | kernel: pulls the pre-collision state of every interface cell (`mom_cells`) from the post-collision populations and writes its record into `mom_new`; boundary cells get rest-state records |

Each level keeps two record arrays, `mom_old` (time t) and `mom_new`
(t + Δt), so a finer level can interpolate in time. Between two level-0 steps
`mom_new` is part of the state: it holds moments from before the last
collision, which the populations no longer contain, and `mom_old` is
overwritten at the next step. `interface_cells(level)`,
`interface_records(level)` and `set_interface_records(values, level)` read and
set it for the fluid cells; `set_populations` alone derives it anew.

On a CPU the kernel of the time step writes the records on the way, from the
populations that it has streamed anyway
([refined_step.md](refined_step.md#rows-on-a-cpu)), and
the numbers of a record lie side by side in memory, because the interpolation
reads whole records. On a GPU the same number of all records lies side by side.
A checkpoint file has the order of the GPU in both cases.

At the start there is no last collision. `fill_flow()` and `fill_scalar()`
therefore write two states: the current buffer after a collision
($\mathbf j^* = \rho\mathbf u + \mathbf F_L/2$) and the old buffer before it
($\mathbf j = \rho\mathbf u - \mathbf F_L/2$, $\sum_i h_i = C - Q_L/2$), and the first
records are read from the old one. Records read from the current buffer would
hold one extra step of the force, $\mathbf F_L = 2^{-L}\mathbf F$, which
differs between the levels.

## Rebuilding populations: `rebuild()`

$$f^*_i = f^{eq}_i(\rho, \mathbf u) + (1-\omega_t)\,f^{neq,t}_i + \text{Guo source}(\mathbf F_t)$$

with the regularised non-equilibrium part

$$\Pi^{neq}_{ab} = S_{ab} - \rho c_s^2\delta_{ab} - \rho u_a u_b,\qquad
f^{neq}_i = \frac{w_i}{2c_s^4}\,Q_{iab}\Pi^{neq}_{ab} + \text{third-order Hermite part},$$

and $\sigma = \tau_t\Delta x_t / (\tau_s\Delta x_s)$ (source s, target t;
Dupuis & Chopard 2003). $\mathbf u$ includes the source level's half force.
$f^{neq,t}$ is $f^{neq}$ with its parts converted to the target level: the
third-order part is multiplied by $\sigma$, the stress by `rescale_stress()`,

$$\Pi^{neq,t} = \sigma\left[\Pi^{neq} + \tfrac12(\mathbf u\mathbf F_s + \mathbf F_s\mathbf u)\right]
 - \tfrac12(\mathbf u\mathbf F_t + \mathbf F_t\mathbf u) ,$$

because a force adds $-\tfrac12(\mathbf u\mathbf F + \mathbf F\mathbf u)$ to
$\Pi^{neq}$ whatever τ is; only the stress of the velocity gradients is
proportional to $\tau\Delta x$. Rescaling all of it with σ left an error at the
level edge proportional to $\mathbf u\mathbf F$. With `forcing="first_order"` a
force adds nothing to $\Pi^{neq}$: the argument `half` of `rescale_stress()` is
0 instead of ½, and so is the same factor in `HaloFill::to_coarse()`, which
converts the fine neighbours of a coarse cell for the gradients.
`third_order()` gives the third-order Hermite part (on D3Q19, which has no
corner velocities, the orthogonal combinations $H_{abb}\pm H_{acc}$ are used).
It matters with a body force: it carries momentum across an interface
parallel to the flow.

**TRT and MRT** rescale the even and the odd part with their own relaxation
times (`neq_scales()`, `rebuild_model()`). They also need a bound on Λ on
every level (`bounded_lambda()`), the same as on a regular grid:

$$\Lambda_L = \min\!\left(\Lambda,\; s\left(\tfrac1{10} + 20 s\right)\right),\qquad
s = \tau_L - \tfrac12 .$$

With a fixed Λ the odd relaxation time $\tau_- = \tfrac12 + \Lambda/s$ grows
without limit as τ → ½ (139 at τ = 0.50135). The third-order part of f is about
$-\tau_- c_s^2\,\partial_b(\rho u_a u_a)\,\Delta x$; at such a $\tau_-$ it is as
large as the momentum, and it differs by a factor of 4 between two levels. A
shear flow through an interface then gets a spurious cross-flow proportional
to $\tau_-$ that ends in NaN. Other factors for the halo cells do not cure it:
the run with edges across the layers failed with the odd part rescaled by
$\tau_-\Delta x$, by 1, by the factor of the even part, and with the odd part
set to zero. The default
Λ = 3/16 is below the bound for τ ≥ 0.6, so nothing changes there. The two
numbers are fits to runs of a tanh shear layer through an interface (80 × 192
cells, U = 0.05 and 0.1): with Λ = 3/16 it ended in NaN for τ ≤ 0.51 (U = 0.05)
and τ ≤ 0.53 (U = 0.1); with the bound, TRT and MRT are stable and their
cross-flow follows BGK's from τ = 0.505 up. Below τ ≈ 0.501 BGK itself fails in
this flow at U = 0.1. The price is the exact wall position of TRT: with a
smaller Λ the error of a channel flow is of second order, like BGK's, instead
of zero. BGK has $\tau_- = \tau_+$ and is not affected. Test: `tests/test_refined_stability.cpp`.

**HRR** takes everything beyond the second moments from the stress
$a_1 = \Pi^{neq} + \tfrac12(\mathbf u\mathbf F + \mathbf F\mathbf u)$, so
`rebuild_hrr()` rescales $a_1$ with $\sigma$, drops the third-order part of the
record and collides the halo cell with the HRR collision at its σ parameter
equal to 1 (a halo cell has no velocity gradient of its own; to leading order
$a_1$ is the stress of the strain rate that σ < 1 blends in).

## Filling the halo: `HaloFill`

| Direction | Steps |
|---|---|
| coarse → fine | time interpolation $(1-w)\,m_{old} + w\,m_{new}$ ($w$ = 0 for the first fine sub-step, ½ for the second); linear space interpolation with gradients from the coarse cell's face neighbours (`stencil`; one-sided next to walls; a neighbour inside the refined region is the average of its fine cells, converted to coarse scaling by `to_coarse()`: stress and third-order parts rescaled, momentum shifted by the force difference); `rebuild` with $\sigma_{c\to f} = \tau_L/(2\tau_{L-1})$ |
| fine → coarse | average of the $2^d$ fine records; `rebuild` with $\sigma_{f\to c} = 2\tau_L/\tau_{L+1}$ |

Scalars go the same way: `rebuild_scalars()` rebuilds $h_i$ from $C$,
$\mathbf J$ and the rescaled non-equilibrium flux $\mathbf J - C\mathbf u$.

`HaloFill` fills one halo cell. A GPU runs it for every cell. A CPU runs
`FillCells` (`refined_rows.hpp`), which takes 16 halo cells at a time:

1. The moments, cell by cell, with the functions of `HaloFill` (`coarse_at()`,
   `neighbour()`, `slope()`, `mean_of_fine()`). The $2^{d-1}$ or more halo
   cells in one coarse cell share its record and its gradients, which are
   computed once.
2. The populations of the 16 cells in a loop with vector instructions, with
   `neq_scales()` and `rebuild()`, `rebuild_model()` or `rebuild_hrr()`.

Both call the same functions, so a change of a formula in `level_coupling.hpp`
holds for both. A new step in `HaloFill::operator()` needs its place in
`FillCells::cells()` too. Scalars with an eddy diffusivity (`EddyModel`) are filled by
`HaloFill` on a CPU too.

### Scalars with an eddy diffusivity

The filter width of the Smagorinsky model is the cell of each level, so the diffusivity
$D + \nu_t/Pr_t$ jumps at the edge between two levels, in physical units by up to a factor of four. The flux of
the scalar is the same on both sides of such an edge, and its gradient jumps. The rescaling above assumes
the same gradient on both sides, therefore `add_eddy()` changes it for these scalars. With $e = \nu_t/(c_s^2 Pr_t)$ of
the source cell, $r = \Delta x_t/\Delta x_s$, and $\tau_{0,t}$, $\tau_{0,s}$ the values of $D$ alone,

$$
\tau_s = \tau_{0,s} + e,\qquad \tau_t = \tau_{0,t} + r\,e,\qquad
k = \frac{\tau_s - ½}{\tau_t - ½},\qquad \sigma = \frac{\tau_t}{\tau_s}\,k .
$$

$k$ is the ratio of the two gradients, each per cell of its own level, for the same flux; without a jump
$k = r$, which is the formula above. The centre of the halo cell lies half a cell beyond the edge, where the
gradient is $kG$ and not $rG$, so $C$ there changes by

$$
\Delta C = \pm\tfrac12\,(k - r)\,G,\qquad G = -\frac{J_n - C j_n}{c_s^2\tau_s},
$$

with $n$ the axis across the edge, $G$ the gradient per cell of the source level, and + where the halo cell lies above the edge.
With uniform shear along the edge, the steady profile of the scalar between two walls then has an error below
$10^{-5}$ of their difference (`test_steady_flux`).

The flow has no such correction: with LES the shear stress jumps at a level edge
([known issue 38](../known-issues.md)).

## A force that changes during a run

The stored populations hold half a step of the force, $\mathbf F_L/2$ with
$\mathbf F_L = 2^{-L}\mathbf F$, so on one level a force changed by
$\mathbf D$ starts half a step after the last one: the next step gains
$(\mathbf F_{old} + \mathbf F_{new})/2$. On a finer level half a step is
shorter and the new force would start earlier than on level 0.
`start_changed_force()` (`refined_forcing.hpp`) writes the state at the change as
that of the velocity $\mathbf u - \mathbf D/2\rho$ with the new force. The
populations of level 0 are then unchanged, and

$$\mathbf j^*_L \mathrel{-}= \tfrac12(1 - 2^{-L})\,\mathbf D,\qquad
\mathbf j_{record} \mathrel{-}= \tfrac12(1 + 2^{-L})\,\mathbf D ,$$

with the second moments of the new momentum and the scalar fluxes
$\mathbf J \mathrel{-}= (C - C_\text{ref})\,\mathbf D/2\rho$, with $C_\text{ref}$ the
`reference` of the scalar. The next level-0 step then gains the same on every level.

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
S'_{ab} = S_{ab} + \tfrac12(u_a F_{s,b} + F_{s,a} u_b),\qquad
S'_{abb} = S_{abb} + c_s^2 (j'_a - j_a),\qquad
C,\qquad \mathbf J' = \mathbf J + \tfrac{Q}{2}\,\rho\mathbf u .$$

($\mathbf F_s = \mathbf F - \mathbf F_b$: the sponge force, drag or rotation;
$\mathbf F_b$: body force and buoyancy, the force `Buoyancy::from_record`
gives.) The record then holds the velocity and the scalar value themselves,
which are the same on every level, and it does not depend on the rates.
With `forcing="first_order"` a force adds nothing to the second moments, so $S'_{ab} = S_{ab}$.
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
