# Adaptive refinement — `detail/refined_follow.hpp`, `detail/refined_rebuild.hpp`, `detail/refined_store.hpp`

[← index](README.md) · overview: [refinement.md](refinement.md) · how to use it: [grid refinement guide](../user-guide/grid-refinement.md#adaptive-refinement)

With adaptive refinement (dynamic refinement, `set_adaptive_refinement()`) the levels
follow the flow: the solver looks at the flow every few time steps, decides
where it needs small cells, and changes its blocks. Between two changes
nothing differs from a grid with fixed blocks: the same kernels run on the same
kinds of tables. Two parts can be read on their own: **where** a level is
wanted (`find_boxes()`), and **how** the blocks change without a change of the
flow (`change_blocks()`). With two fluids the finest level follows their
interface instead of the vorticity: [refined_phase.md](refined_phase.md).

```{image} ../pictures/adaptive_refinement.png
:alt: A loop of three steps, run, look at the flow, change the blocks, and three sketches: a block that becomes four, fine blocks that reach downstream, and the blocks that stay
:width: 100%
:target: ../_images/adaptive_refinement.png
```

*The loop and its rules, in the words of the user guide. Click the picture to enlarge it.*

## Where a level is wanted: `refined_follow.hpp`

A cell of size $h$ is too large when the velocity changes too much across it.
For a flow of speed $U$ level $m$ is wanted where a cell of level $m-1$, of size
$h_{m-1} = 2^{1-m}$ level-0 cells, would have

$$
\left|\nabla \times \mathbf u\right| h_{m-1} \;>\; \varepsilon\, U
$$

(in 2D $\left|\partial v/\partial x - \partial u/\partial y\right|$).
$\varepsilon$ is `vorticity` and $U$ is `velocity` of `set_adaptive_refinement()`. The left side
is the measure of [Gerris](https://gerris.dalembert.upmc.fr/gfsadaptvorticity.html)
(vorticity times cell size over the largest speed). The kernel `FindVortices`
evaluates it in every fluid cell, with differences between the neighbours in the
fluid (one-sided beside a wall).

Three additions make a useful rule of it:

| | What is done | Why |
|---|---|---|
| a level stays | where level $m$ is there already, the limit is $\tfrac12 \varepsilon U$ (`kKeepLevel`) | else a vortex near the limit gets and loses its blocks from one time to the next |
| margin | the region reaches further by the way $\mathbf u\,\Delta t$ that the flow goes until the next time, and by one level-0 cell on every side | the vortex must not leave the fine cells before the solver looks again |
| fixed blocks | the blocks that are there when `set_adaptive_refinement()` is called stay on their level or become finer | boxes of the user, bodies, outlets (below) |

`find_boxes()` returns the regions as boxes, one per block and level, and
`change_blocks()` makes the blocks from them with the 2:1 balance of
[refined_blocks.md](refined_blocks.md). Another rule needs nothing but other boxes.

## New blocks during a run: `refined_rebuild.hpp`

Between two level-0 steps every level is at the same time $t$. The next step
reads two things: the populations after the collision at time $t$ in the
interior cells, and the moment records of the cells beside another level
([level_coupling.md](level_coupling.md)). Both follow from the moments *before*
that collision, so these moments are what a new block receives.

| Step | Where | What |
|---|---|---|
| 1 | host | `BlockTree`: the new blocks; `TransferPlan`: which old blocks each new one is made from; `make_tables()`: halo entries, neighbours, records, stencils |
| 2 | host → device | all tables in one copy (`Store`) |
| 3 | device | `StoreMoments`: the moments in the old blocks that new ones are made from, and of the cells that now need a record |
| 4 | device | `MeanOfFine`: a block that becomes coarser |
| 5 | device | `FromCoarse`: a block that becomes finer |
| 6 | device | `FillBlocks`, `FillRecords`: populations and records; a block that stays is copied, bit for bit |

**Coarser.** Each moment is the mean of the fine cells of a coarse cell, four in 2D
and eight in 3D.

**Finer.** The fine cells lie at $\pm\tfrac14$ in every direction around the centre
of their coarse cell, so each moment $m$ is interpolated linearly,

$$
m_{\text{fine}} = m + \tfrac14\left(\pm \delta_x m \pm \delta_y m \,(\pm \delta_z m)\right),
\qquad \delta_x m = \tfrac12\left(m_{i+1} - m_{i-1}\right),
$$

with a one-sided difference beside a wall or a coarser level. The fine values
have the mean $m$ again. Density and momentum are therefore the same before and
after a change of the blocks, to round-off.

**Other level, other relaxation time.** The part of the moments beyond
equilibrium is multiplied by a factor, from the level $s$ it was on to its new
level $t$, as in the [coupling between levels](level_coupling.md)
(`LevelChange`):

$$
\sigma^{\pm} = \frac{\tau^{\pm}_t \,\Delta x_t}{\tau^{\pm}_s \,\Delta x_s},
$$

$\sigma^+$ for the second moments (the stress) and $\sigma^-$ for the third ones.
With BGK and HRR both are the same. TRT and MRT have a relaxation time $\tau^-$ of
their own, and with LES $\tau^+$ has the eddy viscosity of the cell
(`neq_scales()`). `rebuild()`, `rebuild_model()` or `rebuild_hrr()` then makes the
populations after the collision. `test_refined_rebuild_models.py` compares every
moment of new blocks with these formulas.

**The order of the blocks** is the one that `build()` gives. A run that changed
its blocks goes on exactly as one that was set up with these blocks and the same
populations and records (test `test_a_rebuilt_grid_steps_like_a_new_one`).

## Bodies, walls and outlets

A cell must not turn from a wall into fluid. `same_ids()` compares the ids of
the old and the new cells, and an error names the first difference. This leaves
three cases:

- a wall on the faces of level-0 cells, a free-slip side, an inlet: the blocks
  may change;
- a body: its surface has other cells on every level, and an interpolated wall
  has its distances per level. The blocks at a body stay on `max_level`
  (`Refinement::near`);
- an outlet of the kind `pressure_extrapolated`, `outflow` or `zero_gradient`:
  its condition acts at the first fluid cell, which has another place on every
  level. A change of the level there moves the outlet by a quarter of a cell or
  more, and that sends a sound wave through the flow. In the wake of a cylinder at
  Re = 100 the fast noise in the lift coefficient was 5 to 8 · 10⁻³ (root mean
  square); it is 10⁻⁴ since the blocks beside such an outlet keep the level that
  they have when `set_adaptive_refinement()` is called (`AdaptiveRefinement::keep`). `BlockTree::keep()`
  also marks the regions whose split would split them too by the 2:1 balance;
  `refine()` leaves those whole. A `pressure` outlet acts at the face itself and
  has no such jump.

What `rebuild()` cannot do yet is listed in `can_change()`; the run stops with an
error that names it: scalars, forces, immersed bodies, porous zones, sponge layers,
a Brinkman field, time averages.

## Memory

`Store` (`refined_store.hpp`) keeps the memory of the tables, records and
moments, and grows it by a quarter more than needed, so that a change of the
blocks seldom asks for new memory. The new populations go into the array of the
last step, which is free once the moments are read from it: there is no third
array. A level that outgrows its two arrays gives them back one after the other,
each as soon as nothing reads it any more, before the larger one is made. Whether
the memory is there is checked before that: if not, the run stops with an error
and the solver keeps the old blocks.

## What it costs

One look reads the populations of every cell once and sends at most
`max_level` boxes per block to the CPU. A change of the blocks makes the tables
on the CPU and the new values on the device. `solver._c.adaptive_report()` gives
the seconds of each part: `find` (looking), `leaves` and `tables` (which blocks,
their neighbours, on the CPU), `arrays` (memory) and `transfer` (new values).
`docs/user-guide/cylinder_follow.py` prints their share of the run time: 7 to 12 %
on an NVIDIA A30 for its grids of 70 000 to 180 000 cells, about 5 % for the sphere
of `sphere_follow.py` with 6 to 11 million. On grids with few blocks the share is
larger: the steps are short, and the tables still take about a millisecond. A
larger `every` makes it smaller.

## Debugging tips

- `solver._c.adaptive_report()` gives the number of looks and of changes and the
  seconds in each part.
- `test_refined_rebuild.py` changes the blocks of a uniform flow, of a shear
  layer and of a vortex by hand: start there when a change of the blocks is
  visible in the flow.
- Speckles in the velocity of coarse blocks beside a fine wake are not from the
  change of the blocks: they appear on fixed grids too when a coarse level runs at
  τ close to 1/2.
