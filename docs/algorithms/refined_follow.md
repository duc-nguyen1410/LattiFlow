# Adaptive refinement

Source: `detail/refined/refined_follow.hpp`, `detail/refined/refined_rebuild.hpp`, `detail/refined/refined_store.hpp`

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

A scalar can ask for small cells too, `set_adaptive_refinement(scalars={"S": 0.1})`: level $m$ is wanted where $S$ changes by more than 0.1
across one cell of level $m-1$,

$$
\max_a \left| S(\mathbf x \pm h \mathbf e_a) - S(\mathbf x) \right| \frac{h_{m-1}}{h} \;>\; \varepsilon_S .
$$

This is for salt, whose thin layers can lie where the velocity hardly changes. With `scalars` alone the vorticity does not count; with
both, one of the two is enough. `Simulation` always gives both, with 0.1 for the vorticity if you name no other limit. Neighbours in a
wall do not count. How to use it, with a picture:
[small cells where a scalar changes quickly](../user-guide/grid-refinement.md#small-cells-where-a-scalar-changes-quickly).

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

```{image} ../pictures/follow_blocks.png
:alt: Three panels. A block that stays is copied. A finer block gets each value plus its slope times a quarter of a coarse cell. A coarser block gets the mean of the fine cells
:width: 100%
:target: ../_images/follow_blocks.png
```

*The three things that can happen to a block. Click the picture to enlarge it.*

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
  has its distances per level. The blocks around a shape stay on the level of
  the shape (`AdaptiveRefinement::near`: `max_level`, or the level given with
  `add_geometry(..., max_level=)`); they are kept whole (`BlockTree::keep()`), so
  the rule cannot split them. Bodies that move:
  [below](#shapes-and-bodies-that-move);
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

What new blocks cannot do yet is listed in `can_change()`; the run stops with an
error that names it: time averages, and immersed bodies with `rebuild()` by hand
(adaptive refinement moves their blocks itself). The sections below say what
moves with the blocks for each input.

## Shapes and bodies that move

Every shape of `add_geometry` has a level (`RefinedSolver._levels` in Python,
`AdaptiveRefinement::near` in C++): the `max_level` of the rule, the level given
with `add_geometry(..., max_level=)`, or the finer level of a box of `refine`
that the shape lies in.

**A shape at rest** (cells with the id of a wall or of a porous zone). Its blocks
are made by `build()`. `set_adaptive_refinement()` checks every block that holds
cells of the shape or lies within 2 cells of them (`shapes_at_rest()`): on the
level of the shape it is kept whole; finer, or coarser with cells of the shape
inside, is an error that names the shape, its level, the level found and the
place.

**An immersed body.** Its markers force the cells within 2 cells of its box, on
one level $L$, and `check_region()` asks for 3
([refined_ibm.md](refined_ibm.md)). At a look `shape_boxes()` gives for each
body the box, in level-0 cells and per axis,

$$
\begin{aligned}
x_\text{lo} &= \frac{\lfloor c - R\rfloor - 4}{2^L} - 1 + \min(0, V n),\\
x_\text{hi} &= \frac{\lceil c + R\rceil + 5}{2^L} + 1 + \max(0, V n),
\end{aligned}
$$

with $c$ and $R$ the centre and the radius of the body in cells of level $L$,
$V$ its velocity and $n$ the steps until the next look: the 3 cells asked for,
one more, one level-0 cell, and the way of the body. `follow_flow()` refines
these boxes first, marks the regions of level $L$ under them as whole, then
applies the vorticity rule and the 2:1 balance. Before anything is changed it
checks that every such region is a block of exactly level $L$ and that no block
that must stay whole was split; else the run stops with an error.

**New blocks under a body.** The populations hold half of the body force of the
last step, and blocks that are made anew are made without it. So every block
that the markers forced in the last step must be one that stays (same level,
same place); the box above guarantees it, and `RefinedIbm::keep()` checks it.
The force field goes with the blocks; the markers, their sums and the state of
the body stay as they are.

**The earlier look.** Before a piece of the run the solver counts for how many
steps every body stays inside the cells that `check_region()` asks for, with the
sums that `move()` will make (`steps_inside()`); it runs that many steps and then
looks. For a prescribed motion the count is exact. A body on springs is asked
for one step at a time, with one cell more. The decision depends only on the
state after a step, so a run in pieces and a restart look at the same steps.

**The start.** `build()` is told that adaptive refinement follows
(`Refinement::adaptive`) and does not ask yet that an immersed body lies on one
level; `adaptive_start()` makes the blocks around the bodies from their boxes
and places each body on its level. These blocks are not among the blocks that
stay, so they become coarse again behind a body.

**Restart.** The checkpoint holds the blocks; the bodies are put on their levels
without a look at their surroundings, and their state is read. With more than
one thread a run with an immersed body repeats to round-off only, with fixed
blocks too, because the forces of the markers are added to a cell in the order
in which the threads come; with one thread every split of a run gives the same
bits.

| Check (`test_follow_bodies.py`, `test_follow_bodies_3d.py`) | Result |
|---|---|
| the same step with and without new blocks: force on the body, total mass | equal to 10⁻¹⁴ |
| force against fixed blocks at the places of the start | equal to 5 · 10⁻¹⁵ while the blocks are the same, 8 · 10⁻⁶ in the 20 steps after the first change |
| a body at rest at the last look that then moves at 0.1, `every` = 128 | the next look comes at step 82 |
| cylinder that travels 10 diameters: total mass | changes by 1.4 · 10⁻⁶ (finest level in a fixed box: 3.5 · 10⁻⁷): the edges of the levels do that, not the new blocks ([known issue 42](../known-issues.md)) |

Forces and cell updates against fixed boxes are in the
[user guide](../user-guide/grid-refinement.md#adaptive-refinement).

## With a body force

**What the arrays hold.** With a force $\mathbf F$ per unit volume and time step
of level 0, level $L$ uses $\mathbf F_L = 2^{-L}\mathbf F$ in its own step, and
with the forcing of Guo the first moment of the populations is not the momentum:

$$
\begin{aligned}
\sum_i \mathbf c_i f_i &= \rho\mathbf u - \tfrac12 \mathbf F_L && \text{before the collision, the record,}\\
\sum_i \mathbf c_i f_i^* &= \rho\mathbf u + \tfrac12 \mathbf F_L && \text{after it, the array of the step.}
\end{aligned}
$$

`velocity()` shows $\mathbf u$. The half force depends on the level, so the first
moment itself must not be moved from one level to another: a cell that takes it
from a block of level $s$ and keeps it on level $t$ would show the velocity
changed by $(\mathbf F_s - \mathbf F_t)/(2\rho)$, in every new cell, at every
change of the blocks.

**What moves.** The density and the momentum $\rho\mathbf u$ that `velocity()`
shows. At the cells that new blocks are made from, the moments before the last
collision are brought into the form of a cell without a force, with
$\mathbf d = \rho\mathbf u - \mathbf j$ ($\mathbf j$ the first moment of the
record, so $\mathbf d = \mathbf F_s/2$ for a uniform force):

$$
\mathbf j' = \mathbf j + \mathbf d = \rho\mathbf u,\qquad
S'_{ab} = S_{ab} + u_a d_b + u_b d_a,\qquad
S'_{abb} = S_{abb} + c_s^2 d_a .
$$

The second relation is the part of the second moment that Guo's source term adds
in half a step; with `forcing="first_order"` it is left out, because that term
has no second moment. The third keeps $S_{abb} - c_s^2 j_a$, the part of the
third moments that the collision relaxes. $\rho\mathbf u$ is read from the
populations of the step with the routine of the output (`block_cell_values`), so
that it is the shown value bit for bit, also for the forces of the sections
below.

The transfers are then those without a force: the mean, the slopes and the
factors $\sigma^\pm$. In the new block the populations after the collision are
built with the force $\mathbf F_t$ of the new level, by the routine that fills
the cells between the levels, so their first moment is
$\rho\mathbf u + \mathbf F_t/2$. The record of a new cell goes back to the form
of the step with $\mathbf d = -\mathbf F_t/2$.

**A fluid at rest stays at rest.** Under a uniform force balanced by the
pressure, $c_s^2\nabla\rho = \mathbf F$ and $\mathbf u = 0$, the lattice holds an
exact state at rest on each level,

$$
\begin{aligned}
f_i &= w_i\left(\rho - \tfrac32\,\mathbf c_i\cdot\mathbf F_L\right) && \text{before the collision,}\\
f_i^* &= w_i\left(\rho + \tfrac32\,\mathbf c_i\cdot\mathbf F_L\right) && \text{after it,}
\end{aligned}
$$

with $\rho$ linear in space. Its moved moments are those of a fluid at rest
without a force. A linear $\rho$ is exact under the mean and under the slopes, so
a new cell gets exactly $\rho$ at its centre, and the populations built from it
with $\mathbf F_t$ are the state at rest of the new level. No velocity appears.

| Check (`test_refined_rebuild_force.py`; double precision, CPU and GPU) | Result |
|---|---|
| the same boxes again (`rebuild(..., always=True)`), D2Q9, D3Q19, D3Q27 | the run without it, bit for bit |
| one change of the blocks in a flow with a force, 11 cases (2 and 3 levels, every collision model, LES, `first_order`, periodic and closed, 2D and 3D): change of the sum of `density()` over the mass | 2.7 · 10⁻¹⁷ (CPU), 3.0 · 10⁻¹⁷ (GPU) at most |
| the same, sum of `density() * velocity()` | 3.8 · 10⁻¹⁸ (CPU), 3.2 · 10⁻¹⁸ (GPU) at most |
| closed box at rest, force balanced by the pressure, 3 levels, 40 changes in 2D and 10 in 3D: largest velocity | 3.9 · 10⁻¹⁶ to 1.2 · 10⁻¹⁵ with blocks that change |
| channel from rest driven by a force, 2D, `max_level=2`, against the uniform grid of the finest level, over the largest velocity | level 0 alone 3.05 · 10⁻⁴, adaptive 8.10 · 10⁻⁵ |

## Scalars

**On the lattice.** Per scalar a cell holds the populations $h_i$ (D2Q5 or
D3Q7). Before the last collision $m = \sum_i h_i$ and
$\mathbf J = \sum_i \mathbf c_i h_i$; the collision relaxes towards
$h_i^{eq} = w_i\,C\,(1 + \mathbf c_i\cdot\rho\mathbf u/c_s^2)$ with the mass flux
$\rho\mathbf u$ of that collision. Two things move to new blocks, per scalar:

- $C$, the value that `scalar()` shows (with a source $Q$: $C = m + Q/2$);
- $\mathbf N = \mathbf J - m\,\rho\mathbf u$, the part of the flux beyond the
  equilibrium, $\mathbf N = -\tau_s c_s^2\,\nabla C$ per cell of a level.

A new coarser cell takes the mean of both over its fine cells, new finer cells
the value of the coarse cell plus slope times $\pm\tfrac14$, so the sum of $C$
over the cells, weighted with their volume, stays to round-off. $\mathbf N$ is
then multiplied by $\tau_{s,t}\,\Delta x_t/(\tau_{s,s}\,\Delta x_s)$: the same
gradient of $C$ on the new level. The populations after the collision are

$$
h_i^* = w_i\left[\,C_e\left(1 + \frac{\mathbf c_i\cdot\rho\mathbf u}{c_s^2}\right)
        + (1 - \omega_s)\,\frac{\mathbf c_i\cdot\mathbf N}{c_s^2}\right],
\qquad C_e = C + Q/2,
$$

which is the rule of the halo cells between two levels, so a new block starts as
if it had been filled by its neighbours.

**Buoyancy.** The force of a cell is
$\mathbf F = \mathbf F_0 + \sum_s \mathbf b_s\,(C_s - C_{s,\mathrm{ref}})$. The
collision of step $k$ used the scalar of step $k - 1$, the outputs use that of
step $k$, so "first moment plus half a force" is not the momentum of the
outputs. Therefore the momentum that `velocity()` shows is what moves, as with a
uniform force, and the momentum of the last collision, needed for $\mathbf N$,
is the mean of the first moments before and after it,
$\rho\mathbf u_\text{coll} = (\mathbf j + \mathbf j^*)/2$, which holds whatever
the force was. The populations of a new cell are made with the force of its own
new scalar values.

With a uniform scalar the buoyancy is a uniform force, and a fluid at rest stays
at rest to round-off. With a linear scalar the density of the state at rest is a
parabola. The mean of the fine cells of a parabola is not its value at the
coarse centre, neither in a change of the blocks nor at the faces between fixed
levels, so a small velocity appears in both, of the same order.

The first blocks, which `set_adaptive_refinement()` makes from the initial flow
before the first step, get the initial values set again on them: the run starts
from the state that the same blocks, given as boxes of `refine`, start with.

**Finite-volume schemes** (`scheme="fv"`, `"weno5"`). Such a scalar keeps the sum
of $\rho C$ over the cells, so the move is exact in $\rho C$, not in $C$:

- a coarser cell gets the mean of $\rho C$ of its fine cells, and
  $C = (\rho C)/\rho$ with the mean density, which the flow moves in the same
  way;
- a finer cell gets $\rho C$ from the coarse value and its slopes, with the
  factors $\pm\tfrac14$ that the density gets, so that the fine values add up to
  the coarse one; then $C = (\rho C)/\rho$ with the new density of the fine cell.

The slopes are limited, for every scheme. The fine cells of a coarse cell move
towards the coarse value by one common factor $\theta \in [0, 1]$,
$C_\text{fine} = C_c + \theta\,(C_\text{slope} - C_c)$, with the largest
$\theta$ for which all of them lie between the smallest and the largest $C$ of
the coarse cell and its face neighbours. One factor for all fine cells keeps the
sum. So new blocks give no cell a value beyond those that were around it: bounds
that a scheme keeps are kept through a change of the blocks, and a scheme
without bounds (`"weno5"`) gets no new overshoot from it.

Not moved are the values of the step before, which the scheme uses for its time
step on finer levels, and the tables of the scheme. They are made anew, as after
`set_scalar()`: the windows of all levels start together at the change of the
blocks. The buoyancy of a finite-volume scalar is a force per cell: blocks that
stay keep the force of their last step, new blocks get
$\mathbf b\,(C - C_\mathrm{ref})$ of their new values.

| Check (`test_refined_rebuild_scalars.py`, `test_refined_rebuild_fv.py`; double precision) | Result |
|---|---|
| one change of the blocks, 13 cases (2D and 3D, every collision model, LES, sources, closed box): change of the sums of `density()`, `density() * velocity()` and `scalar()` | 2.7 · 10⁻¹⁷, 3.2 · 10⁻¹⁸ and 4.3 · 10⁻¹⁷ of the totals at most |
| closed box at rest under gravity, uniform scalar, 3 levels, 40 changes (2D) and 8 (3D): largest velocity | 1.9 · 10⁻¹⁵ at most |
| the same with a linear scalar (gradient 0.02 per cell), 2D | 3.9 · 10⁻⁸ with blocks that stay, 6.4 to 7.0 · 10⁻⁸ with blocks that change |
| warm spot that rises in a closed box, 3 changes, against the uniform fine grid | scalar 1.65 · 10⁻², velocity 6.2 · 10⁻³; level 0 alone 3.50 · 10⁻² and 1.22 · 10⁻² |
| heated cavity with `Simulation`, Ra = 10⁴, Pr = 0.71: Nusselt number after 6400 steps, adaptive and level 1 everywhere | 2.20742 and 2.20741 |

Between the changes the total of a scalar is not kept to round-off on a refined
grid, with blocks that stay and with blocks that change alike: the faces between
two levels do that ([known issue 37](../known-issues.md)).

## Forces that depend on the place or on the velocity

A force per cell, a sponge layer, a drag, a rotation and a Brinkman field. The
stored populations of level $L$ hold
$\mathbf j^* = \rho\mathbf u + \mathbf F_L/2$ with the force of the cell.

1. What moves exactly is still $\rho$ and the $\rho\mathbf u$ that `velocity()`
   shows, with the second moments of a cell without a force. The old cell takes
   its half force out: body force, buoyancy, the force per cell, and the force
   of the layer $-\sigma\rho\,(\mathbf u - \mathbf u_t)$, which is solved
   together with the velocity.
2. Mean (coarser) and slopes (finer) of $\rho$ and $\rho\mathbf u$, as without a
   force.
3. The new cell puts its own half force in: the force per cell at the new cell
   (the function of the user evaluated at its centre, times $2^{-L}$ of the new
   level) and the force of the layer from the moved momentum, with the rate and
   the target of the new cell. This is explicit, because $\rho\mathbf u$ is
   known, and a later `velocity()` of the new cell returns the moved
   $\rho\mathbf u$ exactly.
4. Scalars that a layer pulls: their value $C$ moves; the populations of a
   lattice scalar in a new cell hold $C + Q/2$ with the source of the new cell.

Rate, targets and the force per cell are inputs, not state: they are kept block
by block and evaluated anew in new blocks. A fluid at rest under a force per
cell that its pressure balances has $\rho\mathbf u = 0$ in every cell; the moved
momentum is 0 and the new cells get exactly the half force of their place, so it
stays at rest to round-off. A flow with the target velocity of a layer feels no
force and stays uniform through changes of the blocks inside the layer
(`test_refined_rebuild_sponge.py`).

**What was set after the last step.** The populations hold half of the force and
of the layer of the last step, and only one set of them moves with the blocks. A
new force per cell is put aside while the blocks move and is given again on the
new blocks: the same bits as with the force given after the change. A new sponge
layer, drag, rotation or Brinkman field cannot move with the blocks before a
step has used it: `rebuild()` by hand refuses with "run at least one step with
it before the blocks change". With `set_adaptive_refinement()` this does not
occur.

## Porous zones

In a porous cell the equilibrium holds the porosity ($f^{eq}$ with
$\mathbf u\mathbf u/\varepsilon$), and the stored momentum holds the drag of the
cell, which depends on the level through the viscosity and the cell size. The
move of the moments between two levels knows neither, and a zone must not touch
a face between two levels on fixed blocks either. So the blocks of a zone, and
those beside them, are never made anew: they are copied as they are, and a step
with new blocks elsewhere leaves the same bits in the zone.

A porous shape of `add_geometry` is held like a body at rest, on its level; a
zone of `add_porous` keeps the level of the start; `rebuild()` with boxes that
would change the level of a zone gives an error that names the zone. A porous
shape that moves has no cells of its own: it is a body without markers, under
the rules of [shapes and bodies that move](#shapes-and-bodies-that-move).

| Check (`test_refined_rebuild_porous.py`; channel 96 × 64 with a porous cylinder of radius 4, porosity 0.6, permeability 20) | Result |
|---|---|
| velocity through the zone over $U$: finest level everywhere, level 0, levels that follow | 0.7928, 0.7892, 0.7928 |
| largest difference of the velocity from the finest level everywhere: level 0, levels that follow | 6.0 · 10⁻² $U$, 1.1 · 10⁻³ $U$ |
| shape with `max_level` 1, 2, 3 (rule: 2): velocity in the zone against a box of that level that stays | 8.4, 3.0 and 4.4 · 10⁻⁵ $U$ |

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
