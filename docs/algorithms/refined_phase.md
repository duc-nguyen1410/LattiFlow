# Two fluids on a refined grid

Source: `detail/refined/refined_phase.hpp`, `detail/refined/refined_phase_follow.hpp`

[← index](README.md) · the model: [phase_field.md](phase_field.md) · levels: [refinement.md](refinement.md) · how to use it: [two-fluid guide](../user-guide/two-phase.md#small-cells-only-around-the-interface)

Two fluids need small cells at their interface, and mostly nowhere else. So the
finest level lies around the interface, and every block of a coarser level holds
**one** fluid, in 2D and in 3D.

```{image} ../pictures/phase_levels.png
:alt: A bubble of light fluid in heavy fluid on three levels of blocks. The smallest blocks lie around the interface. The blocks far inside and outside hold one fluid each. The edge of the finest level lies at least 12 fine cells beside the interface
:width: 100%
:target: ../_images/phase_levels.png
```

*A bubble on three levels. Green: the edge of the finest level. Click the picture to enlarge it.*

| | Phase φ | What a cell stores | Kernel |
|---|---|---|---|
| finest level | from 0 (light) to 1 (heavy) | populations $g_i$ (pressure, velocity) and $h_i$ (phase) | `PhaseSumBlocks`, `PhaseInterfaceStep`: the two kernels of [phase_step.md](phase_step.md) |
| coarser levels | 0 or 1, the same in the whole block (`Level::phase.fluid`) | $g_i$ | `PhaseBulkStep`: one density, one viscosity |

With `scheme="weno5"` the interface moves by [finite volumes](../multiphase-guide.md#27-the-same-equation-by-finite-volumes)
here too. `PhaseMoveBlocks` then takes the place of `PhaseSumBlocks`, and in place of the $h_i$ (9 in 2D, 19 or 27 in
3D) a cell keeps $\mathbf s$ and $\mathbf u$ of the last step: 4 numbers in 2D, 6 in 3D. A wall has its contact angle as on the uniform grid.

The interface never crosses the edge of a level. What crosses it is the flow of
one fluid, and for that the coupling of [level_coupling.md](level_coupling.md)
is enough. With one level only, the solver gives the numbers of the regular one
to round-off from the same start (test `test_one_level_is_the_regular_solver`). With a
force the starts differ: the regular solver begins half a step of it late.

## The units of a level

Level $L$ has the cell size and the time step $2^{-L}$ of level 0. A velocity
is the same number on every level, and so is $p^* = 3p/\rho$. The
others change:

| Quantity | On level $L$, from its value on level 0 |
|---|---|
| kinematic viscosity, mobility | $2^{L}$ times |
| surface tension | $2^{L}$ times |
| gravity, body force | $2^{-L}$ times |
| interface width $W$ | given in cells of the **finest** level |

`add_phase_field()` of `Solver` takes all values but the width in units of level 0.
`Simulation` converts them.

**TRT and MRT** limit Λ in every cell, on the finest level with the relaxation time of
the cell (`PhaseCollision`): Λ ≤ s(½ + 20 s) with s = τ − ½ (`bounded_lambda()` with
`kLeastTwoFluids`). For one fluid the first number is 1/10
([level coupling](level_coupling.md)). The regular solver with two fluids uses Λ as given.
The limit lies between two faults, both seen in runs:

| Limit | Dam break, 32 fine cells per width, one adaptive level | Edges of a level |
|---|---|---|
| s(1/10 + 20 s), up to 0.5.0 | NaN at Re 500, 1000 and 2000; the regular grid of fine cells runs at Re 500 and 1000 | good |
| Λ as given | NaN at Re 500 | NaN: 15 of 45 random flows with τ from 0.502 to 0.510 on level 0 |
| s(½ + 20 s) | runs at Re 500 and 1000; at Re 2000 NaN, as on the regular grid | good: no random flow in NaN that the regular grid of fine cells can run |

Each fluid alone flows as in the refined solver of one fluid, to 0.3 % (TRT) and 0.5 % (MRT) of the speed of the wall (test
`test_each_fluid_alone_flows_as_in_the_solver_of_one_fluid`). `run()` stops with an error when the
flow is not finite.

## Across the edge of a level

A halo cell gets the moments of $g$ before the collision, as for one fluid:
$p^*$, $\mathbf j$, and the second and third moments, 8 numbers in 2D and 17 in 3D. `phase_change_level()` keeps
$p^*$ and $\mathbf u$ and multiplies the part beyond equilibrium by
$\tau_t \Delta x_t / (\tau_s \Delta x_s)$ (third moments: with the relaxation time of
the odd moments). The force has no second moment in this model, so no part of it
needs a correction.

**It is $p$ that must be the same on both sides, not $p^*$.** Near the edge of
the finest level φ is close to 0 or 1, but not equal to it. At a density
ratio of 1000, φ = 10⁻⁵ in the light fluid changes ρ by 1 %, and $p^*$ with
it. `PhaseRecords` therefore converts $p^*$ to that of the pure fluid at the
same $p$.

## A force that changes

The stored populations hold half a step of the force. So a step of level 0 with the new force
$\mathbf F_1$ after one with $\mathbf F_0$ adds $(\mathbf F_0 + \mathbf F_1)/2$ there. With
$\mathbf F_1$ in all its $2^L$ steps, level $L$ would gain more by

$$
\tfrac12\,(1 - 2^{-L})\,(\mathbf F_1 - \mathbf F_0) ,
$$

and with a force that changes in every step these differences add up: an error of first order in
the time step. So on the finer levels the force goes linearly from $\mathbf F_0$ to $\mathbf F_1$
during the step of level 0. `phase_params(L, t)` and `phase_bulk(L, f, t)` give it at the time $t$
from 0 to 1. Each level then gains $(\mathbf F_0 + \mathbf F_1)/2$ (test
`test_a_force_that_changes_acts_at_the_same_time_on_every_level`). The refined solver of one fluid
reaches this by a change of the stored state
([level coupling](level_coupling.md#a-force-that-changes-during-a-run)).

Within a step of the coarser level the velocity then goes with the square of the time, while the
halo of the finer level takes the records $\mathbf j = \mathbf u - \mathbf a/2$ linear in time. At the
fraction $w$ of the step, $\mathbf j$ plus half of the acceleration at $w^2$ (not at $w$) is the velocity
at $w$, and `phase_step()` uses this one. Two fluids that fall together under
$\mathbf g \cos \omega t$ then have the velocity of the trapezoidal rule on every level, to round-off.

## The outputs between two steps

The velocity and the pressure are computed again from the populations before the last step, with
the force, the fluids and the walls of this step (`TwoFluids::last`, the inputs at $t = 0$). A new
force, a new velocity of a wall or new fluids do not change them before the next step (test
`test_the_outputs_are_those_of_the_last_step`). As on the uniform grid, the density is that of the
fluids set now, and a cell of a wall shows the velocity of the wall set now.

## The amount of light fluid

On the uniform grid the sum of φ over all cells is kept to round-off. The size
of the bubble is not. In the bulk

$$
\partial_t \varphi = -\varphi\, \nabla\cdot\mathbf u ,
$$

and $\nabla\cdot\mathbf u$ is of the order of the Mach number squared, not zero.
So φ in the heavy fluid drifts away from 1, by up to 8 · 10⁻⁴ in case 1 and 1.6 · 10⁻³
in case 2 of the [rising bubble](../examples/rising_bubble.md) (64 cells across it), and the
bubble holds the opposite amount: its area grows by 0.36 to 0.55 % in case 1 and by 0.35 to
1.02 % in case 2 (64 to 256 cells).

In the coarser blocks φ is 0 or 1 by definition, so nothing drifts there. The
price: what flows through the edge of the finest level is not balanced by itself.
`keep_light()` adds up the light fluid, $\sum (1-\varphi)$ over the finest level
plus the light blocks, every 8 level-0 steps (`kKeepLight`), and gives the difference
to the start back at the interface, in proportion to $\varphi(1-\varphi)$. After
each of these steps the amount of each fluid is that of the start to round-off (test
`test_the_volume_of_each_fluid_stays`). In between it is off by up to 2.2 · 10⁻⁴ of the light
fluid (222 random flows; half of them stay below 10⁻⁹).

In the rising bubble this takes 0.50 to 0.64 % of the bubble away over the whole run in case 1
and 0.94 to 1.30 % in case 2 (64 to 256 cells), a little more than the bubble gains on the
uniform grid. Its area then changes by at most 0.3 %. The amount grows with the square of the
lattice velocity: 0.50 %, 2.0 % and 8.2 % of the bubble in case 1 with 64 cells and
`lattice_velocity` = 0.02, 0.04 and 0.08.

## Blocks that follow the interface

`set_adaptive_refinement()` works as for one fluid ([refined_follow.md](refined_follow.md)):
every few steps a kernel gives the regions that must be fine, and the blocks change.
Two parts are different.

**Where the finest level is wanted.** `FindInterface` takes the cells with
0.01 < φ < 0.99 and a margin of 12 cells on every side (`kPhaseMargin`), plus the
way that the flow goes until the next look. The coarser levels follow from the 2:1
balance. A vorticity limit has no meaning here, and `set_adaptive_refinement()` refuses it.

The margin was measured with the [rising bubble](../examples/rising_bubble.md), case 1 with
64 cells across the bubble at the interface and `max_level=2`:

| Margin (cells) | Cell updates, of the uniform grid | Largest rise velocity | Smallest circularity | Height at $t = 3$ |
|---|---|---|---|---|
| 6 | 45.3 % | 0.2401 | 0.9024 | 1.0735 |
| 8 | 46.9 % | 0.2401 | 0.9024 | 1.0734 |
| **12** | 49.7 % | 0.2401 | 0.9024 | 1.0734 |
| 16 | 53.0 % | 0.2401 | 0.9023 | 1.0734 |
| 24 | 57.8 % | 0.2398 | 0.9023 | 1.0733 |
| 32 | 64.2 % | 0.2396 | 0.9023 | 1.0733 |
| uniform grid | 100 % | 0.2397 | 0.9022 | 1.0727 |

In case 2 (density ratio 1000) margins of 6 to 32 cells all give a first peak of 0.2521, and
heights from 1.1039 to 1.1035 (uniform grid: 0.2515 and 1.1026). So the margin is a constant and
not an argument. How often the solver looks, every 2, 8 or 32 steps of level 0, does not change
these digits either.

**How the state moves.** A block that is made or removed lies outside the
interface, so it holds one fluid, and only $g$ is interpolated
(`phase_transfer()`, with the kernels of `refined_rebuild.hpp`). A block that stays is
copied, bit for bit. The change is made at the *start* of the next step, so the
outputs between two calls of `run()` read the blocks of the last one.

**The first blocks.** `phase_blocks()` looks at φ in all cells that the finest level
would have on the whole grid, one row of blocks after the other. So a drop
smaller than a cell of level 0 is found, and so is a jump from 0 to 1 between two
cells.

## The start pressure

`Simulation.set_phase()` computes the pressure of the two fluids at rest
([methods, section 18](../methods.md#18-two-phase-flow-conservative-phase-field)).
On a refined grid it solves this system on the **uniform grid of the finest level**,
as without refinement, and gives each cell of a coarser level the mean over
the small cells in it. The pressure is zero on average at the interface, as on the uniform grid.
The bubble without gravity and the layers under gravity start as quietly as on the
uniform grid (test `test_the_start_is_as_quiet_as_on_the_uniform_grid`). A coarser block starts
with the density of its one fluid, also where the given φ is not exactly 0 or 1. The start takes as
long as on the uniform grid: 0.6 s at a density ratio of 10 and 1.5 s at 1000 for 512 × 1024 cells
at the finest level (4 CPU threads), nearly all of it for this system. In 3D, for 256³ cells
at the finest level, it was 15 s at a density ratio of 10 and 22 s at 1000, with 3.7 GB of main memory: 220 bytes for
each of these cells. `RefinedSolver.set_phase()` takes the pressure as a function and needs no such grid.

## How 3D was checked

`python/tests/test_refined_two_fluids_3d.py`, in double precision:

| Check | Result |
|---|---|
| all blocks on one level, against the regular solver | the same to round-off |
| a drop that falls and does not change along $z$, two levels, against the same case in 2D | D3Q27 with finite volumes: to round-off. D3Q19: 1.1 · 10⁻⁶ of the speed, an error of this lattice at the edge of a level. With populations for φ rounding grows to 6 · 10⁻⁹, on the regular grid too |
| a drop and a bubble at rest, radius 12 cells, density ratio 100, against the regular grid | the jump of the pressure within 1 % |
| each fluid alone between a wall at rest and one that moves, two levels, against the uniform grid | within 2.7 · 10⁻⁴ of the largest speed |
| a bubble that rises, with blocks that follow it, against the uniform grid | velocity within 1 % of the largest one, φ within 0.002, pressure within 0.5 % |

## Errors that stop a run

| Situation | When |
|---|---|
| φ is not 0 or 1 (to 0.01) in a coarser block (blocks behind a wall do not count) | at `set_phase()` |
| the interface reaches the edge of the finest level (fixed boxes) | looked at every 32 level-0 steps |
| `forcing="first_order"`, scalars, porous zones, bodies without `method="staircase"`, LES, HRR, sponge, drag, rotation, time averages, checkpoints | at the call or at the start of the run; the message names the input |

## What it costs

In the rising bubble with 64, 128 and 256 cells across it and `max_level=2` the blocks need 50, 30 and
16 % of the cell updates of the uniform grid in case 1, and 57, 34 and 18 % in case 2
([table](../examples/rising_bubble.md#small-cells-only-around-the-interface)).

They start more kernels, which counts on a GPU: 25, 53 and 109 in one step of level 0 with
`max_level` = 2, 3 and 4. That is 6.3 to 6.8 per step of the finest level, against 2 on the uniform
grid. On an NVIDIA A30 the blocks therefore take 1.6 to 1.9 times the time of the uniform grid with 64
cells across the bubble, 1.2 to 1.3 times with 128, and 0.52 to 0.56 times with 256
([times](../examples/rising_bubble.md#run-time)). So they pay from somewhere between 130 000 and
520 000 cells of the uniform grid on. More levels change little: with 256 cells in case 1,
`max_level` = 2, 3 and 4 need 16.3, 15.7 and 15.6 % of the cell updates and 9.3, 9.6 and 9.8 s.

In 3D a block has 16³ cells, so a small bubble saves little. For a bubble in a box of 4 diameters along each axis the
blocks of the start need 61 % of the cell updates of the uniform grid with 32 cells per diameter, and 17 % with 64.

Speed for the same number of cells, all of them in blocks of level 0, against the regular solver (256² and 64³ cells,
double precision):

| | `scheme="lattice"`, 2D | 3D | `scheme="weno5"`, 2D | 3D |
|---|---|---|---|---|
| NVIDIA RTX 2000 Ada | 1.02 | 0.97 | 1.01 | 1.01 |
| CPU, 8 threads | 1.03 | 0.67 | 0.73 | 0.50 |

## Debugging tips

- `solver._c.adaptive_report()` gives the number of looks and of changes, the seconds
  in each part, and `light`: the light fluid that was given back so far, in cells of level 0.
- A level can have no blocks at all, for instance level 0 in a small box. It can get
  some later, and lose them again (test `test_a_level_gets_its_first_blocks_and_loses_them`).
- One level first: `refine=[((0, 0), shape, 1)]` puts the whole domain on level 1 and
  must give the regular solver to round-off (with BGK, or at τ ≥ 0.6, where Λ is not limited).
- A sound wave at the start means that the pressure does not balance: in lattice units
  `set_phase(phi, pressure)` takes both as functions of the position.
