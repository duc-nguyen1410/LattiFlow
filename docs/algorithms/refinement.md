# Grid refinement — overview, `include/lattiflow/detail/refined/refined_impl.hpp`

[← index](README.md) · physics: [methods §14](../methods.md#14-grid-refinement-refinedsolver) · API: `include/lattiflow/refined.hpp`

`RefinedSolver` uses smaller cells only where they are needed (near bodies,
in wakes). It is a separate class from the regular `Solver`, but every cell is
updated by the **same** `flow_cell()` ([time_step.md](time_step.md)): on a
grid without refinement both solvers compute exactly the same numbers. Only
the memory access differs — blocks with halos instead of one periodic array.

The algorithm is split into one file per step; `refined_impl.hpp` holds the
solver class (setup, level loop, output on a chosen level).

| Step | File | Page |
|---|---|---|
| blocks, halos, reading the upstream neighbour | `refined_blocks.hpp` | [refined_blocks.md](refined_blocks.md) |
| block tree, 2:1 balance, halo / record / neighbour tables | `refined_layout.hpp` | [refined_blocks.md](refined_blocks.md) |
| moment records of interface cells | `refined_moments.hpp` | [level_coupling.md](level_coupling.md) |
| coarse ↔ fine: interpolation, restriction, rescaling | `level_coupling.hpp` | [level_coupling.md](level_coupling.md) |
| one level's stream + collide | `refined_step.hpp` | [refined_step.md](refined_step.md) |
| density / velocity / scalar of a block cell | `refined_output.hpp` | [refined_output.md](refined_output.md) |
| force and torque on a bounce-back wall, one level | `refined_force.hpp` | [momentum_exchange.md](momentum_exchange.md) |
| interpolated walls of resting bodies | `refined_links.hpp` | [refined_step.md](refined_step.md#curved-walls) |
| immersed bodies | `refined_ibm.hpp` | [refined_ibm.md](refined_ibm.md) |
| derived fields, reductions, averages | `refined_post.hpp` | [refined_output.md](refined_output.md) |
| adaptive refinement (levels that follow the flow), new blocks during a run | `refined_follow.hpp`, `refined_rebuild.hpp` | [refined_follow.md](refined_follow.md) |

## Blocks, levels, halos

![blocks](figures/refinement_blocks.svg)

- The level-0 grid is cut into blocks of $B^d$ cells ($B$ = 16, 32 or 64; the
  grid must be a multiple of $B$). A block can be split into $2^d$ children
  with cells half as large; level $L$ has $\Delta x_L = 2^{-L}$. At most
  `kMaxLevels = 8`.
- `build()` splits blocks that overlap a refinement box or (sampled at child
  resolution) contain an id that must be refined, then enforces **2:1
  balance**: neighbours differ by at most one level.
- Each block is stored with a one-cell halo: `(B+2)^d` cells, in
  `f(cell, i, block)` (`LayoutLeft`; one block's cells contiguous).
  `BlockShape<Dim, B>` does the index arithmetic; with B a template parameter
  it folds into shifts.
- Same-level neighbours are read in place through a neighbour table
  `nbr(direction, block)`; only halo cells that face a coarser or finer level
  are filled (`HaloFill`).

## Time stepping: `step_level(L, w)` = `fill_halos` + `stream_collide` + `store_moments`

Acoustic scaling: all levels use the same lattice velocities, so
$\Delta t_L = \Delta x_L$ and level $L+1$ takes two steps per step of level
$L$. To keep the viscosity the same,
$\tau_L = 2^L(\tau_0 - ½) + ½$; a body force scales as $2^{-L}$.

```mermaid
flowchart TD
    A["step_level(L, w)"] --> B["1 HaloFill: halo cells facing level L−1 / L+1<br/>(rebuilt from moments, time weight w)"]
    B --> C["2 BlockStreamCollide: flow_cell() on all interior cells<br/>swap buffers"]
    C --> D["3 StoreMoments: mom_old ← mom_new,<br/>mom_new ← moments of interface cells"]
    D --> E{"level L+1 exists?"}
    E -- yes --> F["step_level(L+1, 0)"]
    F --> G["step_level(L+1, ½)"]
    E -- no --> H["return"]
    G --> H
```

`run(n)` calls `step_level(0, 0)` n times. With three levels, one level-0
step runs level 1 twice and level 2 four times. On a CPU step 2 also writes the
records of step 3, from the populations that it has streamed
([refined_step.md](refined_step.md#rows-on-a-cpu)).

## What crosses a level interface: moments

Populations cannot be copied between levels: their non-equilibrium part scales
with τΔx. LattiFlow sends **moments** and rebuilds the populations on the other
side: [level_coupling.md](level_coupling.md).

## Other pieces (refined_impl.hpp)

| Name | Role |
|---|---|
| `build()`, `create_levels()` | block tree and tables ([refined_blocks.md](refined_blocks.md)), copied to the device |
| `scalars_for()`, `buoyancy()` | a level's scalar data and buoyancy force, scaled by $2^{-L}$ |
| `density()`, `velocity()`, `scalar()` | output on a chosen level (finer cells averaged, coarser repeated), [refined_output.md](refined_output.md) |
| `level_values()`, `level_box()` | raw data per level for VTK ([vtk.md](vtk.md)) |
| `device_*(level)`, `probe(cells, level)`, `run_probes()` | zero-copy views of one level and point probes ([refined_output.md](refined_output.md)) |
| `total_mass()` | $\sum_L 2^{-dL}\sum_{\text{fluid}}\sum_i f_i$ |
| `boundary_force()` | IBM body: `RefinedIbm::force()`; wall id: $\sum_L 2^{-(d-1)L}$ × the link sum of level $L$ ([momentum_exchange.md](momentum_exchange.md)); porous shape or zone: the drag of its cells and the pressure on its solid part, every level with its volume |

## Debugging tips

- First run the same case without refinement boxes: results must equal the
  regular solver's (test `test_refined` checks this).
- Spurious waves at an interface: look at `HaloFill` (scaling factors σ, time
  weight w) and keep τ₀ small enough that the finest level is still accurate.
- Porous zones may not touch a level interface (`build()` refuses it).
