# Grid refinement — `include/lattiflow/detail/refined_impl.hpp`

[← index](README.md) · physics: [methods §14](../methods.md#14-grid-refinement-refinedsolver) · API: `include/lattiflow/refined.hpp`

`RefinedSolver` uses smaller cells only where they are needed (near bodies,
in wakes). It is a separate class from the regular `Solver`, but every cell is
updated by the **same** `flow_cell()` ([time_step.md](time_step.md)): on a
grid without refinement both solvers compute exactly the same numbers. Only
the memory access differs — blocks with halos instead of one periodic array.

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

## Time stepping: `step_level(L, w)`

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
step runs level 1 twice and level 2 four times.

## What crosses a level interface: moments

Populations cannot be copied between levels: their non-equilibrium part scales
with τΔx. Lattiflow sends **moments** and rebuilds the populations on the other
side.

| Function / kernel | What it does |
|---|---|
| `raw_moments()` | record of one cell: ρ, **j**, second moments $S_{ab}$, third moments $S_{abb}$ (+ $S_{xyz}$ in 3D); `kMoments` = 8 (2D) or 17 (3D) |
| `StoreMoments` | writes records of the cells another level needs into `mom_new` (boundary cells get rest-state records) |
| `rebuild()` | populations from a record: $f^{eq}(\rho, \mathbf{u})$ + rescaled non-equilibrium stress and third-order Hermite terms + Guo force terms of the target level |
| `to_coarse()` | converts a fine record to coarse scaling (stress and third-order parts rescaled, momentum shifted by the force difference) |
| `HaloFill` | coarse→fine: time interpolation $(1-w)m_{old} + w\,m_{new}$, linear space interpolation, `rebuild` with $\sigma_{c\to f} = \tau_L/(2\tau_{L-1})$; fine→coarse: average of the $2^d$ fine records, `rebuild` with $\sigma_{f\to c} = 2\tau_L/\tau_{L+1}$ |

The non-equilibrium stress is $\Pi^{neq}_{ab} = S_{ab} - \rho c_s^2\delta_{ab} - \rho u_a u_b$.
Scalars are exchanged the same way (value C and flux **J**).

## Other pieces

| Name | Role |
|---|---|
| `BlockStreamCollide` | the kernel: one thread per interior cell of every block of a level, calls `flow_cell()` and the scalar update |
| `Buoyancy`, `BlockScalars` | force and scalar data of a level |
| `create_levels()`, `make_leaves` | build the block tree, neighbour tables and halo lists |
| `density()`, `velocity()`, `scalar()` | output on a chosen level (finer cells averaged, coarser repeated) |
| `level_values()`, `level_box()` | raw data per level for VTK ([vtk.md](vtk.md)) |
| `total_mass()` | $\sum_L 2^{-dL}\sum_{\text{fluid}}\sum_i f_i$ |

## Debugging tips

- First run the same case without refinement boxes: results must equal the
  regular solver's (test `test_refined` checks this).
- Spurious waves at an interface: look at `HaloFill` (scaling factors σ, time
  weight w) and keep τ₀ small enough that the finest level is still accurate.
- Porous zones may not touch a level interface (`build()` refuses it).

*This file is the largest in the code and will be split into step files in
stage 3 of the reorganisation (it still names populations `g` internally);
this page will follow it.*
