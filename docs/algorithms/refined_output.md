# Refined output

Source: `detail/refined/refined_output.hpp`

[← index](README.md) · overview: [refinement.md](refinement.md)

`block_cell_values<S, SS>(g, h, f, t, sc, fx, fy, fz, nu, lv, what, p, b, out)`
returns one value of padded cell p of block b, from the stored
post-collision populations:

| `what` | Output |
|---|---|
| −1 | cell id |
| 0 | density $\rho = \sum_i f_i$ |
| 1 | velocity (`out[0..2]`): `velocity_post()` with the level's force (uniform, buoyancy, force per cell, immersed bodies, sponge, drag and rotation), as in the regular solver ([forcing.md](forcing.md)); porous cells give the superficial velocity |
| 2 + s | scalar s, $C = \sum_i h_i$; with a source term or a sponge the value that the last step stored, because the sum is $C + Q/2$ |

Boundary cells report their boundary's values. Every output path
(`density()`, `velocity()`, `scalar()`, `level_values()`, VTK) calls this one
function, so they agree exactly.

The solver (`refined_results.hpp`) maps cells to a chosen output level:
`for_each_sample()` averages finer cells and repeats coarser ones.

```{image} ../pictures/level_outputs.png
:alt: A grid whose right half is on level 1, read in four ways: coarse everywhere with the mean of the finer cells, fine everywhere with repeated values, fine with slopes for derivatives, and as one image per level for ParaView with the covered cells hidden
:width: 100%
:target: ../_images/level_outputs.png
```

*A grid with level 1 in its right half, and four ways to read it. Click the picture to enlarge it.*

## Zero-copy arrays and probes (refined_results.hpp)

One level at a time: the blocks of a level are not one rectangular array.

| Function | What it does |
|---|---|
| `device_populations(level, field)` | a `DeviceArray` view of the level's `cur` buffer `f(padded cell, i, block)`, shown as (block, x, y[, z], i) through strides; halo cells included (index 0 and B + 1) |
| `device_density / velocity / scalar(level)` | `values_on_device()` (the kernel of `block_values()`, i.e. `block_cell_values()`) into a buffer `out_[(what, level)]` of shape (block, cell, 3), shown as (block, x, y[, z]) or (dim, block, x, y[, z]) through strides |
| `probe(cells, level)` | `locate()` finds, on the host, for each cell of the uniform level grid the leaf cell containing its centre (level, block, padded cell); `record_probes()` runs one kernel per level with `block_cell_values()` |
| `run_probes(steps, cells, level, every)` | `advance(every)` + `record_probes()` into row k, one copy back at the end (as the regular solver) |

Because every path calls `block_cell_values()` with the same arguments as
`density()` etc., the values are equal bit for bit: a probe on the finest
level equals `density(finest)`; on a coarser level it equals `density(level)`
where that level owns the cell and the finest cell otherwise (where
`density(level)` averages).

## Derived fields and reductions (refined_post.hpp)

The quantities themselves are written once for both solvers, in `output/grid_post.hpp`.

`derived()`, `reduce()` and `nusselt()` work on the uniform grid of one level
with the kernels of the regular solver ([derivatives.md](derivatives.md),
[reductions.md](reductions.md)), so a grid without refinement gives the numbers
of `Solver`. Two steps:

1. `resample()` puts the field an operator needs (velocity, density, a scalar,
   a running average) on that grid, from level 0 up. A cell that covers finer
   cells takes the mean of the fluid cells among them. A cell inside a coarser
   cell takes the value of that cell plus its slope times the offset
   ($\pm\Delta x_c/4$ per axis), with the central difference of the coarser
   grid as slope (one-sided next to a boundary). A repeated value as in
   `velocity(level)` would give steps, and their derivative is wrong.
2. `LevelPost` applies the operator or the sum on this grid, with its cell
   size in level-0 units. An array given by the user is taken as it is, on the
   grid of `level`.

Derivatives are second order inside every level. In the cells next to an
interface they are first order: the mean of the finer cells differs from the
value at the centre, and the slope is that of the coarser grid.

Running averages (`start_averaging`) are kept per block on every level, one
sample per `every` level-0 steps. They are not part of a checkpoint.

Vorticity of a decaying Taylor-Green vortex on a periodic square whose middle
half is refined, largest error relative to the largest vorticity
(`test_refined_state.cpp`):

| Cells | N = 64, start | N = 128, start | N = 64, decayed | N = 128, decayed | order, decayed |
|---|---|---|---|---|---|
| level 0, inside | 1.6e-3 | 3.9e-4 | 1.9e-3 | 4.9e-4 | 2.0 |
| level 0, next to the interface | 1.7e-3 | 4.2e-4 | 1.9e-3 | 4.8e-4 | 2.0 |
| level 1, inside | 3.8e-4 | 9.6e-5 | 6.2e-4 | 1.6e-4 | 2.0 |
| level 1, next to the interface | 3.0e-3 | 1.5e-3 | 3.3e-3 | 1.5e-3 | 1.1 |

N is the number of level-0 cells per side; "next to the interface" is the strip
within N/32 level-0 cells of it.

## Populations

`populations(field)` gives, on the uniform grid of the finest level, the
stored post-collision populations of the cell that owns each position, without
the rescaling of [level_coupling.md](level_coupling.md). `set_populations()`
writes the mean over the covered cells into every padded cell and derives the
interface records again. Those belong to one step earlier in a run
([known issue 14](../known-issues.md)), so on two levels a run continued from
the array differs from the original one: by 6e-5 in the velocity and
1e-4 in a scalar after 100 steps of the case in `test_refined_state.cpp`
(relative to the largest value). `save_checkpoint()` stores the records.

## Debugging tips

- An output that differs from the regular solver on an unrefined grid:
  compare `block_cell_values` with `fields.hpp` / `forcing.hpp` (same force,
  same half-force shift).
