# Refined output — `detail/refined_output.hpp`

[← index](README.md) · overview: [refinement.md](refinement.md)

`block_cell_values<S, SS>(g, h, f, t, sc, fx, fy, fz, nu, lv, what, p, b, out)`
returns one value of padded cell p of block b, from the stored
post-collision populations:

| `what` | Output |
|---|---|
| −1 | cell id |
| 0 | density $\rho = \sum_i f_i$ |
| 1 | velocity (`out[0..2]`): `velocity_post()` with the level's force (uniform + buoyancy), as in the regular solver ([forcing.md](forcing.md)); porous cells give the superficial velocity |
| 2 + s | scalar s, $C = \sum_i h_i$ |

Boundary cells report their boundary's values. Every output path
(`density()`, `velocity()`, `scalar()`, `level_values()`, VTK) calls this one
function, so they agree exactly.

The solver (`refined_impl.hpp`) maps cells to a chosen output level:
`for_each_sample()` averages finer cells and repeats coarser ones.

## Zero-copy arrays and probes (refined_impl.hpp)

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

## Debugging tips

- An output that differs from the regular solver on an unrefined grid:
  compare `block_cell_values` with `fields.hpp` / `forcing.hpp` (same force,
  same half-force shift).
