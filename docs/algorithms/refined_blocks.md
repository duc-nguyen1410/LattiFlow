# Blocks and halos

Source: `detail/refined/refined_blocks.hpp`, `detail/refined/refined_layout.hpp`

[← index](README.md) · overview: [refinement.md](refinement.md) · physics: [methods §14](../methods.md#14-grid-refinement-refinedsolver)

The refined solver stores each level as a list of equal blocks. These two
files hold the block geometry: how a cell finds its upstream neighbour
(device code), and how the block tree and its tables are built once on the
host.

## A block: `BlockShape<Dim, B, Real>`

![blocks](figures/refinement_blocks.svg)

- A block has $B^d$ interior cells ($B$ = 16, 32 or 64) plus a one-cell
  halo: $(B+2)^d$ padded cells. Populations are stored as `f(cell, i, block)`
  (`LayoutLeft`: one block's cells contiguous, x fastest). On a GPU a row has
  $B + 4$ places in double and $B + 8$ in single precision, a few of them unused, so that its
  interior cells start at a 32-byte place of the memory. With $B$ = 16 the populations take 11 % or 33 %
  more memory, and a 3D grid of blocks runs 1.36 or 1.60 times as fast
  ([performance](../resources/performance-details.md)). On a CPU a row has $B + 2$ places: longer
  rows took 7 % (double) and 16 % (single) more time there in 3D.
- `index(x, y, z)`: padded index of block-local cell (x, y, z), each in
  −1 … B (−1 and B are halo cells). `up(cx, cy, cz)`: index offset of the
  upstream neighbour $\mathbf{x} - \mathbf{c}_i$. `coords(r, …)`: interior
  cell number r → (x, y, z).
- B is a template parameter, so the index arithmetic folds into shifts.

## Reading the upstream neighbour

| Function | What it does |
|---|---|
| `read_up<S, B>(g, nbr, x, y, z, b, i)` | $f^*_i$ of the upstream neighbour of interior cell (x, y, z) of block b: inside the block it is read directly; across a block face from the same-level neighbour block `nbr(direction, b)` (read in place, no copy); if there is none, from this block's halo cell (filled by `HaloFill`, [level_coupling.md](level_coupling.md)) |
| `write_up<S, B>(g, nbr, x, y, z, b, i, v)` | the mirror of `read_up`: writes $v$ as $f^*_i$ of the upstream cell, used for the ghost values of a convective outflow ([outflow.md](outflow.md)) |
| `pull_scalar<SS, B>(h, flags, table, nbr, s, x, y, z, b, k)` | the scalar version of streaming + boundary links; the boundary links are the regular solver's `scalar_boundary()` ([scalar.md](scalar.md)); returns $C = \sum_i k_i$ |
| `ScalarLattice<S>` | D2Q5 for D2Q9, D3Q7 for D3Q19 / D3Q27 |

`read_up` is the `nbr_f` accessor the shared `flow_cell()` gets
([time_step.md](time_step.md)); it is the only place where the refined
solver differs from the regular one inside a level. On a CPU `pull_row()` reads
the same populations for the $B$ cells of a row at once
([refined_step.md](refined_step.md#rows-on-a-cpu)).

## Halo entries

`HaloEntry` describes one halo cell that faces **another level** (halo cells
facing the same level are never filled: the kernels read the neighbour block
in place):

| Field | Meaning |
|---|---|
| `dst_cell`, `dst_block` | the halo cell |
| `kind` | `kHaloFromCoarse` or `kHaloFromFine` |
| `sub` | coarse → fine: bit d set if the halo cell lies on the + side of the coarse cell centre in direction d |
| `m[8]` | moment records: the coarse cell (`m[0]`) or the $2^d$ fine cells |

## Building the layout (host): `refined_layout.hpp`

| Function | What it does |
|---|---|
| `make_leaves<D, B>(nb, refinement, eval)` | the leaves of the block octree: start with the level-0 blocks, split blocks that overlap a `RefineBox` or (sampled at the child resolution) contain an id of `Refinement::near`, then enforce **2:1 balance** (blocks that touch across a face, edge or corner differ by at most one level; periodic wrap) |
| `block_lists(leaves)` | `LevelTables` per level with `nblocks` and block `coords`; the block index is the position in the sorted set of leaves |
| `make_tables<D, B>(nb, t, eval)` | fills each level's `LevelTables`: cell ids (halo cells get the id of the cell they stand for), `halo` entries, moment-record cells `mom_cells`, interpolation `stencils` of coarse records (face neighbours: a coarse record, or the $2^d$ fine records covering it), same-level neighbour blocks `nbrs` (27 per block) |

`eval(level, corners, extent)` evaluates the user's geometry at cell centres
(`RefinedKokkosSolver::eval_geometry()`). The solver copies the tables to the
device in `create_levels()`.

**Blocks without fluid** around a vessel (`fluid_inside`) are not made. Each level keeps
one solid block for all of them (`LeftOut`), and the neighbour list points to it. So −1
still means "another level", and no kernel changes. Outputs fill the places left out
from this block. With adaptive refinement, two fluids or a staircase wall all blocks are made.

`make_tables` refuses two layouts the coupling cannot handle: the fine cells
under one coarse cell have different ids (a boundary crosses an interface
obliquely; refine around it with `Refinement::near`), and a porous zone that
touches an interface.

## Debugging tips

- Check the layout first: `blocks()` / `level_map()` (Python: `sim.blocks`,
  `sim.level_map()`); neighbouring cells must never differ by more than one
  level.
- A wrong `nbr` entry shows up as a periodic flow that is not periodic across
  one block face; compare with the same case without refinement, which must
  equal the regular `Solver` exactly.
