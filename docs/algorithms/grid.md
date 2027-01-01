# Grid indexing

Source: `include/lattiflow/detail/cell/grid.hpp`

[← index](README.md) · physics: [methods §4](../methods.md#4-one-time-step-pull-streaming--bgk-collision), [§16](../methods.md#16-implementation-notes-gpu--cpu)

Small helpers used by every kernel: the index type, periodic wrap, and the
map from a thread number to a cell (x, y, z).

## Cells and arrays

The grid has `nx × ny × nz` cells (`nz = 1` in 2D). Cell (x, y, z) covers
$[x, x+1) \times [y, y+1) \times [z, z+1)$; its centre is at $x + ½$.
Populations live in a 4D Kokkos view `f(x, y, z, i)`.

The memory layout depends on the device:

| Device | Layout | Fastest index | Why |
|---|---|---|---|
| GPU (CUDA) | `LayoutLeft` | x | neighbouring threads (x, x+1, ...) read neighbouring addresses: one wide, coalesced memory transaction |
| CPU (OpenMP) | `LayoutRight` | i (direction), then z | one thread reads all Q populations of its cell from one cache line |

```{image} ../pictures/gpu_buffers.png
:alt: A cell reads one population from each neighbour in the buffer f_, the kernel stream_collide does the five parts of the step, and the cell writes its nine populations into the buffer f_next_; then the buffers swap. Below, the order of the bytes: one array per population on a GPU, the populations of a cell side by side on a CPU
:width: 100%
:target: ../_images/gpu_buffers.png
```

*Lower part: the two layouts. On a GPU the cells of one population lie side by side, on
a CPU the populations of one cell. Click the picture to enlarge it.*

You never compute an address yourself: `f(x, y, z, i)` is correct in both
layouts.

## `index_t`

```cpp
using index_t = int;
```

The cell index type. 32-bit on purpose: integer arithmetic is cheaper on GPUs,
and $2^{31}$ cells would need far more memory than one GPU has. The solver
checks the grid size before allocating.

## `wrap(v, n)`

```cpp
int wrap(int v, int n);   // v in [-1, n]  ->  [0, n)
```

Periodic wrap for a shift of at most one cell: −1 → n−1, n → 0, otherwise v.
Cheaper than `%`, which is slow on GPUs and wrong for negative numbers in C++.
Every domain edge is periodic unless boundary cells close it.

## `cell_coords<Layout>(idx, nx, ny, nz, x, y, z)`

Turns the flat thread number `idx` (0 … nx·ny·nz − 1) into (x, y, z), so that
consecutive threads touch consecutive memory:

```text
LayoutLeft  (GPU):  idx = x + nx * (y + ny * z)     x fastest
LayoutRight (CPU):  idx = z + nz * (y + ny * x)     z fastest
```

Kernels are launched as a 1D `RangePolicy` over all cells and call this first.

## `copy_cells<Exec>(dst, src)`

Copies a 3D cell-id array between a C-ordered host-mirror view and the
device-layout `flags_` view (any layouts; Kokkos handles them). Used when the
user sets the geometry.

## `free_device_bytes<Exec>()`

Free memory on the device (CUDA: `cudaMemGetInfo`), or the maximum `size_t`
on the CPU. The solver uses it to reject a grid that would not fit, with a
clear message, before trying to allocate.

## Debugging tips

- An off-by-one at a periodic edge: check that the shift passed to `wrap` is
  at most one cell (it is, for every velocity set here).
- Wrong results only on the GPU but not the CPU often come from code that
  assumes one layout; always index views as `f(x, y, z, i)`.
