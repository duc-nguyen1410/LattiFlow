# Streaming

Source: `include/lattiflow/detail/cell/streaming.hpp`

[← index](README.md) · physics: [methods §4](../methods.md#4-one-time-step-pull-streaming--bgk-collision)

Tutorial: [lbm-guide.md §4.2](../lbm-guide.md#42-pull-streaming-fused-with-the-collision), pull streaming fused with the collision, explained.

## Formula

After the collision, each population moves one cell along its velocity.
LattiFlow writes this in **pull** form — each cell fetches what arrives:

$$
f_i(\mathbf{x}, t+1) = f_i^*(\mathbf{x} - \mathbf{c}_i, t),
$$

where $f^*$ is the post-collision value stored at the end of the previous step.

![pull streaming](figures/pull_streaming.svg)

## Why pull, and why two buffers

- **Pull** means every thread writes only its own cell, so there are no
  write conflicts between GPU threads, and the reads of neighbours are
  cache-friendly.
- **Two buffers** (`f_` and `f_next_`): the kernel reads $f^*(t)$ from one and
  writes $f^*(t+1)$ to the other, then the solver swaps them
  (`swap_buffers()`, [solver.md](solver.md)). Reading and writing the same
  buffer would overwrite values a neighbour still needs.
- Streaming and collision are done in the **same kernel**
  ([time_step.md](time_step.md)): each population is read once and written
  once per step, the minimum memory traffic.

## `stream<S, Real, General>(nbr_id, nbr_f, f)`

| Argument | Meaning |
|---|---|
| `nbr_id(i)` | cell id of the upstream neighbour $\mathbf{x} - \mathbf{c}_i$ (read only if `General`) |
| `nbr_f(i)` | $f_i^*$ of that neighbour |
| `f` | output array of Q values: the pre-collision populations of this cell |
| `General` | `false`: no boundary cells anywhere, pull every population; `true`: skip populations whose upstream cell is a boundary |

The two accessors are small lambdas supplied by the caller. That is what
lets the regular solver (periodic grid with `wrap()`) and the refined solver
(blocks with halos) share this exact code; only "how to find the neighbour"
differs.

Populations skipped here are filled right after by `apply_boundaries()`
([boundary.md](boundary.md)).

## Debugging tips

- A pure-streaming test: call `stream()` in a small host program on a tiny
  periodic array with a single non-zero population; it must move one cell
  per call in its own direction.
- If a periodic flow looks shifted by one cell, check the sign: it is
  $\mathbf{x} - \mathbf{c}_i$ (upstream), not $\mathbf{x} + \mathbf{c}_i$.
