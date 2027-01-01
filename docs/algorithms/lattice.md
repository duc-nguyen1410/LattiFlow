# Velocity sets

Source: `include/lattiflow/detail/cell/stencils.hpp`

[← index](README.md) · physics: [methods §2](../methods.md#2-velocity-sets)

Tutorial: [lbm-guide.md §2](../lbm-guide.md#2-velocity-sets-d2q9-d3q19-d3q27), how the weights follow from the isotropy conditions, and a check.

A velocity set "DdQq" has q discrete velocities $\mathbf{c}_i$ in d
dimensions. Each velocity has a weight $w_i$ and an opposite `opp(i)`
($\mathbf{c}_{\text{opp}(i)} = -\mathbf{c}_i$). Every kernel is a template
over the set, so one source compiles to D2Q9, D3Q19 and D3Q27.

## What a set provides

Each set is a `struct` with only `static constexpr` members:

| Member | Meaning |
|---|---|
| `dim` | 2 or 3 |
| `Q` | number of velocities |
| `w(i)` | weight $w_i$ |
| `cx(i)`, `cy(i)`, `cz(i)` | components of $\mathbf{c}_i$ (integers −1, 0, 1) |
| `opp(i)` | index of $-\mathbf{c}_i$ (used by bounce-back) |
| `cs2` | $c_s^2$ (scalar sets only; flow sets use 1/3) |

Use them as `S::Q`, `S::cx(i)`, ... inside a template `<class S>`.

## D2Q9 (2D flow)

![D2Q9](figures/d2q9.svg)

| i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| $\mathbf{c}_i$ | (0,0) | (1,0) | (0,1) | (−1,0) | (0,−1) | (1,1) | (−1,1) | (−1,−1) | (1,−1) |
| $w_i$ | 4/9 | 1/9 | 1/9 | 1/9 | 1/9 | 1/36 | 1/36 | 1/36 | 1/36 |
| opp | 0 | 3 | 4 | 1 | 2 | 7 | 8 | 5 | 6 |

## D3Q27, D3Q19 (3D flow)

The 3D sets share one ordering: rest, 6 faces, 12 edges, 8 corners. D3Q19 is
the first 19 entries of D3Q27, and D3Q7 (scalars) the first 7.

| i | $\mathbf{c}_i$ | $w_i$ in D3Q19 | $w_i$ in D3Q27 |
|---|---|---|---|
| 0 | (0,0,0) | 1/3 | 8/27 |
| 1–6 | (±1,0,0), (0,±1,0), (0,0,±1) — order +x, −x, +y, −y, +z, −z | 1/18 | 2/27 |
| 7–10 | (1,1,0), (−1,1,0), (1,−1,0), (−1,−1,0) | 1/36 | 1/54 |
| 11–14 | (1,0,1), (−1,0,1), (1,0,−1), (−1,0,−1) | 1/36 | 1/54 |
| 15–18 | (0,1,1), (0,−1,1), (0,1,−1), (0,−1,−1) | 1/36 | 1/54 |
| 19–26 | (±1,±1,±1), x fastest, then y, then z | — | 1/216 |

Note that the 2D and 3D orders differ: in D2Q9, direction 2 is +y; in the 3D
sets, direction 2 is −x. Never hard-code an index — use `S::cx(i)` and
`S::opp(i)`.

## Scalar sets

| Set | Directions | $w_i$ | $c_s^2$ |
|---|---|---|---|
| D2Q5 | first 5 of D2Q9 | 1/3, 1/6 | 1/3 |
| D3Q7 | first 7 of D3Q27 | 1/4, 1/8 | 1/4 |

A linear equilibrium (advection–diffusion) only needs the first two moments,
so these small sets are enough for scalars ([scalar.md](scalar.md)).

## Compile-time check: `stencil_is_valid<S, cs2_den>()`

A `static_assert` at the end of the file checks every set when the code
compiles:

- $\sum_i w_i = 1$ (mass),
- $\sum_i w_i \mathbf{c}_i = 0$ (no net drift),
- $\sum_i w_i c_{ia} c_{ib} = c_s^2 \delta_{ab}$ (isotropic pressure),
- all directions distinct, and `opp(i)` really is $-\mathbf{c}_i$.

If you add or edit a set and make a typo, the build fails with
"... velocity set is inconsistent".

## `LATTIFLOW_UNROLL`

A macro in front of every `for (int i = 0; i < S::Q; ++i)` loop. It asks the
compiler (nvcc, clang or gcc) to unroll the loop completely. Because the
tables are `constexpr`, each `S::cx(i)` then becomes a constant in the
machine code: no table is read from memory on the GPU.

## Debugging tips

- A flow that drifts diagonally or a wall that leaks usually means a wrong
  `opp` or a direction mix-up between 2D and 3D order.
- To print a set: loop `i` from 0 to `S::Q − 1` in a host program and print
  `S::cx(i), S::cy(i), S::cz(i), S::w(i), S::opp(i)`.
