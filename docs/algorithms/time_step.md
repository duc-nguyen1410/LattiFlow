# One time step — `include/lattiflow/detail/time_step.hpp`

[← index](README.md) · physics: [methods §4](../methods.md#4-one-time-step-pull-streaming--bgk-collision)

Tutorial: [lbm-guide.md §4](../lbm-guide.md#4-one-time-step-as-the-code-does-it), the time step explained and checked against NumPy.

This file is the heart of the code. It puts the steps of the other files
together in the order of the textbook algorithm:

| Step | Function | File |
|---|---|---|
| 1 streaming | `stream()` | [streaming.md](streaming.md) |
| 2 boundaries | `apply_boundaries()` | [boundary.md](boundary.md) |
| 3 moments | `density_momentum()`, `velocity()` or `porous_flow()` | [moments.md](moments.md), [forcing.md](forcing.md) |
| 4 collision | `collide()`, or `CollisionModel::collide()` for TRT / MRT / LES | [collision.md](collision.md) |
| 5 scalars | `ScalarSet::update()` | [scalar.md](scalar.md) |

```mermaid
flowchart TD
    K["StreamCollide::operator()(idx)"] --> C["cell_coords → (x, y, z)"]
    C --> B{"boundary cell?"}
    B -- yes --> R["return (not updated)"]
    B -- no --> F["Forcing::at → F(x)"]
    F --> P
    subgraph FC ["flow_cell()"]
      P["pull_cell():<br/>1 stream() + 2 apply_boundaries()"] --> M{"porous id?"}
      M -- no --> V["3 density_momentum() + velocity()"]
      M -- yes --> PF["3 density_momentum() + porous_flow()"]
      V --> CO["4 collide() for each i → store()"]
      PF --> CO
    end
    CO --> SC{"Scalars?"}
    SC -- yes --> SU["5 ScalarSet::update() for each scalar"]
```

## `pull_cell<S, Real, General>(table, nbr_id, nbr_f, own_f, f, links, ghost, extra)`

Steps 1 and 2: the pre-collision populations `f[Q]` of one fluid cell.
`stream()` pulls from the neighbours; with `General` it then calls
`apply_boundaries()` for links that come from boundary cells.

## `flow_cell<S, Real, General>(table, nbr_id, nbr_f, own_f, store, omega, fx, fy, fz, own_id, lev, rho, ux, uy, uz, links, model, ghost, extra, sponge)`

Steps 1–4 for one fluid cell. It is shared by the regular solver and the
refined solver ([refinement.md](refinement.md)); the caller supplies how to
reach memory through four small lambdas:

| Accessor | Meaning |
|---|---|
| `nbr_id(i)` | cell id of the upstream neighbour $\mathbf{x} - \mathbf{c}_i$ |
| `nbr_f(i)` | $f^*_i$ of that neighbour |
| `own_f(i)` | this cell's own $f^*_i$ (needed by the boundary rules) |
| `store(i, v)` | write the new $f^*_i$ to the output buffer |

Other arguments:

| Argument | Meaning |
|---|---|
| `omega` | 1/τ of this level |
| `fx, fy, fz` | force at this cell (`Forcing::at`) |
| `own_id` | this cell's id; an id ≥ 128 switches step 3 to the porous model |
| `lev` | $2^{-L}$ on refinement level L (1 on the regular grid); scales the porous parameters |
| `sponge` | last argument, default `NoSponge` (no code): a `SpongeCell` with the sponge rate `sig` and target velocity `ut` at this cell ([forcing.md](forcing.md)); `sig > 0` replaces the force by the total force with the sponge (`sponge_force`, in a porous cell `sponge_porous`) before the velocity is computed |
| `rho, ux, uy, uz` | outputs: ρ and **u** of this cell (u includes the half force), used by the scalars |
| `links` | link fractions for interpolated bounce-back, or `NoLinks` |
| `model` | `BgkOnly` (default: `collide()`), a `CollisionModel` for TRT / MRT / LES, or the cell model of HRR ([collision.md](collision.md)) |

In a porous cell the force passed to `collide()` is the total force
(body force + drag) returned by `porous_flow()`, and `inv_eps = 1/ε`.

## `StreamCollide<...>` — the kernel

A Kokkos functor run once per time step over all cells
(`parallel_for(nx·ny·nz)`). Members:

| Member | Meaning |
|---|---|
| `f_in` | $f^*(t)$, read-only, through the GPU read-only cache (`RandomAccess`) |
| `f_out` | $f^*(t+1)$ |
| `flags`, `table` | cell ids and the boundary table |
| `forcing` | the `Forcing` struct |
| `scalars` | the `ScalarSet` |
| `link_row`, `link_q` | interpolated bounce-back data (empty if no bodies) |
| `omega`, `nx, ny, nz` | relaxation rate and grid size |
| `model` | `BgkOnly` or `CollisionModel` (template parameter `Model`; the solver picks `BgkOnly` for BGK without LES; HRR has its own kernel, `HrrStreamCollide`) |

Template switches, chosen per `run()` call by the solver:

| `General` | `Scalars` | Used when | Cost |
|---|---|---|---|
| `false` | `false` | fully periodic, no force | fastest: no cell ids read |
| `true` | `false` | boundaries, porous zones, a force or IBM bodies | reads ids, table, force |
| `true` | `true` | scalars present | also updates every scalar at the cell |

A third switch, `Sources`, is `true` when a force per cell, a sponge layer or
a scalar source term is set (`set_body_force_field`, `set_sponge`,
`set_scalar_source`). It selects a separate instantiation of the kernel that
reads the force, the sponge rate and target and calls
`ScalarSet::update_source()` instead of `update()`. Without them the kernel
gets `ForcingBase`, `ScalarSetBase` and `NoSponge`: the same code and the
same data as before these features existed, and the same speed.

`operator()(idx)` does: `cell_coords` → skip boundary cells → `Forcing::at`
(and, with `Sources`, `Forcing::sigma` and `target`) → `flow_cell` → (scalars)
`update` with the mass flux $\rho\mathbf{u}$, which is also the flux of the
scalar source terms ([scalar.md](scalar.md)).

**Why the scalars use $\rho\mathbf{u}$ and not $\mathbf{u}$:** in steady flow
$\nabla\cdot(\rho\mathbf{u}) = 0$ exactly in the LBM, so a uniform scalar
stays exactly uniform. Advecting with $\mathbf{u}$ would add a spurious source
$C\,\nabla\cdot\mathbf{u} = O(Ma^2)$ in this weakly compressible model.

## Why one kernel and not five

Memory bandwidth, not arithmetic, limits LBM speed. Doing the five steps in
one pass reads each population once and writes it once per step. Running them
as five kernels would read and write the populations five times, about five
times slower. The functions are `KOKKOS_FORCEINLINE_FUNCTION`, so the compiler
merges them into one kernel with no call overhead: the code reads like the
textbook and runs at full speed.

## Debugging tips

- To inspect one cell, add a `printf` inside `operator()` guarded by
  `if (x == X && y == Y)` and run on the CPU device.
- If a result differs between a periodic case and the same case with a
  force, the difference is in the `General` path: steps 2–4 with the force.
