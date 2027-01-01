# One time step

Source: `detail/cell/flow_cell.hpp`, `detail/uniform/time_step.hpp`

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

```{image} ../pictures/time_step.png
:alt: One cell gathers its populations from its neighbours, computes density and velocity, collides, and writes the result to the second buffer
:width: 100%
:target: ../_images/time_step.png
```

*The steps at one cell. In the sketch on the left the lower row are boundary cells. Click the picture to
enlarge it.*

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

At the surface of a porous zone the populations also feel the pressure on the solid part
([methods §9](../methods.md#9-porous-media-brinkmanforchheimer)). Few cells need this rule, `porous_surface()`,
but inside the step it slows down all of them: a 3D flow between two walls (160³ cells, double precision),
without any porous zone, ran at 755 instead of 4,380 million cells per second on an A100. So `porous_jump()`
computes it before the step for the cells of a list (`CellValues` in `cell_values.hpp`), with two small kernels. The
first, `porous_sides`, stores density, momentum and drag of each cell of the list (`PorousSide`). The second reads them
for both ends of every link through the surface. `pull_cell()` then adds the stored result. Only the kernels with
`Sources` ([below](#streamcollide--the-kernel)) do so.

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
| `model` | `BgkOnly` (default: `collide()`), a `CollisionModel` for TRT / MRT / LES, the cell model of HRR ([collision.md](collision.md)), or that of a scalar with an eddy diffusivity ([scalar.md](scalar.md#eddy-diffusivity--eddymodelreal-eddy_diffusivityhpp)) |

In a porous cell the force passed to `collide()` is the total force
(body force + drag) returned by `porous_flow()`, and `inv_eps = 1/ε`.

## `StreamCollide<...>` — the kernel

A Kokkos functor that does one time step of one cell; [`step_cells()`](#step_cells-a-short-form-for-most-cells)
starts it on all cells. Members:

| Member | Meaning |
|---|---|
| `f_in` | $f^*(t)$, read-only, through the GPU read-only cache (`RandomAccess`) |
| `f_out` | $f^*(t+1)$ |
| `flags`, `table` | ids of the neighbours and the boundary table; `flags` is the view of the cell ids, or `FluidIds`, which says that no neighbour is a boundary cell |
| `own_ids` | id of the cell itself; cells with a boundary id are left out (`FluidIds`: none) |
| `forcing` | the `Forcing` struct, or `NoForcing`: the kernel has no force term |
| `scalars` | the `ScalarSet` |
| `link_row`, `link_q` | interpolated bounce-back data (empty if no bodies) |
| `omega`, `nx, ny, nz` | relaxation rate and grid size |
| `model` | `BgkOnly` or `CollisionModel` (template parameter `Model`; the solver picks `BgkOnly` for BGK without LES; HRR has its own kernel, `HrrStreamCollide`) |

Template switches, chosen per `run()` call by the solver:

| `General` | `Scalars` | Used when | Cost |
|---|---|---|---|
| `false` | `false` | no scalar and no force (body force, porous zones, IBM bodies): periodic flows, and on a CPU the cells away from boundaries | fastest: no table, no force |
| `true` | `false` | a force or boundary cells | reads ids, table, force |
| `true` | `true` | lattice scalars present | also updates every scalar at the cell |

A finite-volume scalar has kernels of its own ([weno_scalar.md](weno_scalar.md)): when all scalars
are of this kind, the flow takes the kernels with `Scalars = false`, which read the buoyancy as a
part of the force.

A third switch, `Sources`, is `true` when a force per cell, a sponge layer, a
scalar source term, a stress on a free-slip face or a porous zone is set
(`set_body_force_field`, `set_sponge`, `set_scalar_source`, `stress=` of a
boundary, `add_porous`). It selects a separate instantiation of the kernel that
reads the force, the sponge rate and target, holds the rule for the stress, adds
the values of `porous_jump()`, and calls
`ScalarSet::update_source()` instead of `update()`. Without them the kernel
gets `ForcingBase`, `ScalarSetBase` and `NoSponge`: the same code and the
same data as before these features existed, and the same speed.

The neighbours $\mathbf{x} - \mathbf{c}_i$ come from `Upstream` (`grid.hpp`), which wraps
the coordinates once per cell. `operator()(idx)` does: `cell_coords` → skip boundary cells → `Forcing::at`
(and, with `Sources`, `Forcing::sigma` and `target`) → `flow_cell` → (scalars)
`update` with the mass flux $\rho\mathbf{u}$, which is also the flux of the
scalar source terms ([scalar.md](scalar.md)).

**Why the scalars use $\rho\mathbf{u}$ and not $\mathbf{u}$:** in steady flow
$\nabla\cdot(\rho\mathbf{u}) = 0$ exactly in the LBM, so a uniform scalar
stays exactly uniform. Advecting with $\mathbf{u}$ would add a spurious source
$C\,\nabla\cdot\mathbf{u} = O(Ma^2)$ in this weakly compressible model.

## `step_cells()`: a short form for most cells

The rules for boundaries are the longest part of the kernel, but only the
cells beside a boundary cell, and those in or beside a porous zone, need them.
On a CPU all others take a short form:

| Cells | `flags` | `own_ids` | `General` |
|---|---|---|---|
| not porous, and no boundary cell or porous cell among the $3^d - 1$ neighbours | `FluidIds`: the compiler leaves out all that belongs to boundaries | the ids, with all other cells marked as boundary cells | `false` without a force and scalars, else `true` |
| the others | the ids | the ids | `true` |

- **On a CPU** most of a step is arithmetic, and the short form saves most of
  it. Two kernels run: the short form on all cells, where it leaves out the
  marked ones, then the full form on a list of these.
- **On a GPU** the full form steps all cells. The rules for boundaries cost
  little in a cell that has no boundary beside it, while a second kernel
  start costs about 8 µs and the cells of a list are not next to each other in
  memory. With neither a force nor a scalar the kernel is compiled without the
  force term (`NoForcing`), which saves arithmetic and registers. D3Q27 has no
  such kernel: it would compile for ten minutes.

`find_near()` of the solver makes the list and the marked ids, once after
every change of the cell ids. Both forms read only populations of the old
time level and write different cells, so their order does not matter. The
result is that of the full form alone to round-off: a compiler that fuses
multiplications and additions does it differently in a shorter kernel.
Without boundary cells there is one kernel on a CPU too. Two-phase flow
(`PhaseStreamCollide`) uses the same function, and so does the refined solver
(`BlockStreamCollide`, on every level) on a GPU and with HRR. On a CPU its other
collisions step a row of cells at a time, with the cells beside a boundary among
them ([refined_step.md](refined_step.md#rows-on-a-cpu)).

## `FlowAndFlux`: the mass flux in the same kernel (GPU)

A finite-volume scalar needs the mass $J$ that the links carry through the faces
([weno_scalar.md](weno_scalar.md#mass-flux)), after every flow step. $J$ is a sum of the populations
that this step streams, so a kernel of its own would read all of them a second time. On a GPU
`FlowAndFlux` (`flow_flux.hpp`) does both in one kernel, `lattiflow::stream_collide_flux`: it computes
$J$ of the cell with `fluid_link_flux()`, calls the flow step, and adds $J$ to the sum of the window.
The compiler loads a population that both parts read only once. The cells beside a boundary cell are
left out of the sum; the kernel with the rules for walls does them from the list of `find_near()`.
$J$ is the same bit for bit as with two kernels (`tests/test_flow_flux.cpp`). HRR and D3Q27, and a
CPU, keep the two kernels.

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
