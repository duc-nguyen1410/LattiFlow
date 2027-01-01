# One level's time step

Source: `detail/refined/refined_step.hpp`

[← index](README.md) · overview: [refinement.md](refinement.md) · physics: [methods §14](../methods.md#14-grid-refinement-refinedsolver)

`BlockStreamCollide` is the kernel that advances the interior cells of every
block of one level by one step of that level. It is the refined twin of
`StreamCollide` ([time_step.md](time_step.md)): every cell runs the **same**
`flow_cell()`; only the memory access differs.

| Accessor given to `flow_cell()` | Regular solver | Refined solver |
|---|---|---|
| `nbr_id(i)` | `flags(wrap(x − c_i))` | `flags(p + Shape::up(c_i), b)` (halo cells hold the neighbours' ids) |
| `nbr_f(i)` | `f_in(wrap(x − c_i), i)` | `read_up<S, B>(g_in, nbr, x, y, z, b, i)` ([refined_blocks.md](refined_blocks.md)) |
| `own_f(i)`, `store(i, v)` | `f_in(x, i)`, `f_out(x, i)` | `g_in(p, i, b)`, `g_out(p, i, b)` |

## `BlockStreamCollide<S, Real, …, B, General, Scalars, Model>`

| Member | Meaning |
|---|---|
| `g_in`, `g_out` | $f^*$ of this level at t and t + Δt_L (`cur`, `old`; swapped after the kernel) |
| `flags`, `table`, `nbr` | cell ids (halo included), boundary table, same-level neighbour blocks |
| `sc` | `BlockScalars`: the level's scalar populations, $C$ per cell (for buoyancy), $\omega_s$, and the level's `Buoyancy` force model |
| `omega` | $1/\tau_L$, $\tau_L = 2^L(\tau_0 - ½) + ½$ |
| `fx, fy, fz` | uniform body force of the level, $2^{-L}$ × the level-0 force |
| `lev` | $2^{-L}$, scales a porous zone's permeability |
| `model` | `BgkOnly` (default BGK, the plain `collide()`), `CollisionModel` (TRT / MRT / Smagorinsky) or `HrrModel` ([collision.md](collision.md)) with the level's own `omega` |

With `Scalars`, each cell also updates its scalars right after the flow:
`pull_scalar()` (streaming + boundary links) and the BGK relaxation towards
`scalar_feq()` ([scalar.md](scalar.md)) with the mass flux $\rho\mathbf{u}$.

A last template parameter `Src` (default `NoBlockSources`) selects the kernel
with a sponge layer and scalar source terms: `Src = BlockSources`
(`refined_moments.hpp`) holds the regular solver's `Forcing` (sponge part) and
`ScalarSources` on per-cell fields of the level, with the level's rates
($2^{-L}$ × the level-0 rate, like the body force). The kernel passes the
cell's `SpongeCell` to `flow_cell()` and gives a scalar with a source the
collision of `ScalarSet::update_source()`. It is a separate instantiation, so
the kernels without these features are the code they were
([level_coupling.md](level_coupling.md), "Sponge layers and scalar sources").
With `Planes = true`, `BlockSources` also has the terms of an ocean surface layer
(the stress of a free-slip face, a rotation per plane), and the kernel adds what
`porous_jump()` computed before the step for the surface of a porous zone
([time_step.md](time_step.md)); `planes_on()` picks these kernels when one of them is set.

A Brinkman field (`set_brinkman`) uses the same kernel. The drag
$-\alpha\rho\mathbf{u}$ is the force of a sponge layer with target velocity
zero that relaxes no scalar, so $2^{-L}\alpha$ is stored in `Level::sponge` and
the flag `brinkman_` keeps the two features apart. Unlike a sponge rate,
$\alpha$ has no upper limit. With one level this is the regular solver's
Brinkman step to round-off (`test_refined_state`).

## Rows on a CPU

A CPU core can do the arithmetic of several cells with one instruction (in
double precision 2 cells with SSE2, 4 with AVX2, 8 with AVX-512), if the
compiler finds a loop whose passes all do the same, with numbers that lie side
by side in memory. In a block, the values of one population lie side by side
along x. On a CPU `step_rows()` (`detail/refined/refined_rows.hpp`) therefore runs one
pass per row of $B$ cells instead of one per cell (`StepRow`):

| Step | Function | What it does |
|---|---|---|
| 1 | `pull_row()` | `f[i][x]` = $f^*_i$ of the upstream neighbours of the whole row: per direction one piece of the block itself, of the block beside it or of the halo, and one more cell at the end of the row that lies beyond the block |
| 2 | `boundaries()` | for the cells beside a boundary cell only, one after the other: the populations that come from boundary cells, by the rules of [boundary.md](boundary.md) |
| 3 | `records()` | the moments of these populations for the cells that another level reads ([level_coupling.md](level_coupling.md)): what `StoreMoments` would pull a second time after the step |
| 4 | `force()`, `collide()` | the force on each cell; then `flow_cell()`, the function of all other kernels, in a loop over x |
| 5 | `scalar()` | streaming and collision of every lattice scalar |

- **The compiler must see one straight loop.** A call that is not inlined, or
  a branch that depends on data, keeps it from using vector instructions. The
  collision (BGK, TRT, MRT, with or without LES) is therefore a constant of the
  loop (`FixedCollision`), everything that it calls is inlined
  (`LATTIFLOW_INLINE_ALL`), and the arrays of a cell live in a function that
  the loop calls. TRT, and BGK with LES, go through `collide_pairs()` of
  [collision.md](collision.md). For MRT the sums stand here a second time,
  because `collide_sums()` is a function call on a CPU.
- **Some rows are stepped cell by cell** by `BlockStreamCollide` itself: those
  with a cell in a porous zone or in a sponge layer, and all rows if a scalar
  has a source. HRR reads the velocities of the neighbours; it keeps the two
  kernels of `step_cells()` ([time_step.md](time_step.md)) and `StoreMoments`, and
  so does a run with an eddy diffusivity (`EddyModel`). D3Q27 keeps them because
  its rows take too long to compile (`kByRows` in `refined_impl.hpp`).
- **Halo cells** that face another level are filled 16 at a time
  (`FillCells`), and the mass flux of the links for the finite-volume scalars
  is computed for the faces of a row (`LinkFluxRow`).
- **The result is that of the kernels for one cell**
  (`tests/test_refined_rows.cpp`). The operations and their order are the same,
  so it is equal bit for bit where the processor multiplies and adds in two
  instructions, as with the packages from PyPI. With fused instructions
  (`LATTIFLOW_NATIVE_CPU`) the compiler joins other pairs in a loop than in a
  single cell, and the two agree to round-off.
- **Without a finer level** the cells are stepped one after the other by the
  two kernels of `step_cells()`, as in the regular solver, so that the results
  are those of the regular solver bit for bit in every build.
- **A new term in `BlockStreamCollide` needs its place in `StepRow` too**, or
  its cells must be left to the kernel for one cell (`plain` in
  `StepRow::operator()`). Otherwise it is missing on a CPU.

A GPU steps all cells with `BlockStreamCollide`: there every cell is a thread,
and many threads run the same instruction anyway.

## Curved walls

A resting body of `add_geometry()` (`WallMethod::Auto` or `Interpolated`) has
interpolated bounce-back on every level, with the rule and the code of the
regular solver: `interpolated_bb()` ([boundary.md](boundary.md)). The files are
`refined_links.hpp` (host) and the member `links` of `BlockStreamCollide`,
`StoreMoments` and `BlockMomentumExchange`.

1. `rasterize_body()` places the body in cells of level $L$ (scale and offset
   times $2^L$, exact in floating point) and calls `rasterize()`
   ([geometry.md](geometry.md)) on a window around it. Level $L$ thus gets the
   cells and fractions $q$ that a uniform grid as fine as level $L$ has.
2. `mark_wall_bodies()` gives the cells inside their wall id, over the id of
   the geometry function, so `refine_near` sees the body.
3. `make_block_links()` stores the fractions as a row number per padded cell
   and a table (row, direction), as `link_row_` / `link_q_` of the regular
   solver. Without such a body both views are empty and every link is plain
   bounce-back.

$q$ is a fraction of a link of the level, and the rule uses populations of one
time only, so no factor between levels enters. For $q < ½$ it reads
$f^*_k(\mathbf{x} - \mathbf{c}_k)$ from the neighbour on the other side of the
cell (`read_up()`).

**The surface must lie inside one level.** A halo cell that faces another
level has the id of that level's cell, which lies in another staircase of the
same body, and the population from the other side of a cell next to the
interface would be a rebuilt one. `make_block_links()` therefore refuses a
body if a fluid cell with a link to it has a neighbour cell on another level,
and names the place. `Refinement::near` leaves the two fine cells that this
needs (`kNearMargin`). Level interfaces deep inside a body do no harm.

Checks (`tests/test_refined_curved.cpp`): without refinement, or with level 1
everywhere, the velocity equals the regular solver's bit for bit. Poiseuille
flow in a channel inclined by atan(1/2), $32 × 16$ to $128 × 64$ level-0
cells: the error falls from 5.8e-4 to 5.4e-5 of the maximum velocity (mean
order 1.72; staircase walls 4.4e-2 to 1.2e-2, order 0.96). On the last grid level 0
fills the centre, and the uniform fine grid has 3.3e-5. With a coarse region of the same
size the error falls by a factor of 4.0 when the cells are halved, so the edge of a level is second order too.

## Relaxation per level

All levels use the same lattice velocities, so $\Delta t_L = \Delta x_L = 2^{-L}$
(acoustic scaling). The same physical viscosity needs

$$\tau_L - ½ = 2^L(\tau_0 - ½),\qquad\text{i.e. } \tau_f = 2\tau_c - ½ .$$

| Collision | Per level |
|---|---|
| BGK | $\omega_L = 1/\tau_L$ |
| TRT | $\omega_+ = 1/\tau_L$; the magic parameter $\Lambda = (\tau_+ - ½)(\tau_- - ½)$ is the **same on every level** where $\tau_L \ge 0.6$ (default Λ), so $\tau_{-,L} = ½ + \Lambda/(\tau_L - ½)$ (wall position and accuracy properties of TRT are those of Λ, independent of τ); at smaller $\tau_L$ it is bounded for stability, see [level_coupling.md](level_coupling.md) |
| MRT | as TRT for the shear and odd moments; the other even moments keep their fixed rates on every level (as on the regular grid) |
| HRR | $\omega = 1/\tau_L$, the same σ on every level. The velocity gradient of a cell (`velocity_at()`) reads the $f^*$ of its neighbours at time t: in the block, in a neighbour block of the same level, or in the block's own halo, which `HaloFill` has filled for this step. The halo is one cell wide, so next to an interface the one-sided stencil is first order |
| Smagorinsky | in each level's lattice units with the level's own cell size as filter width: $\tau = \tfrac12\bigl(\tau_L + \sqrt{\tau_L^2 + 18\sqrt2\,C_s^2\vert\Pi\vert/\rho}\bigr)$. The eddy viscosity in physical units is $(C_s\Delta x_L)^2\vert S\vert$, so it is smaller on finer levels, as in an LES on any non-uniform grid. With `turbulent_prandtl` the relaxation time of a scalar follows from this $\nu_t$ (`EddyModel`, [scalar.md](scalar.md#eddy-diffusivity--eddymodelreal-eddy_diffusivityhpp)) |

`set_tau()` and `set_scalar_diffusivity()` change the level-0 value; `tau(L)`,
`tau_s(s, L)` and $\omega_L$ follow on every level, and the factors of the
interface rescaling are formed from them in every step.

## The level loop

`RefinedKokkosSolver::step_level(L, w)` ([refinement.md](refinement.md)) is
four named sub-steps, then two steps of level L + 1:

```{image} ../pictures/level_steps.png
:alt: Three levels over one time step of level 0: one step of level 0, two of level 1 and four of level 2, numbered in the order in which they are done
:width: 100%
:target: ../_images/level_steps.png
```

*The calls of `step_level` for three levels, in their order. Click the picture to enlarge it.*

| Sub-step | Function (refined_impl.hpp, kernel launch in refined_advance.hpp) | Kernel |
|---|---|---|
| halo cells facing another level | `fill_halos(L, w)` | `HaloFill` ([level_coupling.md](level_coupling.md)) |
| stream + collide | `stream_collide(L)` | `BlockStreamCollide` |
| swap `cur` / `old` (flow and scalars) | in `step_level` | — |
| interface moments | `store_moments(L, …)`; on a CPU written by `stream_collide(L)`, except with HRR, an eddy diffusivity and D3Q27 | `StoreMoments` |

## Where extra physics goes

The places where new physics plugs in. (Immersed bodies and the given force
per cell are done this way: `ib.add(p, b, Fx, Fy, Fz)` after buoyancy in
`BlockStreamCollide`, `ibm_forcing(L)` before `stream_collide(L)` and
`ibm_.move(L)` after the swap in `step_level()`; see
[refined_ibm.md](refined_ibm.md).)

| Physics | Where |
|---|---|
| another per-cell force | `BlockStreamCollide::operator()`, the `Fx, Fy, Fz` block before `flow_cell()` (as buoyancy and the IBM field `ib`); the force field is a per-level view like `BlockScalars::c`, scaled by $2^{-L}$ |
| a second distribution on every level | like the scalars: a per-level struct like `BlockScalars`, updated in `BlockStreamCollide` after the flow; its interface moments in `StoreMoments` / `HaloFill` (as `kScalarMoments`) |
| per-block halo exchange (MPI) | `fill_halos(L, w)`: blocks owned by another rank are another source of halo cells, beside the coarse / fine entries of `HaloFill`; `read_up` then reads them from the halo instead of in place |
| second-order outflow | the boundary links in `flow_cell()` (`boundary.hpp`, shared with the regular solver). Extrapolation needs a cell two cells inward; `read_up` reads only one cell across a block face, so it needs a two-cell lookup through `nbr` (and an outflow kept off level interfaces) |

## Debugging tips

- Without refinement boxes `BlockStreamCollide` must reproduce the regular
  solver exactly (`test_refined`, "No refinement vs regular solver", and
  the TRT / LES version in the same test).
- A force that is wrong by a factor 2 on a fine level: check `fx` (scaled by
  $2^{-L}$) and `Buoyancy` (scaled the same way in `scalars_for()`).
