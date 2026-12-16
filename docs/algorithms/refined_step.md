# One level's time step — `detail/refined_step.hpp`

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
| `model` | `BgkOnly` (default BGK, the plain `collide()`) or `CollisionModel` (TRT / MRT / Smagorinsky, [collision.md](collision.md)) with the level's own `omega` |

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

A Brinkman field (`set_brinkman`) uses the same kernel. The drag
$-\alpha\rho\mathbf{u}$ is the force of a sponge layer with target velocity
zero that relaxes no scalar, so $2^{-L}\alpha$ is stored in `Level::sponge` and
the flag `brinkman_` keeps the two features apart. Unlike a sponge rate,
$\alpha$ has no upper limit. With one level this is the regular solver's
Brinkman step to round-off (`test_refined_state`).

## Relaxation per level

All levels use the same lattice velocities, so $\Delta t_L = \Delta x_L = 2^{-L}$
(acoustic scaling). The same physical viscosity needs

$$\tau_L - ½ = 2^L(\tau_0 - ½),\qquad\text{i.e. } \tau_f = 2\tau_c - ½ .$$

| Collision | Per level |
|---|---|
| BGK | $\omega_L = 1/\tau_L$ |
| TRT | $\omega_+ = 1/\tau_L$; the magic parameter $\Lambda = (\tau_+ - ½)(\tau_- - ½)$ is the **same on every level**, so $\tau_{-,L} = ½ + \Lambda/(\tau_L - ½)$ (wall position and accuracy properties of TRT are those of Λ, independent of τ) |
| MRT | as TRT for the shear and odd moments; the other even moments keep their fixed rates on every level (as on the regular grid) |
| Smagorinsky | in each level's lattice units with the level's own cell size as filter width: $\tau = \tfrac12\bigl(\tau_L + \sqrt{\tau_L^2 + 18\sqrt2\,C_s^2\vert\Pi\vert/\rho}\bigr)$. The eddy viscosity in physical units is $(C_s\Delta x_L)^2\vert S\vert$, so it is smaller on finer levels, as in an LES on any non-uniform grid. |

`set_tau()` and `set_scalar_diffusivity()` change the level-0 value; `tau(L)`,
`tau_s(s, L)` and $\omega_L$ follow on every level, and the factors of the
interface rescaling are formed from them in every step.

## The level loop

`RefinedKokkosSolver::step_level(L, w)` ([refinement.md](refinement.md)) is
four named sub-steps, then two steps of level L + 1:

| Sub-step | Function (refined_impl.hpp) | Kernel |
|---|---|---|
| halo cells facing another level | `fill_halos(L, w)` | `HaloFill` ([level_coupling.md](level_coupling.md)) |
| stream + collide | `stream_collide(L)` | `BlockStreamCollide` |
| swap `cur` / `old` (flow and scalars) | in `step_level` | — |
| interface moments | `store_moments(L, …)` | `StoreMoments` |

## Where extra physics goes

Not implemented yet; these are the places it plugs in. (Immersed bodies are
done this way: `ib.add(p, b, Fx, Fy, Fz)` after buoyancy in
`BlockStreamCollide`, `ibm_forcing(L)` before `stream_collide(L)` and
`ibm_.move(L)` after the swap in `step_level()`; see
[refined_ibm.md](refined_ibm.md).)

| Physics | Where |
|---|---|
| a per-cell force (phase-field surface tension) | `BlockStreamCollide::operator()`, the `Fx, Fy, Fz` block before `flow_cell()` (as buoyancy and the IBM field `ib`); the force field is a per-level view like `BlockScalars::c`, scaled by $2^{-L}$ |
| a second distribution (phase field) | like the scalars: a per-level struct like `BlockScalars`, updated in `BlockStreamCollide` after the flow; its interface moments in `StoreMoments` / `HaloFill` (as `kScalarMoments`) |
| per-block halo exchange (MPI) | `fill_halos(L, w)`: blocks owned by another rank are another source of halo cells, beside the coarse / fine entries of `HaloFill`; `read_up` then reads them from the halo instead of in place |
| second-order outflow | the boundary links in `flow_cell()` (`boundary.hpp`, shared with the regular solver). Extrapolation needs a cell two cells inward; `read_up` reads only one cell across a block face, so it needs a two-cell lookup through `nbr` (and an outflow kept off level interfaces) |

## Debugging tips

- Without refinement boxes `BlockStreamCollide` must reproduce the regular
  solver exactly (`test_refined`, "No refinement vs regular solver", and
  the TRT / LES version in the same test).
- A force that is wrong by a factor 2 on a fine level: check `fx` (scaled by
  $2^{-L}$) and `Buoyancy` (scaled the same way in `scalars_for()`).
