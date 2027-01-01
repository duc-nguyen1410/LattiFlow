# The regular solver

Source: `include/lattiflow/detail/uniform/solver_impl.hpp`

[← index](README.md) · map of the code: [code-guide.md](../code-guide.md)

`KokkosSolver<S, Real, Exec>` is the class behind the public
`lattiflow::Solver` (one instantiation per lattice × precision × device,
created by `make_solver()` in `src/lattiflow.cpp`). It owns the device data
and runs the time loop; all physics is in the step files it includes.

## Data

| Member | Shape | Content |
|---|---|---|
| `f_`, `f_next_` | (nx, ny, nz, Q) | populations $f_i$: input and output of a step |
| `flags_` | (nx, ny, nz) | cell ids ([boundary_table.md](boundary_table.md)) |
| `table_` | 256 | `BcEntry` per id |
| `link_row_`, `link_q_` | per cell / (rows, Q) | link fractions for interpolated bounce-back |
| `scalars_[s]` | `ScalarField` | `h`, `h_next` populations, per-cell value `c`, diffusivity, buoyancy data, `omega`; source term (`rate`, `g`, the view `q`) and sponge target (`relax`, `target`, `target_field`) |
| `sponge_sig_`, `sponge_w_`, `sponge_u_`, `sponge_uf_[3]` | per cell / 6 doubles / 3 doubles / per cell | sponge layer: rate (empty: none), its factor per velocity component and the rotation, target velocity as a constant or as a profile ([forcing.md](forcing.md)) |
| `ib_*`, `ib_field_[3]` | per marker / per cell | IBM markers and force field ([ibm.md](ibm.md)) |
| `ids_host_` | host vector | the geometry in C order (kept for `geometry()` and body rasterisation) |
| `force_`, `gravity_` | 3 doubles each | body force and gravity |

Memory: `2 × cells × Q × sizeof(Real) + cells` bytes for the flow, plus
`2 × cells × Q_s × sizeof(Real)` per scalar.

```{image} ../pictures/gpu_buffers.png
:alt: A cell reads one population from each neighbour in the buffer f_, the kernel stream_collide does the five parts of the step, and the cell writes its nine populations into the buffer f_next_; then the buffers swap. Below, the order of the bytes: one array per population on a GPU, the populations of a cell side by side on a CPU
:width: 100%
:target: ../_images/gpu_buffers.png
```

*The two buffers `f_` and `f_next_` in one step, and the order of their bytes on a GPU and on a CPU. Click
the picture to enlarge it.*

## The time loop

```cpp
void run(int steps);                 // public entry point
template <bool General, bool Scalars, bool Sources, class Model>
void run_steps(int steps, const Model& model);             // the loop
template <bool General, bool Scalars, bool Sources, class Model>
void stream_collide(const ForcingT& F, const Model& model);   // one StreamCollide launch
void swap_buffers();                 // f_ <-> f_next_, h <-> h_next
```

`run(steps)`:

1. picks the kernel variant: `Scalars` if there are scalars; else `General`
   if there are boundary or porous cells, IBM bodies or a non-zero body
   force; else the fast periodic path. `Sources` selects the kernels with a
   force per cell, a sponge layer, scalar source terms, the stress of a
   free-slip face and the surface of a porous zone, only when one of them is set
   ([time_step.md](time_step.md));
2. calls `run_steps<General, Scalars, Sources>(steps)` between two
   `Kokkos::fence()` and a timer;
3. records the time and MLUPS = fluid cells × steps / seconds / 10⁶.

`stream_collide()` is defined in `solver_advance.hpp`: its kernels are the slowest part of
the build and compile in units of their own (`src/uniform_advance.cpp.in`).

`run_steps()` is the textbook loop:

```cpp
const ForcingT F = forcing();               // body force + buoyancy (+ IBM field)
for (int step = 0; step < steps; ++step) {
  if (!ibm_.empty()) ibm_forcing(F);        // IBM force field for this step
  stream_collide<General, Scalars, Sources>(F);  // every cell: steps 1-5 of time_step.md
  swap_buffers();                           // f* at t+1 becomes the next input
  if (!ibm_.empty()) ibm_move();            // move the markers
}
```

`stream_collide()` packs the scalars into a `ScalarSet` (with `sources()`, the
`ScalarSources` of [scalar.md](scalar.md), when `Sources`), then launches
`StreamCollide` through `step_cells()` ([time_step.md](time_step.md)): one
`parallel_for(RangePolicy(0, cells))`, and with boundary cells in the grid a second one on
the list of the cells beside them.

## `forcing()` — building the force

Builds the `Forcing` struct ([forcing.md](forcing.md)) on the host:

- `f` = body force; for each buoyant scalar s (non-zero expansion and
  gravity), $\mathbf{b}_s = -\mathbf{g}\beta_s$ and $\mathbf{f} \mathrel{-}= \mathbf{b}_s C_{0,s}$;
- `c[s]` = the per-cell value view of each buoyant scalar (filled by the
  scalar update every step);
- with IBM bodies, `ib[3]` = the IBM force field views;
- `ff[3]` = the force per cell of `set_body_force_field`, or empty views;
- with a sponge layer, `sponge`, `sig`, `ut` and `utf` from `set_sponge`.

The struct holds views (handles), so it is built once per `run()`; the IBM
field it points to is refilled every step by `ibm_forcing()`.

## `set_scalar_source(s, source)` and `set_sponge(sponge)`

Both store their arguments on the host (per-cell arrays as device views,
`to_cells()`), and both keep the value of every scalar they touch: they take
`sources()` before and after the change and call `shift_source()`
(`shift_scalar_source` in [fields.md](fields.md)). A scalar that had no source
gets its per-cell value from the populations first (`refresh_value`). Zeros
(a rate that is zero everywhere, a default `ScalarSource`) free the views and
turn the feature off; `source_on(s)` tells whether scalar s has a source or
is relaxed, and `stored_value(s)` gives the outputs its per-cell value.
`set_sponge` checks $0 \le \sigma < 2$ in every cell and the sizes of the
arrays. Combinations that are refused, at `run()`: a sponge with IBM bodies
or a phase field; a rotation, or `directions` other than 1, with porous zones; a sponge or a
source with the adjoint (`adjoint_flow()`
names them as unsupported).

## Geometry and boundaries

| Function | What it does |
|---|---|
| `add_boundary(b)` / `update_boundary(id, b)` | new / changed table entry (`make_bc_entry`) |
| `add_porous(z)` / `update_porous(id, z)` | porous table entry (`make_porous_entry`) |
| `set_geometry(ids)` | sets all cell ids, counts fluid cells, uploads to `flags_` |
| `add_geometry(mesh or polygon, options)` | rasterises ([geometry.md](geometry.md)); a static body becomes a wall id via `add_body()`, a moving one an IBM body via `add_ibm_body()` |
| `add_body(raster, options)` | marks inside cells, stores link fractions (unless `WallMethod::Staircase`), uploads |
| `upload_ids()`, `upload_links()` | host → device copies |
| `boundary_force(id, centre)` | `MomentumExchange` reduction ([momentum_exchange.md](momentum_exchange.md)), or `ibm_force()` for IBM bodies |

## Fields and scalars

| Function | Implemented with |
|---|---|
| `set_uniform`, `set_fields` | `fill_uniform`, `fill_from_fields` ([fields.md](fields.md)) |
| `density`, `velocity` | `compute_moments` |
| `total_mass` | `sum_populations(f_)` |
| `add_scalar(D)` | allocates `h`, `h_next`, sets $\omega_s = 1/(D/c_s^2 + ½)$ |
| `set_scalar_uniform`, `set_scalar` | `fill_scalar` ([scalar.md](scalar.md)) |
| `scalar`, `total_scalar` | `compute_scalar`; `sum_populations(h)`, or the sum of the per-cell values for a scalar with a source |
| `set_gravity`, `set_buoyancy` | stored, used by `forcing()` |
| `device_populations` | `view_of(f_)` / `view_of(h)`: pointer, shape, strides, no copy ([fields.md](fields.md)) |
| `device_density`, `device_velocity`, `device_scalar` | `compute_moments` / `compute_scalar` into `out_rho_`, `out_u_`, `out_c_[s]`, then `view_of()` |
| `probe(cells)` | `probe_cells` into a (1, cells, values) buffer, copied back |
| `run_probes(steps, cells, every)` | `advance(every)` + `probe_cells` into row k, repeated; one copy back at the end |

## Debugging tips

- `last_mlups()` after `run()` tells you whether a change slowed the kernel.
  Compare with `examples/run.cpp` (`lattiflow_run`) on the same grid.
- Everything that changes the geometry calls `upload_ids()`; if a new
  boundary seems ignored, check that it was uploaded before `run()`.
