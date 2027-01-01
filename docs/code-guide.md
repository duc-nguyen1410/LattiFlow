# Reading the LattiFlow code

A guide for someone who wants to understand (or change) the source. The
physics and formulas are in [methods.md](methods.md); this file explains where
things are and in which order to read them. Each source file has its own page,
with every function explained, in [algorithms/](algorithms/README.md).

## 1. The big picture

```{image} pictures/code_layers.png
:alt: Seven layers from top to bottom: your script, the Python package with units.py, solver.py, refined.py and runner.py, the nanobind bindings, the public C++ headers, the library in src, the kernels in include/lattiflow/detail, and Kokkos with Cuda and OpenMP
:width: 100%
:target: _images/code_layers.png
```

*The layers at a glance. The list below names more of the files. Click the picture to enlarge it.*

```
Python (lattiflow package)      python/lattiflow/units.py                 Simulation: inputs and results in your units
                                python/lattiflow/solver.py                Solver: NumPy / DLPack in / out, docstrings
                                python/lattiflow/refined.py               RefinedSolver
                                python/lattiflow/runner.py                Runner: schedules, output, checkpoints
                                python/lattiflow/ecs.py                   Newton, Arnoldi, continuation
                                python/lattiflow/post.py                  spectra, PDFs, time series
   │
nanobind bindings               python/src/bindings.cpp                   thin layer, no logic
   │
public C++ API (no Kokkos)      include/lattiflow/lattiflow.hpp           Solver, Config, Boundary, ...
                                include/lattiflow/refined.hpp             RefinedSolver
                                include/lattiflow/geometry.hpp            Mesh, Polygon, STL
                                include/lattiflow/vtk.hpp                 VTK output
   │
library (compiled once)         src/lattiflow.cpp                         Kokkos start/stop, make_solver()
                                src/uniform_instance.cpp.in               uniform solver, one unit per lattice and precision
                                src/refined_instance.cpp.in               refined solver, one unit per lattice, precision, block size
                                src/*_advance.cpp.in                      kernels of the time step, in further units
                                src/refined*.cpp                          make_refined_solver()
                                src/geometry.cpp                          STL, rasterisation
                                src/vtk.cpp                               file writers
                                src/mpi.cpp                               MPI wrapper of Solver (optional)
   │
Kokkos kernels (internal)       include/lattiflow/detail/                 one folder per layer:
                                  cell/                                   the physics of one cell, shared by both solvers;
                                                                          one file per algorithm step (table in §2)
                                  formula/                                formulas of the user, evaluated in every cell
                                  uniform/                                Solver: solver_impl.hpp (the class), its kernels
                                  refined/                                RefinedSolver: refined_impl.hpp (the class), its kernels
                                  bodies/                                 immersed bodies, markers, springs, moving porous shapes
                                  adjoint/                                discrete adjoint of Solver
                                  output/                                 derived fields, reductions, checkpoint files
```

`cell/` and `formula/` know nothing about a grid: a term written there works in both solvers.

Only the files in `src/` and `include/lattiflow/detail/` see Kokkos. A user
program includes `lattiflow/lattiflow.hpp` and links the library; it never needs a
CUDA compiler.

## 2. Suggested reading order

1. **`include/lattiflow/lattiflow.hpp`**: the whole API with comments. Read it first;
   it tells you what the solver can do.
2. **`include/lattiflow/detail/cell/stencils.hpp`**: the velocity sets (short).
3. **The algorithm, one file per step** in the folders of `include/lattiflow/detail/`, in the
   order a time step uses them:

   | File | What it holds | methods.md |
   |---|---|---|
   | `cell/grid.hpp` | cell index, periodic `wrap()`, cell ↔ (x, y, z) | §4, §16 |
   | `cell/boundary_table.hpp` | cell ids, `BcEntry`, `make_bc_entry()` | §6, §7, §9 |
   | `cell/equilibrium.hpp` | `feq()` | §1 |
   | `cell/streaming.hpp` | `stream()`: pull from the upstream neighbour | §4 |
   | `cell/boundary.hpp` | `bounce_back()`, `anti_bounce_back()`, `interpolated_bb()`, `apply_boundaries()` | §6, §11 |
   | `cell/boundary.hpp` (outflow) | `convective_outflow()`, `NoGhost`, `moving_links_balanced()`: convective outflow with ghost values in the outflow cells; moving walls with the local density ([algorithms/outflow.md](algorithms/outflow.md)) | §6.1, §6.2 |
   | `cell/moments.hpp` | `density_momentum()`, `velocity()` | §1, §5 |
   | `cell/forcing.hpp` | `Forcing`, `guo_force()`, `porous_flow()` | §5, §8, §9 |
   | `cell/collision.hpp` | `collide()`: BGK + Guo source; `CollisionModel`: TRT, MRT, Smagorinsky LES | §4, §4.1, §5 |
   | `cell/hrr.hpp` | HRR collision: `HrrBasis` (third-order Hermite terms per lattice), `velocity_gradient()`, `HrrModel`, `HrrCell` | §4.1, [collision-guide §6](collision-guide.md#6-hrr-hybrid-recursive-regularized-bgk) |
   | `cell/scalar.hpp` | scalar equilibrium, boundaries, `ScalarSet::update()` | §7 |
   | `cell/flat_ice.hpp` | flat ice at a wall: temperature, salinity and melting rate on its surface | [ice.md](algorithms/ice.md#flat-ice) |
   | `cell/eddy_diffusivity.hpp` | eddy diffusivity of scalars with the Smagorinsky model: `EddyModel`, `scalar_rate()`, `FvEddy` | §7 |
   | `cell/flow_cell.hpp` | `flow_cell()`: steps 1–4 for one cell, for both solvers; `porous_surface()`: the surface of a porous zone | §4, §9 |
   | `cell/step_cells.hpp` | how a kernel runs over the cells: all at once on a GPU, apart from the boundaries on a CPU | |
   | `uniform/time_step.hpp` | the `StreamCollide` kernel of the uniform solver | §4 |
   | `uniform/fields.hpp` | initial fields and outputs (ρ, u, point probes, total mass) | §3 |
   | `cell/body_force.hpp` | force and torque of the fluid on a body, what one cell gives, for both solvers: `wall_force()` (walls), `porous_force()` (porous zones) | §9, §12 |
   | `uniform/momentum_exchange.hpp` | force and torque on walls: `wall_force()` summed over the cells | §12 |
   | `uniform/halo.hpp` | MPI slabs, ghost-plane pack / exchange (with `src/mpi.cpp`, [mpi.md](algorithms/mpi.md)) | |
   | `output/checkpoint.hpp` | checkpoint files: `CheckpointWriter`, `CheckpointReader`, header check; used by `save_checkpoint()` / `load_checkpoint()` of both solvers ([checkpoint.md](algorithms/checkpoint.md)) | |
   | `cell/phase_field.hpp` | two-phase flow, one cell: gradients, chemical potential, forces, the contact angle at a wall, collisions of g and h | §18 |
   | `cell/phase_volumes.hpp` | two-phase flow, one cell: the step of φ by finite volumes (`scheme="weno5"`) | §18 |
   | `cell/cell_values.hpp` | `CellValues`: a few numbers for some cells only, computed by a kernel of their own before the step (surfaces of porous zones, walls beside two fluids) | |
   | `uniform/phase_step.hpp` | two-phase flow: `PhaseSum` or `PhaseMove`, `PhaseStreamCollide`, initial state, outputs | §18 |
   | `output/derivatives.hpp` | post-processing: grad, div, curl, laplacian, strain rate, Q, λ2, Liutex, Ω, wall shear | §19 |
   | `output/reductions.hpp` | post-processing: integrals, norms, extrema, plane averages, time-average sums | §19 |
   | `output/grid_post.hpp` | `GridPost`: derived fields, reductions and Nusselt number on a uniform grid, once for both solvers | §19 |

   `flow_cell.hpp` is the heart of the code: `flow_cell()` reads like the
   textbook algorithm, one call per step.
4. **`include/lattiflow/detail/uniform/solver_impl.hpp`**: `KokkosSolver`, the class
   behind `lattiflow::Solver`. Start at `run()` and `run_steps()` (the time
   loop). Its other functions are in files by topic beside it: `solver_setup.hpp`,
   `solver_advance.hpp`, `solver_bodies.hpp`, `solver_scalars.hpp`, `solver_wall_flux.hpp`, `solver_fv_scalars.hpp`,
   `solver_fine_scalar.hpp`, `solver_ice.hpp`, `solver_flat_ice.hpp`, `solver_particles.hpp`, `solver_forcing.hpp`,
   `solver_phase.hpp`, `solver_adjoint.hpp`, `solver_results.hpp`, `solver_state.hpp`.
5. **`src/lattiflow.cpp`**: how `make_solver()` picks the lattice; `src/uniform_impl.hpp`
   picks the device and precision (one template instantiation per combination).
6. Then, depending on interest: `src/geometry.cpp` + the `add_body()` part of
   `KokkosSolver` (bodies, methods §10–12), `bodies/ibm.hpp` (methods §13),
   `bodies/spring.hpp` and `bodies/spring_coupling.hpp` (spring-mounted bodies, methods §13.1),
   the refined solver (methods §14), `src/vtk.cpp` (methods §15).

   The refined solver has its own step files in the folder `refined/`, read in this order (start
   with [algorithms/refinement.md](algorithms/refinement.md)):

   | File | What it holds | Page |
   |---|---|---|
   | `refined_blocks.hpp` | `BlockShape`, `read_up()`, `HaloEntry`, `pull_scalar()` | [refined_blocks.md](algorithms/refined_blocks.md) |
   | `refined_layout.hpp` | block tree, 2:1 balance, halo / record / neighbour tables (host) | [refined_blocks.md](algorithms/refined_blocks.md) |
   | `refined_moments.hpp` | moment records, `Buoyancy`, `StoreMoments` | [level_coupling.md](algorithms/level_coupling.md) |
   | `level_coupling.hpp` | `rebuild()`, `HaloFill`: coarse ↔ fine | [level_coupling.md](algorithms/level_coupling.md) |
   | `refined_follow.hpp`, `refined_rebuild.hpp`, `refined_store.hpp` | `set_adaptive_refinement()`: where the flow wants a level; new blocks during a run and what they are made from; kept memory | [refined_follow.md](algorithms/refined_follow.md) |
   | `refined_step.hpp` | `BlockStreamCollide`: `flow_cell()` on every block cell | [refined_step.md](algorithms/refined_step.md) |
   | `refined_rows.hpp` | the same on a CPU, a row of cells at a time; halo cells 16 at a time | [refined_step.md](algorithms/refined_step.md#rows-on-a-cpu) |
   | `refined_fine_scalar.hpp` | a scalar on finer cells than the flow (`finer=`) on every level | [fine_scalar.md](algorithms/fine_scalar.md#refined-grids) |
   | `refined_ice.hpp`, `refined_ice_salt.hpp`, `refined_ice_follow.hpp` | ice on the finest level: heat, salt, blocks that follow its surface | [ice.md](algorithms/ice.md#refined-grids) |
   | `refined_flat_ice.hpp` | flat ice at a wall, on every level | [ice.md](algorithms/ice.md#flat-ice) |
   | `refined_phase.hpp`, `refined_phase_follow.hpp` | two fluids: the interface on the finest level, one fluid in every coarser block; blocks that follow the interface | [refined_phase.md](algorithms/refined_phase.md) |
   | `refined_output.hpp` | `block_cell_values()`: ρ, u, C of a block cell | [refined_output.md](algorithms/refined_output.md) |
   | `refined_force.hpp` | `BlockMomentumExchange`: force and torque on a bounce-back wall, one level | [momentum_exchange.md](algorithms/momentum_exchange.md) |
   | `refined_ibm.hpp` | `RefinedIbm`: immersed bodies on one level (block lookup, `BlockIbmMoments`, force sums in level-0 units, placement checks) | [refined_ibm.md](algorithms/refined_ibm.md), [refined-ibm-guide.md](refined-ibm-guide.md) |
   | `refined_links.hpp` | interpolated walls of resting bodies, one level | [refined_step.md](algorithms/refined_step.md#curved-walls) |
   | `refined_post.hpp` | derived fields, reductions and averages on one level | [refined_output.md](algorithms/refined_output.md) |
   | `refined_impl.hpp` | `RefinedKokkosSolver`: `step_level()` = `fill_halos()` + `stream_collide()` + `store_moments()`; its other functions by topic in `refined_setup.hpp`, `refined_bodies.hpp`, `refined_scalars.hpp`, `refined_fv_scalars.hpp`, `refined_forcing.hpp`, `refined_results.hpp`, `refined_state.hpp` | [refinement.md](algorithms/refinement.md) |

## 3. What happens in one time step (regular solver)

`Solver::run(n)` → `KokkosSolver::run()`:

1. choose the kernel variant (fast periodic / general / with scalars);
2. `run_steps()` loops `n` times:

   ```cpp
   for (int step = 0; step < steps; ++step) {
     if (!ibm_.empty()) ibm_forcing(F);    // IBM force field (methods §13), new
                                           // velocity of bodies on springs (§13.1)
     stream_collide<General, Scalars, Sources>(F, model);  // StreamCollide over all cells
     swap_buffers();                       // f_ <-> f_next_
     if (!ibm_.empty()) ibm_move();        // move the markers
   }
   ```

   Inside `StreamCollide`, every cell runs `flow_cell()`:
   1. `stream()` pulls $f_i$ from the upstream neighbours;
   2. `apply_boundaries()` replaces what came from boundary cells;
   3. `density_momentum()` and `velocity()` give ρ and u;
   4. `collide()` relaxes towards `feq()` and adds the Guo force, and the
      result is written to the second buffer;
   5. then `ScalarSet::update()` does the same for the scalars of that cell.

   All five steps run in one GPU kernel, so f is read and written once per
   step (fast), while each step stays a separate, readable function.
3. measure the time (MLUPS).

With a phase field (`add_phase_field()`), `advance()` runs
`run_phase_steps()` instead: per step the `PhaseSum` kernel ($\phi = \sum_i h_i$
after streaming; with `scheme="weno5"` `PhaseMove`, a step of $\phi$ by finite volumes) and the `PhaseStreamCollide` kernel (stream $g$ and $h$, walls,
`phase_cell()`), then both buffer pairs are swapped
([algorithms/phase_step.md](algorithms/phase_step.md)). `f_` / `f_next_` then
hold the hydrodynamic $g_i$.

Results (`density()`, `velocity()`, ...) are computed on demand from the
populations by small kernels (`compute_moments()`, `compute_scalar()`) and
copied to the host. `device_density()` etc. run the same kernels into a
solver-owned device buffer and hand out a view of it instead (no copy;
`DeviceArray`, exposed to Python through DLPack); `probe()` / `run_probes()`
evaluate the same per-cell code at a few cells only (`probe_cells()`).
`RefinedSolver` has the same functions with a `level` argument; there every
output goes through `block_cell_values()` ([refined_output.md](algorithms/refined_output.md)).

## 4. Templates you will meet

The kernels are templates so that one source compiles to fast code for every
case. The template parameters are:

| Parameter | Values | Meaning |
|---|---|---|
| `S` | `D2Q9`, `D3Q19`, `D3Q27` | flow velocity set |
| `SS` | `D2Q5`, `D3Q7` | scalar velocity set (follows `S`) |
| `Exec` | `Kokkos::Cuda`, `Kokkos::OpenMP` | where the kernel runs |
| `Real` | `double`, `float` | storage / arithmetic precision |
| `General`, `Scalars` | `bool` | kernel variant (methods §4) |
| `B` | 16, 32, 64 | block size of the refined solver |

`flow_cell()` takes small lambdas (`nbr_id`, `nbr_f`, `own_f`, `store`) for its
memory access. That way the regular solver (periodic grid) and the refined
solver (blocks with halos) share the same physics code and only differ in how
they find a neighbour.

## 5. Data on the device

| Member (`KokkosSolver`) | Shape | Content |
|---|---|---|
| `f_`, `f_next_` | (nx, ny, nz, Q) | populations $f_i$, two buffers |
| `flags_` | (nx, ny, nz) | cell id: 0 fluid, 1–127 boundary, 128–255 porous |
| `table_` | 256 entries | `BcEntry` per id (type, velocity, density, scalar BCs, porous data) |
| `link_row_`, `link_q_` | per cell / per row | interpolated bounce-back fractions (only next to bodies) |
| `scalars_[s].h`, `.h_next` | (nx, ny, nz, Q_s) | scalar populations |
| `ib_*` | per marker | IBM marker positions, weights, forces |
| `ib_field_[3]` | (nx, ny, nz) | IBM force field |
| `ph_h_`, `ph_h_next_` | (nx, ny, nz, Q) | phase-field populations $h_i$ (two-phase only; `f_` then holds $g_i$) |
| `ph_phi_`, `ph_p_`, `ph_u_[3]` | (nx, ny, nz) | $\phi$, pressure and velocity of the last step (two-phase only) |
| `ph_phi_next_`, `ph_s_[3]` | (nx, ny, nz) | with `scheme="weno5"`, in place of the $h_i$: the second buffer of $\phi$, and $4\phi(1-\phi)\mathbf n/W$ of the last step |

Host-side copies: `ids_host_` (the geometry, C order) and the IBM body list
`ibm_`.

## 6. Conventions

- **Units:** lattice units everywhere (Δx = Δt = 1 on level 0).
- **Index order in user arrays:** C order, `(x, y, z)`, x slowest; vectors are
  `(dim, x, y, z)`. The device layout may differ; conversion happens in
  `copy_cells()` and the `compute_*` kernels.
- **Cell (i, j, k)** spans $[i, i+1)$ in each direction; its centre is $i + 1/2$.
- **Populations:** the code stores the textbook $f_i$ (methods §3), so every
  formula in the code is the one in the textbook. Use double precision
  (the default) for research.
- **Errors:** invalid input throws `std::invalid_argument` (Python:
  `ValueError`) with a message that says what to do.

## 7. Tests and examples as documentation

Every feature has a validation test that compares with an exact solution or a
published benchmark; reading the test is often the quickest way to see how a
feature is used.

| Feature | C++ test | Python test | Example |
|---|---|---|---|
| core, all lattices/devices | `tests/test_taylor_green.cpp` | `python/tests/test_python.py` | `examples/run.cpp` |
| boundaries | `tests/test_boundaries.cpp` | | `examples/cavity.cpp`, `examples/cylinder.py` |
| scalars | `tests/test_scalar.cpp` | `test_scalar.py`; on finer cells than the flow: `test_finer_scalar.py`, `test_refined_finer.py` | |
| ice that melts and freezes | | `test_ice.py`; flat ice: `test_flat_ice.py` | `examples/melting_ice.py`, `docs/ice/` |
| buoyancy | `tests/test_convection.cpp` | `test_buoyancy.py` | `examples/rayleigh_benard.py`, `examples/salt_fingers.py` |
| porous media | `tests/test_porous.cpp` | `test_porous.py` | |
| source terms, sponge layers | `tests/test_source_sponge.cpp` | `test_source_sponge.py` | `examples/lee_waves.py` |
| bodies (bounce-back) | `tests/test_geometry.cpp` | `test_geometry.py` | |
| immersed boundary | `tests/test_ibm.cpp` | `test_ibm.py` | |
| spring-mounted bodies (FSI) | `tests/test_ibm.cpp` (5, 6), `test_refined_ibm.cpp` | `test_ibm.py`, `test_refined_ibm.py` | `examples/viv_cylinder.py` |
| refinement | `tests/test_refined.cpp`, `test_refined_3d.cpp` | `test_refined.py` | `examples/cylinder_refined.py` |
| adaptive refinement (levels that follow the flow) | `tests/test_refined_layout.cpp` | `test_follow.py`, `test_refined_rebuild.py`, `test_refined_rebuild_walls.py`, `test_refined_rebuild_models.py`; 3D: `test_follow_3d.py`, `test_refined_rebuild_3d.py` | `examples/cylinder_refined.py --adaptive` |
| immersed bodies on refined grids | `tests/test_refined_ibm.cpp` | `test_refined_ibm.py` | `examples/cylinder_refined_ibm.py`, `docs/refined_ibm/` |
| VTK output | | `test_vtk.py` | |
| checkpoint and restart | `tests/test_checkpoint.cpp`, `tests/test_mpi.cpp` | `test_checkpoint.py` | |
| MPI domain decomposition | `tests/test_mpi.cpp` | | `docs/mpi/`, guide [mpi-guide.md](mpi-guide.md) |
| GPU / CPU performance | | `test_device_arrays.py` | `docs/gpu/`, guide [gpu-guide.md](gpu-guide.md) |
| two-phase flow (phase field) | | `test_multiphase.py`, `test_contact_angle.py`; refined grids: `test_refined_two_fluids.py` | `examples/rayleigh_taylor.py`, `examples/rising_bubble.py --adaptive`, `examples/drop_on_a_wall.py`, `docs/multiphase/` |
| convective outflow, moving walls (local density) | `tests/test_boundaries.cpp` | `test_outflow.py` | `docs/boundaries/` (`cylinder_outflow.py`, `reflection.py`, `moving_plates_drift.py`) |
| post-processing | `tests/test_postprocess.cpp` | `test_postprocess.py` | `examples/statistics.py`, `examples/wake2d.py` |
| exact coherent structures | | `test_ecs.py` | `examples/ecs_onset.py`, `examples/ecs_rbc_validation.py`, `examples/ecs_cylinder.py`, `examples/ecs_cylinder_orbit.py` |

## 8. Adding something new

- **A new boundary type:** add a `BcEntry` type constant, fill it in
  `make_bc_entry()`, handle it in `apply_boundaries()` in `boundary.hpp` (and in `rebuild` if it can sit
  at a refinement interface).
- **A new term for one study:** no C++ is needed, a Python function will do
  ([write your own terms](user-guide/own-terms.md), [how it works](algorithms/formula.md)).
- **A new force:** add it to `Forcing::at()` in `forcing.hpp`; `flow_cell()` then applies it with
  the Guo scheme and every output includes it.
- **Phase field on another grid:** call `phase_cell()` of `phase_field.hpp` with
  that grid's neighbour access, after a pass that stores $\phi = \sum_i h_i$ (see
  `phase_step.hpp`). `refined_phase.hpp` does so on the finest level of a refined
  grid. An interface that crosses the edge of a level is not possible there: it
  would also need $h$ rescaled between the levels and an interface width that is the
  same length on both.
- **A new lattice:** add a struct to `stencils.hpp` (the `static_assert`
  checks it), add it to the lattice loops in `CMakeLists.txt` (they generate the
  kernel units from `src/*_instance.cpp.in` and `src/*_advance.cpp.in`) and to the dispatch in
  `src/lattiflow.cpp` and `src/refined.cpp`.
- Always add a validation test against an exact solution or a benchmark.
