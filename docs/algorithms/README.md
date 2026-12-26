# LattiFlow algorithms, file by file

These pages explain the source code one file at a time: what each function
computes, the formula, its arguments, and what to check when it goes wrong.
Read them next to the code. The physics behind every formula (derivations,
references, validation numbers) is in [../methods.md](../methods.md); the
overall map of the code is in [../code-guide.md](../code-guide.md).

All quantities are in lattice units (Δx = Δt = 1). Populations are the
textbook $f_i$ ([methods §3](../methods.md#3-populations-and-precision)).

## The time loop

One call `solver.run(n)` runs `KokkosSolver::run_steps()`
([solver.md](solver.md)):

```mermaid
flowchart TD
    A["run(n)"] --> B{"step < n ?"}
    B -- no --> Z["measure MLUPS, return"]
    B -- yes --> C{"IBM bodies?"}
    C -- yes --> D["ibm_forcing():<br/>IBM force field<br/>(ibm.md)"]
    C -- no --> E
    D --> E["stream_collide():<br/>StreamCollide kernel,<br/>one GPU thread per cell<br/>(time_step.md)"]
    E --> F["swap_buffers():<br/>f_ ⇄ f_next_"]
    F --> G{"IBM bodies?"}
    G -- yes --> H["ibm_move():<br/>move markers"]
    G -- no --> I["step += 1"]
    H --> I
    I --> B
```

## One cell inside the kernel

`StreamCollide` runs this for every fluid cell (boundary cells are skipped).
All five steps run in one GPU pass, so each population is read once and
written once per time step; splitting them into functions costs no speed.

```mermaid
flowchart LR
    S1["1 stream()<br/>f_i = f*_i(x − c_i)<br/>streaming.md"] --> S2["2 apply_boundaries()<br/>links from walls,<br/>inlets, outlets<br/>boundary.md"]
    S2 --> S3["3 density_momentum()<br/>velocity()<br/>ρ, u (+F/2)<br/>moments.md"]
    S3 --> S4["4 collide()<br/>BGK (or TRT / MRT / LES)<br/>+ Guo force<br/>collision.md"]
    S4 --> S5["5 ScalarSet::update()<br/>scalars with ρu<br/>scalar.md"]
```

The force used in steps 3–4 comes from `Forcing::at()`
([forcing.md](forcing.md)); a porous cell computes its velocity and drag with
`porous_flow()` instead of `velocity()`.

## Pages

**Building blocks** (read in this order)

| Page | Source file | Content |
|---|---|---|
| [lattice.md](lattice.md) | `detail/stencils.hpp` | velocity sets D2Q9, D3Q19, D3Q27, D2Q5, D3Q7 |
| [grid.md](grid.md) | `detail/grid.hpp` | cell index, periodic wrap, memory layout |
| [boundary_table.md](boundary_table.md) | `detail/boundary_table.hpp` | cell ids and the boundary table |
| [equilibrium.md](equilibrium.md) | `detail/equilibrium.hpp` | `feq()` |
| [streaming.md](streaming.md) | `detail/streaming.hpp` | `stream()` |
| [boundary.md](boundary.md) | `detail/boundary.hpp` | bounce-back, anti-bounce-back, Bouzidi |
| [outflow.md](outflow.md) | `detail/boundary.hpp` | convective outflow (ghost values), moving walls with the local density |
| [moments.md](moments.md) | `detail/moments.hpp` | ρ, j, u |
| [forcing.md](forcing.md) | `detail/forcing.hpp` | body force, buoyancy, Guo term, porous drag |
| [collision.md](collision.md) | `detail/collision.hpp`, `detail/hrr.hpp` | `collide()` (BGK); `CollisionModel` (TRT, MRT, Smagorinsky LES); HRR |
| [time_step.md](time_step.md) | `detail/time_step.hpp` | `flow_cell()` and the `StreamCollide` kernel |
| [scalar.md](scalar.md) | `detail/scalar.hpp`, `detail/eddy_diffusivity.hpp` | temperature / concentration; eddy diffusivity with the Smagorinsky model |
| [weno_scalar.md](weno_scalar.md) | `detail/weno_scalar.hpp`, `link_flux.hpp`, `scalar_bounds.hpp`, `refined_weno.hpp`, `refined_weno_advance.hpp`, `refined_weno_bounds.hpp` | finite-volume scalars (MUSCL with a limiter, WENO5-Z and others; a Runge-Kutta step every few flow steps) |

**Around the time step**

| Page | Source file | Content |
|---|---|---|
| [fields.md](fields.md) | `detail/fields.hpp` | initial fields, outputs, point probes, zero-copy views, total mass |
| [refined_step.md](refined_step.md#curved-walls) | `detail/refined_links.hpp` | interpolated walls of resting bodies on refined grids |
| [momentum_exchange.md](momentum_exchange.md) | `detail/momentum_exchange.hpp`, `detail/refined_force.hpp` | force and torque on walls, uniform and refined grids |
| [solver.md](solver.md) | `detail/solver_impl.hpp` | the `KokkosSolver` class and its time loop |
| [geometry.md](geometry.md) | `src/geometry.cpp` | STL / polygon rasterisation, link fractions |
| [ibm.md](ibm.md) | `detail/ibm.hpp`, `detail/ibm_markers.hpp`, `detail/spring.hpp` | immersed boundary method (moving and spring-mounted bodies) |
| [phase_field.md](phase_field.md) | `detail/phase_field.hpp` | two-phase flow: per-cell phase-field physics (gradients, chemical potential, forces, collisions) |
| [phase_step.md](phase_step.md) | `detail/phase_step.hpp` | two-phase flow: the time step of the regular solver |
| [refinement.md](refinement.md) | `detail/refined_impl.hpp` | block-structured grid refinement: overview, level loop |
| [refined_blocks.md](refined_blocks.md) | `detail/refined_blocks.hpp`, `detail/refined_layout.hpp` | blocks and halos, block tree, 2:1 balance, tables |
| [level_coupling.md](level_coupling.md) | `detail/refined_moments.hpp`, `detail/level_coupling.hpp` | moment records, coarse ↔ fine interpolation and restriction, rescaling |
| [refined_follow.md](refined_follow.md) | `detail/refined_follow.hpp`, `detail/refined_rebuild.hpp`, `detail/refined_store.hpp` | adaptive refinement, the levels follow the flow: where a level is wanted, new blocks during a run |
| [refined_phase.md](refined_phase.md) | `detail/refined_phase.hpp`, `detail/refined_phase_follow.hpp` | two fluids on a refined grid: the finest level holds the interface and follows it |
| [refined_step.md](refined_step.md) | `detail/refined_step.hpp` | one level's stream + collide; where extra physics goes |
| [refined_step.md](refined_step.md#rows-on-a-cpu) | `detail/refined_rows.hpp` | the same on a CPU, a row of cells at a time |
| [refined_output.md](refined_output.md) | `detail/refined_output.hpp`, `detail/refined_post.hpp` | density / velocity / scalar of a block cell; zero-copy views and probes per level |
| [refined_ibm.md](refined_ibm.md) | `detail/refined_ibm.hpp` | immersed bodies on refined grids (one level per body, block lookup, level-0 units); tutorial: [../refined-ibm-guide.md](../refined-ibm-guide.md) |
| [vtk.md](vtk.md) | `src/vtk.cpp` | ParaView output |
| [checkpoint.md](checkpoint.md) | `detail/checkpoint.hpp` | checkpoint and restart: what is saved, the file, the checks on load |
| [mpi.md](mpi.md) | `src/mpi.cpp`, `detail/halo.hpp` | MPI domain decomposition (slabs in x, ghost planes) |
| [derivatives.md](derivatives.md) | `detail/derivatives.hpp` | post-processing: derivatives, strain rate, vortex criteria (Q, λ2, Liutex, Ω, Δ), wall shear, stream function |
| [reductions.md](reductions.md) | `detail/reductions.hpp` | post-processing: integrals, norms, extrema, plane averages, Nusselt numbers, time averages |
| [statistics.md](statistics.md) | `python/lattiflow/post.py` | FFT, energy spectra, PDFs, frequencies, time series |
| [ecs.md](ecs.md) | `python/lattiflow/ecs.py` | exact coherent structures: Newton, Arnoldi, continuation |
| [adjoint.md](adjoint.md) | `detail/adjoint_*.hpp`, `python/lattiflow/optimize.py` | discrete adjoint, design gradients, topology optimization |

## Figures

| Figure | Shows |
|---|---|
| ![](figures/d2q9.svg) | D2Q9 directions, weights and `opp(i)` |
| ![](figures/pull_streaming.svg) | pull streaming |
| ![](figures/bounce_back.svg) | half-way and interpolated bounce-back |
| ![](figures/refinement_blocks.svg) | refinement blocks and halo |

## How to debug with these pages

1. **Find the step.** A wrong density near an outlet is step 2
   (`anti_bounce_back`), a wrong velocity with a force is step 3 or 4, a
   scalar leaking through a wall is step 5. The flowchart above tells you
   which file.
2. **Test one cell on the CPU.** Every step function is a plain
   `KOKKOS_FORCEINLINE_FUNCTION`: you can call it from a small host program
   with hand-made numbers (for example `feq<D2Q9, double>(1, 1.0, 0.01, 0, 0)`)
   and compare with the formula on its page.
3. **Run on OpenMP first.** Build with the OpenMP device
   (`Config::device = Device::CPU`), where `printf` and a debugger work
   inside kernels; switch to CUDA once the CPU result is right.
4. **Check the invariants:** at rest, $f_i = w_i$; `total_mass()` is
   constant in a closed or periodic box (to round-off in double); a uniform
   scalar stays uniform.
