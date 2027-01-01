# MPI domain decomposition

Source: `src/mpi.cpp`, `include/lattiflow/detail/uniform/halo.hpp`

[← index](README.md) · uses: [streaming.md](streaming.md), [solver.md](solver.md)

MPI is paused; the [MPI guide](../mpi-guide.md) says why. It is only built with `-DLATTIFLOW_ENABLE_MPI=ON`. It splits the regular `Solver`
over MPI ranks; `RefinedSolver`, IBM bodies and the ECS layer stay on one
device.

## Idea: slabs along x, one ghost plane per side

The grid is cut into slabs along **x**. Rank r owns the planes
`slab_start(nx, P, r) .. + slab_size(nx, P, r) - 1` (as even as possible;
the first `nx % P` ranks get one plane more). Every rank needs `nx >= P`.

```
global x:   0 1 2 3 4 5 6 7 8 9          (nx = 10, P = 2)
rank 0:   [9]0 1 2 3 4[5]                local x = 0 .. 6, ghosts in [ ]
rank 1:           [4]5 6 7 8 9[0]        x wraps: the grid stays periodic in x
```

Why x:

- x is the **slowest index of the user's arrays** (C order `(x, y, z)`), so a
  rank's part of every global array (`set_geometry`, `set_fields`,
  `density()`, `populations()`, ...) is one contiguous block: scatter and
  gather are plain block copies and one `MPI_Allgatherv` per component.
- It works the same in 2D and 3D.

In memory, a plane of fixed x is contiguous on the CPU (LayoutRight, x
slowest) but strided on the GPU (LayoutLeft, x fastest). The halo is always
**packed** into a contiguous buffer by a small kernel, so one code path
serves both.

## One time step

Each rank holds an ordinary single-device solver (`make_solver()` with
`nx_local = slab + 2`) and runs it unchanged:

1. `run(1)` on the local grid: the `StreamCollide` kernel pulls
   $f_i^*(\mathbf{x} - \mathbf{c}_i)$ ([streaming.md](streaming.md)) and
   writes the post-collision $f^*(t+1)$ of every local cell. Interior cells
   (local x = 1 .. n) read only interior and ghost planes, never wrap in x.
   The two ghost planes are updated too, with wrong values (they wrap to each
   other), which step 2 overwrites; this is the price of reusing the kernel
   untouched (two extra planes of work).
2. `exchange_x_halo()`: the post-collision populations of plane n go to the
   next rank's ghost plane 0, those of plane 1 to the previous rank's ghost
   plane n + 1 (all q populations; also every scalar's populations). Two
   `MPI_Sendrecv` per field; rank 0 and rank P − 1 are neighbours, which is
   the periodic wrap of the single-device grid.

Pull streaming then reads the ghosts like any other cell, so **every interior
cell does exactly the arithmetic it does on one device**: results are
bit-identical in double and single precision (tests/test_mpi.cpp). Only sums
over cells (`total_mass()`, `total_scalar()`) differ in the last bits because
they add in another order.

Walls, inlets and outlets are ordinary cell ids: the cells at global x = 0
and x = nx − 1 belong to the first and last rank, and a ghost plane carries
the neighbour's ids, so a fluid cell next to the cut sees the right
neighbour. The ghost id planes are set once by `set_geometry()` (the global
id array is scattered with the ghost planes included).

## `halo.hpp`: reusable pieces

They take Kokkos views and extents only, no solver class, so a refined level
can call them later.

| Function | Does |
|---|---|
| `slab_start(n, p, r)`, `slab_size(n, p, r)` | split n planes over p ranks |
| `cuda_aware_mpi()` | `MPIX_Query_cuda_support()` (Open MPI), else false |
| `pack_x_planes<Exec>(f, nl, buf)` | planes nl and 1 of `f(x, y, z, i)` → `buf[0, 2n)` |
| `unpack_x_planes<Exec>(f, nl, buf)` | `buf[0, 2n)` → ghost planes 0 and nl + 1 |
| `HaloBuffers<Exec, Real>` | send / receive buffers in the solver's memory; `sendrecv()` |
| `exchange_x_halo<Exec>(f, nl, buffers, comm, down, up)` | pack, send / receive, unpack |

**GPU memory:** with a CUDA-aware MPI the device buffers go straight to
`MPI_Sendrecv`; otherwise (`HaloBuffers::stage`) they are copied to host
mirrors first and back after. Several ranks may share one GPU.

## `src/mpi.cpp`: the `MpiSolver` wrapper

`make_solver()` builds it when `Config::mpi_comm` is set and the
communicator has more than one rank (one rank: the plain solver). It
implements the whole `Solver` interface on top of the local solver:

| Call | With MPI |
|---|---|
| `set_fields`, `set_geometry`, `set_scalar`, `set_populations` | global array → this rank's planes + ghosts (wrapped) |
| `density`, `velocity`, `scalar`, `populations`, `geometry` | interior planes gathered: the **global array on every rank** |
| `total_mass`, `total_scalar` | sum over interior non-boundary cells, `MPI_Allreduce` |
| `set_body_force_field` | per-cell array: global array → this rank's planes + ghosts; no exchange |
| `set_scalar_source`, `set_sponge` | per-cell arrays (source field, rate, target profiles): global array → this rank's planes + ghosts, as `set_scalar`; then a halo exchange, because the call shifts the stored scalar populations. The limit on the rate is checked on the global array, so every rank throws alike |
| `probe`, `run_probes` | the owning rank probes, the others add zeros |
| `run` | `run(1)` + exchange per step; time = slowest rank; MLUPS = all fluid cells / time |
| `write_vtk`, `VtkSeries` | collective gather; rank 0 writes the one `.vti` / `.pvd` |
| `mpi_rank`, `mpi_size` | this rank, number of ranks |
| `add_geometry`, `boundary_force`, `set_body_motion`, `body_position`, `body_displacement`, `body_velocity`, `body_history`, `device_*` | throw `std::runtime_error` |
| two-phase flow (`add_phase_field`, `set_phase`, `phase`), post-processing (`derived`, `reduce`, `nusselt`, time averages) | not ported yet: throw `std::runtime_error`; `has_phase_field()` is false, `averaging_samples()` is 0 |
| `BoundaryType::Outflow`, `Collision::HRR` | not ported: throw (the ghost values of the outflow are not exchanged; the HRR stencil reaches two cells next to walls, the slabs have one ghost plane) |
| `pressure`, `gravity`, `buoyancy` | ρ/3 (gathered); this rank's settings (the same on all ranks) |

All calls are **collective**: every rank calls them in the same order with
the same global arrays. The getters return the full field on every rank,
which is simple but costs memory on very large grids.

## Debugging tips

- Run `mpirun -n 2 build/mpi/test_mpi --device cpu`: it compares every case
  with a one-device run in the same process and prints the largest
  differences (0 expected).
- A difference that starts at the slab edges is a halo problem: check the
  direction (plane n goes **up** to ghost 0 of the next rank).
- Open MPI binds each rank to one core by default; with OpenMP threads use
  `--bind-to none` (the ctest sets `OMPI_MCA_hwloc_base_binding_policy=none`).
