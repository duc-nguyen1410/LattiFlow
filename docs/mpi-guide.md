# Running LattiFlow on several ranks with MPI: a guide

:::{admonition} MPI is paused: we focus on the computer you have
:class: note

MPI joins many computers into one large run. That is made for supercomputers, and we realized that most people do
not have one. So we paused MPI. Our work now goes into runs on your own machine: a laptop, a workstation, or a
single node with many CPU cores or a GPU.

The MPI code stays in the repository, but from version 0.3.2 on LattiFlow is built and tested with OpenMP and CUDA
only. The last version tested with MPI is 0.3.1 (1, 2 and 4 CPU ranks). If you need runs on many nodes and want to
continue this part, you are welcome: see [Contributing](developer/contributing.md).
:::

This guide explains how LattiFlow splits one grid over several MPI ranks
(processes), each with its own CPU cores or GPU. It covers:

- how the grid is cut into **slabs along x**, with one ghost plane on each
  side (§2);
- the **halo exchange** that fills the ghost planes after every time step:
  what is sent, in which order, through which memory (§3);
- **one time step** as the code runs it, and why the result is the same, bit
  for bit, as on one device (§4);
- what works with MPI and what throws an error, how outputs, sums and
  restarts behave, and what the Python module does (§5).

Every statement about the code names the file and function it comes from;
the code is [`src/mpi.cpp`](../src/mpi.cpp) (the `MpiSolver` wrapper) and
[`include/lattiflow/detail/uniform/halo.hpp`](../include/lattiflow/detail/uniform/halo.hpp)
(slabs, packing, exchange). Every number comes from a script in
[`docs/mpi/`](mpi/) that you can run again.

Short version of this material: [algorithms/mpi.md](algorithms/mpi.md);
[GPUs, CPUs and MPI](getting-started/gpu-mpi.md#mpi-several-cpus-or-gpus).

**Contents**

1. [The problem: one grid, several devices](#1-the-problem-one-grid-several-devices)
2. [Decomposition: slabs along x](#2-decomposition-slabs-along-x)
3. [The halo exchange](#3-the-halo-exchange)
4. [One time step as the code does it](#4-one-time-step-as-the-code-does-it)
5. [What works with MPI](#5-what-works-with-mpi)
6. [Parameters: ranks, threads and GPUs](#6-parameters-ranks-threads-and-gpus)
7. [Validation](#7-validation)
8. [Usage: C++ and Python](#8-usage-c-and-python)
9. [Pitfalls and debugging](#9-pitfalls-and-debugging)
10. [Known issues](#10-known-issues)
11. [References](#11-references)

**Running the scripts.** MPI is an optional part of the build. Build it once,
then build and run the checks, from the repository root inside the conda
environment (any MPI with `mpicxx` / `mpirun` works, e.g.
`sudo apt install libopenmpi-dev`):

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
unset CFLAGS CXXFLAGS CPPFLAGS            # conda's flags would replace the build's own
cmake --preset mpi -DLATTIFLOW_SINGLE_PRECISION=ON   # the check "equality" has a case in single precision
bash scripts/build.sh mpi --no-test       # preset "mpi": -DLATTIFLOW_ENABLE_MPI=ON, in build/mpi
bash docs/mpi/build_cpp.sh                # -> build/mpi/mpi_checks, build/mpi/libdrop_halo.so
bash docs/mpi/run_checks.sh               # all checks of §7; output in docs/mpi/results/
bash docs/mpi/run_checks.sh equality halo # or some of them
ctest --test-dir build/mpi -R mpi --output-on-failure   # the repository's own MPI tests
```

| File | What it does | Time |
|---|---|---|
| [`mpi_checks.cpp`](mpi/mpi_checks.cpp) | one program, six modes: `equality`, `halo`, `save`, `restart`, `scaling`, `limits` | |
| [`drop_halo.c`](mpi/drop_halo.c) | a small `LD_PRELOAD` library that zeroes or delays one direction of the halo (mutation test, §7.2) | |
| [`build_cpp.sh`](mpi/build_cpp.sh) | compiles both against `build/mpi` | 10 s |
| [`run_checks.sh`](mpi/run_checks.sh) | runs §7.1–§7.5 on 1, 2 and 4 ranks (CPU) and on 1 and 2 ranks sharing the GPU | 6.5 min |
| [`results/`](mpi/results/) | the output of `run_checks.sh` quoted in this guide | |

The checks keep to at most 4 OpenMP threads per run in total (1 rank × 2
threads, 2 × 2, 4 × 1), because the machine they ran on is shared.

**Machine.** All numbers: Intel i9-14900 (32 threads), NVIDIA RTX 2000 Ada
(16 GB), WSL2, Kokkos 5.1 (CUDA + OpenMP), Open MPI 4.1.6 *without* CUDA
support (`ompi_info` reports `mpi_built_with_cuda_support: false`).

**Units.** Lattice units throughout ($\Delta x = \Delta t = 1$).

---

## 1. The problem: one grid, several devices

One time step of the lattice Boltzmann method updates every cell from its
own populations and from those of its nearest neighbours
([lbm-guide §4](lbm-guide.md#4-one-time-step-as-the-code-does-it)). LattiFlow
does it in one fused kernel with **pull streaming**: cell $\mathbf x$ reads
$f^*_i(\mathbf x - \mathbf c_i, t)$, the post-collision populations of its
upstream neighbours, collides, and writes $f^*_i(\mathbf x, t+1)$ to a
second buffer ([algorithms/time_step.md](algorithms/time_step.md)).

A grid that is too large for one device, or a run that should finish
sooner, can be cut into pieces, one per MPI rank. Each rank then updates
its own cells, and needs, once per step, the populations of the cells just
across the cut. Three questions decide the design:

1. **How to cut** the grid, so that the pieces are equal and the cuts are
   small (§2).
2. **What to send** across the cuts, when, and through which memory (§3).
3. **How much of the single-device code to keep.** LattiFlow keeps all of
   it: each rank runs the ordinary single-device solver on its piece plus
   one extra plane on each side, and the MPI layer only copies those extra
   planes. The price is a little extra work; the gain is that every feature
   of the kernel that is local to a cell and its nearest neighbours works
   unchanged, and gives the same bits as on one device (§4).

What is not local — gradients over two cells, bodies whose surface spans
the cut, global sums inside a feature — needs more than this, and those
features throw an error under MPI (§5.2).

---

## 2. Decomposition: slabs along x

### 2.1 Which rank owns which planes

The grid of $n_x \times n_y \times n_z$ cells is cut into $P$ **slabs along
x**: rank $r$ owns all cells with $x_r \le x < x_r + n_r$. The planes are
shared out as evenly as possible; the first $n_x \bmod P$ ranks get one more
(`slab_start`, `slab_size` in `halo.hpp`):

$$
n_r = \left\lfloor \frac{n_x}{P} \right\rfloor + [\,r < n_x \bmod P\,], \qquad
x_r = r \left\lfloor \frac{n_x}{P} \right\rfloor + \min(r,\; n_x \bmod P).
$$

Example, $n_x = 61$: on 2 ranks the slabs are 31 and 30 planes (cut at
x = 31); on 4 ranks 16, 15, 15, 15 (cuts at 16, 31, 46). Every rank needs
at least one plane: `make_solver()` throws `std::invalid_argument` if
$n_x < P$, on every rank (§7.5).

Only x is cut. There is no 2D or 3D block decomposition: y and z stay
whole on every rank.

**Why x.** The user's arrays are in C order, $(x, y, z)$ with x slowest
(`lattiflow.hpp`, "Array conventions"). A slab is then one contiguous block
of every global array: `set_geometry()`, `set_fields()`, `density()`,
`populations()` and the others become plain block copies and one
`MPI_Allgatherv` per vector component (§5.3). The same code serves 2D and
3D.

**What it costs.** A slab cut has $n_y n_z$ cells, whatever $P$ is. A block
decomposition into $P$ cubes of a cube would have cuts of
$(n/P^{1/3})^2$ cells per face, which shrink as $P$ grows. With slabs, the
communication per rank stays constant while the work per rank falls like
$1/P$, so strong scaling stops when $n_r$ becomes small (§6.1). Put the
longest axis of the problem along x.

### 2.2 The local grid: slab plus two ghost planes

Rank $r$ builds an ordinary single-device solver (`make_solver()` with
`mpi_comm = nullptr`) of size $(n_r + 2) \times n_y \times n_z$
(`make_mpi_solver()` in `mpi.cpp`). Local plane $x_\ell$ holds global plane

$$
x = (x_r - 1 + x_\ell) \bmod n_x, \qquad x_\ell = 0, 1, \dots, n_r + 1 .
$$

Planes $1 \dots n_r$ are the **interior**: the cells this rank owns.
Planes $0$ and $n_r + 1$ are the **ghost planes**: copies of the last plane
of the rank below and of the first plane of the rank above. The `mod`
makes the ranks a ring: rank 0's lower neighbour is rank $P-1$
(`lo_ = (rank + size - 1) % size`, `hi_ = (rank + 1) % size`):

```
global x:   0 1 2 3 4 5 6 7 8 9                 (nx = 10, P = 2)
rank 0:   [9]0 1 2 3 4[5]                       local x = 0 .. 6, ghosts in [ ]
rank 1:           [4]5 6 7 8 9[0]               the ring keeps x periodic
```

So the decomposed grid is periodic in x exactly like the single-device
grid. A wall, inlet or outlet at $x = 0$ or $x = n_x - 1$ is an ordinary
row of boundary cells that belongs to the first or last rank; the periodic
link across it is then never used, as on one device.

With $P = 2$ the two neighbours of a rank are the same rank; the two
messages of §3 are told apart by their tags. With $P = 1$,
`make_mpi_solver()` returns the plain solver, without the wrapper: a 1-rank
MPI run *is* a single-device run.

### 2.3 What a rank holds

| Item | Size on rank r | Where |
|---|---|---|
| two population buffers of the flow | $2\,(n_r+2)\,n_y n_z\, Q\, b$ | the local `KokkosSolver` |
| two buffers per scalar | $2\,(n_r+2)\,n_y n_z\, q_s\, b$ ($q_s$ = 5 or 7) | the local `ScalarSet` |
| cell ids, scalar values, ... | as on one device, for $n_r + 2$ planes | the local solver |
| halo send + receive buffers | $2 \times 2\, n_y n_z\, Q\, b$ | `HaloBuffers` (device memory) |
| host mirrors of them | the same again, only when staging (§3.3) | `HaloBuffers::h_send`, `h_recv` |
| global cell ids | $n_x n_y n_z$ bytes | `MpiSolver::ids_` (host) |
| local cell ids incl. ghosts | $(n_r+2)\, n_y n_z$ bytes | `MpiSolver::local_ids_` (host) |

($b$ = 8 bytes in double, 4 in single.) `memory_bytes()` returns the
population storage of **this rank only**. The global id array is kept on
every rank so that `geometry()` and `num_fluid_cells()` need no
communication; on very large grids it is one byte per global cell per rank.

The ghost planes cost $2/n_r$ extra work: they are updated by the kernel
like any other plane (with values that are then thrown away, §4.2).

---

## 3. The halo exchange

### 3.1 What has to cross a cut

Pull streaming at interior plane $x_\ell = 1$ reads $f^*_i(\mathbf x -
\mathbf c_i)$ for every $i$. For the directions with $c_{ix} = +1$ the
upstream cell is in ghost plane 0; for $c_{ix} = -1$ at plane $n_r$ it is in
ghost plane $n_r + 1$. So, strictly, the lower ghost plane needs only the
populations with $c_{ix} > 0$ of the rank below, and the upper ghost plane
only those with $c_{ix} < 0$ of the rank above:

| Lattice | Q | needed per ghost cell | sent per ghost cell |
|---|---|---|---|
| D2Q9 | 9 | 3 | 9 |
| D3Q19 | 19 | 5 | 19 |
| D3Q27 | 27 | 9 | 27 |
| D2Q5 (scalar) | 5 | 1 | 5 |
| D3Q7 (scalar) | 7 | 1 | 7 |

**LattiFlow sends all Q populations of every ghost cell**, of the flow and
of every scalar: 3 to 7 times more than needed. This keeps the packing
kernel one line long and independent of the lattice; it is the first thing
to change if the halo ever limits a run (§10).

Nothing else crosses a cut: no densities, velocities, cell ids or scalar
values. Cell ids of the ghost planes are copied once, when
`set_geometry()` scatters the global id array with the ghost planes
included (`scatter()` in `mpi.cpp`), and never change afterwards.

### 3.2 Packing and the two messages

The local populations are a 4D Kokkos view $f(x, y, z, i)$ whose layout
depends on the device ([methods §16](methods.md#16-implementation-notes-gpu--cpu)):

- **CPU** (`LayoutRight`): $i$ fastest, x slowest. A plane of fixed x is
  one contiguous block of $n_y n_z Q$ values.
- **GPU** (`LayoutLeft`): x fastest. A plane of fixed x is $n_y n_z Q$
  values $n_x^{\text{local}}$ apart.

To serve both with one code path, a small kernel **packs** the two edge
planes into a contiguous buffer, in the same order on both devices
(`pack_x_planes()` in `halo.hpp`). With $n = n_y n_z Q$ and buffer index
$k = s\,n + (y\,n_z + z)\,Q + i$:

| Buffer part | side $s$ | holds | goes to |
|---|---|---|---|
| `send[0, n)` | 0 | interior plane $n_r$ (the top plane) | rank `hi` (above), its ghost plane 0 |
| `send[n, 2n)` | 1 | interior plane 1 (the bottom plane) | rank `lo` (below), its ghost plane $n_r^{lo} + 1$ |

Then two blocking `MPI_Sendrecv` calls (`HaloBuffers::sendrecv()`):

```text
MPI_Sendrecv(send[0, n)  -> hi, tag 0,   recv[0, n)  <- lo, tag 0)   // upward
MPI_Sendrecv(send[n, 2n) -> lo, tag 1,   recv[n, 2n) <- hi, tag 1)   // downward
```

and `unpack_x_planes()` writes `recv[0, n)` into ghost plane 0 and
`recv[n, 2n)` into ghost plane $n_r + 1$. Every rank calls the pair in the
same order, so the sends and receives of one call match around the ring and
nothing can deadlock. The message length $n$ is the same on every rank
because $n_y$ and $n_z$ are; the slabs may differ in $n_r$.

**Volume.** Per rank and step: 2 messages of
$n_y n_z (Q + \sum_s q_s)\, b$ bytes each, sent and received. For a
D3Q19 grid with $n_y = n_z = 256$ in double this is 10 MB each way; with
one D3Q7 scalar, 13.6 MB.

### 3.3 GPU memory: CUDA-aware MPI or host staging

The buffers live in the memory space of the solver (`HaloBuffers`). When
that is GPU memory, there are two cases (`HaloBuffers(size)`):

- **CUDA-aware MPI.** `cuda_aware_mpi()` returns true when Open MPI's
  `mpi-ext.h` defines `MPIX_CUDA_AWARE_SUPPORT` and
  `MPIX_Query_cuda_support()` returns 1 at run time. The device pointers
  go straight to `MPI_Sendrecv`.
- **Otherwise: staging.** `stage = true`: the packed `2n` values are
  copied to a host mirror before the send, and the received ones copied
  back after (`Kokkos::deep_copy` of the used part only).

The test is Open MPI specific: with MPICH, MVAPICH or Cray MPICH,
`cuda_aware_mpi()` is always false and the halo is always staged through
the host, even if that MPI could read GPU memory. On CPUs nothing is
staged. The MPI used for this guide is not CUDA-aware, so the GPU numbers
of §7 are with staging.

### 3.4 Where the exchange sits in the step, and overlap

The exchange runs **after** each time step, for the flow and then for each
scalar (`MpiSolver::run()`):

```text
local step (stream + collide, all n_r + 2 planes)  ->  exchange flow  ->  exchange scalar 0, 1, ...
```

After it, the ghost planes hold the neighbours' post-collision populations
$f^*(t+1)$, which is exactly what the pull streaming of the next step reads.
Before the first step the ghost planes are already right: every `set_*`
call scatters the global array with the ghost planes included.

There is **no overlap** of communication and computation: the exchange is
blocking, with a `Kokkos::fence()` after packing and after unpacking, and
the next step starts only when both messages have arrived. Each `run()`
also begins with an `MPI_Barrier` and ends with an `MPI_Allreduce` of the
run time (the slowest rank's time is reported).

---

## 4. One time step as the code does it

### 4.1 The loop

`MpiSolver::run(steps)` in `mpi.cpp`, written out:

```text
MPI_Barrier(comm); start a steady timer
for k = 1 .. steps:
    local.run(1)                  # KokkosSolver::run: fence, StreamCollide over (n_r + 2) n_y n_z cells,
                                  #   swap the two buffers, fence
    exchange(-1)                  # flow: pack -> fence -> [stage] -> 2 x MPI_Sendrecv -> [stage] -> unpack -> fence
    for s in scalars: exchange(s) # each scalar the same way
seconds = max over ranks of (MPI_Wtime() - t0)
MLUPS   = (global fluid cells) * steps / seconds / 1e6
```

So one step on $P$ ranks is $1 + N_s$ halo exchanges ($N_s$ scalars), $2(1 +
N_s)$ `MPI_Sendrecv` calls and $2(1 + N_s) + 2$ fences, on top of the
single-device step. `local.run(1)` is called once per step, so the
per-`run()` overhead of the local solver (two fences and a timer) is paid
every step.

The kernel inside `local.run(1)` is the single-device `StreamCollide`,
unchanged: streaming, boundaries, moments (with the porous drag), collision
(BGK, TRT, MRT, with or without LES), the force (body force + buoyancy),
then the scalars of the cell ([algorithms/time_step.md](algorithms/time_step.md)).

### 4.2 The ghost planes are updated too, then overwritten

The local solver does not know about MPI. It is periodic in x over its own
$n_r + 2$ planes, so ghost plane 0 pulls from local plane $-1 \equiv n_r +
1$, the other ghost plane. The values it computes there are wrong, and the
exchange overwrites them. This is the price of using the kernel untouched:
two extra planes of work per rank and step, a fraction $2/n_r$.

The wrong values never reach an interior cell: an interior cell reads only
its nearest neighbours' populations, and those of the ghost planes are
replaced before the next step reads them. Other per-cell values of a ghost
cell (its density, velocity, scalar value $C_s$ used for buoyancy) are used
only by that ghost cell itself.

### 4.3 Why the result is bit-identical to one device

Claim: after every step, every interior population on every rank has the
same bits as the same population of the single-device run.

1. **Start.** All `set_*` calls scatter the same global arrays, ghost
   planes included, so before step 1 every local plane equals the global
   plane it stands for.
2. **Step.** Assume it holds at step $t$, and that the ghost planes equal
   their global planes. An interior cell reads (a) its own populations and
   cell id, (b) the populations and ids of its upstream neighbours, which are
   interior or ghost cells, (c) uniform settings (τ, the force, the
   boundary table) that every rank was given identically, (d) its own
   scalar values. All equal the single-device values. The kernel is the same
   code, compiled once, on the same kind of device, and performs the same
   operations in the same order on the same inputs. IEEE arithmetic is
   deterministic, so the outputs have the same bits.
3. **Exchange.** The exchange copies interior values bit for bit into the
   neighbours' ghost planes, so the assumption holds again at $t + 1$.

Two details could break step 2, and §7.1 tests both:

- **Different kernel variants.** The local solver picks the kernel per
  `run()` call from its *own* slab: the fast periodic one
  (`General = false`) if the slab has no boundary or porous cell, no force
  and no scalar, else the general one (`advance()` in `solver_impl.hpp`,
  `has_boundaries_` is set from the local ids). A middle slab of a channel
  with walls only at the x ends thus runs a different variant than the
  single-device solver does for the same cells. For a fluid cell with no
  boundary neighbour and zero force the two variants do the same
  arithmetic (the general one adds a zero force, $x + 0 = x$ exactly), and
  the "couette" case of §7.1 confirms it to the bit.
- **Floating-point contraction.** Compilers may fuse $a b + c$ into one FMA
  differently in different functions. The MPI run uses the same compiled
  kernel as the single-device run, so this cannot differ between them.

**What is not bit-identical: sums over cells.** `total_mass()` and
`total_scalar()` add the populations in another order (each rank sums its
slab on the host, then `MPI_Allreduce`; one device sums with a parallel
reduction on the device). Their relative difference is round-off, at most
5.2 × 10⁻¹⁵ for the mass and 1.2 × 10⁻¹⁴ for the scalar in §7.1.

---

## 5. What works with MPI

### 5.1 Supported

Everything that is a property of a cell and its nearest neighbours, set up
through the global arrays:

| Feature | With MPI | Notes |
|---|---|---|
| D2Q9, D3Q19, D3Q27; double and single precision | yes | |
| BGK, TRT, MRT; Smagorinsky LES | yes | all local to a cell |
| walls, moving walls, velocity inlets (also with a profile, `set_boundary_profile`), pressure outlets, free slip, partial slip, zero-gradient outlets | yes | ids in `set_geometry()`; `update_boundary()` on every rank; not the convective outflow (§5.2) |
| body force (`set_body_force`) | yes | uniform |
| body force per cell (`set_body_force_field`) | yes | a global array, scattered; test case `body_force_field` in `tests/test_mpi.cpp` |
| scalars (up to 4), all scalar boundary rules | yes | each scalar is exchanged like the flow |
| buoyancy (`set_gravity`, `set_buoyancy`) | yes | uses the cell's own $C_s$ |
| scalar source terms (`set_scalar_source`), sponge layers (`set_sponge`) | yes | per-cell fields are global arrays, scattered; test case `source_sponge` in `tests/test_mpi.cpp` |
| porous zones (`add_porous`) | yes | ids in `set_geometry()` |
| `set_uniform`, `set_fields`, `set_scalar`, `set_scalar_uniform`, `set_populations` | yes | global arrays, scattered |
| `set_tau`, `set_scalar_diffusivity` | yes | |
| `density`, `velocity`, `scalar`, `pressure`, `populations`, `geometry` | yes | gathered: the global array on every rank |
| `total_mass`, `total_scalar` | yes | `MPI_Allreduce`; round-off vs one device; with a source term or a sponge target on the scalar, `total_scalar` sums the scalar values (§5.4) |
| `probe`, `run_probes` | yes | owning rank probes, `MPI_Allreduce` |
| `write_vtk`, `VtkSeries` | yes | rank 0 writes one `.vti`; not with `VtkOptions::extra` |
| `save_checkpoint`, `load_checkpoint` | yes | one file per rank plus an index file; restart with the same number of ranks (§5.5) |
| `last_run_seconds`, `last_mlups`, `mpi_rank`, `mpi_size` | yes | slowest rank; all fluid cells |

The boundary rules need only the fluid cell's own populations and the id of
the upstream cell ([algorithms/boundary.md](algorithms/boundary.md)); the
scalar rules the same (`scalar_boundary()` in `scalar.hpp`); the porous
drag and the forces are per cell. That is why they all work with one ghost
plane.

### 5.2 Throws an error

Checked in the code (`mpi.cpp`) and by running every call on 2 ranks
(§7.5; the rows of the convective outflow and of HRR are from the code
only, they are not in that run). All throw `std::runtime_error` on every rank, so a program that
catches the error can go on:

| Call | Message ends with | Why |
|---|---|---|
| `add_geometry(Mesh)`, `add_geometry(Polygon)` — every `WallMethod` (interpolated, staircase, IBM) | "not available with MPI" | rasterisation, link fractions and IBM markers are built for the whole grid; interpolated bounce-back reads $\mathbf x - 2\mathbf c$ |
| `boundary_force`, `set_body_motion`, `body_position`, `body_displacement`, `body_velocity`, `body_history` (so also spring-mounted bodies) | "not available with MPI" | need bodies |
| `device_populations`, `device_density`, `device_velocity`, `device_scalar` | "not available with MPI" | the local arrays have ghost planes; no global device array exists |
| `add_phase_field`, `set_phase`, `phase` | "not available ... yet" | the phase field needs $\nabla\phi$ and $\nabla^2\phi$ (two-cell stencils) |
| `derived`, `device_derived` and the helpers `grad`, `div`, `curl`, `laplacian`, `vorticity`, `strain_rate`, `q_criterion`, `liutex`, `time_average`, `time_rms`, `reynolds_stress` | "not available ... yet" | finite differences across the cut |
| `reduce` and the helpers `kinetic_energy`, `enstrophy`, `reynolds_number`, `buoyancy_flux`; `nusselt` | "not available ... yet" | not ported |
| `start_averaging`, `stop_averaging`, `reset_averaging`, `time_covariance` | "not available ... yet" | not ported |
| `write_vtk` with `VtkOptions::extra` non-empty | (from `derived`) | the extra fields are `derived()` |
| `add_boundary`, `update_boundary` with `BoundaryType::Outflow` (convective outflow) | "not available ... yet" | its ghost populations live in the boundary cells and are not exchanged |
| `make_solver()` with `Collision::HRR` on more than one rank | "not available ... yet" | the HRR strain stencil reaches two cells next to walls; the slabs have one ghost plane |
| `set_rotation_profile` (a rotation vector per plane of the z axis: Stokes drift, sponge layer together with a rotation) | "needs the regular Solver on one device (not with MPI)" | not ported |

`has_phase_field()` returns false and `averaging_samples()` returns 0.
`make_solver()` itself throws `std::invalid_argument` when
`Config::mpi_comm` is set but LattiFlow was built without MPI, and
`std::runtime_error` when MPI has not been initialised.
`make_refined_solver()` throws `std::invalid_argument` when
`Config::mpi_comm` has more than one rank: the refined solver is not
decomposed ([`src/refined.cpp`](../src/refined.cpp)). A communicator of
one rank is accepted.

The adjoint calls (`set_brinkman`, `adjoint`, `unsteady_adjoint` and the shape
calls) throw too: the adjoint is for the uniform solver on one device.

**Not implemented at all**, so nothing to throw: cumulant collisions
(`enum class Collision` has BGK, TRT, MRT and HRR).

### 5.3 Not covered by MPI, without an error

| What | What happens | See |
|---|---|---|
| the Python module | has no `mpi_comm`: under `mpirun` every rank runs its own full, independent solver | §8.2 |
| the ECS layer (`lattiflow/ecs.py`) | Python only, so as above | |

### 5.4 Outputs, sums and probes

All calls are **collective**: every rank calls every function, in the same
order, with the same global arrays.

- **Getters** (`density`, `velocity`, `scalar`, `populations`,
  `geometry`, `pressure`) gather the interior planes of all ranks with one
  `MPI_Allgatherv` per vector component, using an MPI type of one plane
  (`gather()` in `mpi.cpp`). The full global array arrives on **every**
  rank. Simple, but on a large grid each rank must hold the whole field:
  a $1024^3$ `velocity()` is 25.8 GB per rank in double.
- `pressure()` is `density()/3` (single phase).
- **Sums.** `total_mass()` and `total_scalar(s)` copy the local
  populations to the host, add those of the interior non-boundary cells
  (porous cells count, as on one device) and `MPI_Allreduce` the sum.
  With a source term or a sponge target on scalar `s` the value is not
  the sum of the populations, so `total_scalar(s)` sums the scalar values
  of the same cells instead.
- **Probes.** The rank that owns a probed cell computes it on its device,
  the others contribute zeros, and an `MPI_Allreduce` (sum) gives every rank
  all values. Adding zeros changes no bits (§7.1, column `d_probe`).
  `run_probes()` is a loop of `run(every)` and `probe()`, so it pays one
  `MPI_Allreduce` per sample, unlike the single-device version that keeps
  the samples on the device.
- **Timing.** `last_run_seconds()` is the slowest rank's time;
  `last_mlups()` counts all fluid cells of the global grid (not the ghost
  planes). `time_step()` is the local counter, the same on every rank.
- **VTK.** `write_vtk()` calls the getters (collective), then rank 0 alone
  writes one `.vti` file of the whole grid; `VtkSeries` keeps the `.pvd` on
  rank 0. There is no parallel VTK (`.pvti`) output. The file has the same
  bytes as the single-device file (`tests/test_mpi.cpp`). If rank 0 cannot write the file,
  every rank raises an error.

### 5.5 Checkpoints and restart

**Same number of ranks: `save_checkpoint()` and `load_checkpoint()`.**

```cpp
sim->save_checkpoint("state.chk");   // collective: every rank calls it
// later, with the same mpirun -n and the same set-up:
sim->load_checkpoint("state.chk");   // in place of the initial condition
sim->run(1000);                      // goes on from the saved step, bit for bit
```

With $P > 1$ ranks the checkpoint is $P + 1$ files: the index file
`state.chk`, written by rank 0, which holds the global grid and the number
of ranks, and one file `state.chk.rank<r>` per rank, written by that rank's
local solver (its slab and both ghost planes, so nothing has to be
exchanged after loading). All ranks must see the same directory. The files get
their names only when every rank has written its own: if a write fails on one
rank, all ranks throw and the earlier checkpoint stays whole
([algorithms/checkpoint.md](algorithms/checkpoint.md#errors) also says what a
failed rename leaves). With one
rank `make_solver()` returns the single-device solver and the checkpoint is
the single file `state.chk`.

On load every rank checks the index file and its own file against its
solver: format version, lattice, global grid size, precision, number of
ranks, number of scalars, boundary cells of the slab. The result is agreed
with an `MPI_Allreduce`, so if one rank refuses, **all** ranks throw
`std::runtime_error` and none is left waiting; the message names the entry,
for example `MPI ranks is 4 in the file but 2 in this solver`. `time_step()`
is restored. As on one device, the file does not hold the set-up
([algorithms/checkpoint.md](algorithms/checkpoint.md)): repeat it before
loading. `tests/test_mpi.cpp` checks the restart on 1, 2 and 4 ranks and on
2 GPU ranks (§7.6).

**Another number of ranks: the global arrays.** The full state of what MPI
supports is the populations of the flow and of each scalar, and these are
available and settable as global arrays:

```cpp
std::vector<double> f = sim->populations(-1);   // (nx, ny, nz, Q), every rank
std::vector<double> h = sim->populations(0);    // scalar 0: (nx, ny, nz, 5 or 7)
if (sim->mpi_rank() == 0) { /* write f, h and sim->time_step() to a file */ }
// later, on any number of ranks: repeat the set-up, then
sim->set_populations(f, -1);
sim->set_populations(h, 0);
```

The arrays are global, so the restart may use **another number of ranks**
than the run that wrote them. What the file does not hold must be set up
again before `set_populations()`: the geometry and boundaries, porous zones,
scalars (`add_scalar`), the body force, gravity and buoyancy. §7.3 shows
that this restart continues bit for bit. `time_step()` is not restored
this way (the counter starts again at 0); keep the step count in the file.

---

## 6. Parameters: ranks, threads and GPUs

### 6.1 How many ranks

Per rank and step, the work is $(n_r + 2)\, n_y n_z$ cell updates and the
communication is $2 n_y n_z (Q + \sum_s q_s) b$ bytes each way, independent
of $n_r$. The ratio of halo bytes to cell updates is therefore

$$
\frac{2\,(Q + \sum_s q_s)\, b}{n_r + 2}\ \text{bytes per cell update},
$$

and grows as the slabs get thinner. With the measured costs of a halo of
§7.4 you can estimate where scaling stops. As a rule from the local runs
of §7.4: at a fixed 4 cores, one rank with 4 OpenMP threads was
1.15–1.35× faster than 2 × 2 or 4 × 1 ranks, and 4 single-thread ranks
reached 62–64 % parallel efficiency with slabs of 16 (64³) and 32 (128³)
planes. Use one rank per device (per GPU, or per CPU socket or node with
OpenMP threads inside it), not one rank per core, and keep slabs at least a
few tens of planes thick.

Constraints: $P \le n_x$; put the longest axis along x; prefer $n_x$ a
multiple of $P$ (uneven slabs leave the larger ones as the slowest rank,
which sets the time).

### 6.2 Threads per rank (CPU)

Each rank runs Kokkos with its own OpenMP threads. Pass the count to
Kokkos (`--kokkos-num-threads=T`, or `OMP_NUM_THREADS=T` exported to every
rank with `-x` in Open MPI). Open MPI **binds each rank to one core** by
default; then all T threads of a rank share that core. Use
`mpirun --bind-to none` (or a binding that gives each rank T cores, e.g.
`--map-by slot:PE=T`). The repository's ctest sets
`OMPI_MCA_hwloc_base_binding_policy=none` for this reason.

### 6.3 GPUs

One rank per GPU is the normal set-up. Kokkos chooses the GPU of a rank at
`initialize()`; pass `--kokkos-device-id=k` or `--kokkos-map-device-id-by=mpi_rank`
to control it. Several ranks may share one GPU (§7.1 runs 2); this is useful
for testing, not for speed. With an MPI that is not CUDA-aware, or not Open
MPI, every halo makes two host–device copies (§3.3).

### 6.4 Precision

Single precision halves the halo bytes as well as the memory traffic of
the kernel. The equality of §7.1 holds in single precision too ("box3d").

---

## 7. Validation

### 7.1 Equality with one device

**Set-up** ([`mpi_checks.cpp`](mpi/mpi_checks.cpp), mode `equality`). Each
case is built twice in the same process: once on one device
(`mpi_comm = nullptr`), once on the communicator. Both get the same set-up
and the same number of steps, then every output is compared:
`d_rho`, `d_u` = max |difference| of `density()`, `velocity()`; `d_f`,
`d_h` = of the flow and scalar populations; `d_C` = of `scalar()`;
`d_probe` = of `probe()` at one cell in every x plane (so at every cut);
`mass_rel`, `C_rel` = relative difference of `total_mass()` and
`total_scalar()`.

| Case | Lattice | What it exercises |
|---|---|---|
| channel2d | D2Q9, 61 × 24, TRT | velocity inlet (scalar value 1) at x = 0 and pressure outlet (scalar outflow) at x = 60 on the first and last rank; walls in y; a 6 × 6 block of wall cells across the cut at x = 31; a passive scalar |
| couette | D2Q9, 40 × 16, BGK | walls only at the x ends (one moving), no force: on 4 ranks the two middle slabs run the fast periodic kernel, the outer ones the general kernel (§4.3) |
| duct3d | D3Q19, 30 × 12 × 10, MRT + LES ($C_s$ = 0.1) | walls in y and z, body force in x (across the cuts), a porous block across a cut, a buoyant scalar with hot and cold walls |
| box3d | D3Q27, 18 × 10 × 8, **single** precision | periodic, a smooth 3D velocity and density field; uneven slabs (5, 5, 4, 4) |
| thin | D2Q9, **nx = 4** | one plane per rank on 4 ranks; a body force and a scalar |

**Results, CPU** ([`results/equality_cpu.txt`](mpi/results/equality_cpu.txt)):

| Case | 2 ranks: fields | 2 ranks: mass_rel, C_rel | 4 ranks: fields | 4 ranks: mass_rel, C_rel |
|---|---|---|---|---|
| channel2d | all 0 | 0, 2.2e-16 | all 0 | 5.3e-16, 2.2e-16 |
| couette | all 0 | 0, 0 | all 0 | 2.2e-15, 0 |
| duct3d | all 0 | 7.6e-16, 3.8e-16 | all 0 | 1.7e-15, 1.2e-14 |
| box3d | all 0 | 0, 0 | all 0 | 0, 0 |
| thin | all 0 | 0, 0 | all 0 | 5.2e-15, 5.9e-15 |

"Fields" are `d_rho`, `d_u`, `d_f`, `d_h`, `d_C` and `d_probe`. One rank
(the `MpiSolver` is not used: $P = 1$ returns the plain solver) gives 0 in
every column, as it must. Ranks ran with 2, 2 and 1 OpenMP threads. The CPU
table is from the rerun of 2026-12-15 with a CPU-only build; the GPU table
below is from 2026-12-12.

**Results, GPU, 2 ranks sharing the one GPU** ([`results/gpu.txt`](mpi/results/gpu.txt)):

| Case | fields | mass_rel | C_rel |
|---|---|---|---|
| channel2d | all 0 | 7.0e-16 | 6.5e-16 |
| couette | all 0 | 4.3e-15 | 0 |
| duct3d | all 0 | 5.7e-16 | 1.3e-15 |
| box3d | all 0 | 0 | 0 |
| thin | all 0 | 5.6e-16 | 1.1e-16 |

Every field is **bit-identical** to the one-device run, on the CPU and the
GPU, for 2D and 3D, double and single precision, uneven slabs, one plane
per rank, walls on and across the cuts, a velocity inlet and pressure
outlet, a porous block, a body force, a buoyant scalar, TRT, MRT and LES.
Only the two sums differ, by round-off (§4.3): at most 1.2 × 10⁻¹⁴
relative. The proof of §4.3 is an argument about the code; this table is the
measurement that backs it.

### 7.2 The halo: a pulse carried across the cuts, and a mutation test

The equality check would catch a broken halo, but it does not say which
part broke. This check isolates the two directions.

**Set-up** (mode `halo`). D2Q9, 64 × 8, periodic, uniform flow $U = \pm
0.1$ along x, τ = 0.6; a scalar ($D = 0.02$) starts as a Gaussian of width
3 at x = 20 (for $U > 0$) or x = 44 ($U < 0$). After 200 steps it has moved
20 cells and crossed a cut (at x = 32 on 2 ranks; at 16, 32, 48 on 4).
Printed: the expected centroid $x_0 + U t$, the centroid on one device and
with MPI, the largest difference of $C$, and the amount of scalar in each
slab (MPI / one device).

**Mutation test.** [`drop_halo.c`](mpi/drop_halo.c) is loaded with
`LD_PRELOAD` and wraps `MPI_Sendrecv` through the standard PMPI profiling
interface. With `LATTIFLOW_DROP_HALO=up` it discards the upward message
(tag 0): the send still happens, but the received ghost plane is filled
with zeros, as if the message had been lost. `LATTIFLOW_LATE_HALO=up`
instead delivers the message of the *previous* step, a stale ghost plane
(the error of an exchange done at the wrong point of the step). `down`
does the same to tag 1. LattiFlow itself is not changed.

**Results** ([`results/halo.txt`](mpi/results/halo.txt)):

Complete halo (both directions), and the four mutations, 2 ranks:

| Run | +x: centroid (expected 40.000) | +x: max\|dC\| | −x: centroid (expected 24.000) | −x: max\|dC\| | Result |
|---|---|---|---|---|---|
| complete | 40.000 | 0 | 24.000 | 0 | PASSED |
| `DROP_HALO=up` | NaN | NaN | NaN | NaN | FAILED |
| `DROP_HALO=down` | NaN | NaN | NaN | NaN | FAILED |
| `LATE_HALO=up` | 39.810 | 2.3e-2 | 24.094 | 1.3e-2 | FAILED |
| `LATE_HALO=down` | 39.899 | 1.3e-2 | 24.178 | 2.3e-2 | FAILED |

4 ranks:

| Run | +x: centroid | +x: max\|dC\| | −x: centroid | −x: max\|dC\| | Result |
|---|---|---|---|---|---|
| complete | 40.000 | 0 | 24.000 | 0 | PASSED |
| `DROP_HALO=up` / `down` | NaN | NaN | NaN | NaN | FAILED |
| `LATE_HALO=up` | 39.720 | 3.1e-2 | 24.144 | 1.8e-2 | FAILED |
| `LATE_HALO=down` | 39.857 | 1.5e-2 | 24.278 | 3.7e-2 | FAILED |

Scalar per slab with the complete halo, which matches one device to the
printed digits: on 2 ranks 1.147 / 59.012 (+x) and 58.127 / 2.032 (−x); on 4
ranks 0 / 1.147 / 56.985 / 2.027 (+x) and 1.140 / 56.986 / 2.032 / 0 (−x).
The same check on 2 ranks sharing the GPU also gives centroids 40.000 and
24.000 and max|dC| = 0 ([`results/gpu.txt`](mpi/results/gpu.txt)).

With the complete halo the pulse crosses the cuts in both directions and
lands where $x_0 + U t$ puts it, to the bit of the one-device run. Each
of the four mutations is caught on both rank counts. A dropped direction
(zeros in a ghost plane) empties the cells next to the cut: the density there
goes to zero and the run ends in NaN within the 200 steps. A late direction
(the ghost plane one step old) is subtler: the run stays finite, but the
pulse lags by 0.1–0.3 cells and $C$ differs by 1–4 × 10⁻². The lag is in
the flow direction that the late message carries, so the check tells which
direction is broken. The check therefore fails if either direction is
missing or stale.

### 7.3 Restart across rank counts

**Set-up** (modes `save` and `restart`). The duct3d case of §7.1 (walls,
force, porous block, buoyant scalar, MRT + LES) runs 250 steps on $P_1$
ranks and writes `populations(-1)` and `populations(0)` to a file (rank 0).
A second `mpirun` with $P_2$ ranks repeats the set-up, reads the file,
calls `set_populations()` for the flow and the scalar, and runs 150 more
steps. It is compared with an uninterrupted one-device run of 400 steps in
the same process.

**Results** ([`results/restart.txt`](mpi/results/restart.txt)):

| Saved on | Restarted on | max\|d f\| | max\|d h\| | max\|d u\| | max\|d C\| | `time_step()` after restart |
|---|---|---|---|---|---|---|
| 2 ranks | 4 ranks | 0 | 0 | 0 | 0 | 150 (one device: 400) |
| 4 ranks | 2 ranks | 0 | 0 | 0 | 0 | 150 |
| 2 ranks | 1 rank | 0 | 0 | 0 | 0 | 150 |
| 1 rank | 4 ranks | 0 | 0 | 0 | 0 | 150 |

The file holds 68 400 flow and 25 200 scalar values (30 × 12 × 10 × 19 and
× 7) plus the step.

A restart across any rank count is bit-identical to the uninterrupted run,
because `populations()` and `set_populations()` work on the global array and
the state of an LBM step is nothing more than the populations (§5.5). The
step counter is not part of that state: `time_step()` restarts from 0, so
store it yourself.

### 7.4 Strong scaling on this machine (indicative only)

**These timings are indicative.** The machine has 32 hardware threads and was shared
with other jobs while they ran; runs keep to at most 4 cores in total. Do
not read more than a factor of about 1.2 into a difference.

**Set-up** (mode `scaling`). D3Q19, periodic $n^3$ box, double precision,
uniform flow (so every rank runs the fast kernel), 20 warm-up steps, then
the best of three `run(100)` calls. Two CPU series: ranks × 1 thread (the
cores grow with the ranks), and 4 cores split between ranks (MPI against
OpenMP at fixed cores). On the GPU: 1 and 2 ranks sharing the one GPU,
`run(200)`.

**CPU** ([`results/scaling_cpu.txt`](mpi/results/scaling_cpu.txt)):

| Grid | Series | 1 rank | 2 ranks | 4 ranks |
|---|---|---|---|---|
| 64³ | ranks × 1 thread | 7.4 MLUPS | 11.8 (1.59×, 80 %) | 18.4 (2.49×, 62 %) |
| 64³ | 4 cores split | 23.9 (1 × 4) | 20.7 (2 × 2) | 18.6 (4 × 1) |
| 128³ | ranks × 1 thread | 8.4 | 13.1 (1.56×, 78 %) | 21.5 (2.56×, 64 %) |
| 128³ | 4 cores split | 28.4 (1 × 4) | 22.5 (2 × 2) | 21.2 (4 × 1) |

**GPU** ([`results/gpu.txt`](mpi/results/gpu.txt)):

| Grid | 1 rank | 2 ranks sharing the GPU |
|---|---|---|
| 128³ | 356.6 MLUPS | 160.2 |
| 192³ | 513.7 | 177.4 |

On the CPU, adding ranks (with the cores) gives 1.6× on 2 ranks and 2.5×
on 4. At a fixed 4 cores, OpenMP inside one rank is faster than MPI between
ranks, by 1.15–1.35×: each rank adds the halo copies, the fences and a
barrier per step (§3.4), and single-thread ranks share the memory bandwidth
like threads do. On the GPU, two ranks on one GPU are 2.2–2.9× *slower* than
one: they share the same GPU, and every step copies both halos to the host
and back (no CUDA-aware MPI here). This run only shows that the GPU path
works; it says nothing about two GPUs. The timings also vary from run to
run: an earlier run of the same script gave 354 MLUPS for 192³ on one rank,
not 514.

**Multi-GPU scaling on a cluster: to be measured.** No HPC jobs were run for
this guide: which machine, how many GPUs and how much allocation to spend
are the user's decisions, taken later. The table below is therefore empty
on purpose; it is the only placeholder in this guide. To fill it:

1. Build on the cluster with a **CUDA-aware Open MPI** (check
   `ompi_info --parsable --all | grep mpi_built_with_cuda_support:value`,
   which must say `true`; otherwise §3.3 stages every halo through the host),
   `bash scripts/build.sh mpi --no-test`, then `bash docs/mpi/build_cpp.sh`.
2. Check correctness first on 2 GPUs:
   `mpirun -n 2 build/mpi/mpi_checks equality --device gpu` must print
   `PASSED`.
3. Strong scaling, one rank per GPU, e.g. with Slurm:
   `srun -n P --gpus-per-task=1 build/mpi/mpi_checks scaling 512 200 --device gpu`
   for P = 1, 2, 4, 8 (512³ D3Q19 in double needs 41 GB in total, so start
   from as many GPUs as it needs, or use n = 384 for P = 1).
4. Weak scaling: keep $n_x / P$ fixed, e.g. an $n_x = 256 P$, 256 × 256 box
   (a `scaling`-like run with nx ≠ ny needs a one-line change of the mode).
5. Record the GPU model, MPI and its CUDA support, and the interconnect.

| GPUs | grid | MLUPS | efficiency | machine, MPI |
|---|---|---|---|---|
| 1 | — | *to be measured* | — | — |
| 2 | — | *to be measured* | — | — |
| 4 | — | *to be measured* | — | — |
| 8 | — | *to be measured* | — | — |

What to expect: on one A100 LattiFlow reaches 4,375 MLUPS for D3Q19 in double precision at 256³
([performance](resources/performance-details.md)); with slabs the halo of a 512² cut in
D3Q19 double is 40 MB per step and direction, which a 25 GB/s link moves in
about 1.6 ms, against about 31/P ms of compute for a 512³/P slab.

### 7.5 What throws, and two traps

**Set-up** (mode `limits`, 2 ranks). Builds the channel2d case and calls
every function of §5.2 in turn, catching the error on each rank and counting
on how many ranks it was thrown. Then it makes the two calls that were
traps before they were fixed, and prints on which ranks each one threw and
the first line of the message.

**Results**, rerun on 2026-12-15 ([`results/limits.txt`](mpi/results/limits.txt)):

| Call | Result |
|---|---|
| `add_geometry(Polygon)`, `boundary_force`, `set_body_motion`, `body_position`, `body_displacement`, `body_velocity`, `body_history` | throws "… not available with MPI (Config::mpi_comm). …", on 2 of 2 ranks |
| `device_populations`, `device_density`, `device_velocity`, `device_scalar` | throws "… not available with MPI (Config::mpi_comm). …", on 2 of 2 ranks |
| `add_phase_field`, `set_phase`, `phase` | throws "… not available with MPI (Config::mpi_comm) yet; use one device.", on 2 of 2 ranks |
| `derived("vorticity")`, `device_derived`, `reduce("mean")`, `kinetic_energy`, `nusselt` | throws "… not available with MPI (Config::mpi_comm) yet; use one device.", on 2 of 2 ranks |
| `start_averaging`, `stop_averaging`, `reset_averaging`, `time_covariance` | throws "… not available with MPI (Config::mpi_comm) yet; use one device.", on 2 of 2 ranks |
| `write_vtk` with `extra` fields | throws "… not available with MPI (Config::mpi_comm) yet; use one device.", on 2 of 2 ranks |
| `probe`, `pressure()`, plain `write_vtk` | work (`probe` → ρ = 1.000000, `pressure()` of size 1464 = 61 × 24) |
| trap 1: `set_geometry` with an unregistered id in the last slab | threw on 2 of 2 ranks (ranks: 0 1) |
| trap 2: `make_refined_solver` with `mpi_comm` set | threw on 2 of 2 ranks (ranks: 0 1) |
| `nx` = 1 on 2 ranks | `std::invalid_argument` on 2 of 2 ranks |

(The results file labels the second message "not ported yet".) All 24
unsupported calls of the results file throw on every rank, so a program
that does not catch them stops cleanly.

The two trap lines of the results file:

```text
trap 1: set_geometry with an unregistered id in the last slab: threw on 2 of 2 ranks (ranks: 0 1); message on rank 0: lattiflow::set_geometry: an id on another rank was not registered with add_boundary() / add_porous()
trap 2: make_refined_solver with mpi_comm set: threw on 2 of 2 ranks (ranks: 0 1); message on rank 0: lattiflow::make_refined_solver: the refined solver does not support MPI yet, but Config::mpi_comm has 2 ranks; leave mpi_comm unset (one device) or pass a one-rank communicator
```

Both traps are closed. Before the fixes (output of 2026-12-12) trap 1
threw on rank 1 only, and trap 2 was accepted, with all 1024 cells of the
32 × 32 grid on rank 0. `set_geometry()` now agrees on the outcome with an
`MPI_Allreduce`: a bad id throws `std::invalid_argument` on every rank, and
the ranks whose slab was fine go back to their previous geometry
(`mpi.cpp`). `make_refined_solver()` throws `std::invalid_argument` when
the communicator has more than one rank (§5.2). `tests/test_mpi.cpp`
checks both (§7.6).

### 7.6 Tests in the repository

`tests/test_mpi.cpp` runs seven cases (Taylor–Green D2Q9 with 38 planes,
a 3D shear wave along the cut axis, Poiseuille with walls on the slab ends
and TRT, Rayleigh–Bénard with a buoyant scalar, a scalar source with a
sponge, a body force per cell, an inlet profile with partial-slip and free-slip walls, a
zero-gradient outlet and scalar flux and Robin conditions) on 1, 2 and 4 CPU ranks
and on 2 GPU ranks, against one device, and checks that `write_vtk` writes
the same bytes. It also checks the checkpoint of §5.5: a channel with a
buoyant scalar runs 60 steps, saves, runs 40 more; a second solver loads
the file and runs the 40 steps (max |difference| 0 on the CPU); a file of
another grid size or rank count is refused on every rank. A last case
checks the error paths: `set_geometry` with an unregistered id throws on
every rank and the solver still runs, and `make_refined_solver` refuses a
communicator of more than one rank. The CPU times below are from the run of
2026-12-15 with a CPU-only build (`docs/mpi/results/ctest.txt`), which has
no GPU test; the time of `mpi_gpu_2` is from 2026-12-12, before the source
and sponge case was added:

| Test | Ranks | Result | Time |
|---|---|---|---|
| `mpi_1` | 1 CPU | passed | 0.80 s |
| `mpi_2` | 2 CPU | passed | 0.96 s |
| `mpi_4` | 4 CPU | passed | 1.06 s |
| `mpi_gpu_2` | 2 GPU (sharing one) | passed on 2026-12-12, not rerun | 2.98 s |

The `max_diff` of these tests returns infinity when a difference is NaN,
so a field that has become NaN fails the comparison; the error-path case
checks this. (An earlier version used `std::max` alone, which drops a NaN
and read such a field as a difference of 0.) The `mpi_checks` program also
uses a NaN-aware difference.

---

## 8. Usage: C++ and Python

### 8.1 C++

Build with `-DLATTIFLOW_ENABLE_MPI=ON` (preset `mpi`). The CMake target
`lattiflow::lattiflow` then links `MPI::MPI_CXX` publicly, so your program
gets MPI through it. Start MPI first, then Kokkos, then make the solver with
a pointer to the communicator:

```cpp
#include <mpi.h>
#include "lattiflow/lattiflow.hpp"
#include "lattiflow/vtk.hpp"

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  {
    lattiflow::ScopeGuard kokkos(argc, argv);    // after MPI_Init
    MPI_Comm comm = MPI_COMM_WORLD;              // or a sub-communicator
    lattiflow::Config cfg;
    cfg.lattice = lattiflow::Lattice::D3Q19;
    cfg.nx = 512; cfg.ny = 128; cfg.nz = 128;    // the long axis along x
    cfg.mpi_comm = &comm;                         // nullptr (default): one device
    auto sim = lattiflow::make_solver(cfg);       // this rank's slab + 2 ghost planes

    // Same calls, same global arrays, on every rank.
    const auto wall = sim->add_boundary({lattiflow::BoundaryType::Wall});
    std::vector<lattiflow::CellId> ids(sim->num_cells(), lattiflow::kFluid);
    /* ... mark walls, inlets, outlets ... */
    sim->set_geometry(ids);
    sim->set_body_force(1e-6, 0, 0);
    sim->run(10000);

    std::vector<double> u = sim->velocity();     // global field, on every rank
    if (sim->mpi_rank() == 0) std::printf("%.1f MLUPS\n", sim->last_mlups());
    lattiflow::write_vtk(*sim, "out/u");         // collective; rank 0 writes
  }                                               // solver and Kokkos end here
  MPI_Finalize();                                 // after both
}
```

A complete small program is
[examples/mpi_vortices.cpp](../examples/mpi_vortices.cpp); the `mpi` preset
builds it as `build/mpi/lattiflow_mpi`.

Run it with `mpirun -n 4 --bind-to none ./prog --kokkos-num-threads=4` on
CPUs, or one rank per GPU. The order matters: the solver must be destroyed
before Kokkos (`ScopeGuard`) and both before `MPI_Finalize()` (the solver's
destructor frees its duplicated communicator). `make_solver()` duplicates
the communicator (`MPI_Comm_dup`), so your own messages on `comm` cannot mix
with LattiFlow's. To compile a single file without a CMake project, copy
[`build_cpp.sh`](mpi/build_cpp.sh).

### 8.2 Python

**The Python module does not support MPI.** Its configuration has no
communicator (`python/src/bindings.cpp` never sets `Config::mpi_comm`), and
the module is built without MPI in any case unless you build it from the
`mpi` preset. Under `mpirun -n 4 python script.py` each of the four
processes builds its own full-size solver and runs the whole problem: four
times the work, no decomposition. With `mpi4py` this can still be useful
for **independent** runs, one case per rank (a parameter sweep), as long as
each rank gets its own device or its own cores; it is not domain
decomposition. For one large grid on several devices, use the C++ API.

---

## 9. Pitfalls and debugging

- **Every call is collective.** All ranks must call the same functions in
  the same order. A getter called on rank 0 only (e.g. inside
  `if (rank == 0)`) hangs, because it waits for an `MPI_Allgatherv` the
  other ranks never join. Call the getter on every rank, then use the
  result on rank 0.
- **An error in one slab is an error on every rank.** `set_geometry()`
  checks the ids of each rank's own slab (and ghosts) locally, then the
  ranks agree on the outcome with an `MPI_Allreduce`: an unregistered id
  in one slab throws `std::invalid_argument` on every rank and the previous
  geometry stays (§7.5). The checkpoint functions do the same (§5.5).
- **Getters cost global memory on every rank** (§5.4). On large grids use
  `probe()`, or write VTK only now and then.
- **`--bind-to none`.** Without it Open MPI pins each rank to one core and
  the OpenMP threads of the rank fight for it; the run is several times
  slower but correct.
- **`make_refined_solver()` refuses a communicator of more than one rank**
  (`std::invalid_argument`, §5.2); `RefinedSolver` has no `mpi_size()`.
- **Restart:** repeat the whole set-up before `load_checkpoint()` or
  `set_populations()`; with the latter store `time_step()` yourself (§5.5).
- **CUDA-aware detection is Open MPI only** (§3.3).
- **`Config` copies:** `sim->config().mpi_comm` still points to *your*
  `MPI_Comm` variable; it is not used after `make_solver()`, but do not
  dereference it after that variable is gone.

**Debugging.**

1. Run `mpirun -n 2 build/mpi/mpi_checks equality --device cpu`: every
   difference must be 0. Then `--device gpu`.
2. A difference that starts at the slab edges is a halo problem. Plane
   $n_r$ goes **up** to ghost plane 0 of the next rank; plane 1 goes down.
   The mutation library of §7.2 shows what each broken direction looks like.
3. Compare against one device in the same process, as `mpi_checks` and
   `tests/test_mpi.cpp` do: build one solver with `mpi_comm = nullptr` and
   one with the communicator, give both the same set-up.
4. If a run hangs, attach a debugger to each rank or run with
   `mpirun --timeout 60`; the last LattiFlow call on each rank tells which
   collective call one rank skipped.

---

## 10. Known issues

Found while writing this guide, by reading the code and running the checks.
None was changed at that time. Issues 1, 2 and 6 have been fixed since and
are kept here with a note.

1. **Fixed: `make_refined_solver` ignored `Config::mpi_comm`** without an
   error, and every rank ran the whole refined grid (§7.5, trap 2). It now
   throws `std::invalid_argument` when the communicator has more than one
   rank ([`src/refined.cpp`](../src/refined.cpp)).
2. **Fixed: a `set_geometry` error was thrown only on the ranks whose slab
   or ghost planes held the bad id** (§7.5, trap 1), and the other ranks
   hung in the next collective call if the error was caught. The ranks
   now agree on the outcome and all throw.
3. **The halo sends all Q populations** of the edge planes, though only
   the 3 (D2Q9) to 9 (D3Q27) that cross the cut are needed: 3–7× more
   bytes than necessary (§3.1). There is no overlap of the exchange with
   the collision of interior cells, and each step is a separate
   `local.run(1)` with its fences (§3.4).
4. **CUDA-aware MPI is detected for Open MPI only** (`MPIX_CUDA_AWARE_SUPPORT`).
   With MPICH, MVAPICH or Cray MPICH the halo is always staged through the
   host, even if the MPI could take device pointers (§3.3).
5. **Getters and `write_vtk` gather the global array on every rank**
   (`MPI_Allgatherv`), not only on rank 0: a 1024³ velocity is 25.8 GB on
   each rank (§5.4).
6. **Fixed: `tests/test_mpi.cpp` missed NaN** in its field differences; its
   `max_diff` now returns infinity for a NaN (§7.6).
7. **`set_populations` does not restore `time_step()`**; the checkpoint
   functions do, but they need the same number of ranks (§5.5).
8. **`probe()` and the probe series do one `MPI_Allreduce` per sample**
   (all cells and values together, §5.4); sampling often adds many small
   collectives.
9. **Python has no MPI.** The bindings do not expose `mpi_comm`; under
   `mpirun` every Python rank runs its own full solver (§8.2). ECS, which
   is Python-only, therefore has no MPI path either; the C++ adjoint calls
   throw (§5.2).

---

## 11. References

- Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. &
  Viggen, E. M. 2017 *The Lattice Boltzmann Method: Principles and
  Practice*. Springer. doi:10.1007/978-3-319-44649-3. (Chapter 13:
  implementation, including parallel domain decomposition.)
- Latt, J. et al. 2021 Palabos: Parallel Lattice Boltzmann Solver.
  *Comput. Math. Appl.* **81**, 334–350. doi:10.1016/j.camwa.2020.03.022.
  (A block-structured MPI LBM code, for comparison with slabs.)
- MPI Forum 2021 *MPI: A Message-Passing Interface Standard, Version 4.0*.
  (`MPI_Sendrecv`, `MPI_Allgatherv`, the PMPI profiling interface used by
  `drop_halo.c`.)
- Open MPI documentation, "CUDA-aware support" (`MPIX_Query_cuda_support`,
  `ompi_info` parameter `mpi_built_with_cuda_support`).
- Trott, C. R. et al. 2022 Kokkos 3: programming model extensions for the
  exascale era. *IEEE Trans. Parallel Distrib. Syst.* **33**(4), 805–817.
  doi:10.1109/TPDS.2021.3097283.
- Wittmann, M., Zeiser, T., Hager, G. & Wellein, G. 2013 Comparison of
  different propagation steps for lattice Boltzmann methods. *Comput. Math.
  Appl.* **65**(6), 924–935. doi:10.1016/j.camwa.2012.05.002. (Pull versus
  push streaming and their memory traffic.)
