# GPUs and CPUs: a performance guide

This guide explains how LattiFlow runs on a GPU and on CPU cores, and how
fast. It covers:

- where the solver runs and how the populations sit in memory: device
  selection, the **layout of f** on each backend, the two buffers, pull
  streaming and the **fused stream–collide kernel** (§2);
- what limits the speed: the **bytes per cell update** of each lattice and
  precision, the measured memory bandwidth of the GPU and the CPU, and how
  close the solver gets to that limit (§3);
- **one time step** as the code runs it: kernel launches, fences, and what
  `run(n)` costs against a loop of `run(1)` (§4);
- **getting data out**: which calls copy to the host, which are zero-copy
  (DLPack), probes and VTK output, and what each costs (§5);
- the extra kernels and memory traffic of each **feature**: scalars,
  forcing, LES, immersed bodies, refinement, phase field (§6).

Every statement about the code names the file and function it comes from.
Every number comes from a script in [`docs/gpu/`](gpu/) that you can run
again; the output quoted here is in [`docs/gpu/results/`](gpu/results/).

Related: [lbm-guide §8](lbm-guide.md#8-precision-and-memory) (memory and
precision from the numerical side), [mpi-guide](mpi-guide.md) (several
GPUs), the [performance page](resources/performance-details.md) (the long benchmark sweep, also on
an A100), [algorithms/time_step.md](algorithms/time_step.md).

**Contents**

1. [The problem: a memory-bound stencil](#1-the-problem-a-memory-bound-stencil)
2. [Execution and memory: where f lives](#2-execution-and-memory-where-f-lives)
3. [Memory traffic and the bandwidth limit](#3-memory-traffic-and-the-bandwidth-limit)
4. [One time step as the code does it](#4-one-time-step-as-the-code-does-it)
5. [Getting data out: copies, zero-copy views, probes, VTK](#5-getting-data-out-copies-zero-copy-views-probes-vtk)
6. [Features: extra kernels and extra bytes](#6-features-extra-kernels-and-extra-bytes)
7. [Validation](#7-validation)
8. [Profiling recipes](#8-profiling-recipes)
9. [Parameters and tuning knobs](#9-parameters-and-tuning-knobs)
10. [Usage: Python and C++](#10-usage-python-and-c)
11. [Pitfalls and debugging](#11-pitfalls-and-debugging)
12. [Known issues](#12-known-issues)
13. [References](#13-references)

**Running the scripts.** Build LattiFlow ([Installation](getting-started/installation.md)), build the
two small compiled checks, then run the checks from the repository root
inside the conda environment:

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
bash scripts/build.sh release --no-test   # build/release, with the Python module
bash docs/gpu/build_cpp.sh                # build/gpu-checks/gpu_stream, libkp_count.so (30 s)
bash docs/gpu/run_checks.sh               # all checks of §7; output in docs/gpu/results/
bash docs/gpu/run_checks.sh bench plot    # or some of: stream bench agreement transfers features counts plot
```

`run_checks.sh` sets `PYTHONPATH=build/release/python` (the module of your
build) and keeps `OMP_NUM_THREADS` if it is set (else 4); the CPU runs use
that many OpenMP threads, and every CSV row records the thread count. The
GPU checks need CuPy (`bandwidth.py`, `transfers.py`); everything else needs
only NumPy and Matplotlib. The checks `bench`, `agreement`, `transfers`
and `features` measure single precision: they need a build with
`-DLATTIFLOW_SINGLE_PRECISION=ON` (see [Installation](getting-started/installation.md)).

| File | What it does | Time |
|---|---|---|
| [`stream.cpp`](gpu/stream.cpp) | Kokkos copy and scale kernels on the GPU and the host: memory bandwidth (§3.3) | 30 s |
| [`bandwidth.py`](gpu/bandwidth.py) | CuPy cross-check of the bandwidth; FP32 and FP64 FMA throughput; device properties (§3.3) | 20 s |
| [`bench.py`](gpu/bench.py) | MLUPS of the plain step: 3 lattices × 2 precisions × several sizes, GPU and CPU (§7.1) | about 6 min |
| [`agreement.py`](gpu/agreement.py) | CPU against GPU, double and single precision (§7.2) | about 2 min |
| [`transfers.py`](gpu/transfers.py) | cost of the getters, device arrays, probes, VTK; `run(1)` × n against `run(n)` (§7.3) | about 3 min |
| [`features.py`](gpu/features.py) | time per step of each feature against the plain step (§7.4) | about 5 min |
| [`kp_count.cpp`](gpu/kp_count.cpp) | a 140-line Kokkos Tools library: kernel launches, fences, copies (§8.1) | |
| [`counts.py`](gpu/counts.py) | kernels, fences and copies per step of each feature, from `kp_count` (§6) | about 2 min |
| [`plot_roofline.py`](gpu/plot_roofline.py) | Figure 1 | 5 s |
| [`build_cpp.sh`](gpu/build_cpp.sh), [`CMakeLists.txt`](gpu/CMakeLists.txt), [`run_checks.sh`](gpu/run_checks.sh), [`common.py`](gpu/common.py) | build and run helpers | |

**Machine.** All numbers: NVIDIA RTX 2000 Ada Generation (16 GB GDDR6,
128-bit bus, 22 SMs, 24 MiB L2; §3.3), Intel i9-14900 (32 threads), WSL2,
CUDA 12.4, Kokkos 5.1 (CUDA + OpenMP, `ADA89`), driver 596.86. **The machine
is shared with other jobs.** The checks ran through the project's job lock
(`runs/tools/heavy.sh`), which gives each job a slot of **2 pinned CPU cores
with `OMP_NUM_THREADS=2`**, and up to 4 jobs run at once: the CPU numbers are
for 2 threads, and other jobs may have used the GPU or the memory bus at the
same time (the `other_jobs` column of each CSV says how many other slots
were busy). Every timing is therefore indicative: each is repeated 3 times
and reported as the median with the min–max spread, and differences of less
than about 10 % should not be read as real.

**Units.** MLUPS = million lattice-cell updates per second; GB/s = 10⁹
bytes per second; lattice units for the flow.

---

## 1. The problem: a memory-bound stencil

One lattice Boltzmann time step updates every cell from its own $Q$
populations and from one population of each of its $Q - 1$ nearest
neighbours ([lbm-guide §4](lbm-guide.md#4-one-time-step-as-the-code-does-it)).
Per cell it reads $Q$ numbers, does a few hundred floating-point operations,
and writes $Q$ numbers. Nothing is reused between cells except the
neighbours' populations, which the caches catch.

So the speed should be set by how fast the hardware moves bytes, not by how
fast it computes. On the GPU this holds: in single precision LattiFlow runs
at 97–98 % of the measured copy bandwidth (§3.4). A GPU has 5–10 times the
memory bandwidth of a desktop CPU, which is why it is 5–30 times faster
([performance page](resources/performance-details.md)). Three questions decide the speed:

1. **How many bytes per cell update** must move between memory and the
   chip, and does the code move only those (§2, §3)?
2. **How close to the memory bandwidth** does the kernel run (§3, §7.1)?
3. **What else happens per step**: extra kernels, fences, copies to the host,
   Python calls (§4, §5, §6)?

There is one exception to "memory-bound": double precision on GeForce and
workstation GPUs such as the RTX 2000 Ada used here, whose FP64 units run at
1/64 of the FP32 rate. There the arithmetic is the likely limit (§3.4).
The CPU kernel, measured on 2 cores, is also far from its bandwidth limit
(§3.4, §7.1).

---

## 2. Execution and memory: where f lives

### 2.1 Choosing the device

`make_solver()` in [`src/lattiflow.cpp`](../src/lattiflow.cpp) resolves
`Config::device` (Python: `device=`) and instantiates one of twelve solver
classes (six in a build without a GPU) `KokkosSolver<Lattice, Exec, Real>` (`solver_impl.hpp`):

| `device` | Execution space `Exec` | Memory space | Array layout |
|---|---|---|---|
| `"gpu"` (`"cuda"`) | `Kokkos::DefaultExecutionSpace` = `Kokkos::Cuda` | `CudaSpace` (device memory) | `LayoutLeft` |
| `"cpu"` (`"host"`) | `Kokkos::DefaultHostExecutionSpace` = `Kokkos::OpenMP` | `HostSpace` | `LayoutRight` |
| `"auto"` (default) | the GPU if the build has a GPU backend, else the CPU | | |

- `"auto"` is decided at **compile time** (`gpu_available()` returns whether
  CUDA/HIP/SYCL was compiled in), not by looking for a GPU at run time.
- Both backends live in the same library and the same process: one script
  can run a CPU solver and a GPU solver side by side (§7.2 does).
- Which GPU: `lattiflow.initialize(device_id=1)` or
  `--kokkos-device-id=1` (C++ `lattiflow::initialize(argc, argv)`), before
  the first solver. How many CPU threads:
  `lattiflow.initialize(num_threads=8)`, `LATTIFLOW_NUM_THREADS=8`,
  `OMP_NUM_THREADS=8` (Linux) or `--kokkos-num-threads=8`. Without a number the
  Python package starts one thread per processor core, a C++ program one per
  hardware thread. The Python package sets
  `OMP_PROC_BIND=spread` and `OMP_PLACES=cores` unless they are set.
- `sim.backend` (C++ `backend()`) reports `Exec::name()`: `"Cuda"` or `"OpenMP"`.

**A machine without a GPU needs the CPU-only build.** A build with the CUDA
backend needs a GPU at run time, also for `device="cpu"`:
`Kokkos::initialize` starts every backend it was built with
(`ExecSpaceManager::initialize_spaces`, `impl/Kokkos_Core.cpp`), Kokkos 5.1
has no option to leave one out
([its options](https://kokkos.org/kokkos-core-wiki/ProgrammingGuide/Initialization.html)),
and without a visible device the first solver stops with
`cudaGetDeviceCount ... cudaErrorNoDevice` (checked with
`CUDA_VISIBLE_DEVICES=""`). On a laptop, a login node or a CI runner, build
against a Kokkos without a GPU backend, the CMake preset `cpu`:

```bash
bash scripts/setup_wsl_env.sh --cpu   # once: Kokkos with OpenMP only, in ~/.cache/lattiflow-build/kokkos-cpu
bash scripts/build.sh cpu             # builds build/cpu and runs its tests
conda activate LattiFlow
PYTHONPATH=build/cpu/python python -c "import lattiflow; print(lattiflow.gpu_available(), lattiflow.Solver((64, 64)).backend)"
```

The last line prints `False OpenMP`. In this build `gpu_available()` is
false, `"auto"` is the CPU, and `"gpu"` raises an error that says the build
has no GPU support. Nothing in it uses the CUDA toolkit: on a machine where
`setup_wsl_env.sh` has not run before, `--cpu` creates the conda env without
the CUDA packages. That Kokkos sits outside the env, so the other presets
keep finding the CUDA one; the preset stops at configure time if the Kokkos
it finds has a GPU backend.

The tests run with 8 OpenMP threads each. On a machine with fewer CPUs
(a CI runner often has 4), set the number at configure time, because a
program that starts with more threads than CPUs runs several times slower:

```bash
bash scripts/build.sh cpu --no-test            # build only
conda activate LattiFlow
cmake --preset cpu -DLATTIFLOW_TEST_THREADS=4  # changes only the test commands
ctest --preset cpu
```

The constructor checks the memory before allocating: it compares
`memory_bytes()` with the free device memory (`cudaMemGetInfo`,
`free_device_bytes()` in `grid.hpp`) and throws a clear error if the grid
does not fit. The cell index is a 32-bit `int` (`index_t`, `grid.hpp`), so
one device holds at most $2^{31} - 1$ cells; the constructor checks that too.

### 2.2 The populations in memory

The populations are one 4-D Kokkos view per buffer
(`FView = Kokkos::View<Real****, Layout, Device>`, `solver_impl.hpp`),
indexed `f(x, y, z, i)` on every backend. The layout follows the backend
(`Exec::array_layout`), and with it the order of the bytes:

| Backend | Layout | Offset of `f(x, y, z, i)` | Name | Fastest index |
|---|---|---|---|---|
| GPU | `LayoutLeft` | $x + n_x\,(y + n_y\,(z + n_z\, i))$ | structure of arrays (SoA) | x |
| CPU | `LayoutRight` | $i + Q\,(z + n_z\,(y + n_y\, x))$ | array of structures (AoS) | i, then z |

On the GPU each population $i$ is a contiguous 3-D array with x fastest; on
the CPU the $Q$ populations of one cell are next to each other. The kernels
are the same source for both: only the view type differs.

The kernels walk the cells with a flat index `idx` in
`Kokkos::RangePolicy<Exec, IndexType<int>>(0, cells)`, and
`cell_coords<Layout>()` (`grid.hpp`) turns `idx` into (x, y, z) so that
consecutive indices touch consecutive memory:

- **GPU** (`LayoutLeft`): `x = idx % nx`, ... — the 32 threads of a warp
  handle 32 neighbouring x, so for every population $i$ their 32 loads and 32
  stores fall on consecutive addresses (coalesced).
- **CPU** (`LayoutRight`): `z = idx % nz`, ..., `x = idx / ny` — each
  thread gets a contiguous chunk of cells and walks memory forward.

Outputs are different: the macroscopic fields that the getters return
(`ScalarView`, `VectorView`) are `LayoutRight` (C order) **on every backend**,
so they copy straight into a NumPy array. On the GPU this means the output
kernel writes them with a stride (§5.1, §12).

### 2.3 Two buffers, pull streaming, one fused kernel

```{image} pictures/gpu_buffers.png
:alt: A cell reads one population from each neighbour in the buffer f_, the kernel stream_collide does the five parts of the step, and the cell writes its nine populations into the buffer f_next_; then the buffers swap. Below, the order of the bytes: one array per population on a GPU, the populations of a cell side by side on a CPU
:width: 100%
:target: _images/gpu_buffers.png
```

*One step of one cell on a D2Q9 grid, and the order of the bytes of §2.2. Click the picture to enlarge it.*

LattiFlow keeps **two full copies** of the populations, `f_` and `f_next_`
(the "A–B" or two-lattice scheme). One step reads `f_` (post-collision
populations at time t) and writes `f_next_` (time t + 1); then
`swap_buffers()` swaps the two view handles with `std::swap` — no data moves.
There is no in-place scheme (AA pattern, esoteric twist): memory is
$2 Q b$ bytes per cell ($b$ = 8 or 4), twice the minimum, in exchange for a
simple kernel with no ordering constraints (§9.2).

Streaming is **pull**: cell $\mathbf x$ reads $f^*_i(\mathbf x - \mathbf c_i)$
from its upstream neighbours (`stream()` in `streaming.hpp`) and writes all
its own $Q$ populations. Pull makes every write aligned and coalesced; the
reads are shifted by one cell, which the caches absorb. The input view is
declared `const` with `Kokkos::RandomAccess` (`StreamCollide::FViewIn` in
`time_step.hpp`), which on CUDA routes the loads through the read-only data
cache.

Everything a cell does in one step runs in **one kernel**,
`lattiflow::stream_collide` (`StreamCollide::operator()` in `time_step.hpp`):

1. streaming, pulled from the neighbours (`streaming.hpp`);
2. boundary links: bounce-back, moving walls, anti-bounce-back,
   interpolated (Bouzidi) walls (`boundary.hpp`);
3. moments $\rho$, $\mathbf u$, with the half force and porous drag
   (`moments.hpp`, `forcing.hpp`);
4. collision, BGK + Guo forcing, or TRT / MRT / HRR / Smagorinsky
   (`collision.hpp`);
5. the scalars of that cell, advected with $\rho\mathbf u$ of step 3, which
   stays in registers (`scalar.hpp`).

The populations live in a local array `Real f[S::Q]` between the steps; all
loops over $i$ are unrolled (`LATTIFLOW_UNROLL`, `stencils.hpp`). Each
population is read once and written once per step.

The kernel has six compile-time variants, chosen per call by
`advance()` in `solver_impl.hpp`:

| `General` | `Scalars` | `Sources` | When | What it skips |
|---|---|---|---|---|
| `false` | `false` | `false` | no boundary cells, no scalars, no IBM body, zero body force | cell ids, boundary table, force: reads only f |
| `true` | `false` | `false` | boundary cells, no scalars, no IBM body, zero body force | the force term (`NoForcing`; not for D3Q27) |
| `true` | `false` | `false` | body force or IBM, with or without boundary cells | |
| `true` | `true` | `false` | at least one lattice scalar | |
| `true` | `false` or `true` | `true` | a body force per cell, a sponge layer (also a drag or a rotation), a scalar source, a stress on a free-slip face or a porous zone | |

and a collision variant: plain BGK (`BgkOnly`) when `collision="bgk"` and
`smagorinsky=0`, else `CollisionModel` (TRT, MRT, LES); HRR has its own
kernel (`HrrStreamCollide`). A CPU steps the cells beside a boundary cell in
a second kernel
([time step](algorithms/time_step.md#step_cells-a-short-form-for-most-cells)).
Finite-volume scalars have kernels of their own; the flow kernel then also adds up the mass
that they need (§6.2). The phase field has its own kernels (§6.6). A Coriolis vector per plane of the $z$ axis
(`set_rotation_profile`: a Stokes drift, a sponge layer together with a
rotation) uses the variants of the last row built a second time for the
forcing type `ForcingRot` (3D lattices; [forcing](algorithms/forcing.md)), so
the variants above are the same code with and without it.

### 2.4 Precision: what is stored in which type

`precision="double"` (default) or `"single"` sets `Real`. A build from source has
`"single"` only if configured with `-DLATTIFLOW_SINGLE_PRECISION=ON`:

| Data | Type | Where |
|---|---|---|
| populations `f_`, `f_next_`, scalar populations `h` | `Real` | `FView` |
| kernel arithmetic (moments, equilibrium, collision, forcing) | `Real`; every constant cast to `Real` | `time_step.hpp`, `collision.hpp` |
| cell ids | `uint8_t` (`CellId`), one byte per cell | `FlagView` |
| wall fractions of interpolated bodies | `float` | `LinkQ` |
| initial equilibrium | computed in `double`, rounded once | `fill_uniform()`, `fill_from_fields()` |
| outputs: `density()`, `velocity()`, probes, sums | `double`, summed in `double` from the stored `Real` | `cell_moments()`, `sum_populations()` (`fields.hpp`) |
| `device_array("populations")` | `Real` (float32 in single) | |

Single precision halves the bytes per cell update and so, where the kernel
is memory-bound, doubles the speed. On this GPU it gains 3.5–3.7×, because
double is limited by FP64 arithmetic; on the CPU it gains nothing (§3.4,
§7.1). Its cost is accuracy: LattiFlow
stores the textbook $f_i \approx w_i$, and a float keeps only 2–5 digits of
the part $f_i - w_i$ that carries the flow
([lbm-guide §8.2](lbm-guide.md#82-precision): 7 % extra error at
$U = 10^{-3}$, 50 times at $10^{-5}$ in a Taylor–Green vortex). §7.2 measures
how the single-precision difference grows in an unsteady flow.

---

## 3. Memory traffic and the bandwidth limit

```{image} pictures/bytes_per_update.png
:alt: Left: the chip reads 9 numbers of 8 bytes from the memory and writes 9 back, 144 bytes per cell update. Right: bars of the bytes per update: 144 for a plain flow, 72 in single precision, 145 with walls, 192 with an immersed body, 224 with a scalar, 240 with a scalar with buoyancy
:width: 100%
:target: _images/bytes_per_update.png
```

*The bytes of one cell update, and what a feature adds to them. An immersed body (IBM) also runs kernels of its own.
The sections below derive the numbers. Click the picture to enlarge it.*

### 3.1 Bytes per cell update

On the plain path (`General = false`) the kernel reads $Q$ populations and
writes $Q$, nothing else, so one cell update moves

$$
B_{\text{cell}} = 2\,Q\,b \quad\text{bytes}, \qquad b = 8 \text{ (double)},\ 4 \text{ (single)}.
$$

| Lattice | Q | Double | Single |
|---|---|---|---|
| D2Q9 | 9 | 144 B | 72 B |
| D3Q19 | 19 | 304 B | 152 B |
| D3Q27 | 27 | 432 B | 216 B |

This assumes every population is fetched from memory exactly once. The
neighbours' reads ($\mathbf x - \mathbf c_i$) hit the cache when the
neighbouring rows were just read by other threads: on the GPU, along x
within a warp, and along y and z through the L2 cache, which holds
several planes of a 3-D grid of moderate size.

If the memory bandwidth is $W$ (bytes/s), the best possible speed is

$$
\text{MLUPS}_{\max} = \frac{W}{B_{\text{cell}}} \times 10^{-6}.
$$

This is the "roofline" of the memory-bound kernel. We measure $W$ (§3.3)
and compare the measured MLUPS with this limit (§3.4, §7.1).

### 3.2 Extra bytes on the general path and of features

Every feature that the kernel reads or writes per cell adds to $B_{\text{cell}}$:

| What | Extra bytes per cell update | Source |
|---|---|---|
| general path (boundaries or force) | 1 (own cell id) + the $Q$ neighbour ids, mostly from cache | `StreamCollide`, `flags` |
| interpolated (Bouzidi) body | 4 (`link_row`, an `int` per cell) + 4 Q per cell next to the wall | `link_row_`, `link_q_` |
| each scalar | $2 Q_s b$ ($Q_s$ = 5 in 2D, 7 in 3D) | `ScalarSet` |
| each buoyant scalar | + $2b$ (C read for the force, C written) | `Forcing::at`, `c_out` |
| IBM bodies | $3b$ read (force field) in the kernel, $3b$ written to zero it, plus the IBM kernels (§6.4) | `ibm_forcing()` |
| TRT, MRT, LES | none (more arithmetic only) | `CollisionModel` |
| phase field | a second set of $Q$ populations $h$ (D2Q9 / D3Q19 / D3Q27 too), $\phi$, $p$, $\mathbf u$ (§6.6) | `phase_step.hpp` |

### 3.3 The measured memory bandwidth

`stream.cpp` times two Kokkos kernels, `b(i) = a(i)` and
`b(i) = 1.0001 a(i)`, on 1 GiB arrays of doubles — one read stream and one
write stream, like the LBM kernel. Ten trials after a warm-up;
`bandwidth.py` repeats the copy with CuPy. `results/stream.csv`,
`results/bandwidth_cupy.csv`, `results/gpu_props.txt`:

| Device | Kernel | Median | Min–max (10 trials) |
|---|---|---|---|
| RTX 2000 Ada | Kokkos copy | **183 GB/s** | 168–196 |
| RTX 2000 Ada | Kokkos scale | 188 GB/s | 167–196 |
| RTX 2000 Ada | CuPy copy | 193 GB/s | 172–203 |
| i9-14900, 4 threads on 2 cores | Kokkos copy | **31 GB/s** | 29–32 |
| i9-14900, 4 threads on 2 cores | Kokkos scale | 30 GB/s | 27–31 |

The GPU's nominal bandwidth is 224 GB/s (128-bit bus at 14 Gbit/s per pin);
a copy kernel reaching 80–90 % of the nominal value is normal. The spread
between trials (up to ±10 %) comes from the shared machine and from clock
changes under WSL. We use the Kokkos copy medians, 183 GB/s and 31 GB/s, as
$W$ in the limit above. The CPU figure is for the 4 threads (2 cores with
hyper-threading) of one lock slot, not for the whole i9-14900.

How much a second job on the same GPU matters: in one attempt another job
was using the GPU, and the same copy kernel gave 84 GB/s and the FMA kernel
half its rate. Such runs were discarded; the runs used here started with the
GPU at 30–40 % utilisation from the desktop and no other job of the lock.

The device properties (`gpu_props.txt`): 22 SMs, compute capability 8.9,
**24 MiB of L2 cache**, 16 GiB of memory. The FMA kernel of
`bandwidth.py` (4 independent chains of fused multiply-adds per thread) runs
at **11,020 GFLOP/s in FP32 and 155 GFLOP/s in FP64** (counting an FMA as 2
operations), a ratio of 71:1: the FP64 rate is about 1/64 of FP32, as on the
GeForce and workstation Ada GPUs.

### 3.4 How close the solver gets

§7.1 has the full table and Figure 1. The largest grids, medians of 3 runs:

| Device | Lattice, grid | Precision | MLUPS | Limit $W/B_{\text{cell}}$ | Fraction |
|---|---|---|---|---|---|
| GPU | D2Q9 4096² | single | 2499 | 2546 | **98 %** |
| GPU | D2Q9 4096² | double | 705 | 1273 | 55 % |
| GPU | D3Q19 256³ | single | 1179 | 1206 | **98 %** |
| GPU | D3Q19 256³ | double | 355 | 603 | 59 % |
| GPU | D3Q27 192³ | single | 824 | 849 | **97 %** |
| GPU | D3Q27 192³ | double | 254 | 424 | 60 % |
| CPU, 4 threads / 2 cores | D2Q9 2048² | single | 78 | 428 | 18 % |
| CPU, 4 threads / 2 cores | D2Q9 2048² | double | 85 | 214 | 40 % |
| CPU, 4 threads / 2 cores | D3Q19 128³ | single | 24 | 203 | 12 % |
| CPU, 4 threads / 2 cores | D3Q19 128³ | double | 20 | 101 | 20 % |
| CPU, 4 threads / 2 cores | D3Q27 128³ | single | 13 | 143 | 9 % |
| CPU, 4 threads / 2 cores | D3Q27 128³ | double | 12 | 71 | 16 % |

**On the GPU in single precision, the kernel runs at the copy bandwidth**:
the pull scheme with the read-only cache already moves each population once.
No layout or kernel change can make it much faster; only fewer bytes per
cell can (single precision, or D3Q19 instead of D3Q27). An in-place scheme
(AA pattern, esoteric twist) would halve the memory but move the same bytes
per step.

**In double precision the GPU stays at 55–60 % of the limit**, for every
lattice and size. The same access pattern reaches 98 % in single, so memory
is not what limits it. The likely limit is FP64 arithmetic: at the measured
155 GFLOP/s, the measured rates leave 220, 437 and 610 FP64 operations per
cell for D2Q9, D3Q19 and D3Q27, that is 23–24 per population, which is about
what the equilibrium and the relaxation cost. On this GPU, single precision
is therefore **3.5–3.7× faster** than double, not 2×. On a data-centre GPU
(FP64 at 1/2 of FP32) double would be memory bound too. This is an inference
from the numbers; Nsight Compute (§8.3), not available here, would confirm it.

**The CPU is far from its bandwidth limit** (9–40 %), and single precision
is no faster than double: the CPU kernel is limited by computation, not by
memory, on 2 cores. §7.1 discusses it.

---

## 4. One time step as the code does it

### 4.1 The loop

`Solver::run(steps)` (`KokkosSolver::run()` in `solver_impl.hpp`) is

```cpp
Kokkos::fence();                 // finish anything queued before
const SteadyTimer timer;         // std::chrono::steady_clock
advance_sampled(steps);          // = advance(steps) unless time averaging is on
Kokkos::fence();                 // wait for the last step
finish_run(steps, timer.seconds());   // last_run_seconds, last_mlups, time_step += steps
```

and `advance()` picks the kernel variant (§2.3) once, then `run_steps()`
loops:

```cpp
const ForcingT F = forcing();               // body force + buoyancy, built once per run()
for (int step = 0; step < steps; ++step) {
  if (!ibm_.empty()) ibm_forcing(F);        // IBM: force of the immersed bodies (§6.4)
  stream_collide<General, Scalars>(F, model);   // ONE parallel_for over all cells
  swap_buffers();                           // std::swap of the view handles (and scalars')
  if (!ibm_.empty()) ibm_move();            // IBM: move the markers
}
```

For a flow without IBM bodies a step is **one kernel launch and nothing
else**: no fence, no copy, no allocation inside the loop. Kokkos launches
CUDA kernels asynchronously, so the host queues the steps back to back and
the GPU runs them without gaps; the two fences are per `run()` call, not per
step. The kernel runs in the default CUDA stream (no Kokkos execution-space
instance is passed), so all kernels of a solver run in order.

### 4.2 What `last_mlups` measures

`finish_run()` sets `last_run_seconds` to the time between the two fences and

$$
\texttt{last\_mlups} = \frac{\text{fluid cells} \times \text{steps}}{\text{seconds}} \times 10^{-6},
$$

counting **fluid cells only** (`fluid_cells_`: cells whose id is not a
boundary; porous cells count). Boundary cells are skipped by the kernel
(`is_boundary(own)` returns early) and are not counted, so MLUPS of a grid
with many solid cells is the rate of useful updates. The refined solver
counts a level-L cell $2^L$ times per level-0 step.

### 4.3 `run(n)` against a loop of `run(1)`

Each `run()` call adds: two `Kokkos::fence()` (each waits for the GPU to be
idle), building the `Forcing` struct, the variant dispatch, and, from
Python, the nanobind call with the GIL released and taken back. With `run(n)`
this is paid once per n steps. With `run(1)` in a loop it is paid every
step, and, worse, the GPU idles while the host returns to Python and
launches the next step, because the fence emptied the queue.

The time per step of `run(1)` × n is therefore about
$t_{\text{kernel}} + t_{\text{call}}$, against $t_{\text{kernel}}$ for
`run(n)`. §7.3 measures the difference: about **35 µs per call** on the GPU,
4–5 times the step itself on a 64² or 256² grid, 4–9 % on 1024² and 2048².

To follow a signal every step without leaving the loop, use
`run_probes(steps, cells, every)` (§5.3): it records on the device inside one
`run()` and copies once at the end.

---

## 5. Getting data out: copies, zero-copy views, probes, VTK

```{image} pictures/gpu_transfers.png
:alt: Bars of the time that eight ways of getting data out of a GPU run take, in time steps: from 0.003 steps for a view of the populations to 150 steps for a VTK file
:width: 100%
:target: _images/gpu_transfers.png
```

*The measured times of §7.3 for the D2Q9 case, as bars. Click the picture to enlarge it.*

### 5.1 Getters that copy to the host

| Python | C++ | What it does (`solver_results.hpp`) | Bytes to the host |
|---|---|---|---|
| `density()` | `density()` | allocates a device `ScalarView` (zero-filled by Kokkos), runs `compute_moments`, `deep_copy` into a new `std::vector` | 8 per cell |
| `velocity()` | `velocity()` | the same with a `VectorView` of `dim` components | 8 dim per cell |
| `scalar(s)` | `scalar(s)` | the same with `compute_scalar` | 8 per cell |
| `populations(field)` | `populations(field)` | allocates a `double` `LayoutRight` copy, `copy_populations` kernel (converts layout and type), fence, `deep_copy` | 8 Q per cell |
| `mass()` | `total_mass()` | `parallel_reduce` over the populations, one `double` back | 8 |
| `probe(cells)` | `probe(cells)` | copies the cell list to the device, one small kernel, copies $n(1 + \text{dim} + n_s)$ doubles back | tiny |

All are synchronous: `Kokkos::deep_copy` to host memory waits for the
kernels before it. On the GPU the copy goes over PCIe into pageable host
memory (the `std::vector`); nanobind then hands that vector to NumPy
without a further copy (`to_numpy()` in `python/src/bindings.cpp`). On the
CPU the "device" view is host memory, and the `deep_copy` is a second pass
over the data.

Each call allocates its device buffer anew and lets it go at the end, so a
call costs: an allocation (`cudaMalloc` on the GPU), a zero-fill kernel
(Kokkos initialises new views), the moments kernel, the copy, and the
zero-fill of the `std::vector`. §7.3 measures it on the GPU (D2Q9 2048²,
single precision, step 1.7 ms): `velocity()` costs 36 ms, **21 steps**;
`density()` 20 ms; `populations()` 145 ms, 86 steps.

### 5.2 Zero-copy views (DLPack)

`device_array(name, field)` (C++ `device_populations()`, `device_density()`,
`device_velocity()`, `device_scalar()`) returns the memory where the solver
keeps it, wrapped as a DLPack capsule with `__dlpack__` and
`__dlpack_device__` (`wrap()` in `bindings.cpp`, `nb::ndarray<nb::array_api>`).
`cupy.from_dlpack`, `torch.from_dlpack` and, for a CPU solver,
`numpy.from_dlpack` take it without a copy. There is no
`__cuda_array_interface__`; DLPack is the only exchange protocol.

| Name | Shape | dtype | What happens on the call |
|---|---|---|---|
| `"populations"` | (nx, ny, nz, Q), 2D: (nx, ny, Q) | the solver's (`float32` in single) | nothing: a view of `f_` with the backend's strides (x fastest on the GPU) |
| `"density"`, `"velocity"`, `"scalar"` | as `density()` etc. | `float64`, C order | the moments kernel into a buffer the solver keeps (`out_rho_`, `out_u_`, `out_c_`; allocated on the first call), then a fence |

- The population view is valid until the next `run()` or `set_*()` call,
  because `swap_buffers()` swaps `f_` and `f_next_` every step: after an odd
  number of steps the old view shows the *other* buffer. Ask for a new view
  after every run.
- The density / velocity / scalar buffers are overwritten by the next call
  for the same quantity.
- Writing through a population view changes the state. CuPy and PyTorch
  work on their own CUDA stream; synchronise before `run()`.
- The arrays keep the solver alive; `lattiflow.finalize()` frees them.

`device_array("velocity")` saves the allocation, the zero-fill and the PCIe
copy of `velocity()`; it still runs the moments kernel. §7.3 measures 3.4 ms
for it, 2 steps, against 36 ms for `velocity()`; the population view costs
5 µs (no kernel at all).

### 5.3 Probes

`probe(cells)` and `run_probes(steps, cells, every)` evaluate `cell_moments()`
— the same function `density()` and `velocity()` use, so the values are
identical — at a list of cells, on the device (`probe_cells()` in
`fields.hpp`). `run_probes` writes sample k into a device buffer
`(samples, cells, values)` inside the time loop (one extra small kernel
every `every` steps, no fence), and copies the whole series once at the end.
This is the cheap way to record a time signal: one `probe()` call costs
0.26 ms on the GPU (§7.3), a sixth of a 2048² step, whatever the grid size.

### 5.4 VTK output

`write_vtk()` / `VtkSeries::write()` (`src/vtk.cpp`) calls `density()`,
`velocity()` (and `scalar()`, `geometry()` as asked) — the host copies of
§5.1 — then reorders every array on the host into VTK's x-fastest order in a
serial loop, converts to float32 (default) or float64, and writes binary
appended data to a temporary file that is renamed at the end. All of this
runs on one CPU core after the GPU copy. §7.3 measures 252 ms, **150 steps**,
for density and velocity of a 2048² grid (150 ms, 84 steps, for 128³). Write
VTK every few hundred or thousand steps, not every step.

---

## 6. Features: extra kernels and extra bytes

This section lists, from the source, what each feature adds to a step; §7.4
measures the cost and `counts.py` counts the kernels with the Kokkos Tools
library of §8.1 (GPU, D2Q9 1024², kernels per step = (launches in 20 steps −
launches in 10 steps) / 10, so the set-up drops out). `results/kernels_per_step.csv`:

| Case (`features.py` key) | Kernels / step | Which | Fences / step | Deep copies / step |
|---|---|---|---|---|
| plain, body force, walls + force | 1 | `stream_collide` | 0 | 0 |
| 1 scalar, 1 buoyant scalar | 1 | `stream_collide` | 0 | 0 |
| LES, MRT | 1 | `stream_collide` | 0 | 0 |
| body, interpolated | 1 | `stream_collide` | 0 | 0 |
| body, IBM static or moving | **11** | `ibm_moments`, 4 × `ibm_interpolate`, 4 × `ibm_spread`, `stream_collide`, `ibm_move` | **24** | **6** |
| refined, 1 level | 1 | `block_stream_collide` | 0 | 0 |
| refined, + level-1 box | 9 | 3 × (`halo_fill`, `block_stream_collide`, `store_moments`) | 0 | 0 |
| phase field (`scheme="lattice"`) | 2 | `phase_sum`, `phase_stream_collide` | 0 | 0 |

The fences counted here are the ones the code asks for (named fences inside
`deep_copy`, allocation and `fence()` calls), not the fences the tool itself
adds after each kernel.

### 6.1 Body force, walls, porous zones

A nonzero body force, any boundary cell or a porous zone switch the kernel
to `General = true` (§2.3): it then reads the cell's own id, the ids of the
upstream neighbours, the boundary table entry and the force; still one kernel
per step. Boundary cells return at once and do no work. A porous zone also needs
`Sources = true` and two small kernels before the step, for the cells at its surface only: `lattiflow::porous_sides`
stores density, momentum and drag of each of them, and `lattiflow::porous_jump` computes from these what the
surface changes ([time step](algorithms/time_step.md)). What this costs is in §7.4.

### 6.2 Scalars and buoyancy

Each lattice scalar (at most 4 scalars, `kMaxScalars`) is updated **inside the flow kernel**
(`ScalarSet::update()`, `scalar.hpp`), right after the flow of the same cell,
with the mass flux $\rho\mathbf u$ still in registers. It has its own two
buffers of $Q_s$ populations (D2Q5 / D3Q7), swapped with the flow's. A
buoyant scalar also stores its value $C$ per cell (`c_out`), which the next
step's force reads. No extra kernel launch.

A **finite-volume scalar** (`scheme="fv"`, `"weno5"`) moves once per window of $m \le 16$ flow
steps ([algorithm](algorithms/weno_scalar.md#time-one-runge-kutta-step-per-window-of-flow-steps)).
In a box with walls the kernels are:

| Kernel | Runs | Does |
|---|---|---|
| `stream_collide_flux` | every flow step | the flow step, and the mass through the faces of each cell, added to the sum of the window |
| `fv_links_near` | every flow step | the same sum in the cells beside a boundary cell, from a list |
| `fv_start`, `fv_midpoint`, `fv_exchange` | once per window | density and length of the window; buoyancy at its middle; density at its end |
| `weno_stage` or `muscl_stage` | per stage (3 or 2) | the short form of the stage |
| `weno_stage_near`, `muscl_stage_near` | per stage | the full form in the cells beside boundaries, from a list |

Two things decide the time of these kernels on a GPU:

- **Populations read twice.** The mass flux is a sum of the populations that the flow step streams.
  A kernel of its own reads all of them from the memory of the card a second time. Inside the flow
  kernel, the three faces of a D3Q19 cell need 42 populations: 12 that the cell pulls in any case,
  and 30 that its neighbours pull in the same kernel, which can come from the cache.
- **Arrays indexed at run time.** Registers have no address. An array of a thread that is indexed
  with a value known only while the kernel runs is therefore likely to be placed in *local memory*, which is
  a part of the memory of the card, not of the chip
  ([CUDA C++ Programming Guide, "Local Memory"](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/)).
  The full form of a stage finds neighbours, walls and ghost values in loops over axis, side and
  distance. Compiled for an A30 it keeps 464 bytes per thread there, with 227 load and 125
  store instructions in the code; the short form, with a constant in place of every index, keeps
  none. `cuobjdump -res-usage` prints this number for each kernel of an object file, as `STACK`.

### 6.3 Collision models: TRT, MRT, LES

`collision="trt"`, `"mrt"` or `smagorinsky > 0` replace `BgkOnly` by
`CollisionModel` (`collision.hpp`): more arithmetic per cell (the MRT
moment transform, the LES strain rate from the non-equilibrium populations),
no extra memory traffic, no extra kernel. On a GPU all of them collide the two populations of
opposite directions together, with far fewer operations than one direction after the
other ([collision](algorithms/collision.md#two-opposite-directions-at-a-time-collide_pairs)).

### 6.4 Immersed boundary (IBM) bodies

`ibm_forcing()` and `ibm_move()` (`solver_bodies.hpp`) run around the flow
kernel every step:

1. copy the body states to the device (`deep_copy` from a host mirror);
2. **zero three full-grid force fields** `ib_field_` (3 × cells × `Real`,
   also in 2D) and the marker forces;
3. per body, the moments without the IBM force in a box around the body
   (`ibm_moments`);
4. `kIbmIterations` = 4 iterations of `ibm_interpolate` + `ibm_spread` over
   the markers (multi-direct forcing);
5. the flow kernel, which adds the force field to every cell
   (`Forcing::at`, `F.ibm`);
6. `ibm_move`: a `deep_copy` of the marker positions and a kernel that moves
   them; spring-mounted bodies add a `parallel_reduce` of the force and a
   host update.

The host-to-device copies in steps 1 and 6 go through `Kokkos::deep_copy`
without an execution-space argument, which **fences**: the host waits for
the GPU twice per step, so the launch overhead of the many small marker
kernels is not hidden. The memory added (`ib_field_` 3 values and
`ib_mom_` 4 values per cell, in `Real`) is not counted by `memory_bytes()`.

### 6.5 Refinement (RefinedSolver)

The refined solver (`refined_impl.hpp`) stores each level as blocks of
16² / 16³ cells (default `block_size`) with a halo. One level-0 step is
`step_level(0)`, recursively: fill the halo cells that face another level
(`halo_fill`), stream and collide every block of the level
(`block_stream_collide`, the same `flow_cell()` as the regular solver),
swap, store the moments needed by the neighbouring levels (`store_moments`),
then two steps of the next finer level. With one level only the block kernel
runs (one launch per step, like the regular solver); each extra level adds
`halo_fill` and `store_moments` and twice the steps of the level above. The
block layout also reads the neighbours across block faces from other blocks,
and the halo cells are extra memory. On a GPU the rows of a block also have a few unused places, which
makes the step faster ([blocks](algorithms/refined_blocks.md)).

### 6.6 Phase field

`run_phase_steps()` (`solver_advance.hpp`, kernels in `phase_step.hpp`) runs two
kernels per step: `phase_sum` ($\phi = \sum_i h_i$ after streaming, stored per
cell) and `phase_stream_collide` (both distributions $g$ and $h$, the
interface force from $\nabla\phi$ and $\nabla^2\phi$, the collisions). It
moves twice the populations of a plain flow plus $\phi$, $p$ and $\mathbf u$
per cell (`phase_bytes()`), and reads $\phi$ of the neighbours for the
gradients.

With `scheme="weno5"` the kernel `phase_move` takes the place of `phase_sum`, and there are no $h$: 26 values per
cell instead of 41 in 2D, and 47 instead of 81 in 3D (D3Q19). On an RTX 2000 Ada (1024² and 128³ cells, TRT) a
step takes 0.77 ms instead of 1.01 ms in 2D and 2.96 ms instead of 3.80 ms in 3D in single precision. In double
precision, where this GPU is short of arithmetic and not of memory speed, it takes 14.4 ms instead of 8.4 ms, and 41.4 ms
instead of 29.8 ms.

If there are walls, the small kernel `wall_phase` runs between the two. With it a step took 2 % longer in 2D and
6 % longer in 3D (2048 × 1024 and 192³ cells between two walls, double precision, A30).

---

## 7. Validation

All numbers below are from the scripts in `docs/gpu/`, run on the machine of
the header with `bash docs/gpu/run_checks.sh`. The machine is shared with
other jobs (runs go through a lock, but the desktop and WSL are live), so the
numbers are **indicative**: repeat them on your own machine before you quote
them. Times are medians of 3 runs (5 for the getters), with min–max.

All step timings use Python's monotonic clock (`time.perf_counter()`)
around `run()`, not the solver's `last_run_seconds`: on this machine
`last_run_seconds` came back **negative** in 2–3 of the 144 timed runs of
every `bench.py` run (8 times in five runs, from −0.09 s to −0.56 s), which
made `last_mlups` read 0 (fixed since, §12, issue 1). The solver's own `last_mlups`, where
positive, agrees with the Python clock to 0.2 % (`mlups_solver` in the CSV).

### 7.1 MLUPS against the bandwidth limit (`bench.py`)

Periodic box at uniform flow (the plain kernel path), BGK, $\tau = 0.6$.
Each timing is one `run(n)` call of about 1 s on the GPU and 0.5 s on the
CPU; MLUPS counts every cell. GB/s is MLUPS × $B_{\text{cell}}$, the traffic
the kernel must cause; it exceeds the copy bandwidth only when the grid fits
in the 24 MiB L2 cache. `results/bench_gpu.csv`, `results/bench_cpu.csv`:

| Lattice | Grid | f memory, single / double | GPU single | GPU double | CPU single | CPU double |
|---|---|---|---|---|---|---|
| D2Q9 | 256² | 4.6 / 9.1 MiB | 4803 (L2) | 661 | 79 | 84 |
| D2Q9 | 512² | 18 / 36 MiB | 10160 (L2) | 693 | 87 | 85 |
| D2Q9 | 1024² | 73 / 145 MiB | 2502 | 702 | 85 | 85 |
| D2Q9 | 2048² | 292 / 580 MiB | 2505 | 705 | 78 | 85 |
| D2Q9 | 4096² | 1.2 / 2.3 GiB | 2499 | 705 | | |
| D3Q19 | 32³ | 4.8 / 9.5 MiB | 3562 (L2) | 330 | 25 | 21 |
| D3Q19 | 64³ | 38 / 76 MiB | 1195 | 348 | 23 | 20 |
| D3Q19 | 128³ | 306 / 610 MiB | 1185 | 355 | 24 | 20 |
| D3Q19 | 192³ | 1.0 / 2.0 GiB | 1180 | 354 | | |
| D3Q19 | 256³ | 2.4 / 4.8 GiB | 1179 | 355 | | |
| D3Q27 | 32³ | 6.8 / 13.5 MiB | 3191 (L2) | 240 | 13 | 12 |
| D3Q27 | 64³ | 54 / 108 MiB | 831 | 248 | 12 | 11 |
| D3Q27 | 128³ | 434 / 866 MiB | 829 | 254 | 13 | 12 |
| D3Q27 | 192³ | 1.4 / 2.9 GiB | 824 | 254 | | |

MLUPS, medians of 3; the min–max spread is under 2 % for the GPU grids
above the L2 size and up to 15 % on the CPU (in the CSV files). CPU: 4
OpenMP threads on the 2 cores of one lock slot.

![Figure 1](gpu/roofline.png)

**Figure 1.** (a) GPU and (b) CPU MLUPS of the largest grids against the
bytes per cell update; the line is the copy-bandwidth limit $W/B_{\text{cell}}$
of §3.3 (183 GB/s and 31 GB/s). Filled: single, open: double precision.
(c) The fraction of the limit reached, against the number of cells; above
1 the grid fits in the cache. `plot_roofline.py`.

What the numbers say:

- **GPU, single precision: at the bandwidth limit** (97–98 %) from about
  10⁶ cells up, for all three lattices. Below the L2 size (grids up to about
  20 MiB) the data stay in the cache and the rate is 2–4 times higher than
  the DRAM limit; such grids say nothing about large runs.
- **GPU, double precision: 55–60 % of the limit**, flat in the grid size,
  probably FP64 bound (§3.4). Single is 3.5–3.7 times faster.
- **The GPU rates are flat from 10⁶ to 2·10⁷ cells**: no launch-overhead
  regime at these sizes; the time per step at 1024² single is 0.42 ms,
  far above the 9 µs that a whole step of a 64² grid takes (§7.3).
- **CPU: compute bound.** 85 MLUPS in D2Q9 is 40 % of the limit in double and
  18 % in single; D3Q19 (20–24 MLUPS) and D3Q27 (12–13) reach only 9–20 %,
  and the 3D rates fall faster than $1/Q$ (D2Q9 → D3Q19 is 2.1 times the
  bytes but 3.3–4.3 times slower). Single is no faster than double. Two cores
  cannot saturate the memory bus with this kernel; with all 24 cores of the
  i9-14900 (32 threads) the [performance page](resources/performance-details.md) quotes 171 MLUPS for D2Q9 in double. Why the
  CPU kernel is slow (vectorisation, the AoS layout and the `int` index
  arithmetic are candidates) was not investigated here.
- Two of 84 GPU timings and one of 60 CPU timings in this run had a
  negative `last_run_seconds` (`zero_readings` in the CSV; fixed since, §12, issue 1);
  the MLUPS above do not use it.

### 7.2 CPU against GPU (`agreement.py`)

D2Q9 channel 256 × 96, walls at y = 0 and 95, body force, an interpolated
cylinder of radius 10 off the centre line, $\tau = 0.56$; the flow becomes
unsteady. The same case runs on the CPU (`OpenMP`) and the GPU (`Cuda`) in
one process. `results/agreement.csv`:

| Steps | Precision | max \|u\| | CPU − GPU, u | CPU − GPU, f | Bit-identical | Error against GPU double |
|---|---|---|---|---|---|---|
| 100 | double | 0.064 | 0 | 0 | yes | 0 |
| 100 | single | 0.064 | 0 | 0 | yes | 1.0e-6 |
| 1000 | double | 0.051 | 0 | 0 | yes | 0 |
| 1000 | single | 0.051 | 0 | 0 | yes | 6.7e-6 |
| 10000 | double | 0.046 | 0 | 0 | yes | 0 |
| 10000 | single | 0.046 | 0 | 0 | yes | 4.1e-5 |

**The CPU and the GPU give bit-identical populations**, in both precisions,
after 10,000 steps of an unsteady flow with walls, a curved body and a force.
This was not expected: a compiler may fuse `a*b + c` into one FMA on one
device and not the other, and the last bits then differ. Here both compilers
evidently produce the same operations in the same order. It is a property of
this build (nvcc 12.4 and GCC 13.3, `-march=native` on the host), not a
guarantee: another compiler, other flags or another CPU may break it, and the
difference would then grow with the flow's own sensitivity. Sums over cells
(`mass()`) are not bit-identical either way: their order differs.

The single-precision error against double grows with time (GPU,
`results/agreement_growth.csv`):

| Steps | 10 | 100 | 1000 | 3000 | 10,000 | 30,000 |
|---|---|---|---|---|---|---|
| max \|u_single − u_double\| | 2.4e-7 | 1.0e-6 | 6.7e-6 | 1.7e-5 | 4.1e-5 | 6.4e-5 |
| relative to max \|u\| | 4.8e-6 | 1.6e-5 | 1.3e-4 | 3.5e-4 | 9.0e-4 | 1.5e-3 |

It starts at float round-off (about $10^{-7}$ of $f \approx w_i$) and grows
about as $N^{0.8}$ between 100 and 10,000 steps, to 0.15 % of the velocity
after 30,000 steps, as the round-off is carried by the
unsteady wake. Whether that matters depends on the quantity; check it
against a double run for your case.

### 7.3 Getting data out, and many small `run()` calls (`transfers.py`)

Single precision, periodic, uniform flow. Times are the median of 5 calls
(after one warm-up call), with CuPy synchronising after the device-array
calls; "steps" is the time in units of one step. GPU,
`results/transfers_gpu.csv`:

| Operation | D2Q9 2048², ms | steps | D3Q19 128³, ms | steps |
|---|---|---|---|---|
| one step (from `run(200)`) | 1.68 | 1 | 1.78 | 1 |
| `velocity()` | 35.8 | 21 | 28.1 | 16 |
| `density()` | 19.9 | 12 | 7.5 | 4.2 |
| `populations()` | 145 | 86 | 158 | 89 |
| `probe()`, 1 cell | 0.26 | 0.16 | 0.28 | 0.16 |
| `device_array("velocity")` | 3.4 | 2.0 | 3.3 | 1.9 |
| `device_array("velocity")` + CuPy `.get()` | 17.0 | 10 | 14.1 | 7.9 |
| `device_array("populations")` | 0.005 | 0.003 | 0.005 | 0.003 |
| `write_vtk(density, velocity)` | 252 | 150 | 150 | 84 |

- `device_array("velocity")` runs only the moments kernel, yet takes 2 steps.
  It reads $Q$ floats per cell and writes `dim` doubles: 218 MB for D2Q9
  2048², 1.2 ms at 183 GB/s. It takes 3.4 ms, nearly 3 times more: the
  strided output writes of §12, issue 3.
- `.get()` of the device velocity takes 17.0 − 3.4 = 13.6 ms for 67 MB, about
  5 GB/s: a copy into pageable host memory over PCIe. `velocity()` takes
  twice that again (36 ms), for the allocations and zero-fills of §12, issue 2.
- A VTK file costs as much as 84–150 steps.

On the CPU (`results/transfers_cpu.csv`, 4 threads on 2 cores) a step takes
52 ms (2048²) and 96 ms (128³), so the getters cost under one step
(`velocity()` 51 and 60 ms); `populations()` 2–3.4 steps, `write_vtk` 2–5
steps.

**`run(n)` against `run(1)` × n** (GPU, D2Q9, single;
`results/loop_gpu.csv`), µs per step:

| Grid | `run(n)` | `run(1)` × n | Ratio |
|---|---|---|---|
| 64² | 8.8 | 40.7 | 4.7 |
| 256² | 11.0 | 46.1 | 4.2 |
| 1024² | 421 | 459 | 1.09 |
| 2048² | 1686 | 1759 | 1.04 |

A `run()` call from Python costs about 32–38 µs on top of the step (two
fences, the dispatch, the Python call; 73 µs at 2048²). Note also that a
64² step inside `run(n)` costs 8.8 µs for 4096 cells, about 470 MLUPS: tiny
grids are launch bound even without the Python call. On the CPU a call costs
about 12 µs (64²: 52 against 64 µs) and nothing measurable on larger grids.

### 7.4 What each feature costs (`features.py`)

Time per step of each feature against the plain step, single precision,
GPU D2Q9 1024² and D3Q19 128³ (CPU: 512² and 64³), $\tau = 0.6$. The GPU
is the RTX 2000 Ada; the CPU columns are from four threads of an AMD EPYC
7H12 (0.4.0.dev0, 2026-12-25).
`results/features_gpu.csv`, `results/features_cpu.csv`:

| Case | GPU 2D | GPU 3D | CPU 2D | CPU 3D |
|---|---|---|---|---|
| plain (ms per step) | 0.415 ms | 1.76 ms | 1.96 ms | 3.43 ms |
| body force | 1.01 | 1.00 | 1.27 | 1.49 |
| walls + force | 1.01 | 0.99 | 1.29 | 1.52 |
| 1 scalar | 1.56 | 1.37 | 2.04 | 1.97 |
| 2 scalars | 2.13 | 1.73 | 2.54 | 2.50 |
| 1 buoyant scalar | 1.67 | 1.42 | 2.17 | 1.99 |
| LES (BGK + Smagorinsky 0.15) | 1.00 | 0.99 | 2.69 | 2.31 |
| TRT | 1.00 | 0.99 | 1.47 | 1.65 |
| MRT | 1.00 | 0.99 | 2.36 | 2.91 |
| body, interpolated bounce-back | 1.07 | 1.02 | 1.05 | 0.99 |
| body, IBM static | 2.40 | 1.68 | 1.51 | 2.02 |
| body, IBM moving | 2.45 | 1.66 | 1.51 | 2.02 |
| refined, 1 level | 1.60 | 1.91 | 1.45 | 1.73 |
| refined, + level-1 box | 2.24 | 2.68 | 0.84 | 4.42 |
| phase field | 2.93 | 2.69 | 5.87 | 7.44 |

- **On the GPU in single precision, everything that only adds arithmetic is
  free**: force, walls, LES, TRT and MRT cost nothing measurable, because the
  kernel waits for memory anyway. In double, where the GPU is arithmetic
  bound, they cost more. On an NVIDIA A30 (D3Q19, 128³, 2026-12-25), walls cost
  less than 2 % of the speed with BGK, TRT and MRT, and 30 % with HRR; an eddy
  viscosity with a rotation and a force field costs 13 to 15 %. With 0.3.2 the
  walls cost 20 to 52 % and the eddy viscosity 53 to 58 %
  ([`results/boundaries_a30.csv`](gpu/results/boundaries_a30.csv)).
- **Extra bytes cost in proportion**: a scalar adds $2 Q_s b$ bytes, 40 / 72 =
  0.56 of the D2Q9 traffic and 2 · 7 / 38 = 0.37 of D3Q19's; the measured
  extra time is 0.56 and 0.37.
- **A porous zone** makes the kernel longer for every cell (§2.3) and adds two kernels for its surface (§6.1).
  In double precision a step takes 2.0 to 2.6 times as long as in a periodic box without a zone on an RTX 2000 Ada, and
  1.2 to 1.9 times on an NVIDIA A100 (160³ cells; the zone is a quarter of the box, a ball or the whole box). With a
  quarter of the box, 2.5 % of the cells lie at the surface; on the RTX 2000 Ada its two kernels take 11 % of the step
  in double and 38 % in single precision.
- **IBM costs 1.4 steps extra in 2D** (0.58 ms per step for one disc): 10
  small kernels, 6 deep copies and 24 fences per step (§6.4); with a fence
  the GPU idles while the host launches the next kernel.
- **Refinement with one level costs 1.6–1.9×** on the GPU although it is one
  kernel: the block layout with halos is slower than the regular grid.
- **The phase field costs 2.7–2.9×**: two kernels and twice the populations.
- **On the CPU every extra operation shows**, because it is compute bound
  (§7.1): a force costs 1.3–1.5×, a scalar 2.0×, TRT 1.5–1.7×, LES and MRT
  2.3–2.9×, the phase field 6–7×. Boundary cells cost almost nothing, because only the cells
  beside them run the rules for boundaries
  ([time step](algorithms/time_step.md#step_cells-a-short-form-for-most-cells)).
- **On the CPU a grid with a refinement box is computed by rows of 16 cells**
  ([refined step](algorithms/refined_step.md#rows-on-a-cpu)). In 2D it takes
  0.84 of the time of the plain step, for 1.4 times as many cell updates. In
  3D, where the memory sets the speed, it takes 4.4 times as long, for 2.9
  times as many updates.

---

## 8. Profiling recipes

### 8.1 Counting kernels, fences and copies: `kp_count`

Kokkos calls a profiling library at every kernel launch, fence, deep copy and
allocation if one is named in `KOKKOS_TOOLS_LIBS` (Kokkos was built with
`Kokkos_ENABLE_LIBDL`, the default). `docs/gpu/kp_count.cpp` is a 140-line
library of that kind: it counts and times every event by name and prints a
table at the end. It needs no Kokkos headers and builds with
`bash docs/gpu/build_cpp.sh` into `build/gpu-checks/libkp_count.so`.

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
export PYTHONPATH=$PWD/build/release/python
KOKKOS_TOOLS_LIBS=$PWD/build/gpu-checks/libkp_count.so \
  python docs/gpu/features.py --device gpu --case body_ibm_moving --count 10
```

The library asks Kokkos for `requires_global_fencing`, so the kernel times
are device times (Kokkos fences after each kernel when a tool is loaded;
these "tool fences" are counted apart). That also means **a run with the
tool loaded is slower than without**; use it for counts and the split of the
time, not for MLUPS. Real output (D2Q9 1024², one moving IBM disc, 10 steps
plus the set-up; `results/kp/body_ibm_moving_10.txt`, abridged):

```
# kernels: launches, time, name
         1      0.129334 s  Kokkos::View::initialization [lattiflow::boundaries]
         3      0.000138 s  Kokkos::View::initialization [lattiflow::ibm_field] via memset
         2      0.003286 s  lattiflow::fill_uniform
        40      0.002992 s  lattiflow::ibm_interpolate
        10      0.001560 s  lattiflow::ibm_moments
        10      0.000946 s  lattiflow::ibm_move
        40      0.002921 s  lattiflow::ibm_spread
        10      0.004896 s  lattiflow::stream_collide
# fences: count, time, name
        50      0.000746 s  Kokkos::deep_copy: copy between contiguous views, post deep copy fence
        50      0.000082 s  Kokkos::deep_copy: copy between contiguous views, pre view equality check
        80      0.001370 s  Kokkos::deep_copy: scalar copy, post copy fence
        80      0.000046 s  Kokkos::deep_copy: scalar copy, pre copy fence
        15      0.004154 s  SharedAllocationRecord<Kokkos::CudaSpace, void>::SharedAllocationRecord(): fence after copying header from HostSpace
# tool fences (not counted above): 520
# deep copies: count, time, bytes, destination <- source
        10      0.000451 s          139200 B  Cuda <- Cuda
        55      0.003816 s       126020944 B  Cuda <- Host
# allocations: count, -, bytes, space:label
         1      0.000000 s        37748736 B  Cuda:lattiflow::f
         1      0.000000 s        37748736 B  Cuda:lattiflow::f_next
         3      0.000000 s        12582912 B  Cuda:lattiflow::ibm_field
         1      0.000000 s        16777216 B  Cuda:lattiflow::ibm_moments
```

Read it as: per step, one `stream_collide`, one `ibm_moments`, 4 + 4
interpolate / spread and one `ibm_move`; 8 scalar fills (`deep_copy(view, 0)`
of the three 4 MiB force fields and the marker arrays) and 5 view copies,
each fenced; the three `ibm_field` arrays and `ibm_moments` (28 MiB in all,
for 72 MiB of populations) do not appear in `memory_bytes()`. `counts.py`
turns two such reports (10 and 20 steps) into the per-step numbers of §6.

### 8.2 The official Kokkos Tools

The Kokkos Tools repository (github.com/kokkos/kokkos-tools) has the
standard libraries: `kp_kernel_timer` (time per kernel), `kp_memory_events`,
`kp_space_time_stack`, and `kp_nvtx_connector`, which names the NVTX ranges
in Nsight after the Kokkos kernel names. They are **not installed here and
these commands were not run**:

```bash
git clone https://github.com/kokkos/kokkos-tools && cd kokkos-tools
cmake -B build -DCMAKE_INSTALL_PREFIX=$HOME/kokkos-tools && cmake --build build -j 8 && cmake --install build
KOKKOS_TOOLS_LIBS=$HOME/kokkos-tools/lib/libkp_kernel_timer.so python my_case.py
$HOME/kokkos-tools/bin/kp_reader *.dat        # table of kernel times
```

### 8.3 Nsight Systems and Nsight Compute in WSL

Both work for CUDA programs in WSL 2 with a recent Windows driver
(the CUDA on WSL user guide lists the limits). They are **not installed on
this machine and these commands were not run**. Install them from the CUDA
toolkit or NVIDIA's download page (`nsys`, `ncu` on the PATH), then:

```bash
# timeline: kernel launches, gaps, copies, with Kokkos kernel names as NVTX ranges
KOKKOS_TOOLS_LIBS=$HOME/kokkos-tools/lib/libkp_nvtx_connector.so \
  nsys profile -t cuda,nvtx -o lbm python my_case.py
nsys stats lbm.nsys-rep             # or open lbm.nsys-rep in the Nsight Systems GUI

# one kernel in detail: achieved DRAM bandwidth, occupancy, registers
ncu -k regex:StreamCollide -c 3 --set full -o lbm python my_case.py
```

In the `ncu` report, the memory section's "DRAM throughput" of the
`StreamCollide` kernel should be close to the copy bandwidth of §3.3 when the
kernel is memory bound; on Windows hosts, `ncu` needs the GPU performance
counters enabled for non-admin users (NVIDIA Control Panel, "Developer").

---

## 9. Parameters and tuning knobs

### 9.1 What exists

| Knob | Where | Effect |
|---|---|---|
| `device="gpu"`, `"cpu"`, `"auto"` | `Solver(...)`, `Config::device` | backend (§2.1) |
| `precision="single"` | `Solver(...)`, `Config::precision` | half the bytes: 3.5–3.7× faster on this GPU, no gain on the CPU (§7.1) |
| `lattice` | `Solver(...)` | D3Q19 moves 30 % fewer bytes than D3Q27 |
| `collision`, `smagorinsky` | `Solver(...)` | free on the GPU in single precision; TRT / MRT cost 3–5× on the CPU (§7.4) |
| CPU threads | `lattiflow.initialize(num_threads=)`, `LATTIFLOW_NUM_THREADS`, `OMP_NUM_THREADS`, `--kokkos-num-threads` | OpenMP threads; default of the Python package: one per processor core |
| thread binding | `OMP_PROC_BIND`, `OMP_PLACES` | the Python package sets `spread` / `cores` unless set |
| GPU number | `lattiflow.initialize(device_id=)`, `--kokkos-device-id` | which GPU |
| `KOKKOS_ARCH` | `scripts/setup_wsl_env.sh` | the GPU architecture Kokkos compiles for; read from the GPU if not set (ADA89 here) |
| `LATTIFLOW_NATIVE_CPU` | CMake option, ON | `-march=native` for host code (GCC) |
| `block_size` 16 / 32 / 64 | `RefinedSolver(...)` | block edge of the refined solver |

### 9.2 What does not exist

There is **no** knob for: the CUDA block (team) size or tiling (the flow
kernel is a flat `RangePolicy` and Kokkos picks the block size); in-place
streaming (AA pattern, esoteric twist); CUDA streams or Kokkos execution-space
instances (everything runs in the default stream); overlap of copies with
kernels; pinned host buffers; the f layout (fixed per backend, §2.2).
Kokkos' own `--kokkos-tune-internals` option, which lets a tuning tool choose
some launch parameters, was not tried.

---

## 10. Usage: Python and C++

### 10.1 Python

```python
import lattiflow as lf, numpy as np

lf.initialize(num_threads=4)                   # CPU threads (optional); before the first Solver
sim = lf.Solver((1024, 1024), lattice="D2Q9", tau=0.6,
                device="gpu")
sim.set_uniform(1.0, u=(0.05, 0.0))

sim.run(10_000)                                # one call, many steps
print(sim.backend, sim.mlups, sim.memory_bytes / 2**20, "MiB")

rec = sim.run_probes(10_000, [(512, 512)], every=10)   # a time signal, one copy at the end
u = sim.velocity()                             # host copy (NumPy), (dim, nx, ny)

import cupy as cp                              # zero copy on the GPU
f = cp.from_dlpack(sim.device_array("populations"))   # valid until the next run()
uc = cp.from_dlpack(sim.device_array("velocity"))     # recomputed on the device
```

### 10.2 C++

```cpp
#include <lattiflow/lattiflow.hpp>

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);     // --kokkos-num-threads=4 etc.
  lattiflow::Config cfg;
  cfg.nx = 1024; cfg.ny = 1024;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.device = lattiflow::Device::GPU;
  auto sim = lattiflow::make_solver(cfg);
  sim->run(10000);
  std::printf("%s %.0f MLUPS\n", sim->backend().c_str(), sim->last_mlups());
  lattiflow::DeviceArray f = sim->device_populations();   // device pointer + shape + strides
}
```

---

## 11. Pitfalls and debugging

1. **`run(1)` in a Python loop.** Each call fences twice and leaves the GPU
   idle while Python runs; on small grids that is most of the time (§7.3).
   Use `run(n)` and `run_probes`.
2. **`velocity()` every step.** A getter allocates, zero-fills, computes and
   copies the whole field over PCIe (§5.1, §7.3). Use `device_array()` and
   compute on the GPU, or probes.
3. **Double precision on a GeForce / workstation GPU.** FP64 runs at 1/64 of
   FP32 here; the plain step reaches 55–60 % of the bandwidth limit in
   double, so single is 3.5–3.7 times faster (§7.1). Check that single is
   accurate enough for your case (§7.2, lbm-guide §8.2).
4. **Small grids.** Below about 10⁵–10⁶ cells, launch overhead and the L2
   cache dominate: MLUPS is either far below the limit (launch bound) or
   above it (the grid fits in the 24 MiB L2) (§7.1). Size benchmarks so that
   `memory_bytes` is well above the L2 size.
6. **Stale device views.** The population view returned by
   `device_array("populations")` points at one of the two buffers; after an
   odd number of steps it shows the old one. Take a new view after each run.
7. **CPU threads.** The CPU kernel is compute bound (§7.1), and the general
   path (any wall or force), scalars, TRT and MRT cost 2–5 times the plain
   step there (§7.4). Keep `OMP_PROC_BIND=spread`. If a small grid runs slowly,
   try fewer threads: they wait for each other in every step, so one busy core
   delays all ([pitfall 11](students/pitfalls.md#11-more-threads-than-free-cores)).
   Thread scaling was not measured here (the lock gives each job 2 cores).
8. **VTK every step.** Writing is host bound (§7.3); write every few hundred
   steps.

To see where the time goes, run once with `kp_count` (§8.1): the number of
launches, fences and deep copies per step shows at once whether a feature
adds host round trips.

---

## 12. Known issues

Found while writing this guide. Item 1 is fixed since.

1. **Fixed: `last_run_seconds` could be negative, and `last_mlups` then read 0.**
   `run()` timed itself with `Kokkos::Timer`, which reads
   `std::chrono::high_resolution_clock`; in libstdc++ that is the wall clock
   (`system_clock`), which may be stepped by time synchronisation. Under WSL
   it went backwards in 2–3 of the 144 timed runs of every `bench.py` run
   (8 times in five runs, −0.09 to −0.56 s; `bench.py` logs them), and
   `finish_run()` then set `last_mlups = 0`. It now uses a steady clock
   (`std::chrono::steady_clock`). The checks here time with Python's monotonic clock.
2. **Getters allocate on every call.** `density()`, `velocity()`, `scalar()`
   and `populations()` create a new device view each time (allocation plus a
   zero-fill kernel, since Kokkos initialises views) and a zero-filled
   `std::vector`, then copy. The earlier readme's "one device-to-host copy, no extra
   copy" is true of the bytes over PCIe, but each call also writes the field
   twice more on the device and once more on the host. `device_array()` keeps
   its buffers and avoids this. Cost: §7.3.
3. **The moments kernel writes the output strided on the GPU.**
   `compute_moments` runs x-fastest over the cells (coalesced reads of
   `LayoutLeft` f) but writes the `LayoutRight` (C-order, z fastest) output
   views, so neighbouring threads write addresses `ny·nz` apart. Cost: §7.3
   (`device_array("velocity")` against a step).
4. **IBM per-step overhead.** `ibm_forcing()` zeroes three full-grid force
   arrays every step, the z component also in 2D, and copies the body states
   host→device with fencing `deep_copy` calls in `ibm_forcing()` and
   `ibm_move()`, so the host waits for the GPU every step. Cost: §7.4.
5. **`memory_bytes()` undercounts.** It counts the populations, the cell ids,
   scalars and the phase field, but not the IBM arrays (`ib_field_`, 3 values
   per cell, and `ib_mom_`, 4 values per cell, in `Real`), nor `link_row_`
   (an `int` per cell when an interpolated body is present).
6. **`device="auto"` is a compile-time choice.** It means "the GPU if a GPU
   backend was compiled in" (`gpu_available()` returns the build flag
   `LATTIFLOW_HAS_GPU`), not "if a GPU is present": nothing checks at run time
   whether a usable GPU exists. Without one, a GPU build cannot start at all,
   also not with `device="cpu"`; use the CPU-only build (§2.1).
7. **VTK output runs on one host core.** `write_vtk()` goes through the host
   getters and reorders the arrays in a serial loop (§5.4, §7.3).
8. **The speed table of the [performance page](resources/performance-details.md) is older than this build.** It quotes, for
   example, 783 MLUPS (D2Q9 4096², double) and 2689 (single) on the same
   GPU; §7.1 measures 705 and 2499, 10 % and 7 % less. The table was
measured by an earlier version (and its own run); the page now says so.
9. **The CPU step is not memory bound, here.** (The performance page said so
   until 0.3.0.) Measured on 2 cores, the step uses 9–40 % of the copy bandwidth of those
   cores (§7.1), and every extra operation (walls, force, TRT, MRT) costs
   2–5× (§7.4): it is limited by computation. Even the page's 32-thread
   figure, 171 MLUPS for D2Q9 in double, moves only 25 GB/s. Speeding up the
   CPU kernel (vectorisation) is open.

---

## 13. References

- H. C. Edwards, C. R. Trott, D. Sunderland (2014). Kokkos: enabling manycore
  performance portability through polymorphic memory access patterns.
  *J. Parallel Distrib. Comput.* 74, 3202–3216.
- C. R. Trott et al. (2022). Kokkos 3: programming model extensions for the
  exascale era. *IEEE Trans. Parallel Distrib. Syst.* 33, 805–817.
- T. Krüger, H. Kusumaatmaja, A. Kuzmin, O. Shardt, G. Silva, E. M. Viggen
  (2017). *The Lattice Boltzmann Method: Principles and Practice*. Springer.
  Ch. 13 (implementation, memory layout, performance).
- G. Wellein, T. Zeiser, G. Hager, S. Donath (2006). On the single processor
  performance of simple lattice Boltzmann kernels. *Comput. Fluids* 35,
  910–919.
- M. Wittmann, T. Zeiser, G. Hager, G. Wellein (2013). Comparison of different
  propagation steps for lattice Boltzmann methods. *Comput. Math. Appl.* 65,
  924–935.
- M. Bauer, H. Köstler, U. Rüde (2021). lbmpy: automatic code generation for
  efficient parallel lattice Boltzmann methods. *J. Comput. Sci.* 49, 101269.
- M. Lehmann, M. J. Krause, G. Amati, M. Sega, J. Harting, S. Gekle (2022).
  Accuracy and performance of the lattice Boltzmann method with 64-bit,
  32-bit, and customized 16-bit number formats. *Phys. Rev. E* 106, 015308.
- S. Williams, A. Waterman, D. Patterson (2009). Roofline: an insightful
  visual performance model for multicore architectures. *Commun. ACM* 52(4),
  65–76.
- J. D. McCalpin (1995). Memory bandwidth and machine balance in current
  high performance computers. *IEEE TCCA Newsletter*, 19–25 (STREAM).
- NVIDIA. *CUDA C++ Best Practices Guide* (coalesced access);
  *CUDA on WSL User Guide*; *Nsight Systems* and *Nsight Compute* user guides.
- Kokkos Tools: github.com/kokkos/kokkos-tools (profiling interface,
  `kp_kernel_timer`, `kp_nvtx_connector`).
