# More speed measurements

Speed of single features and of other computers, each measured once with the version named beside it. The speed of
the releases, measured again for every release, is on the page [Performance](performance.md).

GPU and performance guide (memory layout, bandwidth limit, transfers, profiling): [docs/gpu-guide.md](../gpu-guide.md).

![LattiFlow speed, GPU vs CPU](../performance.png)

Measured with `lattiflow_run` (periodic shear wave, best of 3 runs) on an
NVIDIA RTX 2000 Ada (16 GB) and an Intel i9-14900 (32 threads), WSL2. MLUPS =
million lattice-cell updates per second. To repeat on your machine, after
`bash scripts/build.sh release` and inside the `LattiFlow` conda env:

```bash
bash scripts/bench_gpu_vs_cpu.sh      # about 20 min, writes docs/performance.csv
python scripts/plot_performance.py    # writes docs/performance.png
```

This table was measured with an earlier version. A later run of the Python
benchmark on the same GPU gave 705 MLUPS (double) and 2,499 (single) for D2Q9
4096², 7 to 10 % less ([GPU guide, section 7.1](../gpu-guide.md)).

Largest grid of each lattice (all points are in [docs/performance.csv](../performance.csv)):

| Case | GPU double | GPU single | CPU double | CPU single |
|---|---|---|---|---|
| D2Q9, 4096² (16.8 M cells) | 783 | **2,689** | 171 | 214 |
| D3Q19, 256³ (16.8 M cells) | 380 | **1,337** | 51 | 57 |
| D3Q27, 192³ (7.1 M cells) | 288 | **936** | 27 | 32 |
| D2Q9, 2048², walls + body force | 472 | **2,730** | 96 | 103 |

The same runs as wall-clock time, in seconds per 1,000 time steps
(= cells / MLUPS / 1000):

| Case | GPU double | GPU single | CPU double | CPU single |
|---|---|---|---|---|
| D2Q9, 4096² | 21.4 | **6.2** | 98 | 78 |
| D3Q19, 256³ | 44.2 | **12.5** | 329 | 294 |
| D3Q27, 192³ | 24.6 | **7.6** | 267 | 223 |
| D2Q9, 2048², walls + body force | 8.9 | **1.5** | 44 | 41 |

- **GPU vs CPU:** the GPU is 13–30× faster in single precision and 5–11× in
  double (the gap grows with the lattice size Q).
- **Single vs double on the GPU: 3.3–3.5×.** GeForce / workstation GPUs run
  FP64 at 1/64 of the FP32 rate, so double precision is limited by arithmetic,
  not memory, and its speed does not change with grid size. Data-centre GPUs
  (A100/H100) have full-rate FP64. On this
  desktop CPU single precision is at most 1.3× faster: the step is limited by
  computation, not by memory ([GPU guide, section 7.1](../gpu-guide.md): 9–40 % of
  the measured memory bandwidth on 2 cores).
- **Walls and body force** (the boundary-aware kernel) cost 2 % in single
  precision and 40 % in double, where the extra arithmetic counts.
- **Small grids:** 2D grids whose populations fit in the GPU's L2 cache run
  much faster in single precision (8,200–10,700 MLUPS at 256² and 512²).
- **CPU threads:** 32 threads was fastest on this machine (D2Q9 1024², double:
  96 / 162 / 147 / 194 / 196 MLUPS with 4 / 8 / 16 / 24 / 32 threads). The Python
  package starts one thread per core, 16 as WSL2 shows this processor, since with two
  per core a busy program easily slows down the whole run
  ([pitfall 11](../students/pitfalls.md#11-more-threads-than-free-cores)). For a large
  grid on a quiet computer try more, here `lattiflow.initialize(num_threads=32)`.
- The code restructure into one file per step (textbook `f`) kept the speed:
  0.98–1.07× the previous version on the same cases.

**Data-centre hardware** (same sweep, `lattiflow_run` built on the node with
`-march=native`; all points in [docs/performance_hpc.csv](../performance_hpc.csv)):
an NVIDIA A100-PCIE-40GB and a two-socket AMD EPYC 7763 node (126 OpenMP threads).

| Case | A100 double | A100 single | EPYC double | EPYC single |
|---|---|---|---|---|
| D2Q9, 4096² | 9,290 | **18,737** | 1,355 | 2,563 |
| D3Q19, 256³ | 4,375 | **8,818** | 451 | 872 |
| D3Q27, 192³ | 3,094 | **6,175** | 281 | 638 |
| D2Q9, 2048², walls + body force | 9,016 | **15,730** | 1,117 | 1,212 |

- With full-rate FP64 the A100 is memory-bound in both precisions: single is
  2× double, the ratio of bytes moved. D3Q19 moves 19 × 2 values per cell, so
  4,375 MLUPS in double is 1.33 TB/s, 86 % of the A100's 1.56 TB/s.
- Against the RTX 2000 Ada above: 11–19× faster in double, 6–7× in single.
- The EPYC node is 8–12× the i9-14900 in double precision and 12–20× in single. Its thread scan is noisy (D2Q9 2048²,
  double: 462 / 900 / 1,713 / 1,343 / 3,050 MLUPS with 16 / 32 / 64 / 96 / 126
  threads), so the CPU numbers are one sample of a shared node.

**A whole script** (NVIDIA A30, double precision, version 0.3.2).
[convection_wind.py](../home/scripts/convection_wind.py), the step "Add wind" on the
[home page](../index.md), has 640 × 160 cells, a buoyant scalar and a body force. Its
76,800 time steps take 3.4 s from the start of Python to the end (3.33 to 3.42 s in
three runs).

**A 3D flow with a scalar** (NVIDIA A30, development version of 0.4.0 of 25 December 2026, mean of two
runs). The [Langmuir turbulence](../examples/langmuir_turbulence.md#run-time) of the examples: 128 × 128 × 64
cells, D3Q19, TRT with an eddy viscosity, wind stress, rotation, a body force and a buoyant scalar, 36,000
time steps. ms per step:

| `scheme` of the buoyancy | Double, waves | Double, no waves | Single, waves | Single, no waves |
|---|---|---|---|---|
| `"weno5"` | 1.00 | 0.99 | 0.65 | 0.59 |
| `"fv"` | 0.94 | 0.89 | 0.64 | 0.56 |
| `"lattice"`, diffusivity $10^{-2}$ m²/s | 0.72 | 0.70 | 0.45 | 0.44 |

1 ms per step is 1,050 MLUPS. A `"lattice"` scalar is not stable at the diffusivity of the example.

**With scalars** (GPU, single precision, walls, best of 3 runs). The scalars are
updated inside the flow kernel: the advecting velocity stays in registers and
there is one kernel launch per step instead of one per field. That gave
1.2–2.7× over the earlier separate scalar kernels, with identical results:

| Case | no scalar | 1 scalar | 2 scalars | 2 buoyant scalars |
|---|---|---|---|---|
| D2Q9 2048² | 1,400–1,590 | 890–900 (was 630–760) | 820–840 (was 519) | 610–730 (was 470) |
| D3Q19 192³ | 680 | 476–489 (was 350–480) | 409–417 (was 290–345) | 490–530 (was 270–320) |
| D2Q9 512 × 130 | 1,770–2,830 | 2,330–2,920 (was ~1,000) | 2,020–2,330 (was 1,200–1,700) | 1,850–2,830 (was 1,000–1,300) |

Each scalar adds 2 × 5 (2D) or 2 × 7 (3D) values per cell of memory traffic
on top of the flow's 2 × 9 or 2 × 19, so some cost remains on large grids.
GPU throughput on this machine varies by up to 2× between runs (clocks / power
state under WSL), so compare numbers from the same session.

**Refined solver** (D2Q9, single precision, 2048 × 1024 level-0 grid with
walls; MLUPS count every cell update, a level-L cell 2^L times per step). Per
cell update the GPU runs at about 65–85 % of the regular solver's speed (same
session: 930–1,180 vs 1,160–1,830 MLUPS), whether or not refinement is
present and with 2 or 3 levels. Reading same-level neighbour blocks in place,
instead of copying them into halo cells, was what brought the GPU from 35 % to
this level. Block sizes 16, 32 and 64 give the same results; 32 was not
clearly faster than 16 within this GPU's run-to-run noise, so 16 (finer control
over where refinement goes) is the default. On small grids the refined solver's
extra kernel launches per step dominate: the 384 × 96 cylinder takes about
1.5× the time of the uniform fine grid (3.9 s vs 2.6 s in one session),
despite 56 % of the cells. The gain grows with the problem size and the
fraction of the domain left coarse.

The same on a data-centre GPU (NVIDIA A30, development version of 0.4.0 of 26 December 2026, one job, BGK,
blocks of 16 cells, walls on two sides). In 2D the level-0 grid has 2048 × 1024 cells, with a box of
1024 × 512 of them on level 1 and, for three levels, 512 × 256 on level 2; in 3D it has 160³ cells, with a box
of 64³ on level 1. MLUPS, and the share of the speed of the uniform grid per cell update:

| Grid | 2D, double | 2D, single | 3D, double | 3D, single |
|---|---|---|---|---|
| uniform | 5,344 | 9,543 | 2,631 | 4,972 |
| refined, one level | 3,799 (71 %) | 6,540 (69 %) | 1,627 (62 %) | 2,748 (55 %) |
| refined, two levels | 3,606 (67 %) | 5,954 (62 %) | 1,222 (46 %) | 2,026 (41 %) |
| refined, three levels | 3,556 (67 %) | 5,945 (62 %) | | |

A body force changes the time of the 2D step with two levels by less than 2 %. One immersed body, 24 level-0
cells across, makes that step 1.3 times as long (2.10 against 1.60 ms, double precision), and one `"weno5"`
scalar 2.8 times (4.41 ms).

Since then the rows of a block start at 32-byte places of the memory of a GPU
([blocks](../algorithms/refined_blocks.md)). MLUPS without and with these places, on an NVIDIA RTX 2000 Ada
(development version of 0.5.0 of 28 December 2026, BGK, periodic; the box on level 1 has half the size of the domain in
each direction):

| Level-0 grid | Double, without | with | Single, without | with |
|---|---|---|---|---|
| 2D, 2048², one level | 940 | 1,022 | 1,761 | 2,686 |
| 2D, 1024², two levels | 893 | 962 | 1,698 | 2,516 |
| 3D, 160³, one level | 371 | 504 | 688 | 1,103 |
| 3D, 80³, two levels | 250 | 294 | 518 | 659 |

On a CPU the refined solver computes the 16 cells of a row of a block together
([rows on a CPU](../algorithms/refined_step.md#rows-on-a-cpu)). MLUPS on 8 cores
of an AMD EPYC 7H12, double precision, TRT, a cylinder or a sphere between
walls; the regular solver has about as many cells as the grid with two levels:

| Lattice, level-0 grid | Build | regular | refined, one level | two levels | three levels |
|---|---|---|---|---|---|
| D2Q9, 256 × 128 | from source, AVX2 | 145 | 120 | 282 | 245 |
| D2Q9, 256 × 128 | SSE2, as in the packages from PyPI | 146 | 122 | 213 | 194 |
| D3Q19, 128 × 64 × 64 | from source, AVX2 | 66 | 46 | 39 | 37 |
| D3Q19, 128 × 64 × 64 | SSE2, as in the packages from PyPI | 64 | 46 | 37 | 35 |

One level alone is stepped cell by cell. In 3D the memory sets the speed.

In 3D (192³ level-0 grid, single precision, walls, same session):

| Lattice | regular | refined, 16³ blocks | refined, 32³ blocks | 16³ + level-1 centre box |
|---|---|---|---|---|
| D3Q19 | 661 | 345 (52 %) | 427 (65 %) | 309 |
| D3Q27 | 471 | 224 (48 %) | 275 (58 %) | 211 |

The 3D gap is larger than in 2D because a 16³ block has 37 % of its cells on
a face (reading from neighbouring blocks) against 23 % in 2D; 32³ blocks
halve that.

**Small grids on the CPU:** with many OpenMP threads the per-step thread
synchronisation dominates on small grids (on this 32-thread WSL machine a
4×34 grid took ~9 ms per step with 32 threads but ~6 µs with 8). Use fewer
threads for small problems, e.g. `OMP_NUM_THREADS=8` or
`--kokkos-num-threads=8`.
