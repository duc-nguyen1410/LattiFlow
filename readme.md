<h1 align="center">Lattiflow</h1>

<p align="center">
<b>GPU lattice Boltzmann framework for flow physics, stability analysis and optimization,<br>
driven from Python or C++.</b>
</p>

<p align="center">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
<img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-informational.svg">
<img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-informational.svg">
<img alt="Kokkos 5.1: CUDA and OpenMP" src="https://img.shields.io/badge/Kokkos%205.1-CUDA%20%7C%20OpenMP-informational.svg">
</p>

Lattiflow is a lattice Boltzmann framework for GPUs and CPUs, built on
[Kokkos](https://kokkos.org). Besides time stepping, it finds steady states and
periodic orbits, their stability and how they change with a parameter, and
computes gradients for optimization, all with the solver running on the
device. It is driven from Python with NumPy arrays or through a small C++ API.

| | |
|---|---|
| **Start** | [Highlights](#highlights) · [Quick start](#quick-start) · [Showcase](#showcase) · [Features](#features) · [Installation](#installation) |
| **Use** | [Python](#using-it-from-python) · [C++ and MPI](#using-it-from-c) · [ParaView output](#output-for-paraview) · [Post-processing](#post-processing) · [Scalars](#scalars-temperature-salinity-concentration-dye) · [Bodies](#bodies-from-stl-files-and-polygons) · [Porous media](#porous-media) · [Two-phase flow](#two-phase-flow-phase-field) · [Grid refinement](#grid-refinement-research-solver) · [Exact coherent structures](#exact-coherent-structures) · [Adjoint](#adjoint-and-topology-optimization) |
| **Reference** | [Documentation](#documentation) · [Validation](#validation) · [Performance](#performance) · [Project layout](#project-layout) · [Roadmap](#roadmap) · [License](#license) |

## Highlights

- **Dynamical-systems tools built in.** Newton–Krylov for steady states and
  periodic orbits, Arnoldi stability, continuation in a parameter and
  symmetries ([ECS guide](docs/ecs-guide.md)), all running the solver itself on
  the GPU. The cylinder wake's Hopf point comes out at Re 45.7 against 46.05
  from a spectral-element code.
- **As fast as the hardware allows.** Single-precision GPU runs reach 97–98 % of
  the memory-bandwidth limit on large grids ([GPU guide](docs/gpu-guide.md)).
- **One code for laptop and cluster.** The same source runs on CPUs (OpenMP)
  and GPUs (CUDA) through Kokkos, and on several ranks with MPI.
- **Reproducible.** CPU and GPU give bit-identical populations on the tested
  cases; MPI runs match one device bit for bit, and the refined solver matches
  the uniform one bit for bit when nothing is refined.
- **Gradients and optimization.** A discrete adjoint of the solver gives
  gradients of drag, pressure drop, dissipation or flow rate with respect to
  a design field or the shape of a body, and drives topology and shape
  optimization ([adjoint guide](docs/adjoint-guide.md)).
- **Python and C++ on equal terms.** NumPy in and out, and GPU fields handed to
  CuPy or PyTorch without a copy.
- **Analysis where the data are.** Derivatives, vortex criteria, time averages,
  spectra and probes are computed on the device
  ([post-processing guide](docs/post-guide.md)).
- **Broad physics in one solver.** BGK, TRT, MRT and HRR collisions with LES,
  convective outflow, scalars with buoyancy, porous media, two-phase flow
  (phase field), bodies by interpolated bounce-back or immersed boundaries
  (moving, or on springs), and static grid refinement.
- **Documented down to the derivations.** Guides derive each method and every
  command in them runs from a fresh clone; the numbers come from committed
  scripts.

## Quick start

```python
import numpy as np, lattiflow

sim = lattiflow.Solver((800, 200), tau=0.572, device="gpu", precision="single")
wall   = sim.add_boundary("wall")
inlet  = sim.add_boundary("velocity", velocity=(0.06, 0))
outlet = sim.add_boundary("pressure", density=1.0)
ids = np.zeros(sim.shape, np.uint8)
ids[:, [0, -1]] = wall; ids[0, 1:-1] = inlet; ids[-1, 1:-1] = outlet
x, y = np.indices(sim.shape)
ids[(x - 200)**2 + (y - 101)**2 <= 20**2] = wall        # cylinder
sim.geometry = ids
sim.run(60_000)
u = sim.velocity()                                     # NumPy, shape (2, 800, 200)
```

![Vorticity and dye behind a cylinder at Re = 100](docs/cylinder.png)

*`examples/cylinder.py`, Re = 100: 60 000 steps take about 5 s of solver time on an
RTX 2000 Ada (single precision, 1 900 MLUPS for flow and dye), 13 s including
3 000 field copies for the probe.*

This needs the Python package; [Installation](#installation) sets it up;
[Using it from Python](#using-it-from-python) explains
the API.

The numbers above are in lattice units (cell size 1, time step 1); `lattiflow.Simulation`
takes metres, seconds and pascals instead and returns SI results
([physical units guide](docs/units-guide.md)).

## Showcase

![Cylinder wake in 2D, Rayleigh–Bénard convection and salt fingers in 3D](docs/lattiflow3d.gif)

*Top: vorticity behind a cylinder. Bottom: the temperature (left) and salinity
(right) fields drawn as volumes, with values near the mean transparent. All
three ran in single precision on one RTX 2000 Ada
([MP4 version](docs/lattiflow3d.mp4)):*

| Case | Lattice, grid | Time steps | Solver time | Speed |
|---|---|---|---|---|
| Cylinder wake, Re = 150 | D2Q9, 2048 × 512 (1.0 M cells) | 74 000 | 30 s | 2 630 MLUPS |
| Rayleigh–Bénard, Ra = 3 × 10⁵, Pr = 0.71 | D3Q19 + D3Q7, 192 × 192 × 98 (3.6 M cells) | 54 000 | 3.5 min | 936 MLUPS |
| Salt fingers, Ra_S = 2 × 10⁵, Le = 4, density ratio 2 | D3Q19 + 2 × D3Q7, 192 × 192 × 98 (3.6 M cells) | 160 000 | 13.8 min | 700 MLUPS |

To make it again (inside the `LattiFlow` env, after `bash scripts/build.sh release`;
the 3D panels are rendered with VTK, the animation needs ffmpeg:
`conda install -c conda-forge ffmpeg`):

```bash
export PYTHONPATH=$PWD/build/release/python
python examples/wake2d.py                     # build/media/wake2d/
python examples/convection3d.py --case rbc    # build/media/rbc3d/ (fields saved as .npy)
python examples/convection3d.py --case fingers
python examples/make_3d_animation.py          # docs/lattiflow3d.gif and .mp4
```

`python examples/render3d.py build/media/fingers3d` redraws the 3D frames from
the saved fields (to change colours or opacity) without rerunning.

## Features

| | |
|---|---|
| Flow lattices | 2D: **D2Q9** · 3D: **D3Q19** (default), **D3Q27** (option for fully turbulent flows) |
| Scalars | up to 4 advection–diffusion fields (temperature, salinity, concentration, dye) on **D2Q5** (2D) / **D3Q7** (3D), carried by the flow; fixed-value, zero-flux, outflow, fixed-flux and Robin (convective) boundaries |
| Buoyancy | Boussinesq: scalars act back on the flow through gravity → natural, Rayleigh–Bénard and double-diffusive (thermohaline) convection |
| Precision | double (default) or single, chosen at run time |
| Collision | BGK (default), TRT (D2Q9 / D3Q19 / D3Q27), MRT (D2Q9, D3Q19), HRR (hybrid recursive regularized, all three); optional Smagorinsky LES (not with HRR); both solvers (HRR: uniform solver only, not MPI) |
| Boundaries | periodic, no-slip / moving walls, free slip (symmetry), partial slip (Navier slip length), velocity inlet (uniform or per-cell profile, time-varying amplitude), pressure outlet or inlet, zero-gradient outlet; any cell can be a boundary ([guide](docs/boundaries/boundary-guide.md)) |
| Outflow | convective outflow (`"outflow"`): reflects 3.5 times less sound than the pressure outlet and keeps a wake shedding even 3 diameters behind a body ([guide](docs/boundaries/outflow-guide.md)) |
| Forcing | uniform body force plus per-cell buoyancy (Guo scheme) |
| Bodies | STL meshes (3D) and polygons (2D): static bodies with interpolated bounce-back; moving bodies (prescribed translation + rotation) with the immersed boundary method; spring-mounted bodies (fluid–structure interaction, mass–spring–damper on chosen axes); force and torque |
| Porous media | REV-scale porous zones (Guo & Zhao 2002 Brinkman–Forchheimer): porosity, permeability, Ergun or custom Forchheimer drag; mixed with clear fluid, walls, scalars and buoyancy; both solvers. Pore-scale: solid grains as wall cells |
| Two-phase flow | conservative phase field (Allen–Cahn) + velocity-based hydrodynamics (Fakhari et al. 2017): density ratio up to 1000, surface tension, gravity, 90° contact angle at walls; regular `Solver` |
| Grid refinement | separate `RefinedSolver` (D2Q9, D3Q19, D3Q27): static block-structured refinement, blocks of 16^d (or 32^d, 64^d) cells, any number of levels, boxes and automatic refinement around chosen boundaries, local time stepping; scalars and buoyancy included; immersed (IBM) bodies with prescribed motion ([guide](docs/refined-ibm-guide.md)) |
| Exact coherent structures | `lattiflow.ecs` (Python): steady states by Newton–Krylov with a hookstep trust region, linear stability by Arnoldi, parameter continuation; Krylov vectors stay on the GPU when CuPy is installed |
| Adjoint and optimization | `Solver.adjoint()` (Python): discrete adjoint of the uniform solver (BGK / TRT, walls, inlets, outlets), steady gradients of drag, pressure drop, dissipation, flow rate or a velocity target with respect to a Brinkman design field; scalars and Boussinesq buoyancy with a per-cell diffusivity design field and heat objectives (Nusselt number, heat rate, mean or point temperature); topology optimization with MMA (`lattiflow.optimize`, `lattiflow.heat`); unsteady adjoint of time-averaged objectives with binomial checkpointing (`Solver.unsteady_adjoint()`), exact tangent and transpose of the N-step map for `lattiflow.ecs`; shape sensitivities with respect to IBM marker positions and interpolated bounce-back link fractions (`lattiflow.shape`) |
| Devices | CUDA GPU and OpenMP CPU, **chosen at run time** in the same build |
| Interfaces | Python package `lattiflow` (NumPy in/out) and C++ library |
| Shapes on the grid | `lattiflow.geometry` (Python): masks and id arrays for `Solver.geometry`: rectangle, box, circle, sphere, ellipse, polygon, a channel with walls, inlet and outlet in one call, random porous media (overlapping or packed grains, target porosity, fixed seed), STL import ([guide](docs/geometry-guide.md)) |
| Plotting | `lattiflow.viz` (Python, optional: `pip install lattiflow[viz]`): Matplotlib plots of speed, vorticity, streamlines and scalar fields, a convergence plot and an animation, from NumPy or device arrays ([guide](docs/viz-guide.md)) |
| Output | VTK ImageData (`.vti`, binary) + `.pvd` time series for ParaView / VisIt |
| Checkpoint and restart | `save_checkpoint()` / `load_checkpoint()`: the full state in one binary file; a restarted run continues bit for bit; both solvers and MPI ([how](#checkpoint-and-restart)) |
| Validation | Taylor–Green, Poiseuille, Couette, lid-driven cavity (Ghia), inlet/outlet channel, cylinder shedding; scalar diffusion, advection–diffusion, conduction, conservation; heated cavity (de Vahl Davis), Rayleigh–Bénard and salt-finger onset; Laplace law, layered Poiseuille, Rayleigh–Taylor, rising bubble (Hysing) |

## Installation

Linux or WSL2 on Windows; no `sudo` needed.

**You need:** Linux or WSL2 on Windows, an NVIDIA GPU with its driver (on WSL
the normal Windows driver is enough; without a GPU see
[the CPU-only build](#without-a-gpu-the-cpu-only-build)), `git`, and
[Miniforge](https://github.com/conda-forge/miniforge) installed in
`~/miniforge3` (the scripts look for it there). If you don't have Miniforge yet:

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh -b -p ~/miniforge3
~/miniforge3/bin/conda init bash      # then open a new terminal
```

0. **Get the code.**
   ```bash
   git clone https://github.com/duc-nguyen1410/LattiFlow.git
   cd LattiFlow
   ```
1. **One-time setup.** Creates the `LattiFlow` conda env
   (GCC 12, CMake, CUDA 12.4 `nvcc`, Python tools), downloads Kokkos 5.1.0 and
   builds it with CUDA + OpenMP into the env. The default GPU target is `ADA89`
   (RTX 40xx / RTX 2000 Ada); for another GPU set `KOKKOS_ARCH`, e.g.
   `KOKKOS_ARCH=AMPERE86 bash scripts/setup_wsl_env.sh` for an RTX 30xx
   ([list of names](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html)).
   ```bash
   bash scripts/setup_wsl_env.sh
   ```
2. **Build and test.**
   ```bash
   bash scripts/build.sh                     # build + all tests (about 20 minutes)
   bash scripts/build.sh release --no-test   # build only
   ```
   The script raises the stack limit (`ulimit -s unlimited`): the CUDA
   compilers need more than the default 8 MB for the kernel files and otherwise
   crash with "internal compiler error: Segmentation fault" at random places.
   Do the same if you run `cmake --build` yourself.
3. **Run.**
   ```bash
   export OMP_PROC_BIND=spread OMP_PLACES=threads
   ./build/release/lattiflow_run --lattice D2Q9 --device gpu --size 2048 --steps 2000
   ./build/release/lattiflow_run --dim 3 --device gpu --precision single --size 256   # D3Q19
   ./build/release/lattiflow_run --dim 3 --device gpu --precision single --walls      # with walls
   ./build/release/lattiflow_cavity --re 100 --n 128 --device gpu                     # vs Ghia
   ```
   `--dim 3` picks D3Q19; use `--lattice D3Q27` for the 27-velocity set.
   `lattiflow_run` prints the speed in MLUPS (million lattice updates per second)
   plus mass and accuracy checks.
4. **Install the Python package** (into the `LattiFlow` env) and run an example:
   ```bash
   bash scripts/install_python.sh        # or: bash scripts/install_python.sh -e  (editable)
   conda activate LattiFlow
   python examples/cylinder.py --device gpu   # saves cylinder.png
   ```

### Without a GPU: the CPU-only build

A build made as above needs a GPU when it runs, also for `device="cpu"`
(Kokkos starts the CUDA backend it was built with). On a machine without one
(laptop, cluster login node, CI runner) use the CPU-only build instead. It
needs neither a GPU nor the CUDA toolkit:

```bash
bash scripts/setup_wsl_env.sh --cpu   # replaces step 1: no CUDA packages; Kokkos with OpenMP only
bash scripts/build.sh cpu             # replaces step 2: builds build/cpu and runs its tests
./build/cpu/lattiflow_run --lattice D2Q9 --device cpu --size 512 --steps 500
conda activate LattiFlow
PYTHONPATH=build/cpu/python python examples/cylinder.py --device cpu --steps 2000
```

`setup_wsl_env.sh --cpu` puts this Kokkos in
`~/.cache/lattiflow-build/kokkos-cpu`, outside the conda env, so on a machine
that has both, the GPU build above is not affected. In the CPU-only build
`lattiflow.gpu_available()` is false, `device="auto"` means the CPU, and
`device="gpu"` raises an error that says the build has no GPU support.
`scripts/install_python.sh` installs the GPU build only; use the Python
package of the CPU-only build through `PYTHONPATH` as above.

## Using it from Python

```python
import lattiflow

lattiflow.initialize(num_threads=8)    # optional; starts automatically otherwise

sim = lattiflow.Solver((256, 256, 128),           # 3D -> D3Q19 by default
                       lattice="D3Q19",           # or "D3Q27"; 2D shapes use "D2Q9"
                       tau=0.6, device="gpu",     # "cpu", "gpu" or "auto"
                       precision="single")        # or "double"

sim.set_uniform(rho=1.0, u=(0.02, 0, 0))      # or sim.set_fields(rho, u) with arrays
wall = sim.add_boundary("wall")               # no-slip; velocity=(...) -> moving wall
inlet = sim.add_boundary("velocity", velocity=(0.05, 0, 0))
outlet = sim.add_boundary("pressure", density=1.0)
sim.geometry = ids                            # uint8 array, shape sim.shape, 0 = fluid
sim.body_force = (1e-6, 0, 0)                 # optional

sim.run(1000)
rho = sim.density()        # (nx, ny, nz)       rho[x, y, z]
u = sim.velocity()         # (3, nx, ny, nz)    u[component, x, y, z]
print(sim.mlups, sim.mass(), sim.viscosity, sim.backend)

sim.update_boundary(inlet, "velocity", velocity=(0.08, 0, 0))   # e.g. ramp the inflow
```

More boundary kinds ([docs/boundaries/boundary-guide.md](docs/boundaries/boundary-guide.md)):

```python
sym = sim.add_boundary("free_slip")                        # also "symmetry", "stress_free"
slip = sim.add_boundary("partial_slip", slip_length=4.0)   # u_t = l_s du_t/dn
inlet = sim.add_boundary("velocity",                       # per-cell profile: array (dim, *shape)
                         velocity=lambda x, y, z: (0.05 * (1 - ((y - 50) / 50) ** 2), 0 * y, 0 * y),
                         amplitude=lambda t: 1 + 0.2 * np.sin(t / 500))  # or a number
outlet = sim.add_boundary("zero_gradient")                 # Neumann outlet; free-slip sides only, not walls
hot = sim.add_boundary("wall", scalar=1e-3, scalar_bc="flux")            # fixed scalar flux
cool = sim.add_boundary("wall", scalar=0.0, scalar_bc="robin", scalar_transfer=0.05)
```

Collision operator (both solvers; the default is BGK, unchanged):

```python
sim = lattiflow.Solver((400, 100), tau=0.8,
                       collision="trt",      # "bgk" (default), "trt", "mrt" (D2Q9 / D3Q19) or "hrr"
                       trt_lambda=3/16,      # TRT magic parameter: walls exactly half-way for any tau
                       smagorinsky=0.15)     # Smagorinsky LES constant Cs; 0 = off (default)
# collision="hrr", hrr_sigma=0.995: hybrid recursive regularized BGK (no LES)
```
Which one to use, and why: [docs/collision-guide.md](docs/collision-guide.md).

- Arrays come back as fresh NumPy arrays. Each call computes the field into a new
  device array (a pass over the populations), copies it once to the host and
  hands that buffer to NumPy without a further copy; to read fields often, use
  `device_array()` or probes (below).
- `run()` releases the GIL, so other Python threads keep working meanwhile.
- `lattiflow.gpu_available()` tells whether the build has a GPU backend (false in
  the CPU-only build).
- The package sets `OMP_PROC_BIND=spread` / `OMP_PLACES=threads` unless you set
  them yourself. For small grids on the CPU, use few threads
  (`lattiflow.initialize(num_threads=8)` or `LATTIFLOW_NUM_THREADS=8`).
- At interpreter exit Lattiflow releases every solver and shuts the backend down
  cleanly; it cannot be restarted in the same process afterwards.

### Probes and zero-copy GPU arrays

To follow a signal (e.g. the shedding period of a wake) there is no need to
copy whole fields: probes are evaluated on the device and only their values
come back, and `run_probes` records a time series without a Python call per
step. `device_array` hands out a field where the solver keeps it (GPU memory
on a GPU) through DLPack, for CuPy, PyTorch or NumPy, without a copy.

```python
import numpy as np
import lattiflow

sim = lattiflow.Solver((128, 64), tau=0.6)
sim.set_uniform(1.0, u=(0.05, 0.0))
wall = sim.add_boundary("wall")
x, y = np.indices(sim.shape)
sim.geometry = np.where((x - 32) ** 2 + (y - 32) ** 2 < 6 ** 2, wall, 0)  # a cylinder

p = sim.probe([(64, 32), (100, 40)])      # p["density"] (2,), p["velocity"] (2, 2)
rec = sim.run_probes(2000, [(64, 40)], every=10)   # 200 samples, one copy at the end
uy, t = rec["velocity"][:, 1, 0], rec["time_step"]  # u_y(t) at cell (64, 40)

if sim.device == "gpu":
    import cupy as xp      # or torch.from_dlpack(...)
else:
    xp = np
u = xp.from_dlpack(sim.device_array("velocity"))     # (2, 128, 64), no copy
f = xp.from_dlpack(sim.device_array("populations"))  # (128, 64, 9), the state itself
print(float(np.max(uy)), float(xp.abs(u).max()), f.dtype)
```

- Probes take integer cells (for a point, its nearest cell) and return
  exactly what `density()`, `velocity()` and `scalar()` give there.
  `rec["scalar"]` holds the scalars, `(samples, num_scalars, cells)`.
- `device_array("density" | "velocity" | "scalar")` is computed into one
  device buffer per quantity, which the next call for the same quantity
  overwrites: copy it to keep it.
- `device_array("populations")` (`field=s` for scalar s) is the solver's own
  state, valid until the next `run()` or `set_*()` call (the two population
  buffers swap every step); ask for a new one after each run. Writing to it
  changes the state; on a GPU, synchronise your stream before `run()`.
  Axes are as in `populations()`; memory order is in the strides (x fastest
  on GPUs), precision is the solver's (`float32` in single precision).
- The arrays keep the solver alive; `lattiflow.finalize()` frees them.

## Using it from C++

```cpp
#include <lattiflow/lattiflow.hpp>

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);   // start/stop Kokkos

  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.device  = lattiflow::Device::GPU;       // CPU, GPU or Auto
  cfg.precision = lattiflow::Precision::Single;  // optional: faster on most GPUs
  cfg.nx = 402; cfg.ny = 66;
  cfg.tau = 0.8;
  // optional: cfg.collision = lattiflow::Collision::TRT;  (BGK default, TRT, MRT, HRR)
  //           cfg.trt_lambda = 3.0 / 16.0;  cfg.smagorinsky = 0.15;  (LES; 0 = off)
  auto sim = lattiflow::make_solver(cfg);

  // Geometry: one uint8 id per cell, 0 = fluid. Register boundary behaviours,
  // then mark cells. Directions without boundary cells stay periodic.
  auto wall   = sim->add_boundary({lattiflow::BoundaryType::Wall});
  auto inlet  = sim->add_boundary({lattiflow::BoundaryType::Velocity, {0.05, 0, 0}});
  auto outlet = sim->add_boundary({lattiflow::BoundaryType::Pressure, {}, 1.0});
  std::vector<lattiflow::CellId> ids(cfg.nx * cfg.ny, lattiflow::kFluid);
  auto at = [&](int x, int y) { return x * cfg.ny + y; };
  for (int x = 0; x < cfg.nx; ++x) ids[at(x, 0)] = ids[at(x, cfg.ny - 1)] = wall;
  for (int y = 1; y < cfg.ny - 1; ++y) { ids[at(0, y)] = inlet; ids[at(cfg.nx - 1, y)] = outlet; }
  // ... e.g. mark a cylinder of `wall` cells ...
  sim->set_geometry(ids);

  sim->set_body_force(0.0, 0.0);          // optional, e.g. gravity
  sim->run(10000);

  std::vector<double> rho = sim->density();   // shape (nx, ny, nz), C order
  std::vector<double> u   = sim->velocity();  // shape (dim, nx, ny, nz)
  double speed = sim->last_mlups();
}
```

Link against the `lattiflow::lattiflow` CMake target. Only the library itself is
compiled with Kokkos/CUDA, so your own code needs nothing but the header.

### MPI (several CPUs or GPUs)

The regular `Solver` can be split over MPI ranks: slabs along x, one ghost
plane on each side, exchanged after every step
([algorithms/mpi.md](docs/algorithms/mpi.md)). The results are bit-identical
to one device. Build with MPI (any MPI with `mpicxx` / `mpirun`, e.g.
`sudo apt install libopenmpi-dev` or `conda install -c conda-forge openmpi`),
then run the MPI tests (1, 2 and 4 CPU ranks, 2 GPU ranks) or one by hand:

```bash
bash scripts/build.sh mpi --no-test          # preset "mpi": -DLATTIFLOW_ENABLE_MPI=ON, in build/mpi
conda activate LattiFlow
ctest --test-dir build/mpi -R mpi --output-on-failure
mpirun -n 4 --bind-to none build/mpi/test_mpi --device cpu --kokkos-num-threads=2
```

In your program, start MPI, then pass the communicator in the `Config`;
every rank calls every function with the same global arrays:

```cpp
MPI_Init(&argc, &argv);
{
  lattiflow::ScopeGuard kokkos(argc, argv);
  MPI_Comm comm = MPI_COMM_WORLD;
  lattiflow::Config cfg;
  cfg.nx = 1024; cfg.ny = 512;
  cfg.mpi_comm = &comm;                       // nullptr (default): one device
  auto sim = lattiflow::make_solver(cfg);     // this rank's slab + ghosts
  sim->set_geometry(ids);                     // global ids, same on every rank
  sim->run(10000);
  std::vector<double> u = sim->velocity();    // global field, on every rank
  lattiflow::write_vtk(*sim, "out/u");        // rank 0 writes one .vti
}
MPI_Finalize();
```

Every rank needs at least one x plane (`nx >= ranks`). Walls and inlets on
the x ends belong to the first and last rank; without them x stays periodic.
`total_mass()` and the probes are summed over ranks, `last_mlups()` counts
all cells. Not available with MPI: `add_geometry()` (pass bodies through
`set_geometry()`), IBM, `boundary_force()`, the zero-copy `device_*()` views,
`RefinedSolver` and the Python module. With GPUs, an MPI built with CUDA
support passes device buffers directly; otherwise the halos go through host
memory.
Guide with the decomposition, the halo exchange, bit-for-bit checks and scaling: [docs/mpi-guide.md](docs/mpi-guide.md).

**Boundary tips**
- Boundaries sit half-way between a fluid cell and a boundary cell.
- `update_boundary(id, ...)` changes an inlet velocity or outlet pressure
  between `run()` calls (e.g. to ramp up the inflow) without resending geometry.
- Where a moving wall meets a stationary one (cavity corners), give the corner
  cell to **one** behaviour consistently on both sides; mixing them makes the
  moving-wall terms add net mass every step. The cavity example shows the
  pattern.

## Output for ParaView

```python
sim.write_vtk("results/state.vti")                 # one snapshot

out = lattiflow.VtkSeries("results/run",               # results/run.pvd + results/run_<step>.vti
                          fields=("density", "velocity", "pressure", "cell_id"),
                          precision="single",          # Float32 (default) or "double"
                          spacing=0.01, origin=(0, 0, 0),   # physical grid placement
                          dt=1e-4)                     # physical time per step (ParaView time axis)
for _ in range(100):
    sim.run(500)
    out.write(sim)
```

Open the `.pvd` in ParaView to step through the series. Each `.vti` is VTK XML
ImageData with binary data: lattice nodes are points, carrying `density`,
`velocity` (3 components, z = 0 in 2D), optional `pressure` = (ρ − 1)/3, and
`cell_id` (0 = fluid; threshold `cell_id > 0` to show obstacles). The time is
stored as `TimeValue`. Files are written under a temporary name and renamed, so
ParaView never reads a half-written snapshot. Size per point in single
precision: 17 bytes with the default fields (density, velocity, cell_id), 21
with pressure added; a 256³ snapshot is about 285 MB.

In C++ the same is in `lattiflow/vtk.hpp`:

```cpp
#include <lattiflow/vtk.hpp>
lattiflow::write_vtk(*sim, "results/state.vti");
lattiflow::VtkSeries out("results/run");   // options via lattiflow::VtkOptions
out.write(*sim);
```

The examples take `--vtk PREFIX`, e.g.
`./build/release/lattiflow_cavity --vtk results/cavity` or
`python examples/cylinder.py --vtk results/cylinder`.

**Refined grids** (`RefinedSolver.write_vtk`, `VtkSeries.write`) are written as
a multiblock file `state.vtm` plus one ImageData file per level in
`state/level_<L>.vti`. Each level file covers the bounding box of that
level's blocks with *cell* data (spacing / 2^L); cells that belong to another
level are flagged `vtkGhostType` = 32 (hidden), so ParaView shows every region
at its own resolution and the levels tile the domain without overlap. An
extra cell array `level` colours the refinement. The size is at most that of
a uniform grid at the finest level (when the refinement is spread over the
whole domain), usually far less. Try
`python examples/cylinder_refined.py --vtk results/cyl`.

## Checkpoint and restart

A run can stop and go on later. `save_checkpoint(path)` writes the state
that changes in time; a new solver, **built with the same script**, calls
`load_checkpoint(path)` in place of the initial condition and continues with
the same bits as a run that was not interrupted:

```python
import numpy as np
import lattiflow

def channel():                                 # the set-up, the same for both runs
    sim = lattiflow.Solver((64, 34), tau=0.8)
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = sim.add_boundary("wall")
    sim.geometry = ids
    sim.body_force = (1e-5, 0)
    return sim

sim = channel()
sim.run(500)
sim.save_checkpoint("state.chk")               # the state after 500 steps
sim.run(500)

again = channel()                              # later, or in another program
again.load_checkpoint("state.chk")             # in place of set_uniform() / set_fields()
again.run(500)
print(again.time_step, np.abs(again.velocity() - sim.velocity()).max())   # 1000 0.0
```

In C++ the two functions have the same names (`sim->save_checkpoint("state.chk")`),
for `Solver` and `RefinedSolver`.

- The file holds the state only: populations of the flow, of the scalars and
  of the phase field, the step counter, immersed bodies (positions,
  velocities, spring state and history), the convective outflow's values,
  running averages, and for the refined solver every level. The set-up
  (geometry, boundaries, bodies, forces) comes from your script.
- A header records lattice, grid size, precision, number of scalars and
  bodies, the refinement layout and the number of MPI ranks. A file that does
  not fit is refused with an error that names the entry, e.g.
  `nx is 64 in the file but 128 in this solver`.
- The numbers are raw binary in the solver's precision: a file loads on CPU
  or GPU, but only into the same precision (single or double) and byte order.
  Size of a flow file: 8 Q bytes per cell in double, e.g. 152 MB for 100³
  cells of D3Q19.
- With MPI the file is `path` plus one `path.rank<r>` per rank; restart with
  the same number of ranks ([MPI guide §5.5](docs/mpi-guide.md#55-checkpoints-and-restart)).
- Bodies of the immersed boundary method add their forces in parallel, so
  with several threads or on a GPU such a run repeats only to round-off
  (with or without a restart).

Details: [docs/algorithms/checkpoint.md](docs/algorithms/checkpoint.md).

## Post-processing

Derivatives, vortex criteria, integrals and time averages are computed on
the device (GPU or CPU threads) from the solver's fields, in double, without
touching the time step. A field is a name (`"velocity"`, `"density"`,
`"pressure"`, `"scalar"` / `"scalar:1"`, any derived name such as
`"vorticity"`) or an array of the grid's shape (NumPy, or CuPy / torch). The
result is a NumPy array; with `device=True`, or for a CuPy input, it stays on
the GPU. Wall and obstacle cells are 0.
Guide with derivations, validations and pitfalls: [docs/post-guide.md](docs/post-guide.md).

```python
import numpy as np
import lattiflow

n = 64
sim = lattiflow.Solver((n, n), tau=0.8)                  # periodic box
x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
k = 2 * np.pi / n
sim.set_fields(np.ones((n, n)), 0.02 * np.stack([-np.cos(k * x) * np.sin(k * y),
                                                np.sin(k * x) * np.cos(k * y)]))
sim.run(100)

w = sim.vorticity()                     # (n, n); in 3D (3, nx, ny, nz)
g = sim.grad("velocity")                # (2, 2, n, n): g[i, j] = du_i/dx_j
S = sim.strain_rate()                   # finite differences; "moments": from the populations
Q, R = sim.q_criterion(), sim.liutex()  # also lambda2 (3D), liutex_magnitude, omega_criterion,
                                        # liutex_omega, delta_criterion, dissipation,
                                        # stream_function (2D), wall_shear_stress
d = sim.div(sim.velocity(), dx=0.5)     # any array; dx scales the derivatives
sim.write_vtk("results/tg.vti", extra=("vorticity", "q_criterion", "liutex"))
```

Second-order central differences in the fluid, periodic wrap, second-order
one-sided differences next to walls. Formulas and references:
[docs/algorithms/derivatives.md](docs/algorithms/derivatives.md).

### Diagnostics

Reductions over the fluid cells, on the device, summed in double:

```python
sim.integrate("density"); sim.mean("vorticity"); sim.rms("velocity")
sim.norm("vorticity", ord=np.inf)          # also ord=1, 2
value, cell = sim.max("vorticity")         # (value, (x, y)); |u| for a vector field
sim.plane_average("velocity", axis=1)      # (2, ny): profile across y
sim.flux_through(axis=0, index=10)         # volume flow through the plane x = 10
sim.integrate("q_criterion", region=((0, 0), (32, None)))   # box x < 32, or a mask
sim.kinetic_energy(), sim.enstrophy(), sim.reynolds_number(length=n)
```

For convection, `sim.nusselt()` returns the Nusselt number between the two
walls normal to the gravity axis in four forms (wall flux, volume flux, and
the exact relations with the viscous and thermal dissipation), plus Ra, Pr,
H and ΔT in lattice units; `sim.sherwood(i)` for a concentration,
`sim.buoyancy_flux()`, `sim.thermal_dissipation()`. For 2D Rayleigh–Bénard
at Ra = 1e4, Pr = 0.71 the forms agree within 0.8 % and give 2.65 (Clever &
Busse: 2.661). See [docs/algorithms/reductions.md](docs/algorithms/reductions.md).

### Statistics

```python
from lattiflow import post

sim.start_averaging(["velocity", "density"], every=10)   # running sums on the device
sim.run(1000)
U, urms = sim.time_average("velocity"), sim.time_rms("velocity")
uu = sim.reynolds_stress()                               # <u'_i u'_j>, (2, 2, n, n)
sim.stop_averaging()                                     # run() is unchanged again

k, E = sim.energy_spectrum()            # shells of |k|; sum(E) * dk = KE per cell
centres, p = sim.pdf("vorticity", bins=50)
sim.skewness("vorticity"), sim.flatness("vorticity")
ts = sim.monitor(energy=sim.kinetic_energy).run(1000, every=50)   # ts["energy"], ts.time_step
f = post.dominant_frequency(ts["energy"], dt=50)          # also time_spectrum, strouhal
```

Averaging off costs nothing (the time step is bit-identical). Spectra use
NumPy / CuPy FFTs over the periodic axes only; see
[docs/algorithms/statistics.md](docs/algorithms/statistics.md). A full
example: `python examples/statistics.py`.

In C++ the same is on `lattiflow::Solver`: `grad`, `div`, `curl`,
`vorticity`, `strain_rate`, `derived(name)`, `reduce(op, field)`,
`nusselt()`, `start_averaging(...)` (lattiflow.hpp).

## Scalars (temperature, salinity, concentration, dye)

```python
sim.add_scalar(diffusivity=0.02)               # returns its index (0); D2Q5 in 2D, D3Q7 in 3D
hot   = sim.add_boundary("wall", scalar=1.0)    # wall held at C = 1 (e.g. heated)
inlet = sim.add_boundary("velocity", velocity=(0.05, 0), scalar=0.5)  # inflow at C = 0.5
out   = sim.add_boundary("pressure")             # scalar leaves with the flow
wall  = sim.add_boundary("wall")                 # insulated: no flux
sim.set_scalar(c0)                               # optional: number or array of shape sim.shape
sim.run(1000)
c = sim.scalar()                                 # NumPy, shape sim.shape
```

Guide with derivations, validations and pitfalls: [docs/scalar-porous-guide.md](docs/scalar-porous-guide.md).

Each scalar solves ∂C/∂t + ∇·(C u) = D ∇²C, carried by the flow. Per
boundary, `scalar_bc` selects `"value"` (Dirichlet, anti-bounce-back),
`"zero_flux"` (bounce-back) or `"outflow"` (zero gradient); `"auto"` (default)
picks zero-flux for walls (value if you pass `scalar=`), value for inlets and
outflow for outlets. With several scalars (up to 4) give one entry per scalar:
`add_boundary("wall", scalar=[1.0, None])` holds scalar 0 at 1 and leaves
scalar 1 insulated; `sim.scalar(1)`, `sim.set_scalar(c, 1)` address scalar 1.
In C++: `Solver::add_scalar()`, `Boundary::scalar_bc[s]` / `scalar_value[s]`.
VTK output includes the scalars automatically (`scalar`, or `scalar0`,
`scalar1`, … when there are several).

### Buoyancy: natural and double-diffusive convection

```python
sim.gravity = (0, -1e-4)
T = sim.add_scalar(kappa_T, expansion=1.0, reference=0.5)    # warm fluid rises
S = sim.add_scalar(kappa_S, expansion=-0.5, reference=0.0)   # salty fluid sinks
```

Scalars with a non-zero `expansion` push on the flow through the Boussinesq
force **F** = −**g** Σₛ βₛ (Cₛ − Cₛ,ref), i.e. a density
ρ₀(1 − Σ βₛ (Cₛ − Cₛ,ref)) in the gravity term only (β > 0 for temperature,
β < 0 for salinity). In lattice units the Rayleigh number is
Ra = g β ΔC H³ / (ν D). Keep the free-fall velocity √(g β ΔC H) at or below
about 0.1. In C++: `set_gravity(gx, gy, gz)` and
`set_buoyancy(s, expansion, reference)`.

![Rayleigh–Bénard convection and salt fingers](docs/convection.png)

*`examples/convection.py`: top, a layer heated from below at Ra = 10⁵; bottom,
warm salty water over cold fresh water. The bottom layer is stably stratified
overall (density ratio 2), yet it convects in fingers because heat diffuses
4× faster than salt. Each run is 512 × 128 cells and 150 000 steps, 9–13 s on
the GPU in single precision.*

Notes:
- The force uses each scalar's value from the end of the previous scalar
  step (one-step lag, the usual explicit coupling).
- The relaxation time is τ_c = D / c_s² + ½ (c_s² = 1/3 on D2Q5, 1/4 on D3Q7).
  Very small D (τ_c near ½) with sharp fronts gives small over/undershoots;
  in the cylinder example (Péclet 120) the dye stays within −0.02…1.03.
- The scalar is advected with the mass flux ρu, so a uniform scalar stays
  exactly uniform even though the LBM flow is weakly compressible (advecting
  with u let C drift with the density, by about 1 % along a test channel).
- Like the flow, the scalar populations are stored as they are (not shifted by
  a reference value), so single precision loses accuracy when the scalar
  varies little around a large mean; use double precision there.
- The outflow condition is first order: where the flow profile at the outlet
  is not uniform it leaves a thin layer (~10 cells, ≲ 1.5 %) next to the outlet.

## Bodies from STL files and polygons

```python
sim = lattiflow.Solver((400, 160, 160), device="gpu", precision="single")   # D3Q19
car = sim.add_geometry("car.stl", scale=50.0, offset=(80, 30, 0))     # x_lattice = 50 x + offset
F, T = sim.boundary_force(car, centre=(120, 50, 20))                  # force and torque on it

sim2 = lattiflow.Solver((442, 84))                                         # 2D: polygons
cyl = sim2.add_geometry(lattiflow.circle((41, 41), 10.0))
```

`add_geometry()` takes an STL file (binary or ASCII), a `lattiflow.Mesh`
(`lattiflow.sphere()`, `lattiflow.load_stl()`) or, in 2D, a polygon (`lattiflow.circle()`
or any (n, 2) array). It registers a new wall id, marks the cells whose centre
lies inside, and, for static bodies (the default `method="auto"`), uses
**interpolated bounce-back** (Bouzidi, Firdaouss & Lallemand 2001): for every
lattice link from a fluid cell into the body the exact fraction q at which the
link crosses the surface is computed (ray-triangle tests), so the wall acts at
its true position instead of a staircase. `method="staircase"` gives plain
bounce-back. Call it after setting `geometry` (which replaces bodies).

`boundary_force(id, centre)` returns the hydrodynamic force and torque on any
wall id (bodies, channel walls, a cavity lid) by momentum exchange.

| Check (`tests/test_geometry.cpp`) | Reference | Result |
|---|---|---|
| Schäfer–Turek 2D-1, cylinder D = 20 cells, Re = 20, interpolated | C_D = 5.5795, C_L = 0.0106 | C_D = 5.5826 (**+0.06 %**), C_L = 0.0124 |
| same, staircase bounce-back | | C_D = 5.6746 (+1.7 %) |
| Stokes flow through a cubic array of spheres (STL round trip), τ = 0.6 | Sangani–Acrivos drag factor | −0.7 %; momentum-exchange drag = body force to 3.5·10⁻⁴ |

With BGK collision the effective wall position of bounce-back schemes drifts
with τ: the sphere-array drag factor is −0.7 % at τ = 0.6, −1.7 % at 0.8 and
−2.7 % at 1.0, independent of resolution. Use τ ≲ 0.6–0.8 for precise force
measurements, or use TRT (`collision="trt"`), which fixes the wall position.

### Moving bodies: immersed boundary method

```python
sim = lattiflow.Solver((400, 200))
cyl = sim.add_geometry(lattiflow.circle((100, 100), 10.0), velocity=(0.02, 0))  # moving -> IBM
rot = sim.add_geometry(lattiflow.circle((250, 100), 10.0), angular_velocity=0.002)
for n in range(1000):
    sim.set_body_motion(cyl, velocity=(0.02, 0.01 * np.sin(2 * np.pi * n / 500)))  # forced vibration
    sim.run(1)
    F, T = sim.boundary_force(cyl, centre=sim.body_position(cyl))
```

A body given a `velocity` or `angular_velocity` (or added with
`method="ibm"`) uses the **immersed boundary method**: markers on its surface
(about one per 0.7 × 0.7 cells; finer meshes are merged) push the fluid towards the body velocity through a force
spread with Peskin's 4-point delta function; four direct-forcing iterations per
time step (multi-direct forcing, Wang et al. 2008) keep the slip small. No cell
is marked as solid, so the body moves freely through the grid (and across
periodic boundaries); the fluid inside follows it. Markers sit 0.5 cell inside
the surface to compensate for the thickness of the diffuse interface (Breugem
2012). The motion is constant until `set_body_motion()` changes it (call
`run(1)` in a loop for a time-dependent motion); rotation is about the body
centre (`body_position()`, the centroid of its surface), which moves with the
body. `boundary_force()` returns minus the sum of the marker forces of the last
step plus the inertia of the enclosed fluid (volume × change of velocity). For a
body driven by a body force, the markers also hold the force on the fluid
inside: subtract `G × volume` for the drag.

| Check (`tests/test_ibm.cpp`) | Reference | Result |
|---|---|---|
| Schäfer–Turek 2D-1 with a static IBM cylinder, D = 20 cells | C_D = 5.5795 | C_D = 5.5613 (−0.3 %; +5.6 % without marker retraction) |
| Cylinder moving at U through fluid at rest vs fixed cylinder in a stream −U | Galilean invariance | forces equal to 2.6·10⁻³; distance travelled exact |
| Circular Couette flow: rotating IBM cylinder R1 = 12 inside a wall at R2 = 36 | u_θ = A r + B/r, torque 4πμΩR1²R2²/(R2²−R1²) | L2 error 1.1 %, torque −0.55 % (+9 % without retraction) |
| Stokes flow through a cubic array of IBM spheres (3D mesh) | Sangani–Acrivos drag factor | K = 1.8398 vs 1.8314 (+0.46 %) |
| Spring integrator alone, free decay, T_n = 50 / 100 steps, ζ = 0 / 0.05 | exact damped oscillator | period error −1.3·10⁻³ / −3.3·10⁻⁴ (= −(ωΔt)²/12, exact for the trapezoidal rule); energy kept to 10⁻¹³; error ratio 3.98–4.00 (second order) |
| Spring-mounted cylinder (D = 24, m\* = 2) released in fluid at rest inside a wall at R2 = 5 R1 | added mass: potential flow 1.083 + viscous 4/√(πβ) = 1.57 (β = 21) | C_A = 1.71 (without the enclosed-fluid term it would be about 1 larger) |

Static bodies stay with interpolated bounce-back by default: its wall is sharp
and second order, whereas the IBM surface is about two cells thick.

Cost: a 48³ box with a sphere of radius 8 takes 2.8 ms per
step on the RTX 2000 Ada, against 0.9 ms with interpolated bounce-back (double
precision). The IBM part is independent of the grid size; on small grids it is
dominated by kernel launches (about 15 per step).

### Spring-mounted bodies: fluid–structure interaction

An IBM body can sit on springs and move under the fluid force (2D and 3D;
translation only, rotation stays prescribed):

```python
D, U = 24, 0.05
cyl = sim.add_geometry(lattiflow.circle((10 * D, 240), D / 2), method="ibm",
                       spring=dict(mass_ratio=10, reduced_velocity=5, U=U, D=D,
                                   damping=0.0, dof="y"))
sim.run(50_000)
h = sim.body_history(cyl)  # per step: "displacement", "velocity", "force"
y = h["displacement"][:, 1] / D
```

Along the free axes (`dof`, default `"y"`) the centre obeys
m x'' + c x' + k x = F, with c = 2 ζ √(k m) and F the hydrodynamic force of
the step. `mass` or `mass_ratio` (m* = m / (ρ × body volume), 2D: area),
`stiffness` or `reduced_velocity` (U* = U / (f_n D), f_n = √(k/m) / 2π in
vacuum) and the damping ratio `damping` set the mount; `velocity` is the
initial velocity on the free axes. The coupling is explicit: the force of a
step moves the body for the next one (Newmark average acceleration,
second order, no numerical damping). The fluid inside the body is taken to
move with it (Uhlmann 2005); its inertia m_f a is added to F with the
acceleration of the previous step. Light bodies are unstable: use
**m\* ≥ 2** (m\* = 1 diverges in the added-mass test below).
`body_displacement()`,
`body_velocity()` and `body_history(clear=False)` return the motion; C++:
`GeometryOptions::spring` and `Solver::body_history()`. Equations:
[docs/methods.md §13.1](docs/methods.md#131-spring-mounted-bodies-fluidstructure-interaction).

Vortex-induced vibration of a cylinder (Re = 100, one run per reduced
velocity, a few minutes each on the GPU):

```bash
python examples/viv_cylinder.py --ustar 5 --mstar 10    # prints A/D and f/f_n
python examples/viv_cylinder.py --ustar 4 --mstar 2.546 --re 150 --D 20 --U 0.08 --periods 100  # a validation point
```

![VIV sweep](docs/viv/viv.png)

Lock-in of a spring-mounted cylinder (1 DOF across the flow, no damping):
(a) amplitude against reduced velocity, with literature values; (b) the
response frequency locks onto the spring frequency, f ≈ f_n, for U\* ≈ 4–7;
(c) the motion at Re 150 inside (U\* = 4) and outside (U\* = 8) lock-in.
Data and script: [docs/viv](docs/viv/README.md).

## Porous media

Guide with the Guo–Zhao model derived and validated: [docs/scalar-porous-guide.md §5](docs/scalar-porous-guide.md#5-porous-media).

Two scales:

- **Pore scale**: resolve the solid matrix (e.g. a micro-CT image) as wall
  cells in `geometry`; nothing else is needed.
- **REV scale**: porous *zones* whose cells hold fluid that feels the drag of
  an unresolved matrix (Guo & Zhao 2002, generalized LBM for the
  Brinkman–Forchheimer equation):

  ∂u/∂t + (u·∇)(u/ε) = −∇(εp)/ρ + ν∇²u − εν/K u − εF_ε/√K |u|u + εG

```python
bed = sim.add_porous(porosity=0.4, permeability=2.0)  # K in lattice units (cells²)
ids[(x > 100) & (x < 160)] = bed                       # mark cells like a boundary
sim.geometry = ids
u = sim.velocity()                                    # superficial (Darcy) velocity in the bed
```

Zone ids are 128–255 (boundaries are 1–127); `update_porous()` changes a zone
between runs. The Forchheimer coefficient defaults to Ergun's
F_ε = 1.75/√(150ε³) (`forchheimer=0` for pure Darcy–Brinkman). Porous zones
mix freely with clear fluid, walls, inlets/outlets, scalars and buoyancy (the
body force and buoyancy act as εG inside the zone). On the refined solver the
permeability is given in level-0 units and scaled per level; a zone must lie
inside one level (`build()` reports a zone crossing a level interface).

Accuracy (`tests/test_porous.cpp`): uniform Darcy and Forchheimer flow exact
to 10⁻⁶ on every lattice, precision and device; Brinkman channel within 0.5 %;
clear fluid over a porous layer (velocity and stress continuous at the
interface) within 0.2–0.6 %; a refined porous block matches the regular
solver on the fine grid to 10⁻³.

Note: with BGK collision the half-way bounce-back wall error inside a thin
Brinkman layer grows with τ (at r = √(ε/K) ≈ 0.9 per cell: 1.5 % at τ = 0.6,
2.6 % at 0.8, 17 % at 1.2; it converges at second order with resolution at
fixed τ). Resolve the Brinkman layer (r Δx ≪ 1) or keep τ small next to walls
in porous zones; on refined grids the fine levels run at larger τ. A
two-relaxation-time collision (`collision="trt"`) reduces this dependence.

## Two-phase flow (phase field)

Two immiscible fluids, light and heavy, on the regular `Solver`: a
conservative phase field φ (0 light, 1 heavy) tracks the interface
(conservative Allen–Cahn equation) and a velocity-based hydrodynamic
equation runs static drops and steady flows at density ratios up to 1000 (Fakhari et al. 2017;
[docs/methods.md §18](docs/methods.md#18-two-phase-flow-conservative-phase-field)).
Tutorial with derivations and runnable checks: [docs/multiphase-guide.md](docs/multiphase-guide.md).
Density and viscosity follow φ, surface tension acts through the chemical
potential, gravity acts as ρ(φ)g (`sim.gravity`); the uniform body force
`sim.body_force` comes on top, e.g. −ρ_heavy·g to take out the weight of the
surrounding fluid.

```python
import numpy as np
import lattiflow

sim = lattiflow.Solver((128, 128), device="cpu", precision="double")
sim.add_phase_field(rho_light=1.0, rho_heavy=1000.0, nu_light=0.1, nu_heavy=0.1,
                    sigma=1e-3, width=4.0, mobility=0.02)
x, y = np.indices(sim.shape) + 0.5 - 64
sim.set_phase(0.5 - 0.5 * np.tanh(2 * (np.hypot(x, y) - 20) / 4.0))  # heavy droplet, R = 20
sim.run(5000)
p = sim.pressure()
print(p[64, 64] - p[2, 2], "vs sigma / R =", 1e-3 / 20)   # 4.96e-05 vs 5e-05
```

`phase()`, `pressure()`, `density()` (ρ(φ)) and `velocity()` return the
fields. With gravity, pass the hydrostatic pressure to
`set_phase(phi, pressure=...)` so the run does not start with sound waves.
[`examples/rayleigh_taylor.py`](examples/rayleigh_taylor.py) runs the
single-mode Rayleigh–Taylor instability (At = 0.5, about 20 s on a GPU).

Parameters: interface width W = 4–5 cells, mobility 0.01–0.05, both kinematic
viscosities ≥ 0.005 and interface velocities well below 0.1. Walls (also
moving) give a 90° contact angle; pressure boundaries, porous zones, scalars,
IBM or interpolated bodies, LES, probes and the refined solver are not
supported with a phase field yet (the solver says so). The flow populations
use `collision=` (BGK, TRT, MRT; not HRR); φ uses BGK.

Accuracy (`docs/multiphase/`, `python/tests/test_multiphase.py`):

- Laplace law, static droplet R = 12–32 (W = 4): pressure jump within
  −7 % at density ratio 1 (the error of the discrete surface-tension force on a
  4-cell interface; −0.7 % at W = 8) and within 2.5 % at ratios 100 and 1000;
  spurious currents 2·10⁻⁶ (ratio 1) to 10⁻⁸ (ratio 1000) for σ = 10⁻³;
  ∫φ conserved to 10⁻¹².
- Layered Poiseuille, viscosity ratio 10: 0.1 % from the diffuse-interface
  solution, 4–8 % from the sharp-interface one (the interface is W cells thick).
- Rayleigh–Taylor, At = 0.5: linear growth rate −2.6 % (L = 256), late bubble
  speed within 3 % of Goncharov's potential-flow value at Re = 256.
- Rising bubble (Hysing et al. 2009 case 1, ratio 10, D = 100): peak rise
  velocity +0.5 %, centroid height at t = 3 −0.2 %.
- Ratio 1000: static and steady cases above are accurate and a rising bubble
  stays stable, but the Hysing case 2 bubble rises too slowly (centroid
  0.93 against 1.13 at D = 100); dynamic flows are validated up to ratio 100.

## Grid refinement (research solver)

`lattiflow.RefinedSolver` puts fine cells only where they are needed. It is a
separate solver from `lattiflow.Solver`, which stays the simplest and fastest
choice for uniform grids (teaching, quick 2D studies); both share the same
cell physics and boundary conditions, so their results are directly
comparable.

```python
sim = lattiflow.RefinedSolver((384, 96), tau=0.529, device="gpu", precision="single")  # Re = 100
wall, cyl = sim.add_boundary("wall"), sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.06, 0))
outlet = sim.add_boundary("pressure")

def geometry(x, y):                       # cell centres, level-0 units, every level
    ids = np.zeros(x.shape, np.uint8)
    ids[(y < 1) | (y > 95)] = wall
    ids[x < 1], ids[x > 383] = inlet, outlet
    ids[(x - 80) ** 2 + (y - 48.5) ** 2 <= 64] = cyl
    return ids

sim.build(geometry,
          refine=[((48, 16), (240, 80), 1)],     # boxes: (lo, hi, level)
          refine_near={cyl: 2})                   # level 2 around the cylinder
sim.run(30_000)                                   # level-0 time steps
u = sim.velocity()                                # resampled on the finest grid
lev = sim.level_map()                             # which level covers each cell
```

![Vorticity on a refined grid](docs/cylinder_refined.png)

*`examples/cylinder_refined.py` (default `--levels 4`): level 1 (32 cells per
diameter) over the cylinder and the whole wake, level 2 (64) around the cylinder
and level 3 (128) on it; the blocks are symmetric about the cylinder, and darker
outlines mark finer levels. The top and bottom are free-slip planes, so no
boundary layers grow along them. The vortex street passes from the fine levels
into the coarse grid without visible reflections.*

How it works:
- 2D (D2Q9) and 3D (D3Q19 default, D3Q27): pass a 3D shape and a geometry
  function `f(x, y, z)`.
- The level-0 grid is split into blocks of 16^d cells (`block_size=32` or
  `64` for fewer, larger blocks; in 3D, 32 runs about 25 % faster on the GPU
  because fewer cells sit on block faces, at the price of refining in coarser
  pieces). A refined block becomes 2^d blocks of half the cell size. Neighbouring blocks differ by at most one level; this 2:1
  balance is enforced automatically (also across periodic boundaries).
- Refinement is **static**: chosen once by `build()` from boxes and
  `refine_near` (blocks containing cells of a given boundary). Any number of
  levels (up to 8).
- Local time stepping: a level-L cell is updated 2^L times per level-0 step,
  with τ_L = 2^L (τ − ½) + ½ (same viscosity everywhere) and the same lattice
  velocity on every level (acoustic scaling). A body force is scaled per level.
- Each block has a one-cell halo. Neighbours on the same level are read in
  place. A halo cell facing another level is rebuilt from that level's
  pre-collision moments: density, momentum, stress and the third-order
  moments, with the non-equilibrium part rescaled by τΔx between levels
  (Dupuis & Chopard 2003, extended to the third-order Hermite terms that a
  body force produces; on D3Q19, which lacks the corner velocities, these use
  the orthogonal combinations H_abb ± H_acc). Coarse values are interpolated linearly to the fine
  halo positions and in time for the second fine sub-step; fine values are
  averaged onto the coarse halo.
- The geometry function is evaluated on every level, so curved walls follow
  the local resolution. A boundary must not cross a level interface unaligned
  with coarse cells; refine around it with `refine_near` (`build()` reports
  the location otherwise).
- Immersed (IBM) bodies with prescribed motion: `sim.add_geometry(polygon or
  mesh, velocity=..., angular_velocity=...)` before or after `build()`, and
  `refine_near={body: level}` to refine around it. A body runs on the finest
  level that covers it, at every step of that level, with the same IBM as
  `Solver`; it must stay 3 of its cells inside that level (checked).
  Positions, velocities and `boundary_force()` are in level-0 units. Guide,
  formulas and validation: [docs/refined-ibm-guide.md](docs/refined-ibm-guide.md);
  example: `examples/cylinder_refined_ibm.py`.

Accuracy (all in `tests/test_refined.cpp`): with no refinement the refined
solver reproduces the regular solver bit for bit in double precision; Couette
flow stays exact (≤ 10⁻⁵) with interfaces along or across the shear and for
every block size; Poiseuille flow through interfaces along and across the
flow, and with three levels, keeps the error at the uniform grid's level
(≤ 3.4·10⁻⁴ of u_max vs 1.3·10⁻⁴); the start-up transient matches the series
solution (≤ 3.1·10⁻⁴). The cylinder example (free-slip channel walls,
blockage 1/6) with `--levels 2` (level 1 as fine as the uniform grid, over the
cylinder and the whole wake) gives the same Strouhal number and wake amplitude
as the uniform grid to the four printed digits (St 0.1918, amplitude 1.365 U),
with 65 % of the cells; the default `--levels 4` resolves the cylinder 4 times
finer (128 cells per diameter) and gives St 0.1931 (+0.7 %) and a 1.2 % smaller
wake amplitude, with 123 % of the uniform grid's cells
([runs](docs/boundaries/cylinder_refined_runs.txt)). With the earlier no-slip
channel walls St was 0.2219: their boundary layers raise the effective
blockage. In 3D
(`tests/test_refined_3d.cpp`, D3Q19 and D3Q27) the refined
solver again matches the regular one exactly without refinement, Couette flow
stays exact (≤ 1.1·10⁻⁵) with interfaces normal to x, y and z, and forced
Poiseuille flow through those interfaces stays within 2.5× the uniform grid's
error (≤ 7.5·10⁻⁴ vs 3.1·10⁻⁴ of u_max).

**Scalars and buoyancy** work as on the regular solver (up to 4 scalars,
D2Q5 / D3Q7, the same boundary options), carried by the flow on every level:

```python
T = sim.add_scalar(kappa, expansion=1.0, reference=0.5)   # before or after build()
sim.set_scalar(lambda x, y: 0.5 + 0.1 * np.sin(x / 10), T)  # number or f(x, y[, z])
sim.gravity = (0, -1e-4)
temp = sim.scalar(T)                                       # finest grid; level=... for others
```

The scalar's relaxation time scales per level like the flow's, and its halo
cells across levels are rebuilt from the scalar and its flux (non-equilibrium
part rescaled by τΔx), interpolated like the flow moments. Checked: identical
to the regular solver without refinement (2D and 3D), conduction through an
interface exact to 6·10⁻¹⁰, a diffusing sine mode through a refined band within
0.4 % with the total exactly conserved, and the heated cavity at Ra = 10⁴ with
refined hot / cold walls gives Nu = 2.2446 (de Vahl Davis: 2.243).

**Collision**: `collision="trt"` / `"mrt"` and `smagorinsky=Cs` work as on
the regular solver (`"hrr"` is rejected: not validated across levels). Between levels the non-equilibrium part is rescaled with
the even and odd relaxation times separately (TRT keeps Λ fixed on every
level, so τ₋ follows τ₊); with LES each level uses its own cell as filter
width and the interface rescaling uses the local total τ (Touil, Ricot &
Lévêque 2014). Checked: identical to the regular solver without refinement;
forced Poiseuille flow through a refined band has an error of 8–11·10⁻⁵ of
u_max with TRT at τ = 0.8, 1.5 and 2.5, where BGK's grows from 2.4·10⁻⁴ to
1.0·10⁻² (wall slip ∝ τ²); the start-up channel with a refined band differs
from the regular solver by 1.2·10⁻⁴ (BGK: 2.2·10⁻⁴).

**Zero-copy arrays and probes**, one level at a time (blocks in the order of
`sim.blocks`):

```python
rho = cupy.from_dlpack(sim.device_array("density", level=1))   # (nblocks, 16, 16)
p = sim.probe([(100, 40), (200, 48)])        # finest-grid cells, finest value there
series = sim.run_probes(1000, [(100, 40)], every=10)   # series["velocity"]: (100, dim, 1)
```

VTK output: see [Output for ParaView](#output-for-paraview). The level
interface is not exactly mass conservative: with flow through a refined region
the total mass drifts by O(Ma²), about −2·10⁻⁹ per level-0 step at u = 0.05.
Pressure boundaries hold the mass fixed; for long runs in closed domains keep
this in mind.

## Exact coherent structures

`lattiflow.ecs` finds steady states that time stepping cannot reach (unstable
ones included) and their linear stability. The flow map F^T runs T time steps
of the solver; a steady state solves x = F^T(x). Newton's method solves it with
GMRES, using one flow map per Krylov vector (Jacobian by finite differences)
and a hookstep trust region; Arnoldi on the same linearised flow map gives the
leading eigenvalues. The algorithms follow
[DECS](https://github.com/duc-nguyen1410/decs).
Guide with derivations, validations and pitfalls: [docs/ecs-guide.md](docs/ecs-guide.md).

```python
import numpy as np
import lattiflow
from lattiflow import ecs

sim = ...                                  # any lattiflow.Solver, set up as usual
steps = 501                                # flow-map time T: an odd number of steps
fmap = ecs.FlowMap(sim)                    # state = populations at the fluid cells
x0 = fmap.state()
eq = ecs.newton(fmap, x0, steps, tol=1e-10 * np.linalg.norm(x0))
st = ecs.stability(fmap, eq.x, steps, n=60) # n = most Arnoldi steps
print(st.growth_rate[:5])                  # per time step, most unstable first
```

`examples/ecs_onset.py` is a complete case: the onset of Rayleigh–Bénard
convection in a few seconds,

```bash
python examples/ecs_onset.py
```

```
Ra 1500: Newton converged (2 iterations), leading growth rate -1.715 kappa/H^2 -> stable
Ra 1900: Newton converged (2 iterations), leading growth rate +1.354 kappa/H^2 -> unstable
```

**Validation: the unstable cylinder wake at Re = 100.** Above Re ≈ 47 the
steady wake behind a cylinder is unstable and time stepping only shows vortex
shedding. `examples/ecs_cylinder.py --diameter 20 --modes 10` finds the steady
wake by Newton and its eigenvalues by Arnoldi, on the domain of the
[nekecs](https://github.com/duc-nguyen1410/nekecs) (Nektar++) reference case
(59 D × 49 D, D = 20 cells, 1180 × 980 cells; 7 min on a GPU with CuPy):

| | Lattiflow | nekecs | difference |
|---|---|---|---|
| recirculation length | 6.35 D | 6.19 D | +2.6 % |
| leading eigenvalue λ (U/D) | 0.1242 ± 0.7311i | 0.1270 ± 0.7407i | growth −2.2 %, frequency −1.3 % |
| Newton residual (relative) | 5·10⁻¹¹ | | |
| Ritz residual of the leading mode | 1.3·10⁻⁷ | | |

![Steady wake at Re = 100 found by Newton (vorticity, recirculation bubble outlined) and the real and imaginary parts of its leading eigenmode (vorticity)](docs/ecs_cylinder_mode.png)

`examples/ecs_cylinder_mode.py --D 20` draws this figure from the run's output.
The shedding cycle itself is a periodic orbit (`examples/ecs_cylinder_orbit.py`):
its period, 5.9995 D/U, is within 0.26 % of nekecs's 5.9842 D/U.

More examples (outputs go to a folder in the working directory; the validation
table below lists their results):

| Example | What it does | Run |
|---|---|---|
| `ecs_rbc_validation.py` | Rayleigh–Bénard onset (growth rates at several Ra, Ra_c) and the convection roll at Ra 2500 by Newton | `python examples/ecs_rbc_validation.py --H 16` (about a minute on a GPU) |
| `ecs_rbc_mode.py` | plots the unstable onset mode | `python examples/ecs_rbc_mode.py --H 16 --ra 1900` |
| `ecs_cylinder.py` | unstable steady wake of a cylinder at Re = 100 (Newton) and its leading eigenmodes (Arnoldi) | `python examples/ecs_cylinder.py --diameter 8` (short test); `--diameter 20 --modes 10` for the validation run (about 7 min on a GPU) |
| `ecs_cylinder_mode.py`, `ecs_cylinder_modes.py` | plot the steady wake with its leading mode, and the 10 leading modes | `python examples/ecs_cylinder_mode.py --D 20` |
| `ecs_cylinder_orbit.py` | vortex-shedding periodic orbit (Newton with period search) and its Floquet multipliers | `python examples/ecs_cylinder_orbit.py --diameter 8 --re 60` (short test; at Re 100, D = 8 gives τ = 0.524 and time stepping blows up); `--diameter 20` (about 25 min on a GPU) |

Points to know:

- **Odd T.** The lattice Boltzmann method has odd-even modes that change sign
  every step. With an even T a period-2 oscillation also solves x = F^T(x).
  `stability()` leaves these modes out of its result (multiplier a negative
  real number); their number is in `Stability.odd_even`.
- **Mass.** In a closed domain (walls, periodic sides) the total mass is
  conserved and set by the initial state; Newton and Arnoldi then work on
  perturbations of zero total mass. With an inlet or outlet the boundaries set
  the mass and nothing is removed. `FlowMap(sim).closed` tells which case applies.
- **GPU.** The state holds every population of every fluid cell (9 per cell in
  D2Q9), and Newton keeps `krylov_dim + 1` such vectors. With
  [CuPy](https://cupy.dev) installed, these vectors stay on the GPU and the
  linear algebra runs there (4–6× faster for a 10-million-entry state);
  without it numpy on the CPU is used. Install CuPy into the environment with
  the CUDA version of the environment, e.g.
  `conda install -c conda-forge cupy cuda-version=12.4`.
- **Periodic orbits.** `ecs.newton(fmap, x0, T0, search_period=True)` solves for
  the state and the period (`result.period`, in time steps, not an integer):
  F^T for a non-integer T interpolates the states of the last few steps (cubic,
  every second step), and a phase condition fixes the point on the orbit.
  `ecs.stability(fmap, orbit.x, orbit.period)` gives the Floquet multipliers;
  one of them is 1 (the shift along the orbit); `project_neutral=True` removes
  it, as `projectNeutralDrift` in DECS (also the shift modes of travelling
  waves and of states that can slide along a periodic axis). Start from a time-stepped
  state and its period measured from a probe signal.
- **Acoustic modes.** The lattice Boltzmann method is weakly compressible, so
  the linearised flow map also has sound modes. For the cylinder orbit they
  have Floquet multipliers |μ| ≈ 0.87–0.9, at both U = 0.1 and 0.05, above the
  physical ones, and Arnoldi finds them first. `ecs.density_fraction(fmap, x,
  st.modes)` tells them apart: about 0.5 for sound, near 0 for vortical modes.
  Physical Floquet multipliers below the sound modes are not yet available.
- **Travelling waves and symmetries.** Along a periodic axis with a uniform
  geometry, `ecs.newton(fmap, x0, T, search_shift=0, shift=a0)` solves
  x = S(a) F^T(x) for the state and the shift a in cells (`result.shift`;
  a = c T for a wave of speed c; FFT shift of the populations, see
  `fmap.shift`); add `search_period=True` for a relative periodic orbit, and
  pass `shift_axis=0, shift=result.shift` to `ecs.stability`. `fmap.reflect(x, axis)`
  mirrors a state (grid and lattice directions); `symmetry=R` in `newton` /
  `stability` keeps the search in R x = x (`-R`: R x = −x), and
  `ecs.parity(R, st.modes)` tells symmetric (+1) from antisymmetric (−1) modes:

  ```python
  R = lambda v: fmap.reflect(v, 0)          # mirror x about the box centre
  st = ecs.stability(fmap, eq.x, steps, symmetry=R)
  print(ecs.parity(R, st.modes))            # +1 for each mode
  ```
- `ecs.continuation()` follows a steady state, travelling wave or (relative)
  periodic orbit in a parameter (secant predictor, step-size control, as DECS):
  `search_period`, `search_shift`/`shift` and `symmetry` go to every Newton
  solve and the period and shift are predicted along the branch;
  `compute_stability=True, project_neutral=True` adds the stability of each
  point (`BranchPoint.stability`):

  ```python
  def set_ra(ra):                           # the parameter: Rayleigh number -> gravity
      sim.gravity = (0.0, -ra * nu * kappa / H**3)
  branch = ecs.continuation(fmap, set_ra, x0, 3000.0, 100.0, steps, n_points=10,
                            search_shift=0, shift=a0, compute_stability=True,
                            project_neutral=True)
  print([(p.mu, p.shift, abs(p.stability.multiplier[0])) for p in branch])
  ```
- **Moving walls and density.** A moving wall adds momentum with the
  boundary's `density` (default 1), not the density of the fluid next to it.
  Where buoyancy stratifies the density (a few % in a convection cell at
  tau 0.8), the wall acts as if it moved at U / rho: rolls carried by moving
  plates drift 1.6 % faster than U (H = 16, tau 0.8). Pass the fluid's density
  next to the wall (`add_boundary(..., density=)`) if that matters.

## Adjoint and topology optimization

`sim.adjoint(J)` returns the gradient of an objective `J` at a steady state
with respect to a Brinkman design field (`sim.set_brinkman(alpha)`) and to the
boundary values, from one adjoint solve. It covers the uniform `Solver` on one
device with BGK or TRT, walls, moving walls, velocity inlets, pressure outlets
and a body force, and with scalars and Boussinesq buoyancy; other features
raise an error.

```python
import numpy as np, lattiflow
from lattiflow import adjoint as adj

sim = lattiflow.Solver((96, 48), tau=0.8, collision="trt")
wall   = sim.add_boundary("wall")
inlet  = sim.add_boundary("velocity", velocity=(0.02, 0))
outlet = sim.add_boundary("pressure", density=1.0)
g = np.zeros(sim.shape, np.uint8)
g[:, 0] = g[:, -1] = wall; g[0, 1:-1], g[-1, 1:-1] = inlet, outlet
sim.geometry = g
alpha = np.zeros(sim.shape); alpha[40:56, 10:38] = 0.1   # a porous block: the design
sim.set_brinkman(alpha)
sim.set_uniform(1.0, (0.02, 0))
sim.run(20_000)                                          # a steady state

J = adj.pressure_drop(sim, axis=0, upstream=1, downstream=94) + adj.dissipation(10.0)
r = sim.adjoint(J, tolerance=1e-10)
r["gradient"]                                            # dJ/dalpha, shape (96, 48)
```

`lattiflow.optimize.topology_optimize` wraps it in a density-filtered
topology optimization with MMA; [`examples/adjoint_bend.py`](examples/adjoint_bend.py)
is a complete run. The full example, the objectives and the checks against
finite differences and the Borrvall–Petersson benchmark are in
[docs/adjoint-guide.md §12](docs/adjoint-guide.md#12-how-to-use-it-in-lattiflow).

For unsteady flows, `sim.unsteady_adjoint(J, steps=N, average_from=n0, checkpoints=K)`
differentiates the average of `J` over steps `n0..N` from the current state,
storing only `K` states (binomial checkpointing: about 3.6 N forward steps for
K = 10, N = 1000). `sim.tangent_steps` and `sim.adjoint_steps` are the exact
N-step Jacobian and its transpose; `lattiflow.ecs.tangent`, `vector_jacobian`
and `optimal_perturbation` use them on a `FlowMap`
([docs/adjoint-guide.md §13](docs/adjoint-guide.md#13-unsteady-adjoint-and-checkpointing)).

With scalars, `sim.set_diffusivity_field(D)` adds a per-cell diffusivity as a
second design field, `adjoint()` also returns `diffusivity_gradient` and
`scalar_boundary_gradient`, and `lattiflow.adjoint` has heat objectives
(`nusselt`, `boundary_flux`, `mean_scalar`, `scalar_at`, `scalar_flux`).
`lattiflow.heat.heat_topology_optimize` is a heat-transfer topology
optimization driver; on the natural-convection heat sink of Alexandersen et al.
(2014) ([docs/adjoint/heat_sink.py](docs/adjoint/heat_sink.py)) it does not yet
converge at large conductivity penalties. See
[docs/adjoint-guide.md §14](docs/adjoint-guide.md#14-scalars-buoyancy-and-heat-transfer-optimization).

`lattiflow.shape` differentiates with respect to the shape of a body, held
by IBM markers or by interpolated bounce-back links. One steady adjoint solve
gives ∂J/∂X for every marker position and weight and ∂J/∂q for every link
fraction; `FourierShape.gradient` turns them into the gradient with respect to
the Fourier coefficients of a body of fixed area.
[`docs/adjoint/shape_optimize.py`](docs/adjoint/shape_optimize.py) minimizes
drag with it. At Re = 0.48, C_D drops by 7.6 % and the optimization converges
to a fore-aft symmetric, elongated body with rounded ends (9 Fourier modes do
not reproduce Pironneau's 90° wedge). At Re = 40, C_D drops by 21 %, limited by
the bound on the elongation mode. See
[docs/adjoint-guide.md §15](docs/adjoint-guide.md#15-shape-sensitivities).

![Borrvall–Petersson double pipe optimized with the adjoint](docs/adjoint/double_pipe.png)

*Borrvall–Petersson double pipe, fluid fraction 1/3 ([`docs/adjoint/double_pipe.py`](docs/adjoint/double_pipe.py)):
two straight pipes at L_x = 1 (φ = 22.27) and one merged pipe at L_x = 1.5
(φ = 24.15), 0.8 % and 2.5 % above the finite-element optima of Alexandersen (2023).*

## Documentation

**Method in one paragraph.** BGK lattice Boltzmann with pull streaming fused into the collision kernel
(one read and one write of the populations per time step, two buffers),
textbook populations f_i (double precision by default), Guo forcing, half-way
bounce-back walls, anti-bounce-back pressure outlets, interpolated
bounce-back for curved bodies, the immersed boundary method for moving
bodies, Guo–Zhao porous zones, and block-structured static refinement with
moment-based level coupling.

**Guides.** Each derives its method step by step and ends in checks that run
from a fresh clone.

| Guide | Covers |
|---|---|
| [LBM fundamentals](docs/lbm-guide.md) | kinetic theory to the code's time step: lattices, equilibrium, streaming, units, boundaries |
| [Collision operators](docs/collision-guide.md) | BGK, TRT, MRT, HRR and Smagorinsky LES: when to use which, stability and accuracy |
| [Open outlets and moving walls](docs/boundaries/outflow-guide.md) | pressure vs convective outflow, reflections, moving walls with the local density |
| [Scalars, buoyancy and porous media](docs/scalar-porous-guide.md) | advection–diffusion, Boussinesq convection, Brinkman–Forchheimer zones |
| [Two-phase flow](docs/multiphase-guide.md) | conservative phase field and its hydrodynamics ([validation scripts](docs/multiphase/README.md)) |
| [Immersed bodies on refined grids](docs/refined-ibm-guide.md) | IBM bodies with prescribed motion on the block-refined solver |
| [Exact coherent structures](docs/ecs-guide.md) | Newton–Krylov, Arnoldi, continuation, periodic orbits, symmetries; cylinder bifurcation diagram |
| [Discrete adjoint](docs/adjoint-guide.md) | adjoint of the LB step, objectives, gradient checks, topology optimization, shape sensitivities |
| [Shapes on the grid](docs/geometry-guide.md) | masks and id arrays: shapes, a channel in one call, random porous media, STL import |
| [Post-processing](docs/post-guide.md) | derivatives, vortex criteria, statistics, spectra, probes, VTK |
| [Plotting](docs/viz-guide.md) | Matplotlib helpers: speed, vorticity, streamlines, scalars, convergence, animation |
| [MPI](docs/mpi-guide.md) | slab decomposition, halo exchange, running on several ranks |
| [GPUs and CPUs](docs/gpu-guide.md) | memory layout, bandwidth limit, transfers, profiling, tuning |

**Reference.**
[docs/methods.md](docs/methods.md) lists every algorithm with formulas,
parameters, limitations, references and code location;
[docs/code-guide.md](docs/code-guide.md) explains how the source is organised
and what happens in one time step; [docs/algorithms/](docs/algorithms/README.md)
has one page per source file with flowcharts and debugging tips.

**Project status.** [CHANGELOG.md](CHANGELOG.md) lists the changes that alter
results; [docs/known-issues.md](docs/known-issues.md) lists known issues and
limits with the test or guide for each; [docs/decisions.md](docs/decisions.md)
records the decisions on scope and design; [docs/baseline.md](docs/baseline.md)
gives the test counts and run times of the present code;
[docs/feature-catalogue.md](docs/feature-catalogue.md) names, for each feature,
the test or script that validates it.

**Memory:** two copies of the populations plus one byte per cell for the
geometry: `2 × cells × Q × bytes + cells` (8 bytes for double, 4 for single).
For example 256³ D3Q19 needs 4.8 GiB in double and 2.4 GiB in single. A grid
that does not fit is rejected with a clear error before allocation.

## Validation

`ctest` runs the 16 C++ suites and the Python tests (about 20 minutes, mostly
the refined-grid suites, whose small grids are dominated by kernel launches). The VTK
tests read every file back with VTK's own `vtkXMLImageDataReader` (the reader
ParaView uses) and compare it value by value with the solver's arrays.

| Case | Reference | Result |
|---|---|---|
| Cylinder at Re = 100 (`examples/cylinder.py`) | St → 0.164–0.166 unconfined (Williamson 1996) | St = 0.240 / 0.191 / 0.176 at blockage 20 / 10 / 5 % |
| Taylor–Green vortex, all lattices × precisions × devices | exact decay | 0.13 % amplitude error |
| Vortex-induced vibration, spring-mounted cylinder, 1 DOF, ζ = 0, D = 20 (`examples/viv_cylinder.py`): Re = 150, m\* = 8/π, U\* = 3 / 4 / 5 / 6 / 7 / 8 | A/D = 0.075 / 0.551 / 0.520 / 0.459 / 0.370 / 0.084 (Ahn & Kallinderis case as computed by Qin et al. 2020, arXiv:2003.12186) | 0.075 / 0.553 / 0.491 / 0.411 / 0.316 / 0.075; locked in (f ≈ f_n) for U\* = 4–7 |
| Same, Re = 100, m\* = 10, U\* = 4 / 4.5 / 5 / 5.5 / 6 / 7 / 8 | onset near U\* ≈ 4.6 (Cheng, Lien & Dowell, arXiv:2406.04538); A/D ≈ 0.49 at U\* = 6 (Menon & Mittal 2020); 0.55–0.57 at U\* = 5 with 2 DOF | 0.03 / 0.04 / 0.51 / 0.50 / 0.47 / 0.31 / 0.13; f D/U = 0.193 at U\* = 5 (2-DOF references: 0.19) |
| Poiseuille channel, BGK vs TRT (Λ = 3/16) vs MRT, τ = 0.6 / 1 / 1.5 / 2.5 | exact parabola | BGK 3.7·10⁻³ … 7.9·10⁻² (grows with τ); TRT and MRT ≤ 4·10⁻⁹ for every τ, D2Q9 / D3Q19 / D3Q27 |
| Taylor–Green vortex with TRT and MRT, CPU and GPU | exact decay | 0.097 % amplitude error; CPU = GPU bit for bit |
| 3D Taylor–Green vortex, D3Q19 32³, Re = 19 200 | stability | BGK blows up; BGK or TRT + Smagorinsky (Cs = 0.17) stable, energy decays to 3 % / 2 % |
| Brinkman channel, low permeability, H = 32 → 64 | second-order convergence | BGK ratio 2.80 (τ-dependent wall error); TRT ratio 3.52 for every τ, error 5.1·10⁻³ at H = 32 (BGK 2.5·10⁻²) |
| Poiseuille channel (body force + walls), all lattices × precisions × devices | exact parabola | L2 error 2–4·10⁻⁴ |
| Couette flow (moving wall) | exact linear profile | 2·10⁻¹¹ |
| Lid-driven cavity, Re = 100, 128² | Ghia, Ghia & Shin (1982) | max deviation 0.5 % of lid speed |
| Inlet / outlet channel | mass balance, developed parabola | flux constant to 10⁻¹⁴; u_max/u_mean = 1.499 |
| Free slip: half channel vs full channel, D2Q9 / D3Q19 / D3Q27 (`docs/boundaries/boundary_check.py`) | full channel | equal to 3·10⁻¹⁴ |
| Partial slip, l_s = 0 / 1 / 4 / 16, TRT and BGK | exact Navier-slip Poiseuille | TRT ≤ 6·10⁻⁷, slip length exact; BGK 2–5·10⁻⁴ (bounce-back slip) |
| Parabolic inlet profile, pressure outlet; amplitude 1 + 0.5 sin(2πt/2000) | mass balance, parabola, a(t) | flux constant to 2·10⁻¹³, shape 2.4·10⁻³; flux / a(t) constant to 1.2·10⁻³ |
| Zero-gradient outlet, uniform inlet, free-slip channel | mass balance | flux constant to 10⁻¹⁴, density steady (with no-slip walls mass piles up: [guide §5](docs/boundaries/boundary-guide.md#5-zero-gradient-outlet-and-pressure-inlet)) |
| Pressure inlet + pressure outlet | Hagen–Poiseuille | flux constant to 10⁻¹²; profile 2·10⁻³ |
| Scalar walls: fixed flux, Robin h = 0.01 / 1 | exact linear profiles | 6·10⁻¹¹ / 5·10⁻¹³ / 3·10⁻¹³ |
| Scalar: diffusion of a sine mode, all lattices × precisions × devices | exact decay | 0.08–0.11 % amplitude error |
| Scalar: advection–diffusion in uniform flow | exact decay and drift | 0.25–0.4 % amplitude, ≤ 5·10⁻⁴ rad phase |
| Scalar: conduction between a hot and a cold wall | exact linear profile | 3·10⁻⁹ |
| Scalar: channel filled from the inlet | C = 1 everywhere | 1.4·10⁻³ (1.4·10⁻² in the outlet layer) |
| Scalar: insulated walls + shear flow | conservation | drift 5·10⁻¹³, no negative values |
| Heated square cavity, Pr = 0.71, Ra = 10³ / 10⁴ / 10⁵ (32² / 64² / 64²) | Nu = 1.118 / 2.243 / 4.519 (de Vahl Davis 1983) | −0.09 % / −0.01 % / −0.31 % (−0.05 % at 128²); single precision the same |
| Rayleigh–Bénard onset, rigid walls, H = 48 | Ra_c = 1707.76 (linear theory) | 1711.9 (+0.24 %) |
| Salt-finger onset: T + S, Lewis number 4, density ratio 2, H = 32 | Ra_S − Ra_T = 1707.76 → Ra_S,c = 3415.5 | 3436.3 (+0.6 %); stable with equal diffusivities |
| Refined grid, no refinement | regular solver | identical in double precision; 2.6·10⁻¹² in single |
| Refined grid: Couette, interfaces along / across the shear, block sizes 16 / 32 / 64 | exact linear profile | ≤ 1.1·10⁻⁵ of U |
| Refined grid: Poiseuille, interfaces along / across, 3 levels | exact parabola | ≤ 3.4·10⁻⁴ of u_max (uniform grid: 1.3·10⁻⁴) |
| Refined grid: start-up Poiseuille | series solution | ≤ 3.1·10⁻⁴ of u_max (uniform: 2.2·10⁻⁴) |
| Refined grid: cylinder at Re = 100, free-slip channel walls (`examples/cylinder_refined.py`) | uniform fine grid | `--levels 2`: St 0.1918 vs 0.1918, wake amplitude equal to 4 digits, 65 % of the cells |
| Refined grid: scalar, no refinement / conduction through an interface | regular solver / exact linear profile | identical / 6·10⁻¹⁰ |
| Porous: uniform medium, Darcy and Forchheimer, all lattices × precisions × devices | u = GK/ν; quadratic Forchheimer root | 10⁻⁶ (double), 10⁻⁴ (single) |
| Porous: Brinkman channel (ε = 0.6, K = 4) | cosh profile | 0.55 % of u_max; low K (r Δx ≈ 0.9) converges at 2nd order |
| Porous: clear fluid over a porous layer | exact coupled solution | 0.23 % / 0.58 % |
| Porous: block inside a refined box | regular solver on the fine grid | 9.7·10⁻⁴ |
| Refined grid: heated cavity Ra = 10⁴, hot and cold walls refined | Nu = 2.243 (de Vahl Davis) | 2.2446 (+0.07 %) |
| Two-phase: static droplet, 128², R = 12–32, W = 4, σ = 10⁻³ (`docs/multiphase/laplace.py`) | Δp = σ/R | density ratio 1: −6.1 … −7.2 % (discrete surface-tension force, −1.8 % at W = 8); ratio 1000: −2.5 … +0.9 %; spurious currents 1.9·10⁻⁶ / 9·10⁻⁹; ∫φ to 2·10⁻¹² |
| Two-phase: layered Poiseuille, viscosity ratio 10, h = 32 | diffuse-interface solution; sharp interface | 0.10 % (TRT 0.08 %); 7.6 % (4.2 % at h = 64) |
| Two-phase: Rayleigh–Taylor, At = 0.5, Re = 3000, a₀ = 0.01 L (`examples/rayleigh_taylor.py`) | linear growth rate; Goncharov (2002) bubble speed | −3.9 % (L = 128), −2.6 % (L = 256); bubble 1.03 / 0.98 / 0.99 × at t* = 2 / 3 / 4 (Re = 256) |
| Two-phase: rising bubble, Hysing et al. (2009) case 1 (ratio 10), D = 100 | V_max = 0.2417 at t = 0.921, y_c(3) = 1.0813 | 0.2430 at 0.87, 1.0787 |
| Two-phase: rising bubble, Hysing case 2 (ratio 1000) | y_c(3) = 1.13 | not reproduced: 0.93 (stable, rises too slowly); ratio 100 and 10 variants rise normally |
| ECS unit tests (`python/tests/test_ecs.py`, CPU and GPU, numpy and CuPy) | GMRES / hookstep on linear systems; Arnoldi on maps with known eigenvalues, odd-even modes left out; Newton on the conduction state and an open channel | all pass; Newton quadratic, conduction state to 10⁻¹², open channel steady to the tolerance |
| ECS: Rayleigh–Bénard onset, box 2H × H, Newton + Arnoldi, H = 16 / 32 (`examples/ecs_rbc_validation.py --H 16`) | Ra_c = 1707.76 at k_c = 3.117 (the box fixes k = π, slightly higher) | 1718.7 / 1710.9, second order; extrapolated 1708.3 |
| ECS: convection rolls at Ra = 2500 by Newton, H = 16 / 32 (same script) | long time stepping (30 diffusive times) | Nu 1.474809 vs 1.474807 / 1.474464 vs 1.474463 |
| ECS: unstable steady wake of a cylinder at Re = 100, D = 20, Newton + Arnoldi (`examples/ecs_cylinder.py --diameter 20`, GPU, about 7 min with CuPy) | nekecs (Nektar++, same domain 59 D × 49 D): recirculation 6.19 D, λ = 0.1270 ± 0.7407i U/D | 6.35 D (+2.6 %), λ = 0.1242 ± 0.7311i (growth −2.2 %, frequency −1.3 %), Ritz residual 1.3·10⁻⁷ |
| ECS: vortex-shedding periodic orbit of the cylinder at Re = 100, D = 20, Newton with period search (`examples/ecs_cylinder_orbit.py`, GPU, about 25 min) | nekecs: T = 5.98417 D/U (St 0.167108) | T = 5.99953 D/U (St 0.166680, +0.26 %), relative residual 4·10⁻¹², closure after 2 periods 2·10⁻¹¹, Floquet shift multiplier 0.999999 (residual 8·10⁻⁸); nekecs's 0.649, 0.579 ± 0.146i not reached: 120 Arnoldi steps find unconverged multipliers of modulus ≈ 0.95 first (probably weakly damped acoustic modes, unverified) |
| Adjoint: dot-product test ⟨J v, w⟩ = ⟨v, Jᵀw⟩, collision / streaming / step, D2Q9 and D3Q19, BGK and TRT (`tests/test_adjoint.cpp`) | exact transpose | worst 8.9·10⁻¹⁴ |
| Adjoint: one step against a complex-step NumPy reference (`docs/adjoint/adjoint_step_check.py`) | independent implementation | forward 1.1·10⁻¹⁵ after 400 steps; adjoint 3.8·10⁻¹⁶ (populations), 2.1·10⁻¹⁶ (α) |
| Adjoint: steady gradients of 6 objectives w.r.t. α, inlet velocity and outlet density, 2D BGK / TRT, 3D TRT, closed channel (`docs/adjoint/gradient_check.py`) | 4th-order central differences | 62 derivatives, worst 1.8·10⁻⁷ |
| Scalar adjoint: dot-product tests, D2Q9+D2Q5 and D3Q19+D3Q7, BGK and TRT, with and without buoyancy, CPU and GPU (`tests/test_scalar_adjoint.cpp`) | exact transpose | worst 1.5·10⁻¹⁴ |
| Scalar adjoint: steady gradients of Nusselt number, mean / point temperature, heat flux, w.r.t. α, diffusivity, wall temperature, forced and natural convection (`docs/adjoint/scalar_gradient_check.py`) | 4th-order central differences | 140 derivatives, worst 6.2·10⁻⁸ |
| Unsteady adjoint: N-step dot-product tests, D2Q9 / D3Q19, BGK / TRT, CPU and GPU (`tests/test_unsteady_adjoint.cpp`) | exact transpose | worst 5.7·10⁻¹⁵ |
| Unsteady adjoint: gradient of the time-averaged drag of a shedding cylinder, Re = 100 (`docs/adjoint/unsteady_check.py`) | 4th-order central differences | 6 derivatives (α, inlet, outlet, initial state), worst 2.2·10⁻⁹; checkpointed (K = 30) = stored to 7.9·10⁻¹⁶ |
| Shape adjoint: one-step dot-product tests for populations, marker positions and weights, link fractions; D2Q9 / D3Q19, BGK / TRT, CPU and GPU (`tests/test_shape_adjoint.cpp`) | exact transpose | worst 2.8·10⁻¹⁴ |
| Shape gradients of drag, lift, pressure drop and dissipation w.r.t. Fourier coefficients (2D IBM body, BGK / TRT; the same body with interpolated bounce-back) and ellipsoid semi-axes (3D IBM) (`docs/adjoint/shape_fd_check.py`) | 4th-order central differences | 72 derivatives; worst 5.1·10⁻⁷ (2D IBM), 2.6·10⁻¹⁰ (3D); three small pressure-drop components of the interpolated body 1.1–2.8·10⁻⁶ (round-off in J), 5.7·10⁻⁸ relative to the largest component |
| Shape optimization: minimum drag at fixed area, Re = 0.48, IBM (`docs/adjoint/shape_optimize.py`) | Pironneau (1974): 90° front wedge | C_D −7.6 %, converged; fore-aft symmetric, rounded ends (47° by a line fit): the wedge is not reproduced with 9 Fourier modes |
| Topology optimization: Borrvall–Petersson double pipe, L_x = 1 / 1.5 (`docs/adjoint/double_pipe.py`) | φ = 22.0956 / 23.5732 (Alexandersen 2023, FEM) | 22.27 / 24.15 (+0.8 % / +2.5 %), same layouts |

Mass is conserved to round-off: the relative drift stays below 10⁻¹² in double
precision and reaches 10⁻⁵–10⁻⁴ in single precision over long runs (measured
values in [docs/methods.md §3](docs/methods.md#3-populations-and-precision)).

## Performance

GPU and performance guide (memory layout, bandwidth limit, transfers, profiling): [docs/gpu-guide.md](docs/gpu-guide.md).

![Lattiflow speed, GPU vs CPU](docs/performance.png)

Measured with `lattiflow_run` (periodic shear wave, best of 3 runs) on an
NVIDIA RTX 2000 Ada (16 GB) and an Intel i9-14900 (32 threads), WSL2. MLUPS =
million lattice-cell updates per second. To repeat on your machine, after
`bash scripts/build.sh release` and inside the `LattiFlow` conda env:

```bash
bash scripts/bench_gpu_vs_cpu.sh      # about 20 min, writes docs/performance.csv
python scripts/plot_performance.py    # writes docs/performance.png
```

Largest grid of each lattice (all points are in [docs/performance.csv](docs/performance.csv)):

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
  (A100/H100) have full-rate FP64. On the CPU both precisions run at about the
  same speed (memory-bound).
- **Walls and body force** (the boundary-aware kernel) cost 2 % in single
  precision and 40 % in double, where the extra arithmetic counts.
- **Small grids:** 2D grids whose populations fit in the GPU's L2 cache run
  much faster in single precision (8,200–10,700 MLUPS at 256² and 512²).
- **CPU threads:** 32 threads was fastest on this machine (D2Q9 1024², double:
  96 / 162 / 147 / 194 / 196 MLUPS with 4 / 8 / 16 / 24 / 32 threads).
- The code restructure into one file per step (textbook `f`) kept the speed:
  0.98–1.07× the previous version on the same cases.

**Data-centre hardware** (same sweep, `lattiflow_run` built on the node with
`-march=native`; all points in [docs/performance_hpc.csv](docs/performance_hpc.csv)):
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
- The EPYC node is 7–10× the i9-14900. Its thread scan is noisy (D2Q9 2048²,
  double: 462 / 900 / 1,713 / 1,343 / 3,050 MLUPS with 16 / 32 / 64 / 96 / 126
  threads), so the CPU numbers are one sample of a shared node.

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
present and with 2 or 3 levels; on the CPU it matches the regular solver
(135–155 MLUPS on 512 × 256). Reading same-level neighbour blocks in place,
instead of copying them into halo cells, was what brought the GPU from 35 % to
this level. Block sizes 16, 32 and 64 give the same results; 32 was not
clearly faster than 16 within this GPU's run-to-run noise, so 16 (finer control
over where refinement goes) is the default. On small grids the refined solver's
extra kernel launches per step dominate: the 384 × 96 cylinder takes about
1.5× the time of the uniform fine grid (3.9 s vs 2.6 s in one session),
despite 56 % of the cells. The gain grows with the problem size and the
fraction of the domain left coarse.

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

## Project layout

```
Lattiflow/
├── include/lattiflow/lattiflow.hpp   public API (plain C++, no Kokkos needed)
├── include/lattiflow/vtk.hpp         VTK output: write_vtk(), VtkSeries
├── include/lattiflow/refined.hpp     block-refined solver API (RefinedSolver)
├── include/lattiflow/geometry.hpp    STL meshes, polygons, rasterisation
├── include/lattiflow/detail/         Kokkos kernels and velocity sets (internal)
├── src/lattiflow.cpp                 library: Kokkos setup, solver factory
├── src/vtk.cpp                       VTK XML ImageData / .pvd writer
├── src/mpi.cpp                       MPI domain decomposition of Solver (optional)
├── src/refined.cpp                   refined solver factory (dispatch on the lattice)
├── src/refined_<lattice>.cpp         refined kernels per lattice (block sizes 16 / 32 / 64)
├── python/lattiflow/__init__.py      Python API (lattiflow.Solver)
├── python/lattiflow/ecs.py           exact coherent structures: Newton, Arnoldi, continuation
├── python/lattiflow/adjoint.py       adjoint objectives (pressure drop, dissipation, drag, ...)
├── python/lattiflow/shape.py         shape sensitivities: IBM markers, interpolated links, Fourier bodies
├── python/lattiflow/optimize.py      topology optimization (density filter, MMA)
├── python/lattiflow/geometry.py      shapes on the grid: masks, channel, porous media, STL import
├── python/lattiflow/viz.py           Matplotlib plots (optional): speed, vorticity, streamlines, animation
├── python/src/bindings.cpp           nanobind bindings -> lattiflow._core
├── python/tests/                     pytest suite (API, physics, VTK read-back, ECS)
├── examples/run.cpp                  lattiflow_run: runner / benchmark
├── examples/cavity.cpp               lattiflow_cavity: lid-driven cavity vs Ghia et al.
├── examples/cylinder.py              flow past a cylinder (Python, vortex street, Strouhal)
├── examples/convection.py            Rayleigh–Bénard convection and salt fingers (Python)
├── examples/cylinder_refined.py      cylinder on a refined grid vs a uniform fine grid
├── examples/cylinder_refined_ibm.py  cylinder as an immersed body on a refined grid (fixed or towed)
├── examples/viv_cylinder.py          vortex-induced vibration of a spring-mounted cylinder (IBM)
├── examples/ecs_onset.py             Rayleigh–Bénard onset by Newton + Arnoldi (lattiflow.ecs)
├── examples/ecs_rbc_*.py             ECS validation: convection onset and rolls, unstable mode
├── examples/ecs_cylinder*.py         ECS validation: unstable cylinder wake, eigenmodes, plots
├── examples/adjoint_bend.py          topology optimization of a channel bend (adjoint + MMA)
├── tests/test_taylor_green.cpp       validation: periodic flow, all lattices/precisions/devices
├── tests/test_boundaries.cpp         validation: Poiseuille, Couette, cavity, inlet/outlet
├── tests/test_scalar.cpp             validation: passive scalar (diffusion, advection, walls)
├── tests/test_convection.cpp         validation: buoyancy (heated cavity, convection onsets)
├── tests/test_porous.cpp             validation: porous zones (Darcy, Forchheimer, Brinkman, layers)
├── tests/test_geometry.cpp           validation: bodies (Schäfer–Turek cylinder, sphere array)
├── tests/test_ibm.cpp                validation: immersed boundary (static, moving, rotating, spring-mounted bodies)
├── tests/test_refined.cpp            validation: refined grids (Couette, Poiseuille, 3 levels, mass)
├── tests/test_refined_3d.cpp         validation: refined grids in 3D (D3Q19, D3Q27)
├── tests/test_refined_ibm.cpp        validation: immersed bodies on refined grids
├── tests/test_mpi.cpp                 validation: MPI on 1, 2, 4 ranks = one device, bit for bit
├── tests/test_adjoint.cpp            validation: adjoint dot-product tests, gradients vs finite differences
├── tests/test_unsteady_adjoint.cpp   validation: N-step dot-product tests, checkpointing schedule and gradient
├── tests/test_scalar_adjoint.cpp     validation: scalar / buoyancy adjoint dot-product tests
├── tests/test_shape_adjoint.cpp      validation: shape adjoint dot-product tests (markers, links)
├── tests/test_checkpoint.cpp         validation: checkpoint and restart, bit for bit (both solvers)
├── scripts/setup_wsl_env.sh          one-time: conda env + Kokkos build
├── scripts/build.sh                  configure + build + test (add `release --no-test` to skip tests)
├── scripts/install_python.sh         pip install the Python package into the env (-e: editable)
├── pyproject.toml                    Python packaging (scikit-build-core + nanobind)
├── CMakePresets.json                 cmake --preset release | debug
├── docs/methods.md                   numerical methods (formulas, references)
├── docs/code-guide.md                how to read the source
├── docs/algorithms/                  one page per source file, with figures
├── docs/refined-ibm-guide.md         tutorial: immersed bodies on refined grids (+ docs/refined_ibm/ scripts)
├── docs/*.png                        images for this readme
├── third_party/                      Kokkos tarball, downloaded by setup (not in git)
└── backup/                           local copies of files before edits (not in git)
```

## Roadmap

Done items are struck through; the next steps of each line follow them.

1. ~~Library + runtime device/lattice/precision selection + MLUPS timing~~ (done)
2. ~~Walls, inlets/outlets, body force; Poiseuille + cavity validation~~ (done) ·
   ~~boundary catalogue: free and partial slip, inlet profiles with a
   time-varying amplitude, zero-gradient outlet, pressure inlet, scalar fixed
   flux and Robin walls~~ (done; both solvers, MPI) · next: non-reflecting
   characteristic (LODI) boundaries, slip on curved walls
3. ~~Python package: `pip install`, NumPy in/out~~ (done) · ~~zero-copy GPU
   arrays for CuPy/PyTorch, point probes (avoid copying whole fields)~~ (done;
   `RefinedSolver`: one level at a time)
4. ~~VTK output for ParaView~~ (done) · possible later: compressed / parallel (MPI) VTK files
5. ~~Scalar transport on D2Q5 / D3Q7, carried by the flow~~ (done) ·
   ~~Boussinesq buoyancy with several scalars (thermal and double-diffusive
   convection)~~ (done) · ~~scalars fused into the flow kernel~~ (done) ·
   possible next: a second-order outflow condition
6. Static grid refinement (`RefinedSolver`): ~~2D, blocks + halo, several levels,
   boxes + refine-near-boundaries, validated~~ (done) · ~~3D (D3Q19 / D3Q27)~~
   (done) · ~~scalars and buoyancy on refined grids~~ (done) · ~~VTK output
   (one ImageData per level, hidden ghost cells)~~ (done) · ~~TRT / MRT /
   Smagorinsky LES, zero-copy arrays and probes~~ (done) · ~~IBM bodies with
   prescribed motion~~ (done) · next: spring-mounted bodies, multiphase, MPI
   on refined grids
7. Physics extensions: ~~porous media (REV Brinkman–Forchheimer zones)~~ (done) ·
   ~~bodies from STL / polygons with interpolated bounce-back, force and torque~~
   (done) · ~~immersed boundary method, bodies with prescribed motion~~ (done) ·
   ~~multiphase flow (phase field)~~ (done; regular `Solver`, dynamic flows
   validated to density ratio 100) · ~~spring-mounted bodies (FSI), validated
   in 2D (VIV of a cylinder)~~ (done) · ~~IBM on refined grids (prescribed
   motion)~~ (done) · next: free rigid bodies (6 DOF), spring-mounted bodies
   and phase field on refined grids, contact angles
8. Exact coherent structures (`lattiflow.ecs`): ~~Newton–Krylov search for
   equilibria, Arnoldi stability, parameter continuation, GPU Krylov vectors~~
   (done) · ~~periodic orbits (period search, Floquet multipliers)~~ (done;
   cylinder shedding period within 0.26 % of nekecs) · ~~travelling waves and
   relative periodic orbits (shift search), symmetry constraints
   (reflections)~~ (done; relative periodic orbit of double-diffusive
   convection in a test) · ~~continuation of travelling waves and orbits,
   with stability along the branch~~ (done) · next: Floquet multipliers of
   the cylinder orbit (acoustic LB modes hide the physical ones), moving walls
   with the local density, 3D validation
9. Collision and parallelism: ~~TRT, MRT (D2Q9, D3Q19), Smagorinsky LES~~
   (done; also on refined grids) · ~~MPI~~ (done; uniform `Solver` only, slabs
   in x) · ~~HRR collision~~ (done; uniform solver, not refined or MPI) · next: cumulant
   collision, MPI for refined grids
10. Adjoint and optimization: ~~discrete adjoint of the uniform `Solver`
   (BGK / TRT, walls, inlets, outlets, Brinkman design field), steady
   gradients of drag, pressure drop, dissipation, flow rate and profile
   objectives, topology optimization with MMA~~ (done; Borrvall–Petersson
   double pipe within 0.8 % / 2.5 % of Alexandersen 2023, see
   [docs/adjoint-guide.md §12](docs/adjoint-guide.md#12-how-to-use-it-in-lattiflow))
   · ~~time-dependent adjoint with binomial checkpointing, exact JVP / VJP
   for ECS~~ (done, [§13](docs/adjoint-guide.md#13-unsteady-adjoint-and-checkpointing))
   · ~~scalar / buoyancy adjoint, per-cell diffusivity design field, heat
   objectives~~ (done, [§14](docs/adjoint-guide.md#14-scalars-buoyancy-and-heat-transfer-optimization))
   · ~~shape sensitivities of IBM markers and interpolated bounce-back links,
   drag minimization at fixed area~~ (done, [§15](docs/adjoint-guide.md#15-shape-sensitivities))
   · next: a converged heat-sink optimization (`lattiflow.heat` oscillates at
   large conductivity penalties), unsteady adjoint with scalars, unsteady
   shape adjoint (moving bodies), MPI / refined grids (also for shape
   sensitivities)

## License

MIT, see [LICENSE](LICENSE).
