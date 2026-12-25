# LattiFlow

**Fast GPU lattice Boltzmann framework for flow physics, stability analysis and
optimization, driven from Python or C++.**

LattiFlow is a lattice Boltzmann framework for GPUs and CPUs, built on
[Kokkos](https://kokkos.org). Besides time stepping, it finds steady states and
periodic orbits, their stability and how they change with a parameter, and
computes gradients for optimization, all with the solver running on the
device. It is driven from Python with NumPy arrays or through a small C++ API.

::::{grid} 1 3 3 3
:gutter: 2

:::{grid-item}
```{button-ref} getting-started/index
:ref-type: doc
:color: primary
:expand:

Get started
```
:::

:::{grid-item}
```{button-link} https://github.com/duc-nguyen1410/LattiFlow
:color: secondary
:outline:
:expand:

View on GitHub
```
:::

:::{grid-item}
```{button-ref} examples/index
:ref-type: doc
:color: secondary
:outline:
:expand:

Example gallery
```
:::
::::

![Cylinder wake in 2D, Rayleigh–Bénard convection and salt fingers in 3D](lattiflow3d.gif)

*Top: vorticity behind a cylinder. Bottom: the temperature (left) and salinity
(right) fields drawn as volumes, with values near the mean transparent. All
three ran in single precision on one RTX 2000 Ada; the commands are in the
[example gallery](examples/index.md).*

## Install

::::{tab-set}

:::{tab-item} From source
Linux or WSL2 on Windows, an NVIDIA GPU with its driver, `git`, and
[Miniforge](https://github.com/conda-forge/miniforge) installed in
`~/miniforge3`. No `sudo` needed.

```bash
git clone https://github.com/duc-nguyen1410/LattiFlow.git
cd LattiFlow
bash scripts/setup_wsl_env.sh             # one-time: conda env + Kokkos
bash scripts/build.sh release --no-test   # build only
bash scripts/install_python.sh            # Python package into the LattiFlow env
```

Each step is explained in [Installation](getting-started/installation.md).
:::

:::{tab-item} pip
```bash
pip install lattiflow
```

This is the CPU build. On x86-64 processors pip installs a ready-made wheel, so
no compiler, no conda and no Kokkos are needed:

- Linux, and Windows with WSL2: Python 3.10 and newer (OpenMP threads);
- Windows itself: Python 3.12 and newer (C++ threads). It gives the same results
  but is several times slower than the Linux wheel on the same machine, so for
  long runs on Windows use WSL2.

On other systems pip compiles the code, which needs a C++20 compiler and takes
several minutes; it downloads Kokkos itself.

The wheel is built for any x86-64 processor, so it is somewhat slower than a
build from source tuned for your machine. For a GPU build, build from source.
:::

:::{tab-item} conda
A conda-forge package has been submitted and is under review. Until it is
accepted, use pip or build from source.
:::

::::

## A first simulation

Flow past a cylinder at Reynolds number 100 in a channel 20 diameters long and
5 diameters high. The diameter, the inflow speed and the density are 1, so the
results are dimensionless; with values in metres, m/s and kg/m³ the same script
works in SI units:

```python
import lattiflow as lf

Re = 100.0                      # Reynolds number = U D / viscosity, with U = D = 1 below
U_ref = 1.0                     # reference velocity: the inflow speed

sim = lf.Simulation(
    x=(-5, 15), y=(-2.5, 2.5),  # domain: (min, max) along each axis
    ref_length=1.0, cells=20,   # reference length: the diameter, 20 cells across it
    ref_velocity=U_ref,
    viscosity=1.0 / Re,         # kinematic viscosity, from the Reynolds number
    periodic=(False, False))    # no periodic axis: the y faces are walls
sim.set_boundary("x-", "velocity", velocity=(U_ref, 0.0))  # inlet
sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)  # outlet
sim.set_velocity((U_ref, 0.05))  # initial velocity; the small cross-flow starts the vortex shedding
cylinder = sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5))

sim.run(time=100.0)             # 100 time units, each D / U
```

Full script to run this case and plot the results: [`examples/cylinder.py`](../examples/cylinder.py).

![Vorticity behind a cylinder at Re = 100](cylinder.png)

`sim.force(cylinder)`, `sim.velocity()` and `sim.pressure()` return the
results, the fields as NumPy arrays. `Simulation` chooses the cell size and the
time step and builds the solver. The [quick start](getting-started/quickstart.md)
explains it, the lower level in lattice units (`Solver`) and the C++ interface.

## What is in it

The [feature status](feature-status.md) page lists which features are stable,
which are experimental, and what is not included.

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Equations and their terms
:link: user-guide/equations
:link-type: doc

Your equations, term by term: forces, buoyancy, rotation, drag, sources,
backgrounds, sponges and boundary conditions, with the call for each.
:::

:::{grid-item-card} Students
:link: students/index
:link-type: doc

New to the method: the LBM in 30 minutes, seven notebooks with solved
exercises, pitfalls, glossary.
:::

:::{grid-item-card} LBM fundamentals
:link: lbm-guide
:link-type: doc

Kinetic theory to the code's time step: lattices, equilibrium, streaming,
units, boundaries.
:::

:::{grid-item-card} Collision operators
:link: collision-guide
:link-type: doc

BGK, TRT, MRT, HRR and Smagorinsky LES: when to use which, stability and
accuracy.
:::

:::{grid-item-card} Boundaries and outlets
:link: boundaries/boundary-guide
:link-type: doc

Slip walls, inlet profiles, pressure and convective outlets, scalar fluxes.
:::

:::{grid-item-card} Scalars, buoyancy and porous media
:link: scalar-porous-guide
:link-type: doc

Advection–diffusion, Boussinesq convection, Brinkman–Forchheimer zones.
:::

:::{grid-item-card} Two-phase flow
:link: multiphase-guide
:link-type: doc

Conservative phase field and its hydrodynamics.
:::

:::{grid-item-card} Bodies and grid refinement
:link: refined-ibm-guide
:link-type: doc

Immersed bodies with prescribed motion or on springs on the block-refined solver.
:::

:::{grid-item-card} Exact coherent structures
:link: ecs-guide
:link-type: doc

Newton–Krylov, Arnoldi, continuation, periodic orbits, symmetries; cylinder
bifurcation diagram.
:::

:::{grid-item-card} Adjoint and optimization
:link: adjoint-guide
:link-type: doc

Adjoint of the LB step, objectives, gradient checks, topology optimization,
shape sensitivities.
:::

:::{grid-item-card} Post-processing
:link: post-guide
:link-type: doc

Derivatives, vortex criteria, statistics, spectra, probes, VTK.
:::

:::{grid-item-card} GPUs and CPUs
:link: gpu-guide
:link-type: doc

Memory layout, bandwidth limit, transfers, profiling, tuning.
:::

:::{grid-item-card} MPI
:link: mpi-guide
:link-type: doc

Paused, not tested with new versions: slab decomposition, halo exchange, running on several ranks.
:::

:::{grid-item-card} Methods and code
:link: methodology/index
:link-type: doc

Every algorithm with formulas, parameters, limitations and code location; one
page per source file.
:::

::::

## How to cite

There is no `CITATION.cff` file yet. Until it exists, cite the repository,
<https://github.com/duc-nguyen1410/LattiFlow>, with the version or commit you
used.

## Licence

MIT, see [LICENSE](../LICENSE).

```{toctree}
:hidden:
:maxdepth: 2

Get started <getting-started/index>
For students <students/index>
examples/index
user-guide/index
Methods <methodology/index>
API <api/index>
workflows/index
developer/index
resources/index
```
