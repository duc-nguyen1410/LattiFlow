<h1 align="center">Lattiflow</h1>

<p align="center">
<b>Fast GPU lattice Boltzmann framework for flow physics, stability analysis and optimization,<br>
driven from Python or C++.</b>
</p>

<p align="center">
<a href="https://pypi.org/project/lattiflow/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/lattiflow.svg"></a>
<a href="https://github.com/duc-nguyen1410/LattiFlow/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/duc-nguyen1410/LattiFlow/actions/workflows/ci.yml/badge.svg?branch=development"></a>
<a href="https://duc-nguyen1410.github.io/LattiFlow/"><img alt="Documentation" src="https://img.shields.io/badge/docs-online-blue.svg"></a>
<a href="https://github.com/duc-nguyen1410/LattiFlow/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
<img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-informational.svg">
<img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-informational.svg">
<img alt="Kokkos 5.1: CUDA and OpenMP" src="https://img.shields.io/badge/Kokkos%205.1-CUDA%20%7C%20OpenMP-informational.svg">
</p>

<p align="center">
<b><a href="https://duc-nguyen1410.github.io/LattiFlow/">Documentation</a></b> ·
<a href="https://pypi.org/project/lattiflow/">PyPI</a> ·
<a href="https://github.com/duc-nguyen1410/LattiFlow/blob/main/CHANGELOG.md">Changelog</a>
</p>

Lattiflow is a lattice Boltzmann framework for GPUs and CPUs, built on
[Kokkos](https://kokkos.org). Besides time stepping, it finds steady states and
periodic orbits, their stability and how they change with a parameter, and
computes gradients for optimization, all with the solver running on the
device. It is driven from Python with NumPy arrays or through a small C++ API.

<p align="center">
<img alt="Cylinder wake in 2D, Rayleigh–Bénard convection and salt fingers in 3D" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/lattiflow3d.gif" width="100%">
</p>

*Top: vorticity behind a cylinder. Bottom: temperature in Rayleigh–Bénard
convection (left) and salinity in salt fingers (right), in 3D. All three ran
in single precision on one RTX 2000 Ada; the
[example gallery](https://duc-nguyen1410.github.io/LattiFlow/examples/index.html)
has the commands.*

## What it does

- **One code for laptop and cluster.** The same source runs on GPUs (CUDA) and
  CPUs (OpenMP) through Kokkos, and on several ranks with MPI. Device and
  precision (single or double) are chosen at run time.
- **Flow solver.** D2Q9, D3Q19 and D3Q27 lattices; BGK, TRT, MRT and HRR
  collisions with Smagorinsky LES; walls, slip, inlets, pressure and
  convective outlets.
- **More physics in the same solver.** Scalars with buoyancy, source terms and
  sponge layers, porous media, two-phase flow (phase field), bodies by
  interpolated bounce-back or immersed boundaries (moving, or on springs), and
  static grid refinement.
- **Scripts that read like your equations.** One call per term, with the
  coefficient you have in front of it, and fields by name: `sim["u"]`,
  `sim["T"]`. [Every term and its call](https://duc-nguyen1410.github.io/LattiFlow/dev/user-guide/equations.html)
  (development version).
- **Dynamical-systems tools.** Newton–Krylov for steady states and periodic
  orbits, Arnoldi stability, continuation in a parameter and symmetries, all
  running the solver itself on the GPU.
- **Gradients and optimization.** A discrete adjoint of the solver gives
  gradients of drag, pressure drop, dissipation or flow rate with respect to a
  design field or the shape of a body, and drives topology and shape
  optimization.
- **Python and C++ on equal terms.** NumPy in and out, GPU fields handed to
  CuPy or PyTorch without a copy, a front end that takes metres, seconds and
  pascals, and a check of the setup before a long run.
- **Analysis and output.** Derivatives, vortex criteria, time averages,
  spectra and probes are computed on the device; VTK files for ParaView;
  checkpoints that restart bit for bit.
- **Documented down to the derivations.** Guides derive each method and every
  command in them runs from a fresh clone; the numbers come from committed
  scripts.

The full list is on the page
[Features at a glance](https://duc-nguyen1410.github.io/LattiFlow/user-guide/features.html).

## Installation

```bash
pip install lattiflow
```

This is the CPU build. On x86-64 processors pip installs a ready-made wheel: no
compiler, no conda and no Kokkos are needed.

- Linux, and Windows with WSL2: Python 3.10 and newer (OpenMP threads).
- Windows itself: Python 3.12 and newer (C++ threads). It gives the same
  results but is several times slower than the Linux wheel on the same
  machine, so for long runs on Windows use WSL2.

On other systems pip compiles the code, which needs a C++20 compiler and takes
several minutes; it downloads Kokkos itself.

For a GPU, build from source: one script sets up a conda environment with
Kokkos (CUDA and OpenMP), a second one builds and tests. The steps are on the
[installation page](https://duc-nguyen1410.github.io/LattiFlow/getting-started/installation.html).

## A first simulation

Flow past a cylinder at Reynolds number 100 in a channel 20 diameters long and
5 diameters high. The diameter, the inflow speed and the density are 1, so the
results are dimensionless; with values in metres, m/s and kg/m³ the same script
works in SI units:

```python
import lattiflow

Re = 100.0                      # Reynolds number = U D / viscosity, with U = D = 1 below

sim = lattiflow.Simulation(
    x=(-5, 15), y=(-2.5, 2.5),  # domain: (min, max) along each axis
    length=1.0, cells=20,       # reference length: the diameter, 20 cells across it
    velocity=1.0,               # reference velocity: the inflow speed
    viscosity=1.0 / Re,         # kinematic viscosity, from the Reynolds number
    density=1.0,
    periodic=(False, False))    # no periodic axis: the y faces are walls
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))    # inlet
sim.set_boundary("x+", "pressure", pressure=0.0)           # outlet
sim.set_velocity((1.0, 0.05))  # initial velocity; the small cross-flow starts the vortex shedding
cylinder = sim.add_geometry(lattiflow.circle(centre=(0.0, 0.0), radius=0.5))
print(sim)                    # the cell size, time step and relaxation time it chose

for _ in range(6):            # 60 times D / U in all, one line of output per 10
    sim.run(time=10.0)
    drag, lift = sim.force(cylinder)                       # per unit length of cylinder
    print(f"t = {sim.time:.1f}: drag coefficient {2 * drag:.3f}, lift coefficient {2 * lift:+.3f}")
u = sim.velocity()            # NumPy array of shape (2, 400, 100)
p = sim.pressure()            # relative to the outlet
```

<p align="center">
<img alt="Vorticity behind a cylinder at Re = 100" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/cylinder.png" width="80%">
</p>

*Flow past a cylinder at Re = 100: the vorticity, from `examples/cylinder.py`, which is the example above with 40 cells across the diameter.*

The run is 24 000 time steps on 400 × 100 cells. With the CPU build it takes a
few minutes; `sim.run(time=5.0)` is enough for a first test.

`Simulation` chooses the cell size and the time step and builds the solver.
Below it, `lattiflow.Solver` works in lattice units and gives access to
everything in the library; the
[quick start](https://duc-nguyen1410.github.io/LattiFlow/getting-started/quickstart.html)
shows both, and the C++ API.

## Documentation

The documentation is at <https://duc-nguyen1410.github.io/LattiFlow/>.

| | |
|---|---|
| [Getting started](https://duc-nguyen1410.github.io/LattiFlow/getting-started/index.html) | installation, quick start in Python and C++, GPUs, CPUs and MPI |
| [Examples](https://duc-nguyen1410.github.io/LattiFlow/examples/index.html) | complete cases with their commands and figures |
| [User guide](https://duc-nguyen1410.github.io/LattiFlow/user-guide/index.html) | usage by feature, and guides that derive and validate each method |
| [Workflows](https://duc-nguyen1410.github.io/LattiFlow/workflows/index.html) | exact coherent structures, adjoint and optimization |
| [Methods](https://duc-nguyen1410.github.io/LattiFlow/methodology/index.html) | every algorithm with formulas and references; one page per source file |
| [API reference](https://duc-nguyen1410.github.io/LattiFlow/api/index.html) | Python and C++ |
| [Validation](https://duc-nguyen1410.github.io/LattiFlow/resources/validation.html) | every validation case with its reference and result |
| [Performance](https://duc-nguyen1410.github.io/LattiFlow/resources/performance.html) | measured speed on GPUs and CPUs |

## Status

Lattiflow is released on [PyPI](https://pypi.org/project/lattiflow/); the
[changelog](https://github.com/duc-nguyen1410/LattiFlow/blob/main/CHANGELOG.md) lists what each version added. The uniform solver, its boundaries,
collision operators, scalars and buoyancy are checked against exact solutions
and published benchmarks in the test suites. The refined solver is a research
solver, and some features have no reference comparison yet (for example
spring-mounted bodies and convection in 3D, and two-phase flows that move at
density ratios above 100). The
[feature status page](https://duc-nguyen1410.github.io/LattiFlow/feature-status.html)
lists the stable and the experimental features and what is not included.

- [Changelog](https://github.com/duc-nguyen1410/LattiFlow/blob/main/CHANGELOG.md):
  the changes that alter results.
- [Known issues and limits](https://duc-nguyen1410.github.io/LattiFlow/known-issues.html),
  with the test or guide for each.
- [Feature catalogue](https://duc-nguyen1410.github.io/LattiFlow/feature-catalogue.html):
  for each feature, the test or script that validates it.
- [Roadmap](https://duc-nguyen1410.github.io/LattiFlow/resources/roadmap.html):
  what is done and what comes next.
- [Contributing](https://github.com/duc-nguyen1410/LattiFlow/blob/main/CONTRIBUTING.md):
  how to build, test and send a change.

## License

MIT, see [LICENSE](https://github.com/duc-nguyen1410/LattiFlow/blob/main/LICENSE).
