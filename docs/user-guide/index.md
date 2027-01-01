# User guide

Start with [Equations and their terms](equations.md): every term of the equations
(forces, buoyancy, rotation, drag, sources, backgrounds, sponges), the boundary
conditions, and the call that adds each. [Features at a glance](features.md) lists
what LattiFlow does in one page.

```{image} ../pictures/user_guide_map.png
:alt: The lines of a script in eight groups, each with an arrow to the page of the user guide that explains it: physical units, grid refinement, equations and their terms, boundary catalogue, bodies, preflight checks, running a simulation, post-processing
:width: 100%
:target: ../_images/user_guide_map.png
```

*The parts of a script and the page that explains each. The tables below link every page. Click the
picture to enlarge it.*

## Usage by feature

Short pages: the calls, their options and the accuracy to expect.

| Page | Covers |
|---|---|
| [Equations and their terms](equations.md) | each term of your equations and the call that adds it; boundary and initial conditions |
| [Domains](domains.md) | which domains work; bends, pipes, vessels and channels in any direction, with two scripts and checks |
| [Write your own terms](own-terms.md) | a reaction, a viscosity, a force or a source that no call offers, as a short Python function: how to write, check and correct it |
| [Ready formulas for your field](ready-formulas.md) | blood, mud, water and air, chemistry, plankton, patterns, the sea, the mantle, wind and smoke, heating, packed beds, small channels |
| [What works together](combinations.md) | the pairs of features that do not work in one run, with the reason and a way out |
| [Features at a glance](features.md) | highlights, the feature table, the method in one paragraph |
| [Scalars and buoyancy](scalars.md) | `add_scalar`, scalar boundaries, warm shapes, finer cells for salt, Boussinesq buoyancy, notes on accuracy |
| [Ice that melts and freezes](ice.md) | `add_ice`: a melting ball, ice on a lake in metres and °C, water that is heaviest at 4 °C, salt water, flat ice on the sea |
| [Bodies](bodies.md) | `add_geometry` for STL files and polygons, force and torque; bodies that move, sit on springs, are turned by the flow or fall freely |
| [Dye and grains](particles.md) | `add_particles`: points that go with the flow, sand that sinks |
| [Porous media](porous-media.md) | `add_porous`, pore scale and REV scale, accuracy |
| [Two-phase flow](two-phase.md) | `add_phase_field`, parameters, accuracy |
| [Grid refinement](grid-refinement.md) | `RefinedSolver`: how it works, scalars, collision, probes, accuracy |
| [ParaView output](paraview-output.md) | `write_vtk`, `vtk_series`, files of refined grids |
| [Running a simulation](running.md) | the run manager `lattiflow.runner`: schedules, callbacks, progress lines, output on a schedule, automatic checkpoints and pickup |
| [Preflight checks](preflight.md) | `lattiflow.check`: relaxation time, Mach number, memory, cell updates, thin grids; the thresholds |
| [Checkpoint and restart](checkpoint.md) | `save_checkpoint`, `load_checkpoint`, what the file holds |
| [Post-processing](post-processing.md) | which call answers which question about the flow: fields, numbers, profiles, spectra, signals in time |

## Guides

Each guide derives its method step by step and ends in checks that run from a
fresh clone.

| Guide | Covers |
|---|---|
| [LBM fundamentals](../lbm-guide.md) | kinetic theory to the code's time step: lattices, equilibrium, streaming, units, boundaries |
| [Physical units](../units-guide.md) | the front end that takes metres, seconds and pascals: `Simulation` and `Units`, conversion table, limits |
| [Collision operators](../collision-guide.md) | BGK, TRT, MRT, HRR and Smagorinsky LES: when to use which, stability and accuracy |
| [Boundary catalogue](../boundaries/boundary-guide.md) | slip walls, inlet profiles, outlets and scalar fluxes |
| [Open outlets and moving walls](../boundaries/outflow-guide.md) | pressure vs convective outflow, reflections, moving walls with the local density |
| [Shapes on the grid](../geometry-guide.md) | masks and id arrays: shapes, a channel in one call, random porous media, STL import |
| [Scalars, buoyancy and porous media](../scalar-porous-guide.md) | advection–diffusion, Boussinesq convection, Brinkman–Forchheimer zones |
| [Scalar source terms and sponge layers](../source-sponge-guide.md) | sources in the scalar equation (background gradients, stratified flow in perturbation form), absorbing layers with constant or profile targets |
| [Two-phase flow](../multiphase-guide.md) | conservative phase field and its hydrodynamics ([validation scripts](../multiphase/README.md)) |
| [Immersed bodies on refined grids](../refined-ibm-guide.md) | IBM bodies with prescribed motion or on springs on the block-refined solver |
| [Vortex-induced vibration](../viv/README.md) | data and script behind the sweep of a spring-mounted cylinder |
| [Post-processing](../post-guide.md) | derivatives, vortex criteria, statistics, spectra, probes, VTK |
| [Plotting](../viz-guide.md) | Matplotlib helpers: speed, vorticity, streamlines, scalars, convergence, animation |
| [GPUs and CPUs](../gpu-guide.md) | memory layout, bandwidth limit, transfers, profiling, tuning |
| [MPI](../mpi-guide.md) (paused) | slab decomposition, halo exchange, running on several ranks |

The guides on exact coherent structures and on the adjoint are under
[Workflows](../workflows/index.md). Which features are stable and which are
experimental is on the [feature status](../feature-status.md) page.

```{toctree}
:caption: Usage by feature
:maxdepth: 1

Equations and their terms <equations>
Domains <domains>
Write your own terms <own-terms>
Ready formulas for your field <ready-formulas>
What works together <combinations>
Features at a glance <features>
Scalars and buoyancy <scalars>
Ice that melts and freezes <ice>
Bodies <bodies>
Dye and grains <particles>
Porous media <porous-media>
Two-phase flow <two-phase>
Grid refinement <grid-refinement>
Preflight checks <preflight>
Running a simulation: schedules, output, checkpoints <running>
ParaView output <paraview-output>
Checkpoint and restart <checkpoint>
Post-processing <post-processing>
```

```{toctree}
:caption: Fundamentals
:maxdepth: 1

LBM fundamentals <../lbm-guide>
Physical units <../units-guide>
Collision operators <../collision-guide>
```

```{toctree}
:caption: Boundaries
:maxdepth: 1

Boundary catalogue <../boundaries/boundary-guide>
Open outlets and moving walls <../boundaries/outflow-guide>
Shapes on the grid <../geometry-guide>
```

```{toctree}
:caption: Physics
:maxdepth: 1

Scalars, buoyancy and porous media <../scalar-porous-guide>
Scalar source terms and sponge layers <../source-sponge-guide>
Two-phase flow <../multiphase-guide>
Two-phase validation scripts <../multiphase/README>
```

```{toctree}
:caption: Bodies and grid refinement
:maxdepth: 1

Immersed bodies on refined grids <../refined-ibm-guide>
Vortex-induced vibration <../viv/README>
```

```{toctree}
:caption: Output and analysis
:maxdepth: 1

Post-processing <../post-guide>
Plotting <../viz-guide>
```

```{toctree}
:caption: Performance and parallel runs
:maxdepth: 1

GPUs and CPUs <../gpu-guide>
MPI <../mpi-guide>
```
