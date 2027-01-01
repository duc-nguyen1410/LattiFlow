# User guide

New here? Read [Equations and their terms](equations.md) first: every term of the equations, and the call that
sets it. [Models at a glance](features.md) shows what LattiFlow can compute, with one picture for each model.

```{image} ../pictures/user_guide_map.png
:alt: The lines of a script in eight groups, each with an arrow to the page of the user guide that explains it: physical units, grid refinement, equations and their terms, walls, inlets and outlets, bodies, checks before a run, running a simulation, post-processing
:width: 100%
:target: ../_images/user_guide_map.png
```

*The parts of a script and the page that explains each. Click the picture to enlarge it.*

The pages stand in the order of the work, and each one starts with the calls. The column *In depth* names the
longer pages of a topic. Most of them are tutorials, which derive the method step by step and end in checks that
run from a fresh clone. In the menu they fold out below their topic.

## Set up a case

| Page | Covers | In depth |
|---|---|---|
| [Equations and their terms](equations.md) | each term of your equations and the call that adds it; boundary and initial conditions |  |
| [Physical units](../units-guide.md) | the front end that takes metres, seconds and pascals: `Simulation` and `Units`, conversion table, limits |  |
| [Domains](domains.md) | which domains work; bends, pipes, vessels and channels in any direction, with two scripts and checks |  |
| [Walls, inlets and outlets](../boundaries/boundary-guide.md) | slip walls, inlet profiles, outlets and scalar fluxes | [Open outlets and moving walls](../boundaries/outflow-guide.md) |
| [Write your own terms](own-terms.md) | a reaction, a viscosity, a force or a source that no call offers, as a short Python function: how to write, check and correct it |  |
| [Ready formulas for your field](ready-formulas.md) | blood, mud, water and air, chemistry, plankton, patterns, the sea, the mantle, wind and smoke, heating, packed beds, small channels |  |
| [Checks before a run](preflight.md) | `lattiflow.check`: relaxation time, Mach number, memory, cell updates, thin grids; the thresholds |  |

## Models

| Page | Covers | In depth |
|---|---|---|
| [Models at a glance](features.md) | every model on a card: a picture, what it does, the call; below the cards the table of all features |  |
| [Collision models and turbulence](../collision-guide.md) | BGK, TRT, MRT, HRR and Smagorinsky LES: when to use which, stability and accuracy |  |
| [Heat, salt and other scalars](scalars.md) | `add_scalar`, scalar boundaries, warm shapes, finer cells for salt, Boussinesq buoyancy, notes on accuracy | [Tutorial: scalars, buoyancy, porous media](../scalar-porous-guide.md), [Sources and sponge layers](../source-sponge-guide.md) |
| [Ice](ice.md) | `add_ice`: a melting ball, ice on a lake in metres and °C, water that is heaviest at 4 °C, salt water, flat ice on the sea |  |
| [Two-phase flow](two-phase.md) | `add_phase_field`, parameters, accuracy | [Tutorial](../multiphase-guide.md), [Validation scripts](../multiphase/README.md) |
| [Porous media](porous-media.md) | `add_porous`, pore scale and REV scale, accuracy |  |
| [Bodies](bodies.md) | `add_geometry` for STL files and polygons, force and torque; bodies that move, sit on springs, are turned by the flow or fall freely | [Shapes on the grid](../geometry-guide.md), [Immersed bodies on refined grids](../refined-ibm-guide.md), [Cylinder on springs: data](../viv/README.md) |
| [Dye and grains](particles.md) | `add_particles`: points that go with the flow, sand that sinks |  |
| [What works together](combinations.md) | the pairs of features that do not work in one run, with the reason and a way out |  |

## Grid and speed

| Page | Covers |
|---|---|
| [Grid refinement](grid-refinement.md) | `RefinedSolver`: how it works, scalars, collision, probes, accuracy |
| [GPUs and CPUs](../gpu-guide.md) | memory layout, bandwidth limit, transfers, profiling, tuning |
| [MPI (paused)](../mpi-guide.md) | slab decomposition, halo exchange, running on several ranks |

## Run and look at results

| Page | Covers | In depth |
|---|---|---|
| [Running a simulation](running.md) | the run manager `lattiflow.runner`: schedules, callbacks, progress lines, output on a schedule, automatic checkpoints and pickup |  |
| [ParaView output](paraview-output.md) | `write_vtk`, `vtk_series`, files of refined grids |  |
| [Checkpoint and restart](checkpoint.md) | `save_checkpoint`, `load_checkpoint`, what the file holds |  |
| [Post-processing](post-processing.md) | which call answers which question about the flow: fields, numbers, profiles, spectra, signals in time | [Tutorial](../post-guide.md) |
| [Plotting](../viz-guide.md) | Matplotlib helpers: speed, vorticity, streamlines, scalars, convergence, animation |  |

## Optimize and analyse

| Page | Covers | In depth |
|---|---|---|
| [Adjoint optimization](../workflows/adjoint-usage.md) | gradients of drag, pressure loss or heat, and the optimization of shapes and layouts | [Tutorial](../adjoint-guide.md) |
| [Steady states and stability](../workflows/ecs-usage.md) | steady flows and periodic orbits by Newton's method, their stability, bifurcation diagrams | [Tutorial](../ecs-guide.md) |

Which features are stable and which are experimental is on the [feature status](../feature-status.md) page.

```{toctree}
:caption: Set up a case
:hidden:
:maxdepth: 1

Equations and their terms <equations>
Physical units <../units-guide>
Domains <domains>
Walls, inlets and outlets <../boundaries/boundary-guide>
Write your own terms <own-terms>
Ready formulas for your field <ready-formulas>
Checks before a run <preflight>
```

```{toctree}
:caption: Models
:hidden:
:maxdepth: 1

Models at a glance <features>
Collision models and turbulence <../collision-guide>
Heat, salt and other scalars <scalars>
Ice <ice>
Two-phase flow <two-phase>
Porous media <porous-media>
Bodies <bodies>
Dye and grains <particles>
What works together <combinations>
```

```{toctree}
:caption: Grid and speed
:hidden:
:maxdepth: 1

Grid refinement <grid-refinement>
GPUs and CPUs <../gpu-guide>
MPI (paused) <../mpi-guide>
```

```{toctree}
:caption: Run and look at results
:hidden:
:maxdepth: 1

Running a simulation <running>
ParaView output <paraview-output>
Checkpoint and restart <checkpoint>
Post-processing <post-processing>
Plotting <../viz-guide>
```

```{toctree}
:caption: Optimize and analyse
:hidden:
:maxdepth: 1

Adjoint optimization <../workflows/adjoint-usage>
Steady states and stability <../workflows/ecs-usage>
```
