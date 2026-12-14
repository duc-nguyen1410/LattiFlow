# User guide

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
| [Two-phase flow](../multiphase-guide.md) | conservative phase field and its hydrodynamics ([validation scripts](../multiphase/README.md)) |
| [Immersed bodies on refined grids](../refined-ibm-guide.md) | IBM bodies with prescribed motion on the block-refined solver |
| [Vortex-induced vibration](../viv/README.md) | data and script behind the sweep of a spring-mounted cylinder |
| [Post-processing](../post-guide.md) | derivatives, vortex criteria, statistics, spectra, probes, VTK |
| [Plotting](../viz-guide.md) | Matplotlib helpers: speed, vorticity, streamlines, scalars, convergence, animation |
| [GPUs and CPUs](../gpu-guide.md) | memory layout, bandwidth limit, transfers, profiling, tuning |
| [MPI](../mpi-guide.md) | slab decomposition, halo exchange, running on several ranks |

The guides on exact coherent structures and on the adjoint are under
[Workflows](../workflows/index.md).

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
