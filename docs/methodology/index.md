# Methods

How LattiFlow computes: the numerical methods with their formulas, the
organisation of the source, and one page per source file.

- [Numerical methods](../methods.md) lists every algorithm with formulas,
  parameters, limitations, references and code location.
- [Reading the code](../code-guide.md) explains how the source is organised
  and what happens in one time step.
- [Algorithms, file by file](../algorithms/README.md) has one page per source
  file with flowcharts and debugging tips.

```{toctree}
:caption: Reference
:maxdepth: 1

Numerical methods <../methods>
Reading the code <../code-guide>
```

```{toctree}
:caption: Algorithms, file by file
:maxdepth: 1

Overview <../algorithms/README>
The regular solver <../algorithms/solver>
Forces <../algorithms/forcing>
Velocity sets <../algorithms/lattice>
Grid indexing <../algorithms/grid>
Cell ids and the boundary table <../algorithms/boundary_table>
Equilibrium <../algorithms/equilibrium>
Streaming <../algorithms/streaming>
Flow boundary conditions <../algorithms/boundary>
Convective outflow and moving walls <../algorithms/outflow>
Moments <../algorithms/moments>
Collision <../algorithms/collision>
One time step <../algorithms/time_step>
Scalar transport <../algorithms/scalar>
Functions of the user in every cell <../algorithms/formula>
Finite-volume scalars <../algorithms/weno_scalar>
A scalar on finer cells than the flow <../algorithms/fine_scalar>
Ice that melts and freezes <../algorithms/ice>
Particles in the flow <../algorithms/particles>
Initial fields and outputs <../algorithms/fields>
Force and torque on walls <../algorithms/momentum_exchange>
Bodies: STL meshes and polygons <../algorithms/geometry>
Immersed boundary method <../algorithms/ibm>
Two-phase physics of one cell <../algorithms/phase_field>
Two-phase time step <../algorithms/phase_step>
Grid refinement <../algorithms/refinement>
Blocks and halos <../algorithms/refined_blocks>
Level coupling <../algorithms/level_coupling>
Adaptive refinement <../algorithms/refined_follow>
Two fluids on a refined grid <../algorithms/refined_phase>
One level's time step <../algorithms/refined_step>
Refined output <../algorithms/refined_output>
Immersed bodies on refined grids <../algorithms/refined_ibm>
ParaView output <../algorithms/vtk>
Checkpoint and restart <../algorithms/checkpoint>
MPI domain decomposition <../algorithms/mpi>
Derivatives and vortex criteria <../algorithms/derivatives>
Reductions, diagnostics and time averages <../algorithms/reductions>
Spectra, PDFs and time series <../algorithms/statistics>
Exact coherent structures <../algorithms/ecs>
Discrete adjoint <../algorithms/adjoint>
```
