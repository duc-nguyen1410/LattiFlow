# Methods

How LattiFlow computes. [Numerical methods](../methods.md) has the formulas of every algorithm, with parameters,
limits and references, on one page. [Reading the code](../code-guide.md) explains how the source is organised and
what happens in one time step. The other pages take one source file each. Their groups have the names of the
[user guide](../user-guide/index.md).

::::{grid} 1 2 2 2
:gutter: 2

:::{grid-item}
```{toctree}
:caption: Start here
:maxdepth: 1

The lattice Boltzmann method <../lbm-guide>
Numerical methods <../methods>
Reading the code <../code-guide>
All files <../algorithms/README>
```
:::

:::{grid-item}
```{toctree}
:caption: Flow
:maxdepth: 1

The regular solver <../algorithms/solver>
One time step <../algorithms/time_step>
Velocity sets <../algorithms/lattice>
Grid indexing <../algorithms/grid>
Equilibrium <../algorithms/equilibrium>
Streaming <../algorithms/streaming>
Moments <../algorithms/moments>
Collision <../algorithms/collision>
Forces <../algorithms/forcing>
Functions of the user in every cell <../algorithms/formula>
```
:::

:::{grid-item}
```{toctree}
:caption: Walls, inlets and outlets
:maxdepth: 1

Flow boundary conditions <../algorithms/boundary>
Cell ids and the boundary table <../algorithms/boundary_table>
Convective outflow and moving walls <../algorithms/outflow>
```
:::

:::{grid-item}
```{toctree}
:caption: Heat, salt and other scalars
:maxdepth: 1

Scalar transport <../algorithms/scalar>
Finite-volume scalars <../algorithms/weno_scalar>
A scalar on finer cells than the flow <../algorithms/fine_scalar>
```
:::

:::{grid-item}
```{toctree}
:caption: Ice, dye and grains
:maxdepth: 1

Ice that melts and freezes <../algorithms/ice>
Particles in the flow <../algorithms/particles>
```
:::

:::{grid-item}
```{toctree}
:caption: Two-phase flow
:maxdepth: 1

Physics of one cell <../algorithms/phase_field>
Time step <../algorithms/phase_step>
On a refined grid <../algorithms/refined_phase>
```
:::

:::{grid-item}
```{toctree}
:caption: Bodies
:maxdepth: 1

STL meshes and polygons <../algorithms/geometry>
Immersed boundary method <../algorithms/ibm>
Immersed bodies on refined grids <../algorithms/refined_ibm>
Force and torque on walls <../algorithms/momentum_exchange>
```
:::

:::{grid-item}
```{toctree}
:caption: Refined grids and MPI
:maxdepth: 1

Grid refinement <../algorithms/refinement>
Blocks and halos <../algorithms/refined_blocks>
Level coupling <../algorithms/level_coupling>
One level's time step <../algorithms/refined_step>
Adaptive refinement <../algorithms/refined_follow>
MPI domain decomposition <../algorithms/mpi>
```
:::

:::{grid-item}
```{toctree}
:caption: Output and analysis
:maxdepth: 1

Initial fields and outputs <../algorithms/fields>
Refined output <../algorithms/refined_output>
ParaView output <../algorithms/vtk>
Checkpoint and restart <../algorithms/checkpoint>
Derivatives and vortex criteria <../algorithms/derivatives>
Reductions, diagnostics and time averages <../algorithms/reductions>
Spectra, PDFs and time series <../algorithms/statistics>
```
:::

:::{grid-item}
```{toctree}
:caption: Optimize and analyse
:maxdepth: 1

Discrete adjoint <../algorithms/adjoint>
Exact coherent structures <../algorithms/ecs>
```
:::

::::
