# C++ API

The C++ interface is a small set of public headers; your own code needs
nothing but them, because only the library itself is compiled with
Kokkos/CUDA. Link against the `lattiflow::lattiflow` CMake target. A first
program is in the [quick start](../getting-started/quickstart.md).

| Header | Contents |
|---|---|
| [include/lattiflow/lattiflow.hpp](../../include/lattiflow/lattiflow.hpp) | public API (plain C++, no Kokkos needed) |
| [include/lattiflow/vtk.hpp](../../include/lattiflow/vtk.hpp) | VTK output: `write_vtk()`, `VtkSeries` |
| [include/lattiflow/refined.hpp](../../include/lattiflow/refined.hpp) | block-refined solver API (`RefinedSolver`) |
| [include/lattiflow/geometry.hpp](../../include/lattiflow/geometry.hpp) | STL meshes, polygons, rasterisation |
| [include/lattiflow/detail/](../../include/lattiflow/detail/) | Kokkos kernels and velocity sets (internal) |

The headers carry the documentation of each function in their comments.
[Reading the code](../code-guide.md) explains how the source is organised and
what happens in one time step, and
[Algorithms, file by file](../algorithms/README.md) has one page per source
file.

A generated C++ reference (Doxygen) is not part of this site yet.
