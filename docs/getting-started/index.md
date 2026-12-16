# Getting started

`pip install lattiflow` installs the CPU build on Linux, WSL2 and Windows,
without a compiler on x86-64 processors. A GPU needs a build from source, on
Linux or on WSL2. The front page lists [every way to install](../index.md#install).

1. [Installation](installation.md): the conda environment, Kokkos, the build
   and the Python package.
2. [Quick start](quickstart.md): a first simulation in Python and in C++.
3. [GPUs, CPUs and MPI](gpu-mpi.md): choosing the device and the precision,
   and running on several ranks.
4. [Quick start for students](student-quickstart.md): install with pip, a
   first run and seven notebooks for readers new to the lattice Boltzmann
   method. It belongs to the section [Students](../students/index.md).

```{toctree}
:hidden:

installation
quickstart
gpu-mpi
```
