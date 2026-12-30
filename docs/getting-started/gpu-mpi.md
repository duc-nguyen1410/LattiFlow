# GPUs, CPUs and MPI

## Device and precision

One build holds the CUDA GPU backend and the OpenMP CPU backend; the device
and the precision are chosen at run time:

```python
import lattiflow as lf

sim = lf.Solver((256, 256, 128), tau=0.6,
                device="gpu")                 # "cpu", "gpu" or "auto"
print(sim.backend, lf.gpu_available())
```

On the CPU the package starts one thread per processor core. If a small grid runs
slowly while other programs are busy, try fewer
(`lattiflow.initialize(num_threads=6)` or `LATTIFLOW_NUM_THREADS=6`).

**Memory:** two copies of the populations plus one byte per cell for the
geometry: `2 × cells × Q × bytes + cells` (8 bytes for double, 4 for single).
For example 256³ D3Q19 needs 4.8 GiB in double and 2.4 GiB in single. A grid
that does not fit is rejected with a clear error before allocation.

The [GPU and CPU guide](../gpu-guide.md) explains the memory layout, the
bandwidth limit, transfers between host and device, profiling and tuning.

## MPI (several CPUs or GPUs)

MPI is paused. It is made for supercomputers, and most people do not have one, so our work goes into runs on one
computer: a laptop, a workstation or a single node. New versions are not tested with MPI; the last one is 0.3.1
([MPI guide](../mpi-guide.md)).

The regular `Solver` can be split over MPI ranks: slabs along x, one ghost
plane on each side, exchanged after every step
([algorithms/mpi.md](../algorithms/mpi.md)). The results are bit-identical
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
`set_geometry()`), IBM, `boundary_force()`, the HRR collision, the
convective outflow, two-phase flow, the adjoint, derived fields, reductions and time averages, the zero-copy `device_*()` views,
`RefinedSolver` and the Python module. With GPUs, an MPI built with CUDA
support passes device buffers directly; otherwise the halos go through host
memory.
Guide with the decomposition, the halo exchange, bit-for-bit checks and scaling: [docs/mpi-guide.md](../mpi-guide.md).
