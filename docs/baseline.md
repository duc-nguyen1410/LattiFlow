# Baseline, 2026-12-14

The state of the code at the start of the work towards version 0.1.0. Later changes are measured
against these numbers.

- Branch `development`, commit `9265922`.
- The test runs below are on commit `5be7788`. The two commits after it change one guide and remove
  four build logs; they change no code.

## Test suites

Run on one cluster node: one NVIDIA A30 GPU, 16 CPU cores. Kokkos 5.1 with the CUDA, OpenMP and
Serial back ends. Both builds (`release` and `mpi` presets) were made from a clean tree in the same
job.

| Suite | Command | Result | Wall time |
|---|---|---|---|
| C++ tests and the Python suite as one CTest entry | `ctest --test-dir build/release` | 17 of 17 passed | 496 s |
| MPI tests: 1, 2, 4 CPU ranks and 2 ranks on one GPU | `ctest --test-dir build/mpi -R mpi` | 4 of 4 passed | 13 s |
| Python tests | `pytest python/tests` | 248 passed, 4 skipped | 179 s |

The longest single test is `boundaries` (431 s).

### The same suites on a workstation

Run on commit `9265922` under WSL2: one NVIDIA RTX 2000 Ada GPU (16 GB), 8 CPU threads for each
test. Other builds and tests ran on the machine at the same time, so the times are upper bounds,
not a speed measurement.

| Suite | Command | Result | Wall time |
|---|---|---|---|
| C++ tests | `ctest --test-dir build/release -E python` | 16 of 16 passed | 1152 s |
| MPI tests | `ctest --test-dir build/mpi -R mpi` | 4 of 4 passed | 14 s |
| Python tests | `pytest python/tests` | 250 passed, 2 skipped | 223 s |

The longest tests are `boundaries` (367 s), `ibm` (218 s), `refined_3d` (204 s) and `refined`
(164 s). The two builds took 2703 s (`release`) and 2824 s (`mpi`), with 4 compile jobs each (45 and 47
build steps).

## Tests that can be skipped, and why

The log of this run gives the count of skipped tests (4), not their names. The conditions in the
test files are:

| Test file | Skipped when |
|---|---|
| `test_device_arrays.py` | CuPy or PyTorch is not installed; a GPU-only case when the device is the CPU |
| `test_ecs.py` | the array library of a parametrized case (CuPy) is not installed |
| `test_postprocess.py` | no GPU, or CuPy is not installed (device-array cases) |
| `test_python.py` | the module was built without a GPU back end |
| `test_unsteady_adjoint.py` | no GPU (the CPU = GPU comparison) |
| `test_vtk.py` | the VTK Python package is not installed (read-back check) |

On the workstation the 2 skipped tests are both in `test_device_arrays.py`: the PyTorch case
(PyTorch is not installed) and the CPU instance of a GPU-only case.

No test is skipped because of a known failure.

## Size of the repository

- 517 tracked files.
- Largest tracked files: `docs/Lattiflow_documentation.pdf` (13.7 MB), `docs/lattiflow3d.gif`
  (5.0 MB), `docs/post/vortex_criteria.png` (0.8 MB).
- A source distribution built from this tree (`scikit-build-core`) is 21 MB, of which the `docs`
  folder is the largest part. It contains no build output and no local folders.

## Not covered by this baseline

- A run on a machine without a GPU (the CPU-only build came after this baseline).
- The names of the 4 skipped tests in the cluster environment.
- Performance: the speed tables of the [performance page](resources/performance-details.md) were measured earlier and are not repeated here.
