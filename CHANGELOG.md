# Changelog

All notable changes to Lattiflow are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[semantic versioning](https://semver.org/). The first release is 0.1.0.

## 0.1.2 (2026-12-15)

### Fixed
- Windows wheel: a run used one CPU thread unless `lattiflow.initialize(num_threads=...)` was called.
  It now starts with every logical core, like the Linux wheel. Measured with the 0.1.1 wheel on a
  1024 x 1024 grid in single precision: 10 MLUPS with one thread, 36 with 16 threads; the Linux wheel
  on the same machine under WSL2 reaches 192, so on Windows WSL2 remains the faster way.

## 0.1.1 (2026-12-14)

### Added
- Ready-made wheels on PyPI for Linux (x86-64, also under WSL2), Python 3.10 and newer:
  `pip install lattiflow` needs no compiler, no conda and no Kokkos. CPU build (OpenMP), Kokkos 5.1.0
  inside. The workflow `release.yml` builds them and runs the Python tests on each.
- A wheel for Windows itself (x86-64, Python 3.12 and newer), built with the Microsoft compiler and
  Kokkos with C++ threads in place of OpenMP. It passes the Python tests on a Windows machine of the
  build service; its speed has not been measured.

### Changed
- `pip install` from the source package now downloads Kokkos 5.1.0 and builds it into the module
  (CMake option `LATTIFLOW_FETCH_KOKKOS`), instead of needing an installed Kokkos. To build against an
  installed Kokkos (a GPU build, a conda package): `pip install . -C cmake.define.LATTIFLOW_FETCH_KOKKOS=OFF`;
  `scripts/install_python.sh` does this.
- pip builds no longer use `-march=native` (0.1.0 did, so a module built on one machine could stop with
  "illegal instruction" on another). `scripts/install_python.sh` and the CMake presets still tune for
  the build machine.

### Fixed
- 0.1.0: `pip install lattiflow` on a machine with an NVIDIA GPU and conda's CUDA build of Kokkos
  stopped with "Could not find `nvcc`". The default pip build no longer looks for an installed Kokkos.
- CPU: a scalar with values next to exact zeros (a dye between 0 and 1, for example) ran about four
  times slower in single precision, because the edge of the scalar fills with denormal numbers
  (below 1.2e-38). During a run the CPU threads now treat such numbers as zero; the earlier mode is
  restored after the run. `examples/cylinder.py` (800 x 200 cells, 8 threads) ran at 20 MLUPS with the
  dye against 91 without it; now the two run at the same speed (43 and 45 MLUPS in one test on a
  busy machine).
  Results change only in values below 1.2e-38 (single) or 2.2e-308 (double).

## 0.1.0 (2026-12-14)

First release. It was tagged at the owner's request before the 0.1 checklist was complete: there is no
continuous integration yet, no page that lists stable and experimental features, and no ready-made
wheels. Fixes follow in 0.1.x.

**Baseline, 2026-12-14:** branch `development` at commit `9265922`. Test counts and run times are in
[docs/baseline.md](docs/baseline.md). Entries below are changes after this baseline; the list under
"Before the baseline" names the changes of December 2026 that alter results.

### Added
- Packaging: a source package for PyPI (licence, author and links in `pyproject.toml`; `docs/` is not
  in the package), built and uploaded by the workflow `release.yml` from the tag. `pip install lattiflow`
  compiles the code and needs Kokkos 5.1 or newer; it was tested against Kokkos 5.3 from conda-forge
  (OpenMP, no GPU).
- This changelog, the decision log ([docs/decisions.md](docs/decisions.md)), the list of known issues
  ([docs/known-issues.md](docs/known-issues.md)) and the baseline record.
- The feature catalogue ([docs/feature-catalogue.md](docs/feature-catalogue.md)): for each feature, the
  test or script that validates it and a proposed status for 0.1; the standard features still missing.
- A documentation site built with Sphinx from the guides in `docs/`, with Python API pages generated
  from the docstrings ([docs/README-site.md](docs/README-site.md) gives the build commands), published at
  <https://duc-nguyen1410.github.io/LattiFlow/>.
- A CPU-only build for machines without a GPU: `bash scripts/setup_wsl_env.sh --cpu` builds a Kokkos
  with OpenMP only in its own folder, and the CMake preset `cpu` (`bash scripts/build.sh cpu`) uses it.
  It needs no CUDA toolkit. The GPU build is unchanged.
- A physical-units front end over the uniform solver, Python (`lattiflow.units`, decision 19):
  `Simulation` takes the domain size, viscosity, density and velocities in SI units, chooses the cell
  size and the time step, checks the lattice velocity and the relaxation time, and returns velocity,
  pressure, density and forces in SI units; `Units` is the conversion alone
  ([docs/units-guide.md](docs/units-guide.md), `examples/channel_physical.py`). `Solver` now warns
  when a boundary or initial velocity is above 0.3 in lattice units; its results do not change.
- Checkpoint and restart: `save_checkpoint(path)` and `load_checkpoint(path)` on the uniform, refined
  and MPI solvers, C++ and Python. The file holds everything that changes in time; the setup is
  rebuilt by the same script, and the run then continues as the one that wrote the file
  ([docs/algorithms/checkpoint.md](docs/algorithms/checkpoint.md)). With MPI, the restart needs the
  same number of ranks.

### Changed
- In a build without a GPU backend, the error for `device="gpu"` now says that the build has no GPU
  support and where to find how to build one.

### Before the baseline (changes in December 2026 that alter results)
- `set_uniform` / `set_fields` with a body force store the state so that `velocity()` returns the
  velocity that was set. Runs with a force start half a step later in the transient than before.
- `velocity()`, `density()`, `probe()` use the force of the last step, not the force that is set
  now (uniform, MPI and refined solvers). `probe()` applies the Brinkman correction.
- Post-processing: the 2D Delta criterion uses the 3D discriminant; spectra count wall cells as
  zero; `TimeSeries.run` runs the remaining steps; the MRT strain rate from the moments uses the
  bulk relaxation rate for the trace.
- `refine_near` keeps a margin of two fine cells, so that a wall does not touch a refinement
  interface. Layouts made by `refine_near` can contain more blocks than before.
- MPI: `set_geometry` with a bad id fails on every rank. `make_refined_solver` refuses a
  communicator with more than one rank.
- Timers use a steady clock.
- New boundary types: free slip, partial slip, zero gradient; scalar flux and Robin conditions;
  inlet profiles (`set_boundary_profile`).
