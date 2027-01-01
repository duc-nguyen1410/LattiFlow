# Project layout

The files and folders of the repository:

```
LattiFlow/
├── include/lattiflow/lattiflow.hpp   public API (plain C++, no Kokkos needed)
├── include/lattiflow/vtk.hpp         VTK output: write_vtk(), VtkSeries
├── include/lattiflow/refined.hpp     block-refined solver API (RefinedSolver)
├── include/lattiflow/geometry.hpp    STL meshes, polygons, rasterisation
├── include/lattiflow/detail/         Kokkos kernels (internal), one folder per layer: cell, formula, uniform,
│                                     refined, bodies, adjoint, output
├── src/lattiflow.cpp                 library: Kokkos setup, solver factory
├── src/uniform_instance.cpp.in       uniform-grid solver: CMake makes one unit per lattice and precision
├── src/uniform_advance.cpp.in        its time-step kernels, in further units that compile in parallel
├── src/vtk.cpp                       VTK XML ImageData / .pvd writer
├── src/mpi.cpp                       MPI domain decomposition of Solver (optional)
├── src/refined.cpp                   refined solver factory (dispatch on the lattice)
├── src/refined_instance.cpp.in       refined solver: one unit per lattice, precision and block size (16 / 32 / 64)
├── src/refined_advance.cpp.in        its time-step kernels, in further units that compile in parallel
├── python/lattiflow/__init__.py      Python API (lattiflow.Solver)
├── python/lattiflow/units.py        Simulation: inputs in SI or dimensionless units
├── python/lattiflow/reactions.py     functions of the user as formulas, and ready laws of reactions
├── python/lattiflow/combinations.py  the table of what works together
├── python/lattiflow/particles.py     dye and grains: positions, files for ParaView
├── python/lattiflow/<field>.py       ready formulas: bio, rheology, materials, chemistry, ecology, patterns,
│                                     ocean, geo, atmosphere, energy, porous, microfluidics
├── python/lattiflow/preflight.py    lattiflow.check: checks of a setup before the run
├── python/lattiflow/runner.py       run loop, time series, snapshots, restarts
├── python/lattiflow/post.py         spectra, PDFs and other statistics of fields
├── python/lattiflow/ecs.py           exact coherent structures: Newton, Arnoldi, continuation
├── python/lattiflow/adjoint.py       adjoint objectives (pressure drop, dissipation, drag, ...)
├── python/lattiflow/shape.py         shape sensitivities: IBM markers, interpolated links, Fourier bodies
├── python/lattiflow/optimize.py      topology optimization (density filter, MMA)
├── python/lattiflow/heat.py         topology optimization of heat transfer (adjoint)
├── python/lattiflow/geometry.py      shapes on the grid: masks, channel, porous media, STL import
├── python/lattiflow/viz.py           Matplotlib plots (optional): speed, vorticity, streamlines, animation
├── python/src/bindings.cpp           nanobind bindings -> lattiflow._core
├── python/tests/                     pytest suite (API, physics, VTK read-back, ECS)
├── examples/run.cpp                  lattiflow_run: runner / benchmark
├── examples/cavity.cpp               lattiflow_cavity: lid-driven cavity vs Ghia et al.
├── examples/cylinder.py              flow past a cylinder (Python, vortex street, Strouhal)
├── examples/rayleigh_benard.py       Rayleigh–Bénard convection (Python)
├── examples/salt_fingers.py          salt fingers, two scalars (Python)
├── examples/lee_waves.py             stratified flow past a cylinder: scalar source + sponge layers (Python)
├── examples/double_diffusive_wake.py  cylinder wake with heat and salt on a refined grid (Python)
├── examples/kelvin_helmholtz.py      stratified shear layer: background velocity, refined band (Python)
├── examples/<name>.py                blood_vessel, packed_bed, ...: one per set of ready formulas
├── examples/progress.py              progress lines (step, speed, time left) for the examples
├── examples/cylinder_refined.py      cylinder on a refined grid vs a uniform fine grid
├── examples/cylinder_refined_ibm.py  cylinder as an immersed body on a refined grid (fixed or towed)
├── examples/viv_cylinder.py          vortex-induced vibration of a spring-mounted cylinder (IBM)
├── examples/ecs_onset.py             Rayleigh–Bénard onset by Newton + Arnoldi (lattiflow.ecs)
├── examples/ecs_rbc_*.py             ECS validation: convection onset and rolls, unstable mode
├── examples/ecs_cylinder*.py         ECS validation: unstable cylinder wake, eigenmodes, plots
├── examples/adjoint_bend.py          topology optimization of a channel bend (adjoint + MMA)
├── tests/test_taylor_green.cpp       validation: periodic flow, all lattices/precisions/devices
├── tests/test_boundaries.cpp         validation: Poiseuille, Couette, cavity, inlet/outlet
├── tests/test_scalar.cpp             validation: passive scalar (diffusion, advection, walls)
├── tests/test_convection.cpp         validation: buoyancy (heated cavity, convection onsets)
├── tests/test_source_sponge.cpp      validation: scalar source terms, sponge layers, internal waves
├── tests/test_porous.cpp             validation: porous zones (Darcy, Forchheimer, Brinkman, layers)
├── tests/test_geometry.cpp           validation: bodies (Schäfer–Turek cylinder, sphere array)
├── tests/test_ibm.cpp                validation: immersed boundary (static, moving, rotating, spring-mounted bodies)
├── tests/test_collision.cpp         validation: TRT, MRT, LES, HRR
├── tests/test_postprocess.cpp       validation: derived fields, reductions, averages
├── tests/test_refined.cpp            validation: refined grids (Couette, Poiseuille, 3 levels, mass)
├── tests/test_refined_3d.cpp         validation: refined grids in 3D (D3Q19, D3Q27)
├── tests/test_refined_curved.cpp     validation: interpolated walls on refined grids
├── tests/test_refined_ibm.cpp        validation: immersed bodies on refined grids
├── tests/test_refined_force.cpp     validation: force on walls on refined grids
├── tests/test_refined_hrr.cpp       validation: HRR on refined grids
├── tests/test_refined_post.cpp      validation: derived fields and averages on refined grids
├── tests/test_refined_sources.cpp   validation: scalar sources and sponge layers on refined grids
├── tests/test_refined_stability.cpp validation: TRT and MRT at level edges near tau = 1/2
├── tests/test_refined_state.cpp     validation: setting the state and parameters of refined grids
├── tests/test_mpi.cpp                 validation: MPI on 1, 2, 4 ranks = one device, bit for bit
├── tests/test_adjoint.cpp            validation: adjoint dot-product tests, gradients vs finite differences
├── tests/test_unsteady_adjoint.cpp   validation: N-step dot-product tests, checkpointing schedule and gradient
├── tests/test_scalar_adjoint.cpp     validation: scalar / buoyancy adjoint dot-product tests
├── tests/test_shape_adjoint.cpp      validation: shape adjoint dot-product tests (markers, links)
├── tests/test_checkpoint.cpp         validation: checkpoint and restart, bit for bit (both solvers)
├── scripts/setup_wsl_env.sh          one-time: conda env + Kokkos build
├── scripts/build.sh                  configure + build + test (add `release --no-test` to skip tests)
├── scripts/install_python.sh         pip install the Python package into the env (-e: editable)
├── pyproject.toml                    Python packaging (scikit-build-core + nanobind)
├── CMakePresets.json                 cmake --preset release | debug | mpi | cpu
├── docs/methods.md                   numerical methods (formulas, references)
├── docs/code-guide.md                how to read the source
├── docs/algorithms/                  one page per source file, with figures
├── docs/refined-ibm-guide.md         tutorial: immersed bodies on refined grids (+ docs/refined_ibm/ scripts)
├── docs/*.png                        images of the readme and of this site
├── third_party/                      Kokkos tarball, downloaded by setup (not in git)
└── backup/                           local copies of files before edits (not in git)
```
