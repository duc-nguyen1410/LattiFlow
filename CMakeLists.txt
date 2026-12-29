cmake_minimum_required(VERSION 3.25)

project(LattiFlow
        VERSION 0.5.0
        DESCRIPTION "Lattice Boltzmann framework (Kokkos, CPU + GPU)"
        LANGUAGES CXX)

# Optimised build unless asked otherwise.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# liblattiflow is linked into the Python extension module, so it must be PIC.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(LATTIFLOW_BUILD_EXAMPLES "Build the example programs" ON)
option(LATTIFLOW_BUILD_TESTS "Build the validation tests" ON)
option(LATTIFLOW_BUILD_PYTHON "Build the Python module lattiflow._core (needs nanobind)" ON)
option(LATTIFLOW_ENABLE_MPI "MPI domain decomposition of the regular Solver (Config::mpi_comm)" OFF)
option(LATTIFLOW_CPU_ONLY "Stop if the Kokkos that is found has a GPU backend (set by the cpu preset)" OFF)
option(LATTIFLOW_FETCH_KOKKOS "Download Kokkos and build it into this build (OpenMP, no GPU) instead of using an installed one; pip install does this" OFF)

# conda-forge CUDA keeps its headers under targets/<arch>/include, where
# CMake's FindCUDAToolkit (called by Kokkos) does not look by default.
if(DEFINED ENV{CONDA_PREFIX} AND NOT DEFINED CUDAToolkit_TARGET_DIR
   AND EXISTS "$ENV{CONDA_PREFIX}/targets/x86_64-linux/include/cuda_runtime.h")
  set(CUDAToolkit_TARGET_DIR "$ENV{CONDA_PREFIX}/targets/x86_64-linux")
endif()

if(LATTIFLOW_FETCH_KOKKOS)
  # The self-contained CPU build: needs no Kokkos on the machine. Kokkos is compiled as a
  # static library and linked into liblattiflow; nothing of it is installed.
  include(FetchContent)
  # Kokkos needs OpenMP 4.5, which the Microsoft compiler does not have: C++ threads there.
  if(MSVC)
    set(Kokkos_ENABLE_THREADS ON CACHE BOOL "" FORCE)
    set(LATTIFLOW_FETCHED_DEVICES "THREADS;SERIAL")
  else()
    set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
    set(LATTIFLOW_FETCHED_DEVICES "OPENMP;SERIAL")
  endif()
  set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "" FORCE)
  set(BUILD_SHARED_LIBS OFF)
  FetchContent_Declare(Kokkos
    URL https://github.com/kokkos/kokkos/releases/download/5.1.0/kokkos-5.1.0.tar.gz
    URL_HASH SHA256=7bdbdfc88033ed7d940c7940ed8919e1f2b78a9656c69276beb76ad45c41ec4e)
  FetchContent_MakeAvailable(Kokkos)
  set(Kokkos_VERSION 5.1.0)
  set(Kokkos_DEVICES "${LATTIFLOW_FETCHED_DEVICES}")
else()
  find_package(Kokkos 5.1 REQUIRED)
endif()
if(LATTIFLOW_CPU_ONLY AND Kokkos_DEVICES MATCHES "CUDA|HIP|SYCL")
  message(FATAL_ERROR "LATTIFLOW_CPU_ONLY (preset cpu) needs a Kokkos without a GPU backend, but the "
    "one in ${Kokkos_DIR} has the devices ${Kokkos_DEVICES}. "
    "Build one with: bash scripts/setup_wsl_env.sh --cpu")
endif()

# ccache, if it is installed, takes the files that did not change from its store, also after a change of
# branch or in a new build folder. For a CPU build only: with a GPU, Kokkos puts its own launcher in front
# of the compiler, which does not recognise the compiler behind a second one. -DCMAKE_CXX_COMPILER_LAUNCHER= turns it off.
if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER AND NOT Kokkos_DEVICES MATCHES "CUDA|HIP|SYCL")
  find_program(LATTIFLOW_CCACHE ccache)
  if(LATTIFLOW_CCACHE)
    set(CMAKE_CXX_COMPILER_LAUNCHER ${LATTIFLOW_CCACHE})
    message(STATUS "LattiFlow: compiling with ${LATTIFLOW_CCACHE}")
  endif()
endif()

# --- core library ------------------------------------------------------------
# Only src/ sees Kokkos; the public headers in include/lattiflow/ are plain C++.
option(LATTIFLOW_REFINED_3D "Build the refined solver for D3Q19 and D3Q27 (OFF: a much faster GPU build; a 3D refined solver then throws)" ON)
option(LATTIFLOW_SINGLE_PRECISION "Also build the solvers in single precision (twice as many kernel files)" OFF)
set(LATTIFLOW_REALS double)
if(LATTIFLOW_SINGLE_PRECISION)
  list(APPEND LATTIFLOW_REALS float)
endif()
set(LATTIFLOW_BLOCK_SIZES "16" CACHE STRING
    "Block sizes of the refined solver to build: 16 and, if wanted, 32 and 64 (16;32;64: a longer build)")
foreach(LF_BLOCK IN LISTS LATTIFLOW_BLOCK_SIZES)
  if(NOT LF_BLOCK MATCHES "^(16|32|64)$")
    message(FATAL_ERROR "LATTIFLOW_BLOCK_SIZES: ${LF_BLOCK} is not 16, 32 or 64")
  endif()
endforeach()
if(NOT "16" IN_LIST LATTIFLOW_BLOCK_SIZES)
  message(FATAL_ERROR "LATTIFLOW_BLOCK_SIZES must contain 16, the default block size (got ${LATTIFLOW_BLOCK_SIZES})")
endif()
set(LATTIFLOW_LATTICES "D2Q9;D3Q19;D3Q27" CACHE STRING
    "Lattices to build; fewer of them, e.g. D2Q9 alone for work in 2D, give a much shorter build")
foreach(LF_LATTICE IN LISTS LATTIFLOW_LATTICES)
  if(NOT LF_LATTICE MATCHES "^(D2Q9|D3Q19|D3Q27)$")
    message(FATAL_ERROR "LATTIFLOW_LATTICES: ${LF_LATTICE} is not D2Q9, D3Q19 or D3Q27")
  endif()
endforeach()
if(NOT LATTIFLOW_LATTICES)
  message(FATAL_ERROR "LATTIFLOW_LATTICES is empty; give one or more of D2Q9, D3Q19, D3Q27")
endif()
# The solver kernels: translation units per lattice and precision (uniform grid) and per
# lattice, precision and block size (refined), generated from src/*_instance.cpp.in, so that
# the heavy template instances compile in parallel. The kernels of the time step are the
# largest part: they have their own units (src/*_advance.cpp.in), one per collision model and
# group of kernels below. The slowest come first in every list, so that the build starts them first.
set(LATTIFLOW_KERNEL_SOURCES)
set(LATTIFLOW_MODELS bgk hrr general eddy viscosity)
set(LATTIFLOW_MODEL_viscosity "typename SolverT<Exec>::ViscosityT")  # set_viscosity()
set(LATTIFLOW_MODEL_hrr "HrrModel<Real>")
set(LATTIFLOW_MODEL_eddy "EddyModel<Real>")  # eddy diffusivity of the scalars (Smagorinsky model)
set(LATTIFLOW_MODEL_general "CollisionModel<Real>")
set(LATTIFLOW_MODEL_bgk "BgkOnly")
# Kernels per group: LF_STREAM_COLLIDE(exec, general, scalars, sources), the terms compiled in.
set(LATTIFLOW_STEP_scalars_sources "LF_STREAM_COLLIDE(LF_EXEC, true, true, true)")
set(LATTIFLOW_STEP_scalars "LF_STREAM_COLLIDE(LF_EXEC, true, true, false)")
set(LATTIFLOW_STEP_sources "LF_STREAM_COLLIDE(LF_EXEC, true, false, true)")
set(LATTIFLOW_STEP_general "LF_STREAM_COLLIDE(LF_EXEC, true, false, false)")
set(LATTIFLOW_STEP_plain "LF_STREAM_COLLIDE(LF_EXEC, false, false, false)")
# with sources and a rotation per plane (set_rotation_profile), without and with scalars
set(LATTIFLOW_STEP_rotation "LF_STREAM_COLLIDE_ROTATION(LF_EXEC, false)")
set(LATTIFLOW_STEP_rotation_scalars "LF_STREAM_COLLIDE_ROTATION(LF_EXEC, true)")
set(LATTIFLOW_STEP_halos "LF_HALOS(LF_EXEC, true)\nLF_HALOS(LF_EXEC, false)")
set(LATTIFLOW_STEP_moments_sources "LF_MOMENTS(LF_EXEC, true)")
set(LATTIFLOW_STEP_moments "LF_MOMENTS(LF_EXEC, false)")
set(LATTIFLOW_STEP_fv "LF_FV(LF_EXEC)\nLF_TWO_FLUIDS(LF_EXEC)")  # finite-volume scalars; two fluids
# refined: with a stress on a free-slip face (BlockSources with Planes), without and with scalars
set(LATTIFLOW_STEP_planes "LF_STREAM_COLLIDE_PLANES(LF_EXEC, false)")
set(LATTIFLOW_STEP_planes_scalars "LF_STREAM_COLLIDE_PLANES(LF_EXEC, true)\nLF_HALOS_PLANES(LF_EXEC)")
set(LATTIFLOW_STEP_moments_planes "LF_MOMENTS_PLANES(LF_EXEC)")
set(LATTIFLOW_STEP_reactions "LF_REACTIONS(LF_EXEC)")  # refined: reactions of the scalars (set_reaction)
set(LATTIFLOW_STEP_moments_reactions "LF_MOMENTS_REACTIONS(LF_EXEC)")
set(LATTIFLOW_STEP_start_shear "LF_START_SHEAR(LF_EXEC)")  # refined: set_viscosity
set(LATTIFLOW_STEP_phase "LF_PHASE(LF_EXEC)")
set(LATTIFLOW_STEPS_refined moments_sources moments scalars_sources scalars sources general plain halos fv
    moments_planes planes_scalars planes reactions moments_reactions start_shear)
set(LATTIFLOW_STEPS_uniform scalars_sources scalars sources general plain phase rotation rotation_scalars)
# The models eddy and viscosity have the kernels with scalars and sources only, which do for all
# their runs; on refined grids viscosity has the kernels with reactions, which contain all terms.
set(LATTIFLOW_NOT_EDDY "scalars|sources|general|plain|phase|rotation|moments.*|fv|planes")
# Every solver gets one unit per collision model. A slow one is cut into more: after every group of
# kernels in the 3D refined solvers; after two of the groups in the 3D uniform solvers, with a GPU
# compiler only. Not finer, because each unit costs the time to read the headers (about 50 s with nvcc).
set(LATTIFLOW_FINE_SPLIT refined_d3q27 refined_d3q19)
set(LATTIFLOW_SPLIT_AFTER)
if(Kokkos_DEVICES MATCHES "CUDA|HIP|SYCL")
  foreach(lattice d3q27 d3q19 d3q19c)
    list(APPEND LATTIFLOW_SPLIT_AFTER uniform_${lattice}_scalars uniform_${lattice}_phase)
  endforeach()
endif()
# Writes the kernels that are waiting in LF_KERNELS as the unit <name>.
macro(lattiflow_kernel_unit kind name)
  set(unit ${CMAKE_CURRENT_BINARY_DIR}/kernels/${name}.cpp)
  configure_file(src/${kind}_advance.cpp.in ${unit} @ONLY)
  list(APPEND LATTIFLOW_KERNEL_SOURCES ${unit})
  set(LF_KERNELS)
endmacro()
# lattiflow_kernel_units(<uniform|refined> <lattice> <unit name>): the solver and its time steps
macro(lattiflow_kernel_units kind lattice name)
  set(unit ${CMAKE_CURRENT_BINARY_DIR}/kernels/${name}.cpp)
  configure_file(src/${kind}_instance.cpp.in ${unit} @ONLY)
  list(APPEND LATTIFLOW_KERNEL_SOURCES ${unit})
  foreach(model IN LISTS LATTIFLOW_MODELS)
    set(LF_MODEL ${LATTIFLOW_MODEL_${model}})
    set(LF_KERNELS)
    foreach(step IN LISTS LATTIFLOW_STEPS_${kind})
      # no two-phase flow with HRR; the moments and the finite-volume scalars do not depend on the
      # collision model
      if(NOT "${step}_${model}" MATCHES "phase_hrr|(moments.*|fv)_(hrr|general)|^(${LATTIFLOW_NOT_EDDY})_(eddy|viscosity)$"
         AND NOT "${kind}_${model}_${step}" MATCHES "^refined_viscosity_(scalars_sources|planes_scalars|halos)$"
         AND NOT "${step}_${model}" MATCHES "^start_shear_(bgk|hrr|general|eddy)$")
        string(APPEND LF_KERNELS "${LATTIFLOW_STEP_${step}}\n")
        set(last ${step})
      endif()
      if(LF_KERNELS AND (${kind}_${lattice} IN_LIST LATTIFLOW_FINE_SPLIT OR ${kind}_${lattice}_${step} IN_LIST LATTIFLOW_SPLIT_AFTER))
        lattiflow_kernel_unit(${kind} ${name}_${model}_${last})
      endif()
    endforeach()
    if(LF_KERNELS)
      lattiflow_kernel_unit(${kind} ${name}_${model})
    endif()
  endforeach()
endmacro()
# D3Q19C: D3Q19 with the corrected equilibrium (Config::equilibrium), for the uniform solver only.
foreach(LF_LATTICE D3Q27 D3Q19 D3Q19C D2Q9)
  string(TOLOWER ${LF_LATTICE} lattice)
  string(REPLACE "D3Q19C" "D3Q19" built ${LF_LATTICE})
  if(built IN_LIST LATTIFLOW_LATTICES)
    foreach(LF_REAL IN LISTS LATTIFLOW_REALS)
      lattiflow_kernel_units(uniform ${lattice} uniform_${lattice}_${LF_REAL})
    endforeach()
  endif()
endforeach()
foreach(LF_LATTICE D3Q27 D3Q19 D2Q9)
  string(TOLOWER ${LF_LATTICE} lattice)
  if(LF_LATTICE IN_LIST LATTIFLOW_LATTICES AND (LF_LATTICE STREQUAL "D2Q9" OR LATTIFLOW_REFINED_3D))
    foreach(LF_REAL IN LISTS LATTIFLOW_REALS)
      foreach(LF_BLOCK IN LISTS LATTIFLOW_BLOCK_SIZES)
        lattiflow_kernel_units(refined ${lattice} refined_${lattice}_${LF_REAL}_${LF_BLOCK})
      endforeach()
    endforeach()
  endif()
endforeach()
add_library(lattiflow STATIC ${LATTIFLOW_KERNEL_SOURCES}
            src/lattiflow.cpp src/vtk.cpp src/geometry.cpp src/refined.cpp)
add_library(lattiflow::lattiflow ALIAS lattiflow)
target_include_directories(lattiflow PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(lattiflow PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
foreach(LF_LATTICE IN LISTS LATTIFLOW_LATTICES)
  target_compile_definitions(lattiflow PRIVATE LATTIFLOW_${LF_LATTICE})
endforeach()
if(LATTIFLOW_REFINED_3D AND LATTIFLOW_LATTICES MATCHES "D3Q")
  target_compile_definitions(lattiflow PRIVATE LATTIFLOW_REFINED_3D)
endif()
if(LATTIFLOW_SINGLE_PRECISION)
  target_compile_definitions(lattiflow PRIVATE LATTIFLOW_SINGLE_PRECISION)
endif()
foreach(LF_BLOCK IN LISTS LATTIFLOW_BLOCK_SIZES)
  target_compile_definitions(lattiflow PRIVATE LATTIFLOW_BLOCK_${LF_BLOCK})
endforeach()
target_compile_features(lattiflow PUBLIC cxx_std_20)
if(MSVC)
  # The template instances exceed the default section limit of an object file; M_PI
  # needs _USE_MATH_DEFINES with the Microsoft headers.
  target_compile_options(lattiflow PUBLIC /bigobj)
  target_compile_definitions(lattiflow PUBLIC _USE_MATH_DEFINES)
endif()
target_link_libraries(lattiflow PRIVATE Kokkos::kokkos)

# Tune the CPU (OpenMP) kernels for the build machine.
option(LATTIFLOW_NATIVE_CPU "Optimise host code for this machine (-march=native)" ON)
if(LATTIFLOW_NATIVE_CPU AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(lattiflow PRIVATE -march=native)
endif()
# sqrt() without errno, so that a loop with it can use vector instructions (LES, refined_rows.hpp).
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(lattiflow PRIVATE -fno-math-errno)
endif()

# MPI: slabs along x, one ghost plane per side (src/mpi.cpp). Only the C API is used.
if(LATTIFLOW_ENABLE_MPI)
  set(MPI_CXX_SKIP_MPICXX ON)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_sources(lattiflow PRIVATE src/mpi.cpp)
  target_compile_definitions(lattiflow PRIVATE LATTIFLOW_ENABLE_MPI)
  target_link_libraries(lattiflow PUBLIC MPI::MPI_CXX)
endif()

# --- examples ----------------------------------------------------------------
if(LATTIFLOW_BUILD_EXAMPLES)
  add_executable(lattiflow_run examples/run.cpp)
  target_link_libraries(lattiflow_run PRIVATE lattiflow::lattiflow)
  add_executable(lattiflow_cavity examples/cavity.cpp)
  target_link_libraries(lattiflow_cavity PRIVATE lattiflow::lattiflow)
  if(LATTIFLOW_ENABLE_MPI)
    add_executable(lattiflow_mpi examples/mpi_vortices.cpp)
    target_link_libraries(lattiflow_mpi PRIVATE lattiflow::lattiflow)
  endif()
endif()

# --- tests -------------------------------------------------------------------
if(LATTIFLOW_BUILD_TESTS)
  enable_testing()
  # The test grids are small; with many OpenMP threads the per-step thread
  # synchronisation dominates (badly so under WSL), so use a few threads.
  # Not more than the CPUs the tests may use: an OpenMP program that starts with
  # more threads than CPUs runs several times slower.
  set(LATTIFLOW_TEST_THREADS 8 CACHE STRING "OpenMP threads of each test")
  set(LATTIFLOW_TEST_ARGS --kokkos-num-threads=${LATTIFLOW_TEST_THREADS})
  set(LATTIFLOW_TESTS taylor_green boundaries scalar convection refined geometry ibm porous refined_3d collision
            postprocess refined_ibm adjoint unsteady_adjoint scalar_adjoint
            shape_adjoint checkpoint source_sponge refined_sources refined_force refined_post refined_state
            refined_curved refined_stability refined_hrr refined_layout refined_rows weno weno_inner equilibrium
            force_term collision_pairs flow_flux locale)
  # The suites that create a 3D refined solver.
  set(LATTIFLOW_TESTS_REFINED_3D refined_3d refined_ibm refined_sources refined_force refined_post
      refined_state refined_curved refined_hrr collision)
  if(NOT LATTIFLOW_REFINED_3D)
    list(REMOVE_ITEM LATTIFLOW_TESTS ${LATTIFLOW_TESTS_REFINED_3D})
  endif()
  foreach(t ${LATTIFLOW_TESTS})
    add_executable(test_${t} tests/test_${t}.cpp)
    target_link_libraries(test_${t} PRIVATE lattiflow::lattiflow)
    add_test(NAME ${t} COMMAND test_${t} ${LATTIFLOW_TEST_ARGS})
  endforeach()
  target_link_libraries(test_weno PRIVATE Kokkos::kokkos)  # calls a kernel function itself
  target_link_libraries(test_force_term PRIVATE Kokkos::kokkos)  # the velocity sets
  target_link_libraries(test_weno_inner PRIVATE Kokkos::kokkos)      # the header alone
  target_link_libraries(test_collision_pairs PRIVATE Kokkos::kokkos)  # the header alone
  target_link_libraries(test_flow_flux PRIVATE Kokkos::kokkos)        # the header alone
  target_link_libraries(test_refined_layout PRIVATE Kokkos::kokkos)  # the header alone
  target_link_libraries(test_refined_rows PRIVATE Kokkos::kokkos)  # the header alone
  # The long suites. A plain ctest still runs them; the short set (continuous
  # integration) is: ctest -LE long
  set_tests_properties(boundaries refined geometry ibm PROPERTIES LABELS long)
  if(LATTIFLOW_REFINED_3D)
    set_tests_properties(refined_3d refined_ibm refined_curved PROPERTIES LABELS long)
  endif()
  # With one thread the immersed-boundary cases restart bit for bit too (with
  # more threads the order of their parallel sums changes from run to run).
  add_test(NAME checkpoint_serial COMMAND test_checkpoint --kokkos-num-threads=1)
  # The same cases on 1, 2 and 4 ranks (CPU), compared with one device in the
  # same process; plus a GPU smoke test with 2 ranks sharing the GPU.
  if(LATTIFLOW_ENABLE_MPI)
    add_executable(test_mpi tests/test_mpi.cpp)
    target_link_libraries(test_mpi PRIVATE lattiflow::lattiflow)
    foreach(np 1 2 4)
      add_test(NAME mpi_${np}
               COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                       $<TARGET_FILE:test_mpi> ${MPIEXEC_POSTFLAGS} --device cpu
                       --kokkos-num-threads=2)
    endforeach()
    if("CUDA" IN_LIST Kokkos_DEVICES)
      add_test(NAME mpi_gpu_2
               COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                       $<TARGET_FILE:test_mpi> ${MPIEXEC_POSTFLAGS} --device gpu)
    endif()
    # Open MPI binds each rank to one core by default, which would put a rank's
    # OpenMP threads on that core.
    set_tests_properties(mpi_1 mpi_2 mpi_4 PROPERTIES ENVIRONMENT
                         "OMPI_MCA_hwloc_base_binding_policy=none")
  endif()
endif()

# --- Python module -----------------------------------------------------------
# lattiflow._core (nanobind) + the pure-Python package in python/lattiflow. In a plain
# CMake build the package is assembled in <build>/python so tests can import
# it; `pip install .` (scikit-build-core) installs it properly.
if(LATTIFLOW_BUILD_PYTHON)
  # Development.SABIModule (Python 3.12 and newer) lets nanobind build against the stable
  # ABI, so that one wheel serves every later Python version.
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module
               OPTIONAL_COMPONENTS Development.SABIModule)
  if(Python_FOUND)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
      ERROR_QUIET)
  endif()
  find_package(nanobind CONFIG QUIET)
  if(NOT Python_FOUND OR NOT nanobind_FOUND)
    message(WARNING "LattiFlow: Python or nanobind not found; skipping the Python module")
  else()
    nanobind_add_module(_core NB_STATIC STABLE_ABI python/src/bindings.cpp)
    target_link_libraries(_core PRIVATE lattiflow::lattiflow)
    if(SKBUILD)
      install(TARGETS _core LIBRARY DESTINATION lattiflow COMPONENT python)
    else()
      set(LATTIFLOW_PY_DIR "${CMAKE_BINARY_DIR}/python/lattiflow")
      set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${LATTIFLOW_PY_DIR}")
      # A target of its own, which every build runs: a POST_BUILD command of _core runs only when
      # _core is linked, and would leave the old copy after a change of a .py file alone.
      add_custom_target(lattiflow_python
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${CMAKE_CURRENT_SOURCE_DIR}/python/lattiflow" "${LATTIFLOW_PY_DIR}"
        COMMENT "Assembling the lattiflow Python package in ${LATTIFLOW_PY_DIR}")
      add_dependencies(_core lattiflow_python)      # so `--target _core` gives the whole package
      if(LATTIFLOW_BUILD_TESTS)
        add_test(NAME python
                 COMMAND "${Python_EXECUTABLE}" -m pytest -q
                         "${CMAKE_CURRENT_SOURCE_DIR}/python/tests")
        set_tests_properties(python PROPERTIES ENVIRONMENT
          "PYTHONPATH=${CMAKE_BINARY_DIR}/python;LATTIFLOW_NUM_THREADS=${LATTIFLOW_TEST_THREADS}")
      endif()
    endif()
  endif()
endif()

message(STATUS "LattiFlow ${PROJECT_VERSION}: build type ${CMAKE_BUILD_TYPE}, "
               "Kokkos ${Kokkos_VERSION} (devices: ${Kokkos_DEVICES})")
