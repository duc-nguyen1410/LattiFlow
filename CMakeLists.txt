cmake_minimum_required(VERSION 3.25)

project(Lattiflow
        VERSION 0.4.0   # CMake takes numbers only; the Python package says 0.4.0.dev0 until the release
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

# --- core library ------------------------------------------------------------
# Only src/ sees Kokkos; the public headers in include/lattiflow/ are plain C++.
option(LATTIFLOW_REFINED_3D "Build the refined solver for D3Q19 and D3Q27 (OFF: a much faster GPU build; a 3D refined solver then throws)" ON)
# The solver kernels: one translation unit per lattice and precision (uniform grid)
# and per lattice, precision and block size (refined), generated from
# src/*_instance.cpp.in, so that the heavy template instances compile in parallel.
# The slowest (3D refined) come first, so the build starts them first.
set(LATTIFLOW_KERNEL_SOURCES)
foreach(LF_LATTICE D3Q27 D3Q19 D2Q9)
  string(TOLOWER ${LF_LATTICE} lattice)
  if(LF_LATTICE STREQUAL "D2Q9" OR LATTIFLOW_REFINED_3D)
    foreach(LF_BLOCK 64 32 16)
      foreach(LF_REAL double float)
        set(unit ${CMAKE_CURRENT_BINARY_DIR}/kernels/refined_${lattice}_${LF_REAL}_${LF_BLOCK}.cpp)
        configure_file(src/refined_instance.cpp.in ${unit} @ONLY)
        list(APPEND LATTIFLOW_KERNEL_SOURCES ${unit})
      endforeach()
    endforeach()
  endif()
endforeach()
foreach(LF_LATTICE D3Q27 D3Q19 D2Q9)
  string(TOLOWER ${LF_LATTICE} lattice)
  foreach(LF_REAL double float)
    set(unit ${CMAKE_CURRENT_BINARY_DIR}/kernels/uniform_${lattice}_${LF_REAL}.cpp)
    configure_file(src/uniform_instance.cpp.in ${unit} @ONLY)
    list(APPEND LATTIFLOW_KERNEL_SOURCES ${unit})
  endforeach()
endforeach()
add_library(lattiflow STATIC ${LATTIFLOW_KERNEL_SOURCES}
            src/lattiflow.cpp src/vtk.cpp src/geometry.cpp src/refined.cpp)
add_library(lattiflow::lattiflow ALIAS lattiflow)
target_include_directories(lattiflow PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(lattiflow PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(LATTIFLOW_REFINED_3D)
  target_compile_definitions(lattiflow PRIVATE LATTIFLOW_REFINED_3D)
endif()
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
            refined_curved refined_stability refined_hrr weno)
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
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module
               OPTIONAL_COMPONENTS Development.SABIModule)
  if(Python_FOUND)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
      ERROR_QUIET)
  endif()
  find_package(nanobind CONFIG QUIET)
  if(NOT Python_FOUND OR NOT nanobind_FOUND)
    message(WARNING "Lattiflow: Python or nanobind not found; skipping the Python module")
  else()
    nanobind_add_module(_core NB_STATIC STABLE_ABI python/src/bindings.cpp)
    target_link_libraries(_core PRIVATE lattiflow::lattiflow)
    if(SKBUILD)
      install(TARGETS _core LIBRARY DESTINATION lattiflow COMPONENT python)
    else()
      set(LATTIFLOW_PY_DIR "${CMAKE_BINARY_DIR}/python/lattiflow")
      set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${LATTIFLOW_PY_DIR}")
      add_custom_command(TARGET _core POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${CMAKE_CURRENT_SOURCE_DIR}/python/lattiflow" "${LATTIFLOW_PY_DIR}"
        COMMENT "Assembling the lattiflow Python package in ${LATTIFLOW_PY_DIR}")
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

message(STATUS "Lattiflow ${PROJECT_VERSION}: build type ${CMAKE_BUILD_TYPE}, "
               "Kokkos ${Kokkos_VERSION} (devices: ${Kokkos_DEVICES})")
