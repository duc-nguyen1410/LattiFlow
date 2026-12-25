# The two compiled checks of docs/gpu-guide.md: the bandwidth kernel
# (gpu_stream, needs Kokkos) and the Kokkos Tools counter (libkp_count.so,
# plain C++). Built by docs/gpu/build_cpp.sh into build/gpu-checks.
cmake_minimum_required(VERSION 3.25)
project(LattiFlowGpuChecks LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# conda-forge CUDA keeps its headers under targets/<arch>/include (as in the
# top-level CMakeLists.txt).
if(DEFINED ENV{CONDA_PREFIX} AND NOT DEFINED CUDAToolkit_TARGET_DIR
   AND EXISTS "$ENV{CONDA_PREFIX}/targets/x86_64-linux/include/cuda_runtime.h")
  set(CUDAToolkit_TARGET_DIR "$ENV{CONDA_PREFIX}/targets/x86_64-linux")
endif()
find_package(Kokkos 5.1 REQUIRED)

add_executable(gpu_stream stream.cpp)
target_link_libraries(gpu_stream PRIVATE Kokkos::kokkos)
target_compile_options(gpu_stream PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)

add_library(kp_count SHARED kp_count.cpp)
