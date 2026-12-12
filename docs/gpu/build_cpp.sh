#!/usr/bin/env bash
# Build the compiled checks of docs/gpu-guide.md into build/gpu-checks:
#   gpu_stream       memory bandwidth of the GPU and the CPU (Kokkos copy kernel)
#   libkp_count.so   Kokkos Tools library: kernel launches, fences, copies
#
#   source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
#   bash docs/gpu/build_cpp.sh
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# Same compiler setup as scripts/build.sh.
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS || true
export NVCC_WRAPPER_DEFAULT_COMPILER="$CXX"
unset CFLAGS CXXFLAGS CPPFLAGS DEBUG_CXXFLAGS DEBUG_CFLAGS || true
ulimit -s unlimited 2>/dev/null || true
cmake -S docs/gpu -B build/gpu-checks -G Ninja -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build/gpu-checks -j 4
echo "built build/gpu-checks/gpu_stream and build/gpu-checks/libkp_count.so"
