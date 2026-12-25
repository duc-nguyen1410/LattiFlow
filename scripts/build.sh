#!/usr/bin/env bash
# Configure, build and test LattiFlow inside the "LattiFlow" conda env.
#
#   bash scripts/build.sh                 # Release build + tests
#   bash scripts/build.sh debug           # Debug build + tests
#   bash scripts/build.sh release --no-test   # build only
#   bash scripts/build.sh cpu             # build without a GPU backend (after setup_wsl_env.sh --cpu)
set -euo pipefail

PRESET=${1:-release}
RUN_TESTS=1
[ "${2:-}" = "--no-test" ] && RUN_TESTS=0
ENV_NAME=${ENV_NAME:-LattiFlow}
cd "$(dirname "${BASH_SOURCE[0]}")/.."

source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u
conda activate "$ENV_NAME"
set -u

# The project compiler is plain g++. Kokkos' launcher redirects only the
# targets that use Kokkos (liblattiflow) to nvcc_wrapper, so examples, tests and
# the Python bindings never go through nvcc.
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS || true
export NVCC_WRAPPER_DEFAULT_COMPILER="$CXX"
# conda's default flags (-O2 -march=nocona ...) would override our -O3 and
# target a 2004-era CPU; the CMake build sets its own optimisation flags.
unset CFLAGS CXXFLAGS CPPFLAGS DEBUG_CXXFLAGS DEBUG_CFLAGS || true
# The CUDA front end (cicc), ptxas and the host g++ need more than the default
# 8 MB stack for the heavily templated kernel files; with it they crash with
# "internal compiler error: Segmentation fault" at random places.
ulimit -s unlimited 2>/dev/null || ulimit -s 1048576 2>/dev/null || true

cmake --preset "$PRESET"
cmake --build --preset "$PRESET" -j "$(nproc)"
if [ "$RUN_TESTS" = 1 ]; then ctest --preset "$PRESET"; fi
