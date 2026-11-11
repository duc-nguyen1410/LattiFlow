#!/usr/bin/env bash
# Create the "LattiFlow" conda env (compilers, CMake, CUDA nvcc, Python tools) and
# build + install Kokkos into it. No sudo needed.
#
#   bash scripts/setup_wsl_env.sh
#
# Options (environment variables):
#   KOKKOS_ARCH   GPU architecture flag   (default: ADA89 -> RTX 40xx / RTX 2000 Ada)
#   CUDA_VER      CUDA version            (default: 12.4)
#   ENV_NAME      conda env name          (default: LattiFlow)
set -euo pipefail

ENV_NAME=${ENV_NAME:-LattiFlow}
CUDA_VER=${CUDA_VER:-12.4}
KOKKOS_ARCH=${KOKKOS_ARCH:-ADA89}
KOKKOS_VER=5.1.0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$HOME/.cache/lattiflow-build"

source "$HOME/miniforge3/etc/profile.d/conda.sh"

if ! conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
  echo ">>> Creating conda env ${ENV_NAME}"
  conda create -y -n "$ENV_NAME" -c conda-forge \
    cmake ninja make "gxx_linux-64=12" "gcc_linux-64=12" \
    "cuda-version=${CUDA_VER}" cuda-nvcc cuda-cudart-dev cuda-driver-dev \
    "python=3.12" numpy nanobind scikit-build-core pip pytest matplotlib vtk-base
fi
# conda's activation scripts read unset variables, so relax -u around them.
set +u
conda activate "$ENV_NAME"
set -u

# nvcc_wrapper chooses the host compiler itself; drop conda's -ccbin injection.
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS || true
export NVCC_WRAPPER_DEFAULT_COMPILER="$CXX"

if [ -f "$CONDA_PREFIX/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
  echo ">>> Kokkos already installed in $CONDA_PREFIX"
  exit 0
fi

echo ">>> Building Kokkos ${KOKKOS_VER} (CUDA ${KOKKOS_ARCH} + OpenMP)"
mkdir -p "$WORK"
# Build from a copy on the Linux filesystem: much faster than /mnt/<drive>.
# The tarball lives in third_party/; download it if missing.
TARBALL="$HERE/third_party/kokkos-${KOKKOS_VER}.tar.gz"
if [ ! -f "$TARBALL" ]; then
  mkdir -p "$(dirname "$TARBALL")"
  curl -fL -o "$TARBALL" \
    "https://github.com/kokkos/kokkos/releases/download/${KOKKOS_VER}/kokkos-${KOKKOS_VER}.tar.gz"
fi
if [ ! -d "$WORK/kokkos-${KOKKOS_VER}" ]; then
  tar -xzf "$TARBALL" -C "$WORK"
fi
SRC="$WORK/kokkos-${KOKKOS_VER}"

cmake -S "$SRC" -B "$WORK/kokkos-build" -G Ninja \
  -DCMAKE_CXX_COMPILER="$SRC/bin/nvcc_wrapper" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_OPENMP=ON \
  -DKokkos_ENABLE_CUDA=ON \
  -DKokkos_ENABLE_CUDA_CONSTEXPR=ON \
  -DKokkos_ARCH_${KOKKOS_ARCH}=ON \
  -DCUDAToolkit_TARGET_DIR="$CONDA_PREFIX/targets/x86_64-linux"
cmake --build "$WORK/kokkos-build" -j "$(nproc)"
cmake --install "$WORK/kokkos-build"
echo ">>> Done. Activate with: conda activate ${ENV_NAME}"
