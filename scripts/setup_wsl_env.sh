#!/usr/bin/env bash
# Create the "LattiFlow" conda env (compilers, CMake, CUDA nvcc, Python tools) and
# build + install Kokkos into it. No sudo needed.
#
#   bash scripts/setup_wsl_env.sh
#   bash scripts/setup_wsl_env.sh --cpu   # for a machine without a GPU: no CUDA packages, and a
#                                         # Kokkos with OpenMP only, installed outside the env in
#                                         # ~/.cache/lattiflow-build/kokkos-cpu (scripts/build.sh cpu)
#
# Options (environment variables):
#   KOKKOS_ARCH   GPU architecture flag   (default: read from the first GPU that nvidia-smi lists)
#   CUDA_VER      CUDA version            (default: 12.4; 12.8 for an RTX 50xx, which needs it)
#   ENV_NAME      conda env name          (default: LattiFlow)
set -euo pipefail

ENV_NAME=${ENV_NAME:-LattiFlow}
KOKKOS_VER=5.1.0
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$HOME/.cache/lattiflow-build"
CPU_ONLY=0
[ "${1:-}" = "--cpu" ] && CPU_ONLY=1
if [ "$CPU_ONLY" = 0 ] && [ -z "${KOKKOS_ARCH:-}" ]; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || true)
  case "$CC" in
    6.0|6.1)             KOKKOS_ARCH=PASCAL${CC/./} ;;
    7.0|7.2)             KOKKOS_ARCH=VOLTA${CC/./} ;;
    7.5)                 KOKKOS_ARCH=TURING75 ;;
    8.0|8.6|8.7)         KOKKOS_ARCH=AMPERE${CC/./} ;;
    8.9)                 KOKKOS_ARCH=ADA89 ;;
    9.0)                 KOKKOS_ARCH=HOPPER90 ;;
    10.0|10.3|12.0|12.1) KOKKOS_ARCH=BLACKWELL${CC/./} ;;
    *) echo "No supported NVIDIA GPU found (nvidia-smi: '${CC:-nothing}'). Set KOKKOS_ARCH, or use --cpu." >&2
       exit 1 ;;
  esac
  echo ">>> GPU with compute capability $CC: $KOKKOS_ARCH"
fi
case "${KOKKOS_ARCH:-}" in
  BLACKWELL*) CUDA_VER=${CUDA_VER:-12.8} ;;
  *)          CUDA_VER=${CUDA_VER:-12.4} ;;
esac
CUDA_PKGS="cuda-version=${CUDA_VER} cuda-nvcc cuda-cudart-dev cuda-driver-dev"
[ "$CPU_ONLY" = 1 ] && CUDA_PKGS=""

source "$HOME/miniforge3/etc/profile.d/conda.sh"

if ! conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
  echo ">>> Creating conda env ${ENV_NAME}"
  conda create -y -n "$ENV_NAME" -c conda-forge \
    cmake ninja make "gxx_linux-64=12" "gcc_linux-64=12" \
    $CUDA_PKGS \
    "python=3.12" numpy nanobind scikit-build-core pip pytest matplotlib scipy h5py pillow vtk-base
fi
# conda's activation scripts read unset variables, so relax -u around them.
set +u
conda activate "$ENV_NAME"
if [ "$CPU_ONLY" = 0 ] && [ ! -x "$CONDA_PREFIX/bin/nvcc" ]; then   # an env made with --cpu
  echo ">>> Adding the CUDA compiler to ${ENV_NAME}"
  conda install -y -c conda-forge $CUDA_PKGS
fi
set -u

# nvcc_wrapper chooses the host compiler itself; drop conda's -ccbin injection.
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS || true
export NVCC_WRAPPER_DEFAULT_COMPILER="$CXX"

# The CPU-only Kokkos gets its own prefix, where the other presets do not look.
PREFIX="$CONDA_PREFIX"
BUILD="$WORK/kokkos-build"
if [ "$CPU_ONLY" = 1 ]; then
  PREFIX="$WORK/kokkos-cpu"
  BUILD="$WORK/kokkos-cpu-build"
fi
if [ -f "$PREFIX/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
  echo ">>> Kokkos already installed in $PREFIX"
  exit 0
fi

if [ "$CPU_ONLY" = 1 ]; then
  echo ">>> Building Kokkos ${KOKKOS_VER} (OpenMP, no GPU backend)"
else
  echo ">>> Building Kokkos ${KOKKOS_VER} (CUDA ${KOKKOS_ARCH} + OpenMP)"
fi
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

if [ "$CPU_ONLY" = 1 ]; then
  BACKEND_ARGS=(-DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_INSTALL_LIBDIR=lib)
else
  BACKEND_ARGS=(-DCMAKE_CXX_COMPILER="$SRC/bin/nvcc_wrapper"
    -DKokkos_ENABLE_CUDA=ON
    -DKokkos_ENABLE_CUDA_CONSTEXPR=ON
    -DKokkos_ARCH_${KOKKOS_ARCH}=ON
    -DCUDAToolkit_TARGET_DIR="$CONDA_PREFIX/targets/x86_64-linux")
fi
cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_OPENMP=ON \
  "${BACKEND_ARGS[@]}"
cmake --build "$BUILD" -j "$(nproc)"
cmake --install "$BUILD"
echo ">>> Done. Activate with: conda activate ${ENV_NAME}"
