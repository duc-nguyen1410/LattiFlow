#!/usr/bin/env bash
# Build and install the lattiflow Python package into the "LattiFlow" conda env.
#
#   bash scripts/install_python.sh          # regular install
#   bash scripts/install_python.sh -e       # editable install (rebuilds on import)
#
# Then:  conda activate LattiFlow && python -c "import lattiflow; print(lattiflow.gpu_available())"
set -euo pipefail

ENV_NAME=${ENV_NAME:-LattiFlow}
cd "$(dirname "${BASH_SOURCE[0]}")/.."

source "$HOME/miniforge3/etc/profile.d/conda.sh"
set +u
conda activate "$ENV_NAME"
set -u

# Same compiler setup as scripts/build.sh: g++ for everything, Kokkos'
# launcher sends only liblattiflow through nvcc_wrapper.
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS || true
export NVCC_WRAPPER_DEFAULT_COMPILER="$CXX"
unset CFLAGS CXXFLAGS CPPFLAGS DEBUG_CXXFLAGS DEBUG_CFLAGS || true
# The CUDA compilers need a large stack for the kernel files (see build.sh).
ulimit -s unlimited 2>/dev/null || ulimit -s 1048576 2>/dev/null || true

# --no-build-isolation: use the env's scikit-build-core, nanobind and Kokkos.
# KOKKOS: the Kokkos of the env and code tuned for this machine (plain pip install builds its own).
KOKKOS="-Ccmake.define.LATTIFLOW_FETCH_KOKKOS=OFF -Ccmake.define.LATTIFLOW_NATIVE_CPU=ON"
if [ "${1:-}" = "-e" ]; then
  pip install --no-build-isolation --no-deps -e . $KOKKOS \
      -Ceditable.rebuild=true -Cbuild-dir=build/python-editable
else
  pip install --no-build-isolation --no-deps . $KOKKOS
fi
python -c "import lattiflow; print('lattiflow', lattiflow.__version__, 'installed; GPU available:', lattiflow.gpu_available())"
