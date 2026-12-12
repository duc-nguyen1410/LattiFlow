#!/usr/bin/env bash
# Run the checks of docs/gpu-guide.md §7; output in docs/gpu/results/.
#
#   source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
#   bash scripts/build.sh release --no-test     # once: build/release (+ the Python module)
#   bash docs/gpu/build_cpp.sh                  # once: build/gpu-checks
#   bash docs/gpu/run_checks.sh                 # everything, about 25 min
#   bash docs/gpu/run_checks.sh bench plot      # or some of: stream bench agreement
#                                               #   transfers features counts plot
#
# CPU runs use OMP_NUM_THREADS OpenMP threads (4 if unset; 2 inside a slot of
# runs/tools/heavy.sh, which pins each job to 2 cores; that is kept). Every CSV
# row records the threads, the slot and how many other slots were busy.
# LATTIFLOW_BUILD=<dir> picks another build directory (not BUILD:
# conda's compiler activation sets BUILD to the host triple).
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
BUILD=${LATTIFLOW_BUILD:-build/release}
export PYTHONPATH=$PWD/$BUILD/python
MOD=$(python -c 'import lattiflow; print(lattiflow.__file__)')
echo "== module: $MOD"
[[ $MOD == $PWD/$BUILD/* ]] || { echo "lattiflow is not the module of $BUILD" >&2; exit 1; }
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_PROC_BIND=spread OMP_PLACES=threads
echo "== $OMP_NUM_THREADS CPU threads, heavy.sh slot ${LATTIFLOW_HEAVY_SLOT:--}; other jobs now:"
ps -eo args | grep -v grep | grep '^bash .*runs/tools/heavy.sh' | grep -v "run_checks.sh" | cut -c1-160 || true
R=docs/gpu/results
mkdir -p $R/kp
STEPS=${*:-stream bench agreement transfers features counts plot}
has() { [[ " $STEPS " == *" $1 "* ]]; }

if has stream; then
  echo "== stream: memory bandwidth (Kokkos copy kernel, GPU and the CPU threads; CuPy)"
  build/gpu-checks/gpu_stream --kokkos-num-threads=$OMP_NUM_THREADS |
    awk -v t=$OMP_NUM_THREADS -v s="${LATTIFLOW_HEAVY_SLOT:-}" 'NR == 1 {print $0 ",threads,slot"; next} {print $0 "," t "," s}' > $R/stream.csv
  python docs/gpu/bandwidth.py
fi
if has bench; then
  echo "== bench: MLUPS of the plain step"
  python docs/gpu/bench.py --device gpu
  python docs/gpu/bench.py --device cpu
fi
if has agreement; then
  echo "== agreement: CPU vs GPU"
  python docs/gpu/agreement.py
fi
if has transfers; then
  echo "== transfers: getters and run(1) x n"
  python docs/gpu/transfers.py --device gpu
  python docs/gpu/transfers.py --device cpu
fi
if has features; then
  echo "== features: cost of each feature"
  python docs/gpu/features.py --device gpu
  python docs/gpu/features.py --device cpu
fi
if has counts; then
  echo "== counts: kernel launches, fences and copies per step (kp_count, GPU, 2D)"
  for c in plain body_force walls_force 1_scalar 1_buoyant_scalar les_bgk mrt body_interpolated \
           body_ibm_static body_ibm_moving refined_1_level refined__level-1_box phase_field; do
    for n in 10 20; do
      KOKKOS_TOOLS_LIBS=$PWD/build/gpu-checks/libkp_count.so KP_COUNT_OUT=$R/kp/${c}_$n.txt \
        python docs/gpu/features.py --device gpu --case "$c" --count $n
    done
  done
  python docs/gpu/counts.py
fi
if has plot; then
  python docs/gpu/plot_roofline.py
fi
