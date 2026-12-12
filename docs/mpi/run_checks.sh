#!/usr/bin/env bash
# Run the checks of docs/mpi-guide.md §6 and keep their output in
# docs/mpi/results/. Needs build/mpi (bash scripts/build.sh mpi --no-test) and
# docs/mpi/build_cpp.sh.
#
#   bash docs/mpi/run_checks.sh                 # everything (about 4 minutes)
#   bash docs/mpi/run_checks.sh equality halo   # some parts: equality halo
#                                               # restart limits scaling gpu ctest
#
# Thread budget: at most 4 OpenMP threads in total per run (the machine is
# shared), so 1 rank x 2 threads, 2 x 2, 4 x 1 for the checks.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
BUILD=${LATTIFLOW_MPI_BUILD:-build/mpi}  # not $BUILD: conda sets that
EXE=$BUILD/mpi_checks
OUT=docs/mpi/results
mkdir -p "$OUT"
PARTS=${*:-equality halo restart limits scaling gpu ctest}

# mpirun with T OpenMP threads per rank. Open MPI binds each rank to one core
# by default, which would squeeze a rank's threads onto that core.
run() {
  local np=$1 t=$2; shift 2
  mpirun -n "$np" --bind-to none -x OMP_NUM_THREADS="$t" -x OMP_PROC_BIND=false "$@" \
         --kokkos-num-threads="$t"
}
threads() { case $1 in 1) echo 2 ;; 2) echo 2 ;; *) echo 1 ;; esac; }

for part in $PARTS; do
  case $part in
  equality)
    : > "$OUT/equality_cpu.txt"
    for np in 1 2 4; do
      run "$np" "$(threads "$np")" "$EXE" equality --device cpu | tee -a "$OUT/equality_cpu.txt"
    done ;;
  halo)
    : > "$OUT/halo.txt"
    for np in 2 4; do
      echo "== $np ranks, halo complete" | tee -a "$OUT/halo.txt"
      run "$np" "$(threads "$np")" "$EXE" halo --device cpu | tee -a "$OUT/halo.txt"
      for m in DROP LATE; do
        for d in up down; do
          echo "== $np ranks, LATTIFLOW_${m}_HALO=$d (drop_halo.c)" | tee -a "$OUT/halo.txt"
          run "$np" "$(threads "$np")" -x LD_PRELOAD="$PWD/$BUILD/libdrop_halo.so" \
              -x LATTIFLOW_${m}_HALO="$d" "$EXE" halo --device cpu | tee -a "$OUT/halo.txt" || true
        done
      done
    done ;;
  restart)
    : > "$OUT/restart.txt"
    ck=$BUILD/mpi_checkpoint.bin
    for pair in "2 4" "4 2" "2 1" "1 4"; do
      set -- $pair
      run "$1" "$(threads "$1")" "$EXE" save "$ck" 250 --device cpu | tee -a "$OUT/restart.txt"
      run "$2" "$(threads "$2")" "$EXE" restart "$ck" 150 --device cpu | tee -a "$OUT/restart.txt"
    done
    rm -f "$ck" ;;
  limits)
    run 2 2 "$EXE" limits --device cpu | tee "$OUT/limits.txt"
    rm -f mpi_limits_*.vti ;;
  scaling)
    # Indicative only: a shared 32-core machine. Two series at <= 4 threads:
    # 1 thread per rank (ranks = cores), and 4 cores split between ranks.
    : > "$OUT/scaling_cpu.txt"
    for n in 64 128; do
      for np in 1 2 4; do
        echo "== n $n, $np ranks x 1 thread" | tee -a "$OUT/scaling_cpu.txt"
        run "$np" 1 "$EXE" scaling "$n" 100 --device cpu | tee -a "$OUT/scaling_cpu.txt"
      done
      for np in 1 2 4; do
        echo "== n $n, $np ranks x $((4 / np)) threads (4 cores)" | tee -a "$OUT/scaling_cpu.txt"
        run "$np" $((4 / np)) "$EXE" scaling "$n" 100 --device cpu | tee -a "$OUT/scaling_cpu.txt"
      done
    done ;;
  gpu)
    # 1 and 2 ranks on the one local GPU (the halo goes through host memory
    # unless the MPI is CUDA-aware).
    : > "$OUT/gpu.txt"
    for np in 1 2; do
      run "$np" 1 "$EXE" equality --device gpu | tee -a "$OUT/gpu.txt"
    done
    run 2 1 "$EXE" halo --device gpu | tee -a "$OUT/gpu.txt"
    for n in 128 192; do
      for np in 1 2; do
        run "$np" 1 "$EXE" scaling "$n" 200 --device gpu | tee -a "$OUT/gpu.txt"
      done
    done ;;
  ctest)
    # The repository's MPI tests, then tests/test_mpi.cpp under the mutations
    # of drop_halo.c: does it notice a broken halo?
    ctest --test-dir "$BUILD" -R mpi 2>&1 | tee "$OUT/ctest.txt"
    for m in DROP LATE; do
      echo "== test_mpi, 2 ranks, LATTIFLOW_${m}_HALO=up" | tee -a "$OUT/ctest.txt"
      run 2 2 -x LD_PRELOAD="$PWD/$BUILD/libdrop_halo.so" -x LATTIFLOW_${m}_HALO=up \
          "$BUILD/test_mpi" --device cpu | tee -a "$OUT/ctest.txt" || true
    done
    rm -f test_mpi_*.vti ;;
  *) echo "unknown part $part"; exit 1 ;;
  esac
done
