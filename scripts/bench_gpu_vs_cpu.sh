#!/usr/bin/env bash
# GPU vs CPU speed of the current LattiFlow build (lattiflow_run, periodic
# shear wave; one case with walls + body force for the general kernel).
# Writes docs/performance.csv. Takes about 20 minutes (17 on an RTX 2000 Ada + i9-14900).
#
#   bash scripts/bench_gpu_vs_cpu.sh          (from the repository root, WSL / Linux)
#   python scripts/plot_performance.py        (then: plot -> docs/performance.png)
set -eo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUN=$REPO/build/release/lattiflow_run
OUT=$REPO/docs/performance.csv
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate LattiFlow
export OMP_PROC_BIND=spread OMP_PLACES=threads

"$RUN" --lattice D2Q9 --device cpu --size 32 --steps 1 --precision single >/dev/null || {
  echo "this benchmark needs a build with -DLATTIFLOW_SINGLE_PRECISION=ON" >&2; exit 1; }

mlups() { "$RUN" "$@" 2>/dev/null | grep -oE '[0-9.]+ MLUPS' | cut -d' ' -f1; }
best() { local b=0 v; for r in 1 2 3; do v=$(mlups "$@"); b=$(echo "$v $b" | awk '{print ($1>$2)?$1:$2}'); done; echo "$b"; }
steps_for() {  # about `target` lattice updates per run, at least 20 steps
  awk -v c="$1" -v t="$2" 'BEGIN{s=int(t/c); print (s<20)?20:s}'
}

echo "lattice,size,cells,precision,device,threads,kernel,mlups" > "$OUT"
row() { echo "$*" | tr ' ' ',' | tee -a "$OUT"; }

# 1. CPU thread scaling (D2Q9 1024^2 double) to pick the CPU thread count
best_t=8; best_v=0
for t in 4 8 16 24 32; do
  v=$(best --lattice D2Q9 --device cpu --size 1024 --steps 100 --kokkos-num-threads=$t)
  row D2Q9 1024 1048576 double cpu $t periodic $v
  best_v_new=$(echo "$v $best_v" | awk '{print ($1>$2)?1:0}')
  [ "$best_v_new" = 1 ] && best_t=$t && best_v=$v
done
echo "# best CPU thread count: $best_t"

# 2. size sweep, GPU vs CPU, double and single
sweep() {  # lattice dim sizes...
  local lat=$1 dim=$2; shift 2
  for n in "$@"; do
    local cells=$(( dim == 2 ? n * n : n * n * n ))
    for p in double single; do
      row $lat $n $cells $p gpu - periodic \
        "$(best --lattice $lat --device gpu --size $n --precision $p --steps "$(steps_for $cells 4e9)")"
      row $lat $n $cells $p cpu $best_t periodic \
        "$(best --lattice $lat --device cpu --size $n --precision $p --steps "$(steps_for $cells 3e8)" --kokkos-num-threads=$best_t)"
    done
  done
}
sweep D2Q9 2 256 512 1024 2048 4096
sweep D3Q19 3 64 128 256
sweep D3Q27 3 64 128 192

# 3. general kernel (walls + body force)
for p in double single; do
  row D2Q9 2048 4194304 $p gpu - walls "$(best --lattice D2Q9 --device gpu --size 2048 --precision $p --steps 1000 --walls)"
  row D2Q9 2048 4194304 $p cpu $best_t walls "$(best --lattice D2Q9 --device cpu --size 2048 --precision $p --steps 70 --walls --kokkos-num-threads=$best_t)"
done
