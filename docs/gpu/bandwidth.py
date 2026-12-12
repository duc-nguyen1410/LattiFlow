"""Check (a), part 1: what the GPU can do at best (docs/gpu-guide.md §3.3).

    python docs/gpu/bandwidth.py          # about 20 s -> results/bandwidth_cupy.csv, gpu_props.txt

1. Device properties (CuPy): name, memory bus, L2 cache size, SM count.
2. Copy bandwidth with CuPy (b[...] = a, 1 GiB arrays, 10 trials), as a
   cross-check of the Kokkos kernel in stream.cpp.
3. Arithmetic throughput of a chain of fused multiply-adds in float32 and
   float64 (GFLOP/s), to show the FP64 : FP32 ratio of this GPU.
"""
import os

import cupy as cp

from common import RESULTS, write_csv

dev = cp.cuda.Device(0)
props = cp.cuda.runtime.getDeviceProperties(0)
lines = [
    f"name                 {props['name'].decode()}",
    f"global memory        {props['totalGlobalMem'] / 2**30:.2f} GiB",
    f"memory bus width     {props['memoryBusWidth']} bit",
    f"memory clock         {props['memoryClockRate'] / 1e3:.0f} MHz",
    f"L2 cache             {props['l2CacheSize'] / 2**20:.1f} MiB",
    f"SMs                  {props['multiProcessorCount']}",
    f"compute capability   {props['major']}.{props['minor']}",
]
os.makedirs(RESULTS, exist_ok=True)
with open(os.path.join(RESULTS, "gpu_props.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

rows = []
n = 2**30 // 8
a = cp.ones(n, dtype=cp.float64)
b = cp.empty_like(a)
start, stop = cp.cuda.Event(), cp.cuda.Event()
for t in range(11):
    start.record()
    b[...] = a
    stop.record()
    stop.synchronize()
    s = cp.cuda.get_elapsed_time(start, stop) / 1e3
    if t > 0:  # trial 0: warm-up
        rows.append(dict(kind="copy", dtype="float64", trial=t, value=round(2 * a.nbytes / s / 1e9, 2),
                         unit="GB/s"))
del a, b

# FMA chain: each thread does 4 independent chains of `iters` FMAs (2 flops each).
src = r"""
extern "C" __global__ void fma_T(T* out, int iters) {
  T a = (T)threadIdx.x * (T)1e-7, b = a + (T)1e-7, c = b + (T)1e-7, d = c + (T)1e-7;
  const T m = (T)0.999999, k = (T)1e-7;
  for (int i = 0; i < iters; ++i) {
    a = a * m + k; b = b * m + k; c = c * m + k; d = d * m + k;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = a + b + c + d;
}
"""
for name, ctype, dtype in (("float32", "float", cp.float32), ("float64", "double", cp.float64)):
    kern = cp.RawKernel(src.replace("fma_T", "fma_" + ctype).replace("T", ctype), "fma_" + ctype)
    blocks, threads, iters = props["multiProcessorCount"] * 64, 256, 4096 if dtype == cp.float32 else 256
    out = cp.empty(blocks * threads, dtype=dtype)
    for t in range(6):
        start.record()
        kern((blocks,), (threads,), (out, cp.int32(iters)))
        stop.record()
        stop.synchronize()
        s = cp.cuda.get_elapsed_time(start, stop) / 1e3
        if t > 0:
            rows.append(dict(kind="fma", dtype=name, trial=t,
                             value=round(blocks * threads * iters * 4 * 2 / s / 1e9, 1), unit="GFLOP/s"))

for kind, dtype, unit in (("copy", "float64", "GB/s"), ("fma", "float32", "GFLOP/s"),
                          ("fma", "float64", "GFLOP/s")):
    v = sorted(r["value"] for r in rows if r["kind"] == kind and r["dtype"] == dtype)
    print(f"{kind:5s} {dtype:8s} median {v[len(v) // 2]:9.1f} {unit}  (min {v[0]}, max {v[-1]})")
write_csv("bandwidth_cupy.csv", rows)
