"""Check (a): speed (MLUPS) of the plain time step against the memory
bandwidth limit (docs/gpu-guide.md §3 and §7.1).

    python docs/gpu/bench.py --device gpu      # about 3 min -> results/bench_gpu.csv
    python docs/gpu/bench.py --device cpu      # OMP_NUM_THREADS (or 4) OpenMP threads, about 6 min -> results/bench_cpu.csv

Case: periodic box at uniform flow (the fastest kernel path, no boundary
cells and no force), D2Q9, D3Q19 and D3Q27, double and single precision,
several grid sizes. Each timing is one run(n) call of about `--target`
seconds (n chosen from a short warm-up run), repeated 3 times; the CSV holds
the median, min and max MLUPS, the bytes per cell update 2 Q sizeof(real),
and the effective bandwidth MLUPS x bytes. MLUPS is from Python's monotonic
clock around run(); mlups_solver is the solver's own last_mlups (median), and
zero_readings counts runs whose last_mlups came back as 0.
"""
import argparse
import lattiflow

from common import THREADS, bytes_per_cell, repeat, run_time, write_csv

p = argparse.ArgumentParser()
p.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
p.add_argument("--threads", type=int, default=THREADS, help="OpenMP threads (CPU); default OMP_NUM_THREADS or 4")
p.add_argument("--target", type=float, default=None, help="seconds per timing")
p.add_argument("--repeats", type=int, default=3)
args = p.parse_args()
lattiflow.initialize(num_threads=args.threads)
target = args.target or (1.0 if args.device == "gpu" else 0.5)

if args.device == "gpu":
    cases = [("D2Q9", (n, n)) for n in (256, 512, 1024, 2048, 4096)] + \
            [("D3Q19", (n, n, n)) for n in (32, 64, 128, 192, 256)] + \
            [("D3Q27", (n, n, n)) for n in (32, 64, 128, 192)]
else:
    cases = [("D2Q9", (n, n)) for n in (256, 512, 1024, 2048)] + \
            [("D3Q19", (n, n, n)) for n in (32, 64, 128)] + \
            [("D3Q27", (n, n, n)) for n in (32, 64, 128)]

rows = []
for lattice, shape in cases:
    for prec in ("double", "single"):
        sim = lattiflow.Solver(shape, lattice=lattice, tau=0.6, device=args.device, precision=prec)
        sim.set_uniform(1.0, u=(0.05, 0.02, 0.01)[: len(shape)])
        steps = max(5, int(target / (run_time(sim, 3) / 3)))  # warm-up; estimates the time per step

        own, zero = [], []

        def once():
            t = run_time(sim, steps)
            own.append(sim.mlups)
            if sim.mlups <= 0:  # last_run_seconds came back as <= 0 (see the guide, section 12)
                zero.append(sim.run_seconds)
            return sim.num_cells * steps / t / 1e6
        med, lo, hi = repeat(once, args.repeats)
        b = bytes_per_cell(lattice, prec)
        rows.append(dict(device=args.device, backend=sim.backend, lattice=lattice, precision=prec,
                         shape="x".join(map(str, shape)), cells=sim.num_cells, steps=steps,
                         mlups=round(med, 1), mlups_min=round(lo, 1), mlups_max=round(hi, 1),
                         bytes_per_cell=b, gbs=round(med * b / 1e3, 1),
                         mib_f=round(sim.memory_bytes / 2**20, 1),
                         mlups_solver=round(sorted(own)[len(own) // 2], 1), zero_readings=len(zero)))
        r = rows[-1]
        print(f"{lattice:6s} {prec:6s} {r['shape']:>14s} {r['steps']:6d} steps  "
              f"{med:8.1f} MLUPS ({lo:.1f}-{hi:.1f})  {r['gbs']:6.1f} GB/s"
              f"  (last_mlups {r['mlups_solver']:.1f}){'  last_run_seconds: ' + str(zero) if zero else ''}",
              flush=True)
        del sim

write_csv(f"bench_{args.device}.csv", rows)
