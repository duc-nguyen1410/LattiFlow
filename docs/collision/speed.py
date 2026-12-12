"""Speed of the collision operators (MLUPS) on a periodic shear wave.

    python docs/collision/speed.py            # writes docs/collision/speed.csv

Cases: D2Q9 1024^2 and D3Q19 128^3, fully periodic, no force (the fastest
kernel path), double and single precision, on the GPU if one was compiled in.
Each case runs WARMUP steps first (compilation, caches), then STEPS timed
steps. The operators are run in turn, ROUNDS times, and the best run of each
is kept, so that a GPU shared with other jobs slows all of them alike.
MLUPS = cells * steps / s / 1e6.
"""
import csv
import os

import numpy as np

import lattiflow

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [("D2Q9", (1024, 1024)), ("D3Q19", (128, 128, 128))]
MODELS = [("bgk", 0.0), ("trt", 0.0), ("mrt", 0.0), ("bgk", 0.15), ("trt", 0.15), ("mrt", 0.15),
          ("hrr", 0.0)]
WARMUP, STEPS, ROUNDS = 50, 300, 3


def mlups(lattice, shape, precision, collision, cs):
    s = lattiflow.Solver(shape, lattice=lattice, tau=0.6, device="auto", precision=precision,
                         collision=collision, smagorinsky=cs)
    u = np.zeros((len(shape),) + shape)
    x = np.arange(shape[0]) * 2 * np.pi / shape[0]
    u[1] = 0.05 * np.sin(x).reshape((-1,) + (1,) * (len(shape) - 1))  # shear wave
    s.set_fields(np.ones(shape), u)
    s.run(WARMUP)
    s.run(STEPS)
    return s.mlups, s.backend


def main():
    rows = []
    for lattice, shape in CASES:
        for precision in ("double", "single"):
            best = {}
            for _ in range(ROUNDS):
                for collision, cs in MODELS:
                    m, backend = mlups(lattice, shape, precision, collision, cs)
                    best[collision, cs] = max(best.get((collision, cs), 0.0), m)
            for collision, cs in MODELS:
                m = best[collision, cs]
                name = collision.upper() + (" + LES" if cs else "")
                rows.append([lattice, "x".join(map(str, shape)), precision, name, f"{m:.1f}", backend])
                print(f"{lattice:6s} {precision:6s} {name:10s} {m:8.1f} MLUPS ({backend})", flush=True)
    with open(os.path.join(HERE, "speed.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lattice", "grid", "precision", "collision", "mlups", "backend"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
