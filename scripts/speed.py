"""Speed of LattiFlow for a few typical cases, one CSV line each, to compare versions on the same GPU.

    python scripts/speed.py --label 0.4.0 --out speed.csv      # adds lines to speed.csv

Run the versions in turn on one machine, more than once, and compare the medians: the speed of a GPU changes with
its model, its driver and the other programs on the node. A case that a version or a build does not have is left out.
"""
import argparse
import csv
import datetime
import pathlib
import statistics
import time

import lattiflow as lf

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--label", required=True, help="version or commit")
p.add_argument("--machine", default="", help="name of the GPU or CPU")
p.add_argument("--out", required=True)
p.add_argument("--device", default="gpu")
p.add_argument("--size", type=float, default=1.0, help="factor on the cells per direction (below 1: a quick test)")
p.add_argument("--seconds", type=float, default=1.0, help="of one timing")
p.add_argument("--repeats", type=int, default=3)
args = p.parse_args()


def box(size, cells, periodic, refine=None, precision="double"):
    cells = max(16, round(cells * args.size / 16) * 16)
    return lf.Simulation(size, ref_length=1.0, cells=cells, ref_velocity=1.0, viscosity=1e-2, periodic=periodic,
                         refine=refine, precision=precision, device=args.device)


def flow_2d(precision):
    return box((2.0, 1.0), 1024, (True, True), precision=precision)


def flow_3d(precision):
    return box((1.0, 1.0, 1.0), 192, (True, True, True), precision=precision)


def body_2d(precision):
    sim = box((2.0, 1.0), 1024, (False, True), precision=precision)
    sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
    sim.set_boundary("x+", "pressure")
    sim.add_geometry(lf.circle((0.5, 0.5), 0.1))
    return sim


def convection_3d(precision):
    sim = box((1.0, 1.0, 1.0), 160, (True, True, False), precision=precision)
    sim.add_scalar(1e-2, name="T", buoyancy=(0.0, 0.0, 1.0))
    sim.set_boundary("z-", "wall", scalar=1.0)
    sim.set_boundary("z+", "wall", scalar=0.0)
    return sim


def refined_3d(precision):
    cells = 96 / args.size      # always 96: on fewer blocks the fine box covers the whole grid
    return box((1.0, 1.0, 1.0), cells, (True, True, True), [((0.26, 0.26, 0.26), (0.74, 0.74, 0.74), 1)], precision)


def reaction_2d(precision):
    sim = box((2.0, 1.0), 1024, (True, True), precision=precision)
    sim.add_scalar(1e-2, name="c")
    sim.set_reaction("c", lambda c: 0.1 * c * (1 - c))      # calls newer than 0.4.0: AttributeError before
    return sim


rows = []
for case in (flow_2d, flow_3d, body_2d, convection_3d, refined_3d, reaction_2d):
    for precision in ("double", "single"):
        try:
            sim = case(precision)
        except (AttributeError, RuntimeError) as error:      # RuntimeError: e.g. a build without single precision
            print(f"{case.__name__} {precision}: not in this version or build ({error})")
            continue

        def timing(steps):
            start = time.perf_counter()
            sim.run(steps=steps)
            return (time.perf_counter() - start) / steps

        timing(5)
        steps = max(5, int(args.seconds / timing(20)))
        ms = [1e3 * timing(steps) for _ in range(args.repeats)]
        rows.append(dict(date=datetime.date.today().isoformat(), label=args.label, machine=args.machine, case=case.__name__,
                         precision=precision, cells=sim.solver.num_cells, steps=steps, ms_per_step=f"{statistics.median(ms):.4f}",
                         fastest=f"{min(ms):.4f}", slowest=f"{max(ms):.4f}"))
        print(f"{args.label} {case.__name__:14s} {precision}: {statistics.median(ms):.3f} ms per step "
              f"({min(ms):.3f} to {max(ms):.3f}), {rows[-1]['cells']} cells", flush=True)
        del sim

path = pathlib.Path(args.out)
new = not path.exists()
with path.open("a", newline="") as file:
    writer = csv.DictWriter(file, rows[0], lineterminator="\n")
    if new:
        writer.writeheader()
    writer.writerows(rows)
