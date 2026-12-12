"""Kernel launches, fences and copies per time step of each feature case
(docs/gpu-guide.md §5), from the kp_count reports that run_checks.sh writes
for 10 and for 20 steps: per step = (count(20) - count(10)) / 10, so the
set-up work drops out.

    python docs/gpu/counts.py      # reads results/kp/*.txt -> results/kernels_per_step.csv
"""
import glob
import os
import re

from common import RESULTS, write_csv


def parse(path):
    """{(section, name): count} of one kp_count report."""
    out, section = {}, None
    for line in open(path):
        if line.startswith("# tool fences"):
            out[("tool fences", "")] = int(line.split(":")[1])
        elif line.startswith("#"):
            section = line[2:].split(":")[0]
        else:
            m = re.match(r"\s*(\d+)\s+\S+ s\s+(?:\S+ B\s+)?(.*)$", line.rstrip("\n"))
            if m:
                out[(section, m.group(2))] = int(m.group(1))
    return out


rows = []
for p10 in sorted(glob.glob(os.path.join(RESULTS, "kp", "*_10.txt"))):
    case = os.path.basename(p10)[:-7]
    a, b = parse(p10), parse(p10.replace("_10.txt", "_20.txt"))
    per = {k: (b.get(k, 0) - a.get(k, 0)) / 10 for k in set(a) | set(b)}
    per = {k: v for k, v in per.items() if v and k[0] != "allocations"}
    kern = {k[1]: v for k, v in per.items() if k[0] == "kernels"}
    fences = sum(v for k, v in per.items() if k[0] == "fences")
    copies = sum(v for k, v in per.items() if k[0] == "deep copies")
    rows.append(dict(case=case, kernels_per_step=f"{sum(kern.values()):g}",
                     fences_per_step=f"{fences:g}", deep_copies_per_step=f"{copies:g}",
                     kernels="; ".join(f"{n.replace('lattiflow::', '')} x{v:g}" for n, v in sorted(kern.items()))))
    print(f"{case:28s} kernels {sum(kern.values()):5g}  fences {fences:4g}  copies {copies:4g}  "
          f"{rows[-1]['kernels']}")
write_csv("kernels_per_step.csv", rows)
