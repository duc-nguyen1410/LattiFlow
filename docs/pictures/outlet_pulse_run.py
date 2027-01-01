"""A weak pulse of pressure runs out of a channel through two kinds of outlet; writes outlet_pulse.csv for draw.py.

    python docs/pictures/outlet_pulse_run.py      # needs lattiflow; a few seconds on a CPU

The setup is the one of docs/boundaries/outflow_check.py: 600 cells, mean flow 0.05, a bump of the density that splits
into two halves of the height 1. The right half meets the outlet (cell 599) about 320 steps after the start.
"""
import csv
import pathlib

import numpy as np

import lattiflow as lf

STEPS = (150, 650)                                       # before and after the pulse meets the outlet


def pulse(outlet):
    """The density around 1, in units of the incoming pulse, after each number of STEPS."""
    solver = lf.Solver((600, 2), tau=0.6, device="cpu", precision="double")
    cells = np.zeros(solver.shape, np.uint8)
    cells[0], cells[-1] = solver.add_boundary("velocity", velocity=(0.05, 0)), solver.add_boundary(outlet)
    solver.geometry = cells
    x = np.indices(solver.shape)[0]
    solver.set_fields(1 + 1e-3 * np.exp(-((x - 400) / 8) ** 2), np.stack([np.full(solver.shape, 0.05), np.zeros(solver.shape)]))
    lines, done = [], 0
    for step in STEPS:
        solver.run(step - done)
        done = step
        lines.append((solver.density()[:, 0] - 1) / 0.5e-3)
    return lines


pressure, outflow = pulse("pressure"), pulse("outflow")
for name, lines in (("pressure", pressure), ("outflow", outflow)):
    print(name, "comes back:", round(float(np.abs(lines[-1][300:561]).max()), 3))       # as in outflow_check.py
with open(pathlib.Path(__file__).with_name("outlet_pulse.csv"), "w", newline="\n") as f:
    table = csv.writer(f, lineterminator="\n")
    table.writerow(["step", "x", "pressure", "outflow"])
    for k, step in enumerate(STEPS):
        table.writerows([step, i, f"{pressure[k][i]:.4f}", f"{outflow[k][i]:.4f}"] for i in range(360, 599))
