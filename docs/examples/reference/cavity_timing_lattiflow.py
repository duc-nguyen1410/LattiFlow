"""Lid-driven cavity at Re = 100 with LattiFlow, for the run-time table of
docs/examples/cavity.md: the calls of examples/cavity.py, with the time loop timed.

    python cavity_timing_lattiflow.py <cpu|gpu> <N> <csv file>

Double precision. The run stops when the velocity on the vertical centre line
changes by less than 1e-6 in one time unit, or after 40 time units. The time
measured is the time loop alone (not the start of the solver, not the figure).
Appends one line to the csv file:
  code,version,device,threads,N,t_end,steps,seconds,deviation,last_change
"""
import os
import sys
import time

import numpy as np

import lattiflow as lf
from lattiflow import runner

device, N, csv = sys.argv[1], int(sys.argv[2]), sys.argv[3]
Re = 100
nu = 1.0 / Re

# Ghia, Ghia & Shin (1982), Table I, Re = 100: (y, u / U) on the vertical centre line,
# the values of examples/cavity.cpp.
ghia = np.array([(1.0000, 1.00000), (0.9766, 0.84123), (0.9688, 0.78871), (0.9609, 0.73722),
                 (0.9531, 0.68717), (0.8516, 0.23151), (0.7344, 0.00332), (0.6172, -0.13641),
                 (0.5000, -0.20581), (0.4531, -0.21090), (0.2813, -0.15662), (0.1719, -0.10150),
                 (0.1016, -0.06434), (0.0703, -0.04775), (0.0625, -0.04192), (0.0547, -0.03717),
                 (0.0000, 0.00000)])[::-1]

sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=N, ref_velocity=1.0,
                    viscosity=nu, density=1.0, periodic=(False, False),
                    device=device, precision="double")
sim.set_boundary("y+", "wall", velocity=(1.0, 0.0))

x, y = sim.coordinates()
middle = len(x) // 2


def centre_line():
    u = sim.velocity()[0]
    return 0.5 * (u[middle - 1] + u[middle])


profile = [centre_line()]


def steady(run):
    profile.append(centre_line())
    if np.abs(profile[-1] - profile[-2]).max() < 1e-6:
        run.stop("steady")


run = runner.Runner(sim, stop_time=40.0, progress=None)
run.add_callback(steady, runner.EveryTime(1.0))
t0 = time.perf_counter()
run.run()
seconds = time.perf_counter() - t0

change = np.abs(profile[-1] - profile[-2]).max()
u = np.interp(ghia[:, 0], np.r_[0.0, y, 1.0], np.r_[0.0, centre_line(), 1.0])
deviation = np.abs(u - ghia[:, 1]).max()
line = (f"lattiflow,{lf.__version__},{device},{os.environ.get('OMP_NUM_THREADS', '')},{N},{sim.time:.1f},"
        f"{sim.units.steps(sim.time)},{seconds:.2f},{deviation:.4f},{change:.1e}")
print(line)
with open(csv, "a") as fh:
    fh.write(line + "\n")
