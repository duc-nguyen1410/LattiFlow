# Checkpoint and restart

A run can stop and go on later. `save_checkpoint(path)` writes the state
that changes in time; a new solver, **built with the same script**, calls
`load_checkpoint(path)` in place of the initial condition and continues with
the same bits as a run that was not interrupted:

```python
import numpy as np
import lattiflow as lf

def channel():                                 # the set-up, the same for both runs
    sim = lf.Solver((64, 34), tau=0.8)
    ids = np.zeros(sim.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = sim.add_boundary("wall")
    sim.geometry = ids
    sim.body_force = (1e-5, 0)
    return sim

sim = channel()
sim.run(500)
sim.save_checkpoint("state.chk")               # the state after 500 steps
sim.run(500)

again = channel()                              # later, or in another program
again.load_checkpoint("state.chk")             # in place of set_uniform() / set_fields()
again.run(500)
print(again.time_step, np.abs(again.velocity() - sim.velocity()).max())   # 1000 0.0
```

In C++ the two functions have the same names (`sim->save_checkpoint("state.chk")`),
for `Solver` and `RefinedSolver`. With `Simulation` they are calls of
`sim.solver`: `sim.solver.save_checkpoint("state.chk")`.

- The file holds the state only: populations of the flow, of the scalars and
  of the phase field, the step counter, immersed bodies (positions,
  velocities, spring state and history), the convective outflow's values,
  running averages (uniform solver only), and for the refined solver every level. The set-up
  (geometry, boundaries, bodies, forces, scalar source terms and the sponge
  layer) comes from your script.
- A header records lattice, grid size, precision, number of scalars and
  bodies, the refinement layout and the number of MPI ranks. A file that does
  not fit is refused with an error that names the entry, e.g.
  `nx is 64 in the file but 128 in this solver`.
- The file holds lattice units. With another time step, for example another
  `lattice_velocity` of `Simulation`, the velocities in m/s and the time would
  change. So `load_checkpoint` warns when the viscosity in lattice units is not
  that of the run that wrote the file. If you changed the viscosity on purpose,
  the warning only confirms it.
- Three set-ups have no checkpoint yet and give an error: a porous shape that
  moves, a scalar with a finite-volume scheme on a uniform grid, and two fluids
  on a refined grid. The run manager (below) gives the error before the first
  step.
- The numbers are raw binary in the solver's precision: a file loads on CPU
  or GPU, but only into the same precision (single or double) and byte order.
  Size of a flow file: 8 Q bytes per cell in double, e.g. 152 MB for 100³
  cells of D3Q19.
- With MPI the file is `path` plus one `path.rank<r>` per rank; restart with
  the same number of ranks ([MPI guide §5.5](../mpi-guide.md#55-checkpoints-and-restart)).
- Bodies of the immersed boundary method add their forces in parallel, so
  with several threads or on a GPU such a run repeats only to round-off
  (with or without a restart).

## Automatic checkpoints and pickup

The run manager writes the checkpoints for you, on a schedule and when the
run ends, keeps the newest two, and continues from the newest one when the
script is started again:

```python
import numpy as np
import lattiflow as lf
from lattiflow import runner

sim = lf.Solver((64, 34), tau=0.8)             # the set-up, as above
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0] = ids[:, -1] = sim.add_boundary("wall")
sim.geometry = ids
sim.body_force = (1e-5, 0)

run = runner.Runner(sim, stop_step=1000)
run.add_checkpointer("state", runner.EverySteps(250))   # state_00000250.chk, ...
run.run(pickup=True)                # from the newest state_*.chk, or from the start
print(run.step, run.checkpoints())  # 1000 ['state_00000750.chk', 'state_00001000.chk']
```

A file is written under a temporary name and renamed when it is complete, so
a job that dies while writing leaves the earlier files intact. After a pickup
everything attached to the runner is due at the same steps as in a run that
was not interrupted. A wall-clock limit (`wall_time_limit`) ends a batch job
in time with a last checkpoint. See
[Running a simulation](running.md#checkpoints-and-pickup).

```{image} ../pictures/output_files.png
:alt: Four rows: the call in the script, the files it writes, and the program or call that opens them, for a VTK series, an HDF5 series, a NumPy series and checkpoints
:width: 100%
:target: ../_images/output_files.png
```

*The checkpoints (last row) beside the output files of a run. Click the picture to enlarge it.*

Example: [examples/long_run.py](../../examples/long_run.py) runs a wake in two
jobs and compares it with a run without a break.

Details: [docs/algorithms/checkpoint.md](../algorithms/checkpoint.md).
