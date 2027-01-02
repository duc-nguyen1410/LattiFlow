# Running a simulation: schedules, output, checkpoints

`sim.run(steps)` advances the flow. A long run also needs things done on the
way: a progress line, a probe every few steps, files for ParaView, a
checkpoint every hour, a clean stop before the batch job's time limit. The
run manager `lattiflow.runner` owns the time loop for that. You attach what
is to be done, each with a **schedule**, and call `run()`:

```python
import numpy as np
import lattiflow as lf
from lattiflow import runner

# The set-up, in lattice units: a channel with a cylinder, Re = U D / nu = 60.
nx, ny, D, U = 320, 82, 16, 0.05
sim = lf.Solver((nx, ny), tau=3 * (U * D / 60) + 0.5)
wall = sim.add_boundary("wall")
ids = np.zeros(sim.shape, np.uint8)
ids[:, 0] = ids[:, -1] = wall
ids[0, 1:-1] = sim.add_boundary("velocity", velocity=(U, 0))
ids[-1, 1:-1] = sim.add_boundary("pressure_extrapolated", density=1.0)
x, y = np.indices(sim.shape)
ids[(x - 64) ** 2 + (y - 42) ** 2 <= (D / 2) ** 2] = wall
sim.geometry = ids
sim.set_uniform(1.0, (U, 0))

run = runner.Runner(sim, stop_step=4000)           # the run ends at time step 4000

# A callback: f(runner), here a probe of the cross-stream velocity behind the cylinder.
signal = []
run.add_callback(lambda run: signal.append(sim.velocity()[1, 112, 42]), runner.EverySteps(10),
                 name="probe")

# A callback may stop the run.
def watch(run):
    speed = np.abs(sim.velocity()).max()
    print(f"step {run.step}: largest speed {speed:.3f}")
    if speed > 0.3:
        run.stop("the flow is too fast for the lattice")

run.add_callback(watch, runner.EverySteps(1000))

# Output: files for ParaView, and the velocity on the line y = 42 as NumPy files.
run.add_output(lf.VtkSeries("running_out/flow"), runner.EverySteps(1000))
run.add_output(runner.NpzSeries("running_out/line", ["velocity"], index=(slice(None), 42)),
               runner.EveryTime(500))

# Checkpoints: every 2000 steps and at the end; the two newest files are kept.
run.add_checkpointer("running_out/state", runner.EverySteps(2000))

print(run)
run.run(pickup=True)                               # continues from a checkpoint if there is one

print(f"ended at step {run.step} ({run.stop_reason}), {run.wall_seconds:.1f} s, "
      f"{len(signal)} probe samples in this run")
line = runner.load_npz("running_out/line")
print("steps of the line output:", line["step"], " array:", line["velocity"].shape)
```

Save it as `running.py` and run `python running.py` (about ten seconds on a
laptop CPU). It prints the runner, the lines of `watch`, a progress line about
every two seconds, and at the end

```text
ended at step 4000 (stop_step), ... s, 400 probe samples in this run
steps of the line output: [ 500 1000 1500 2000 2500 3000 3500 4000]  array: (8, 2, 320)
```

The folder `running_out/` then holds `flow.pvd` with four `.vti` files, eight
`line_<step>.npz` files and the checkpoints `state_00002000.chk` and
`state_00004000.chk`. Run the script a second time: it picks up from step 4000
and has nothing left to do. Change `stop_step` to 6000 and it runs the 2000
steps that are missing.

```{image} ../pictures/run_schedule.png
:alt: A time line from step 0 to step 4000 with one row for each thing attached to the runner and a mark at every step where it is due
:width: 100%
:target: ../_images/run_schedule.png
```

*The run of the script above: one row for each thing that was attached, with a mark at every time step
where it is due. Click the picture to enlarge it.*

## Schedules

A schedule says when something is due. Steps are the solver's `time_step`,
counted from 0; time is `time_step * dt`.

| Schedule | Due |
|---|---|
| `runner.EverySteps(n)` | at steps n, 2n, 3n, ... |
| `runner.EveryTime(T)` | at the first step at or after T, 2T, 3T, ... |
| `runner.AtSteps([s1, s2, ...])` | at these steps |
| `runner.AtTimes([t1, t2, ...])` | at the first step at or after each time |
| `runner.EveryWallTime(seconds)` | when this much wall-clock time has passed since it was last due |

- **Time** is lattice time for a `Solver` or a `RefinedSolver` (one unit per
  step, so `EveryTime(500)` and `EverySteps(500)` are the same) and seconds
  for a [`Simulation`](../units-guide.md), whose time step is `sim.units.dt`.
- The time step of a lattice Boltzmann run is fixed, and the runner never
  changes it. A time that falls between two steps is due at the later one.
  The k-th time of `EveryTime(T)` is k T, not a sum of rounded intervals, so
  the output times do not drift.
- Nothing is due at the step a run starts from. For a file of the initial
  state, call the writer yourself before `run()`, e.g. `series.write(sim)`.
- Schedules hold no state, which is why a run that is picked up from a
  checkpoint is due at the same steps as one that was not interrupted.
  `EveryWallTime` is the exception: its steps depend on the machine.

The runner advances the solver with `sim.run(n)`, with `n` the number of
steps to the next thing that is due. The pieces give the same bits as one
`sim.run(steps)`, except with [finite-volume scalars](../algorithms/weno_scalar.md#a-fixed-window-and-the-state-between-two-runs),
where a piece also ends a window of the scalar. With nothing attached, `progress=None` and `check=None` the
run is one call of `sim.run`; with the defaults it is a piece per 1000 steps
(the check) and per two seconds (the progress line). With a wall-clock
schedule the runner estimates from the speed of the last piece how many steps
fit into the time that is left; the first pieces of a run are short (1, 8,
64, ... steps) until the speed is known. With finite-volume scalars it takes pieces of a fixed
number of steps instead, so that a script gives the same numbers every time it runs.

The loop itself costs under a microsecond per piece. On an 800 × 200 grid a
callback every 100 steps changed the run time by less than the scatter
between repeated runs (about 1 %).

## The runner and when it stops

```python
run = runner.Runner(sim, stop_step=None, stop_time=None, wall_time_limit=None,
                    progress=2.0, check=runner.EverySteps(1000))
```

- `stop_step`: the run ends when `time_step` reaches it. It is counted from
  step 0, not from where the run starts, so a run that is picked up ends at
  the same step.
- `stop_time`: the run ends at the first step at or after this time.
- `wall_time_limit`: the run ends after the first piece that finishes later
  than this many seconds after `run()` started. With a checkpointer the state
  is saved, and the next job continues ([below](#checkpoints-and-pickup)).
- Give at least one of the three. They are attributes and may be changed
  between runs: `run.stop_step += 1000; run.run()`.
- `run.stop_reason` tells why the run ended: `"stop_step"`, `"stop_time"`,
  `"wall_time_limit"`, or the text a callback gave to `run.stop(text)`.
- `run.wall_seconds` is the wall-clock time of the last `run()` and
  `run.solver_seconds` the part of it inside the solver.
- `print(run)` lists what is attached, with the schedules.

The runner is built from a `Solver`, a `RefinedSolver` or a `Simulation`.
`run.sim` is that object, `run.solver` the solver that is stepped
(`sim.solver` of a `Simulation`), `run.step` and `run.time` the present step
and time. It calls only the public methods of the solver, so it runs on the
CPU and the GPU alike. The Python module has no MPI
([MPI guide §8.2](../mpi-guide.md#82-python)), so neither has the runner.

## Callbacks

`run.add_callback(f, schedule, name=None)` calls `f(run)` when the schedule
is due. Callbacks that are due at the same step are called in the order they
were added. A callback reads the state from the solver (`run.sim`) and may
call `run.stop(reason)`: what else is due at that step is still done, then
the run ends.

A copy of a field to NumPy costs about as much as a few time steps. Sample a
few cells often and whole fields seldom, or use `sim.probe(cells)`, which
copies only the cells asked for.

## Progress lines

About every two seconds, and at the end, the runner prints

```text
step 2300/4000 ( 57 %)     412 MLUPS  passed     2 s  left     1 s
```

the step, the part done, the speed of the last piece in million lattice
updates per second, the wall-clock time passed and an estimate of the time
left. `progress=10` prints every ten seconds, `progress=None` nothing.

## The check for a blow-up

A run with too large a velocity or too small a viscosity for its resolution
blows up: the numbers grow until they overflow. The runner checks on the
schedule `check` (default: every 1000 steps), at the end of the run and
before every checkpoint that the total mass `sim.mass()` is finite, and
raises `FloatingPointError` otherwise:

```text
FloatingPointError: the run has blown up: the total mass is nan at step 3000 (it was finite at step 2000). ...
```

The check is one sum over the grid on the device, with no copy of a field:
less than the cost of one time step per check. The mass turns into `inf` or
`nan` when the populations overflow, which in double precision is some
hundred steps after the growth starts, so the step in the message is the step
of the check, not of the cause. `check=None` switches the check off.

## Output

`run.add_output(writer, schedule)` writes a snapshot when the schedule is due.

- `sim.vtk_series(prefix)` of a `Simulation` writes `.vti` files for [ParaView](paraview-output.md) (the
  whole grid, in m, s and SI units) and the `.pvd` file to open. For a `Solver` it is `lf.VtkSeries(prefix)`,
  in lattice units.
- A `runner.NpzSeries(prefix, fields, index=None)` writes NumPy files
  `prefix_<step>.npz`, one per snapshot, with the arrays in the units of
  `run.sim` (SI for a `Simulation`), plus `step` and `time`.
- A `runner.H5Series(path, fields)` writes every snapshot into one HDF5 file
  with an XDMF file for ParaView, in the units of `run.sim`
  ([below](#hdf5-output-with-an-xdmf-file)).

```{image} ../pictures/output_files.png
:alt: Four rows: the call in the script, the files it writes, and the program or call that opens them, for a VTK series, an HDF5 series, a NumPy series and checkpoints
:width: 100%
:target: ../_images/output_files.png
```

*The three writers and the checkpoints of [Checkpoints and pickup](#checkpoints-and-pickup): what each
writes and what opens it. Click the picture to enlarge it.*

`fields` is a list of names: methods that return an array (`"density"`,
`"velocity"`, `"vorticity"`, ...) and scalars, by the `name` that `add_scalar`
of a `Simulation` gave them (`"scalar"` is the first one). Or it is a dict of
functions `f(sim)`:

```python
runner.NpzSeries("out/full", ["density", "velocity"])                 # whole fields
runner.NpzSeries("out/heat", ["velocity", "T"])                       # with the scalar named T
runner.NpzSeries("out/plane", ["velocity"], index=(40,))              # the plane (2D: line) x = 40
runner.NpzSeries("out/line", ["velocity"], index=(slice(None), 42))   # y = 42
runner.NpzSeries("out/point", ["density"], index=(112, 42))           # one cell (3D: a line along z)
runner.NpzSeries("out/numbers", {"mass": lambda sim: sim.mass(),
                                 "energy": lambda sim: sim.kinetic_energy()})
```

`index` is applied to the grid axes of the fields given by name; a velocity
keeps its component axis in front. Functions store what they return.
`runner.load_npz(prefix)` reads a series back as a dict of arrays with the
snapshots stacked along a new first axis, so a point output becomes a time
series: `data["density"]` has shape `(snapshots,)`, with the steps in
`data["step"]`.

Every file also holds the cell-centre coordinates of the grid, `x`, `y` (and
`z`): in the units of a `Simulation`, cell numbers for a `Solver`. A
`RefinedSolver` gives its fields on the uniform grid of the finest level, and
the coordinates are those of that grid in level-0 cells (level-0 cell `i` is
centred on `i`; with two levels the first values are -0.25, 0.25, 0.75). A
plot in the coordinates of the domain therefore needs only the files, not the
simulation:

```python
from lattiflow import runner, viz

data = runner.load_npz("out/flow")            # written by NpzSeries("out/flow", ["velocity"])
fig, ax = viz.plot_vorticity(data["velocity"][-1], x=data["x"], y=data["y"])
fig.savefig("vorticity.png")
```

One file per snapshot was chosen over one growing file because a `.npz` file
cannot be appended to: a run that dies loses nothing that was written, and a
run that is picked up writes files of the same names again. For a signal that
is sampled every few steps over a long run, collect it in a callback instead
(as `signal` above) or use `sim.run_probes`. NetCDF output is not part of
this version.

## HDF5 output with an XDMF file

`runner.H5Series(path, fields=("density", "velocity"), compression=None)`
writes all snapshots of a run into one file `path.h5` and keeps a small text
file `path.xdmf` next to it that tells ParaView what the HDF5 file holds. It
works with a `Solver`, a `Simulation` and a `RefinedSolver`, in 2D and 3D, in
serial. It needs the `h5py` package, which is not installed with LattiFlow:

```bash
pip install "lattiflow[io]"
```

```python
import lattiflow as lf
from lattiflow import runner

sim = lf.Simulation(size=(0.04, 0.02), ref_length=0.02, cells=32, ref_velocity=0.1,
                    viscosity=1e-4, density=1000.0, periodic=(True, False))
sim.set_body_force(acceleration=(0.1, 0.0))

run = runner.Runner(sim, stop_time=1.0)
run.add_output(runner.H5Series("running_h5/flow", ["density", "velocity", "pressure"]),
               runner.EveryTime(0.1))
run.run()

data = runner.load_h5("running_h5/flow")
print(data["time"])                           # 0.1, 0.2, ..., 1.0 to within one time step
print(data["velocity"].shape)                 # (10, 2, 64, 32): snapshot, component, x, y
print(data["velocity"][-1, 0].max(), "m/s")
```

This writes `running_h5/flow.h5` and `running_h5/flow.xdmf`. `fields` follows
the same rules as for an `NpzSeries`: names of methods and scalars, or a dict of
functions `f(sim)`. There is no `index`: the fields are stored on the whole
grid. `compression="gzip"` makes the file smaller and the writing slower; the
data are the same.

`runner.load_h5(path)` returns the same dict as `runner.load_npz` does for an
`NpzSeries` with the same fields: the snapshots along the first axis, the
arrays in the order of the solver's getters, and the coordinates `x`, `y`
(and `z`) once. Code written for one works with the other.

### Opening the result in ParaView

1. File, Open, and choose `flow.xdmf` (not the `.h5` file). The two files
   must stay in the same folder.
2. If ParaView asks for a reader, choose "XDMF Reader" or "Xdmf3 Reader S".
   Both work.
3. Press Apply. The fields appear as cell data, one value per lattice cell,
   and the time controls step through the snapshots. With a `Simulation` the
   axes are in metres and the time in seconds.

A 2D run appears as a plane in x and y that is one cell thick in z, and its
velocity has a third component of zero.

### What the HDF5 file holds

| Where | What |
|---|---|
| attributes of the file | `lattiflow_version`, `lattice`, `precision`, `shape` (nx, ny[, nz]), `spacing` (the cell size per axis), `origin` (the position of the first cell centre), `dt` (time per step), `units` (`"SI"` for a `Simulation`, `"lattice"` for a `Solver`), `axis_order` (`"zyx"`) |
| `/x`, `/y`, `/z` | the cell-centre coordinates, stored once |
| `/step_00001200` | one group per snapshot, named by its step, with the attributes `step` and `time` |
| `/step_00001200/velocity` | one dataset per field, with the attribute `kind` |

The datasets are stored with z as the first axis and x as the last, because
that is the order in which XDMF and ParaView read a grid: `dataset[k, j, i]`
is the cell `(i, j, k)`. A scalar field (`kind = "scalar"`) has the shape
`(nz, ny, nx)` and a vector field (`kind = "vector"`) the shape
`(nz, ny, nx, 3)`, with the components last. A 2D grid is stored as one
layer, `nz = 1`, and its vectors get a third component of zeros. The XDMF
file then describes exactly what is in the file, and nothing is stored
twice. `load_h5` undoes this, so in Python the arrays look like those of
`sim.density()` and `sim.velocity()`. To read the file with `h5py` directly:

```python
import h5py

with h5py.File("running_h5/flow.h5", "r") as f:
    print(f.attrs["units"], f.attrs["shape"], f.attrs["spacing"])
    u = f["step_00000320/velocity"][()]       # shape (1, 32, 64, 3): z, y, x, component
    ux = u[0, :, :, 0].T                      # the x-velocity with the shape (64, 32) of sim.shape
```

What a function returns in another shape (a number, a line) is stored as it
is, with `kind = "other"`. `load_h5` returns it, and the XDMF file leaves it
out.

One file holds the whole run, and the file is opened and closed for every
snapshot, so between two snapshots the file on disk is complete. A job that
is killed in the middle of writing a snapshot can leave a damaged file; an
`NpzSeries` or a `VtkSeries`, with one file per snapshot, does not have this
risk. A run that is picked up from a checkpoint appends to the file (next
section). An `H5Series` does not write over a file of another run: if the
file at `path` has another grid, lattice, precision or unit system, the
first snapshot raises an error. Delete the old file, or choose another path.
Snapshots of an earlier run on the same grid stay in the file until it is
deleted. A run under MPI is not supported.

A `RefinedSolver` is written as an `NpzSeries` writes it: every field on the
uniform grid of the finest level, as `sim.density()` returns it (finer cells
averaged, coarser cells repeated). The file and the XDMF file then describe
one uniform grid: the attribute `shape` is that grid, `spacing` is
`1 / 2**(num_levels - 1)`, and the coordinates are in level-0 cells, with
level-0 cell `i` centred on `i` as for a `Solver`. The levels and blocks are
not in the file. Add `"level": "level_map"` to a dict of fields to store
which level owns each cell. For files that keep every level at its own
resolution use `write_vtk` or a `VtkSeries`
([Output for ParaView](paraview-output.md)).

## Checkpoints and pickup

`run.add_checkpointer(prefix, schedule, keep=2)` writes a
[checkpoint](checkpoint.md) `prefix_<step>.chk` when the schedule is due and
when a run ends, and deletes all but the newest `keep` files. A file is
written under a temporary name and renamed when it is complete. If the job
dies while writing, the earlier files are intact; this is why two are kept.
At a step, the checkpoint is written after the callbacks and the output of
that step.

`run.run(pickup=True)` loads the newest checkpoint and goes on from its
step. Without a file it starts from the state the script has set up, so the
same script serves for the first job and for every later one. For a batch
job with a time limit of two hours:

```python
run = runner.Runner(sim, stop_step=2_000_000, wall_time_limit=110 * 60)
run.add_output(lf.VtkSeries("out/flow"), runner.EverySteps(20_000))
run.add_checkpointer("out/state", runner.EveryWallTime(30 * 60))
run.run(pickup=True)
print(run.stop_reason)          # "wall_time_limit": submit the job again; "stop_step": done
```

After a pickup the run continues as if it had not been interrupted: the
solver restarts bit for bit ([checkpoint and restart](checkpoint.md)), and
the schedules are due at the same steps. What happened between the
checkpoint and the end of the earlier job is done again, and the output
files of those steps are written again with the same content. An `H5Series`
appends to its file: a snapshot of a step that is already in the file is
written over in place, so no step appears twice, and the XDMF file lists the
snapshots of all jobs.

Not restored by a pickup:

- What a callback has collected in Python (a list of probe samples): write
  it to a file in the callback, or use an `NpzSeries`.
- The `.pvd` file of a `VtkSeries` lists the snapshots of the last job only.
  The `.vti` files of the earlier jobs stay on disk.
- A run with bodies of the immersed boundary method repeats to round-off,
  not bit for bit, with several threads or on a GPU (with or without a
  restart).

A checkpoint that does not fit the solver (another grid, lattice or
precision) is an error, not a fresh start. One from a run with another time step
or viscosity gives a warning. A set-up that has no checkpoint yet
([which ones](checkpoint.md)) gives its error at the start of `run()`, not when
the first checkpoint is due.

## With physical units

With a [`Simulation`](../units-guide.md) times are in seconds and the NumPy
output in SI units:

```python
import lattiflow as lf
from lattiflow import runner

sim = lf.Simulation(size=(0.04, 0.02), ref_length=0.02, cells=32, ref_velocity=0.1,
                    viscosity=1e-4, density=1000.0, periodic=(True, False))
sim.set_body_force(acceleration=(0.1, 0.0))

run = runner.Runner(sim, stop_time=1.0)                              # one second
run.add_output(runner.NpzSeries("running_si/profile", ["velocity"], index=(0,)),
               runner.EveryTime(0.1))                                # every 0.1 s
run.run()
data = runner.load_npz("running_si/profile")
print(data["time"])                       # 0.1, 0.2, ..., 1.0 to within one time step
print(data["velocity"][-1, 0].max(), "m/s")
```

## What is not included

Time averages over an output window are not part of the runner. The solver
has running averages (`start_averaging`, [post-processing](post-processing.md)),
and their sums are in the checkpoint (uniform solver only; on a refined grid
they start again). A window average in Python would lose
its sums at a pickup.

Reference: [`lattiflow.runner`](../api/python.md). Tests:
`python/tests/test_runner.py`, `python/tests/test_runner_h5.py`. The example
[examples/cylinder.py](../../examples/cylinder.py) uses the runner for its
force samples, its progress lines and its ParaView output;
[examples/long_run.py](../../examples/long_run.py) has checkpoints, a restart
and HDF5 output.
