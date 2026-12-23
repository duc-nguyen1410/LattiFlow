# A long run in two jobs

A run that is longer than a batch job may last is cut into several jobs. Each
job saves the state of the flow at its end, and the next one goes on from
there. The script plays this through with the wake of a cylinder and compares
the result with a run without a break: the difference is 0.

![Vorticity behind a cylinder, drawn from the HDF5 file that two jobs have written](../long_run.gif)

*Vorticity in 48 snapshots around the restart at $t = 40\,D / U$, drawn from
the HDF5 file that both jobs wrote; the label names the job. Saved with
`--gif` (the second command under [Run it](#run-it)). The still picture of the
script is under [Result](#result).*

## Problem formulation

The script runs the same flow three times:

1. Job 1 builds the simulation, runs to half of the time and writes a
   checkpoint: a file with the state of the flow.
2. Job 2 builds the same simulation again, loads the checkpoint and runs to
   the end. Nothing of job 1 is left but its files.
3. A third run goes from the start to the end without a break, to compare
   with.

In practice job 1 and job 2 are the same script, started twice:
`run.run(pickup=True)` goes on from the newest checkpoint, or starts anew if
there is none. Both jobs write the velocity and the force on the cylinder to
one HDF5 file.

The flow is the wake of a cylinder of diameter $D$ in a stream of speed $U$.
The one input is the Reynolds number $Re = U D / \nu$. With lengths in $D$,
velocities in $U$ and times in $D / U$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u
    - \sigma(x)\, (\mathbf u - \mathbf e_x), \qquad \nabla \cdot \mathbf u = 0 .
$$

The last term is a sponge layer in front of the outlet, which absorbs the
vortices and the sound. Its rate $\sigma$ is zero outside the layer.

| | |
|---|---|
| Domain | $-4 \le x \le 12$, $-3 \le y \le 3$: 16 $D$ long and 6 $D$ wide, the centre of the cylinder at the origin |
| Grid | 16 cells across the diameter (`--cells`): 256 × 96 cells, lattice D2Q9 |
| Face `x-`, the inlet | given velocity: $\mathbf u = (1, 0)$ |
| Face `x+`, the outlet | given pressure: $p = 0$ (kind `"pressure_extrapolated"`) |
| Faces `y-`, `y+` | periodic |
| Sponge layer | the last 3 $D$ in front of the outlet, $9 \le x \le 12$: $\sigma$ rises from zero to 20 $U / D$ at the outlet |
| Cylinder | a circle of radius 0.5 with a wall at rest, placed at its exact position (interpolated wall) |
| Initial state | $\mathbf u = (1, 0.05)$ everywhere; the small cross-flow starts the vortex shedding |
| Reynolds number | $Re = U D / \nu = 100$ (`--reynolds`) |
| Viscosity | $\nu = 1 / Re = 0.01$, the coefficient in front of $\nabla^2 \mathbf u$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the diameter $D$, the speed of the stream $U$ and the density |
| Length of the run | 80 $D / U$ (`--time`), 25 600 time steps: job 1 to 40 $D / U$, job 2 from there to 80 |
| Output | velocity and force every 0.25 $D / U$ into `build/long_run/wake.h5` |
| Checkpoints | every 10 $D / U$ and at the end of each job, as `build/long_run/state_<step>.chk`; the two newest are kept |

A checkpoint holds the state of the flow only. The set-up comes from the
script, so every job builds the simulation with the same function:

```{literalinclude} ../../examples/long_run.py
:language: python
:pyobject: setup
```

One job: the run manager with the HDF5 output, the checkpoints, and the
pickup.

```{literalinclude} ../../examples/long_run.py
:language: python
:pyobject: job
```

The two jobs, the run without a break, and the comparison:

```{literalinclude} ../../examples/long_run.py
:language: python
:start-at: print("job 1")
:end-before: "try:"
```

## Reference

The reference is the same simulation run from the start to the end without a
break, in the same script. The value to reach is a difference of exactly 0:
a checkpoint holds the populations of the method as raw numbers, so the
restarted run goes on with the same bits
([checkpoint and restart](../user-guide/checkpoint.md)). The docstring of the
script states this result, and the test `test_long_run` asks for it.

The flow itself is not compared with anything here. For the numbers of this
wake see [flow past a cylinder](cylinder.md).

## Result

| Quantity | Run | Lattiflow | Reference | Number from |
|---|---|---|---|---|
| Largest difference of the velocity at the end, restarted run against the run without a break | default: 256 × 96 cells, 80 $D / U$, restart at 40 | 0 | 0 | docstring of `examples/long_run.py`, card of the [examples page](index.md); a run of the default command made for this page printed `0.0e+00 U` |
| The same | short run of the test (`--cells 8 --time 10`), restart at 5 | 0 | 0 | `python/tests/test_examples.py`, `test_long_run`, which asks for exactly 0 |
| Snapshots in the HDF5 file, and how many of them job 1 wrote | default | 320 and 160 | 320 and 160: one every 0.25 $D / U$, none twice | the run for this page |
| The same | short run of the test | 40 and 20 | 40 and 20 | `python/tests/test_examples.py`, `test_long_run` |

The expected numbers of snapshots are computed here from the length of the
run and the 0.25 $D / U$ between two snapshots. Job 2 writes to the file that
job 1 left, and no snapshot appears twice.

![Lift coefficient in time, in one colour per job, and the vorticity at the end of the run](../long_run.png)

*The picture that the script saves, made from the HDF5 file alone. Top: the
lift coefficient in time; the two colours are the two jobs, and the dotted
line marks the restart. Bottom: the vorticity at the end of the run.*

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| Lattiflow, `python examples/long_run.py` | 8 CPU threads of a workstation that ran other jobs | 256 × 96 | 80 $D / U$ in two jobs, and 80 $D / U$ once more without a break | 80 s | card of the [examples page](index.md), [examples/README.md](../../examples/README.md) |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The script needs `h5py`,
which is not installed with Lattiflow; the picture needs `matplotlib`, the
animation Pillow.

```bash
pip install "lattiflow[io]"
python examples/long_run.py
```

The docstring names no longer or finer run. The card of the
[examples page](index.md) has the run on a GPU that made the animation:

```bash
python examples/long_run.py --device gpu --gif long_run.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--reynolds` | `100` | Reynolds number $U D / \nu$ |
| `--cells` | `16` | cells across the diameter $D$ |
| `--time` | `80` | length of the whole run in $D / U$ |
| `--gif PATH` | off | also save an animation of the vorticity around the restart |

The script prints, for each of the three runs, a progress line about every two
seconds. It prints where job 1 ended and which checkpoints it left, the
checkpoint that job 2 picked up, and at the end what the HDF5 file holds and
the largest difference. This is the output of the default command in a run on
a CPU made for this page, without the progress lines:

```text
job 1
job 1 ended at t = 40.00; checkpoints: state_00009600.chk, state_00012800.chk
job 2
picked up from build/long_run/state_00012800.chk at step 12800
the same without a break
HDF5 file: 320 snapshots from t = 0.25 to 80.00, 160 of them from job 1
restarted run against the run without a break at t = 80.00: largest difference of the velocity 0.0e+00 U
saved build/long_run.png
```

It empties the folder `build/long_run` at the start and writes there the HDF5
file `wake.h5`, the file `wake.xdmf` that opens it in ParaView, and the
checkpoints. In the run for this page `wake.h5` had 190 MB and each checkpoint
1.8 MB. The picture is `build/long_run.png`; with `--gif` also the animation.

A job with a time limit also gets `wall_time_limit=<seconds>` in `Runner`: the
run then ends in time with a last checkpoint
([running a simulation](../user-guide/running.md#checkpoints-and-pickup)).

## References

This page names no paper: the reference is the run without a break.

## See also

- Guides: [running a simulation](../user-guide/running.md) for the run
  manager, its
  [HDF5 output](../user-guide/running.md#hdf5-output-with-an-xdmf-file) and
  its [checkpoints and pickup](../user-guide/running.md#checkpoints-and-pickup);
  [checkpoint and restart](../user-guide/checkpoint.md) for what a checkpoint
  holds; [how a checkpoint is written](../algorithms/checkpoint.md);
  [sources and sponge layers](../source-sponge-guide.md).
- API: {py:class}`lattiflow.runner.Runner`,
  {py:meth}`add_output <lattiflow.runner.Runner.add_output>`,
  {py:meth}`add_checkpointer <lattiflow.runner.Runner.add_checkpointer>`,
  {py:meth}`run <lattiflow.runner.Runner.run>`,
  {py:class}`lattiflow.runner.H5Series`, {py:func}`lattiflow.runner.load_h5`,
  {py:class}`lattiflow.runner.EveryTime`,
  {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_sponge <lattiflow.units.Simulation.set_sponge>`,
  {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`force <lattiflow.units.Simulation.force>`,
  {py:func}`lattiflow.viz.vorticity`.
- Related: [flow past a cylinder](cylinder.md), the same wake between walls
  with its drag and Strouhal number.
- Source: [examples/long_run.py](../../examples/long_run.py)
