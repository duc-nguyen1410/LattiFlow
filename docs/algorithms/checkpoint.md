# Checkpoint and restart

Source: `detail/output/checkpoint.hpp`

[← index](README.md) · API: `Solver::save_checkpoint`, `Solver::load_checkpoint` (`include/lattiflow/lattiflow.hpp`), the same two in `RefinedSolver` (`refined.hpp`) · tests: `tests/test_checkpoint.cpp`, `tests/test_mpi.cpp`, `python/tests/test_checkpoint.py`

A run can stop and go on later, with the same result as a run that was not
interrupted: the same bits on the CPU and on the GPU (bodies of the immersed
boundary method: to round-off, see below).

```{image} ../pictures/restart_steps.png
:alt: Top: a first run starts with set_fields and ends with save_checkpoint; a second run of the same script starts with load_checkpoint and goes on, equal bit for bit. Bottom: the file holds what changes in time, the script sets the rest again, and a few entries are compared on loading
:width: 100%
:target: ../_images/restart_steps.png
```

*Top: a run that stops and goes on. Bottom: what the file holds, what the script sets again and what is compared. Click the picture to enlarge it.*

## How a restart works

1. `save_checkpoint(path)` writes the state that changes in time to one
   binary file.
2. Later, **build the solver again with the same script**: grid, lattice,
   collision, boundaries, geometry, bodies, scalars, forces.
3. Call `load_checkpoint(path)` in place of the initial condition
   (`set_uniform`, `set_fields`, ...), then `run()`.

The file holds the state only, not the set-up. A short header describes the
solver that wrote the file; loading compares it with the solver that reads
and throws `std::runtime_error` (Python: `RuntimeError`) that names the
first entry that differs, for example

```
lattiflow::load_checkpoint: state.chk: nx is 12 in the file but 14 in this solver.
Build the solver with the same setup as the run that wrote the file, then load it
```

## What is in the file

| Solver | Header (checked on load) | State |
|---|---|---|
| all | format version, solver kind (regular / refined), lattice, `nx`, `ny`, `nz`, precision, MPI ranks | `time_step` |
| regular (`solver_state.hpp`) | number of scalars, phase field on/off, number of boundary cells, number of IBM bodies and of their markers | flow populations; the force of the last step; per scalar: populations and the field $C$; phase field: populations, $\phi$, pressure, velocity; per IBM body: position, velocity, angle, the spring-mount state and its history (`body_history`); marker positions and forces, the force field; running averages: settings, shift, sums, sample count |
| refined (`refined_state.hpp`, `refined_ibm.hpp`) | block size, number of levels, blocks per level, number of scalars, number of IBM bodies and of those on springs | per level: block coordinates (checked), both population buffers, the moments at the level interfaces of the last coarse step, per scalar both buffers and the field; the force of the last step; IBM bodies (with the spring-mount state and history) and, per level, marker positions, the accumulated marker forces and the force field |
| MPI (`mpi.cpp`) | the global grid and the number of ranks, in the index file `path` | one file `path.rank<r>` per rank, written by the rank's local solver: its slab and ghost planes |

Not in the file, because the script sets them again: boundary table and
inlet profiles, geometry and link fractions, relaxation times, porous
zones, the force per cell (`set_body_force_field`), scalar source terms and
the sponge layer (`set_scalar_source`, `set_sponge`), body shapes and spring constants. The value $C$ of a scalar
with a source is in the file (the field $C$), so a restart with the same
source and sponge continues bit for bit. Work arrays that every step
rebuilds are left out too, and so is the working data of the adjoint.

**The second population buffer.** The regular solver keeps two buffers and
swaps them every step. A step writes every fluid cell of the output
buffer, but not the boundary cells: these keep what an earlier step left
there (the ghost values of the convective outflow, for one). So the file
holds the current buffer in full and, of the other buffer, the boundary
cells only (`save_buffers()` / `load_buffers()`).

**Running averages.** The file brings the settings back: a solver that
loads a file with averages continues them without a call to
`start_averaging()` (calling it with the same arguments is fine: it
resumes). After loading a file without averages, a solver that averages keeps
its settings but starts again from zero samples: those it had belong to
another run. The refined solver never has averages in the file, so it always
starts them again.

**Time-dependent inlets.** The step counter is in the file, so a Python
inlet `amplitude(t)` continues from the right step.

## The file

```
magic "LATTIFLOW-CHKPT\n" (16 bytes), byte-order mark, format version (uint32 each)
header entries: name, value   (texts: uint64 length + characters)
state: numbers as raw bytes; arrays as uint64 count + values
the text "viscosity" and one double: lattice units, level 0
end mark "CHKPTEND"
```

- Numbers are in the **precision of the solver** (a single-precision run
  writes Float32 populations) and in the byte order of the machine. A file
  loads only into a build with the same precision, byte order and format
  version; each of these is checked.
- Regular solver: arrays are in C order, so a file written on the GPU loads
  on the CPU and back. Refined solver: arrays are in the order of its views,
  which is the same on both devices.
- The viscosity is there to be compared only; loading does not set it
  ("Errors" below). Files of version 0.3.2 and earlier end without it and load
  without the comparison.
- The file is written as `path.tmp` and renamed at the end, so an older
  checkpoint at `path` stays whole until the new one is complete. A file
  without the end mark is refused. With MPI no file is renamed before every
  rank has written its own ("Errors" below).
- Size of a regular flow file: the populations, `8 Q` bytes per cell in
  double precision (D3Q19: 152 MB for $100^3$ cells), half of that in
  single, plus the same again for the boundary cells only; each scalar adds
  its own populations and one field. A refined
  file holds two population buffers per level.

## Errors

All checks of the header run before anything in the solver changes, so a
refused file leaves the solver as it was. The same holds for a missing
file, a file that is not a checkpoint, and a truncated one. Only when the
header fits but an array later in the file has another size (a different
refinement with the same number of blocks, say) can the load stop half
way: set the initial condition or load a good file before going on.

**Another viscosity is a warning.** The file holds lattice units. With
`Simulation` and another time step (`lattice_velocity`, `ref_velocity`) the
velocities in m/s and the time would change without a word. But a new
viscosity for the second part of a run is a normal use, and a solver cannot
tell the two apart. So `load_checkpoint` of the Python package compares its
viscosity in lattice units with the one in the file and warns when they differ
([decision 133](../decisions.md)). The C++ call does not compare.

**Set-ups without a checkpoint.** `save_checkpoint` throws for a porous shape
that moves, for a finite-volume scalar on the regular solver and for two fluids
on a refined grid. In C++ `check_checkpoint()` gives the same error without
writing a file. The run manager asks at the start of `run()`, so a long run
does not stop at the step of its first checkpoint.

With MPI every rank checks the index file, then loads its own file; the
ranks agree on the result (`agree()` in `mpi.cpp`), so if one rank fails,
all ranks throw. An error from the index file (other grid, other number of
ranks) changes nothing. If only one rank's own file is bad or missing, the
other ranks have loaded theirs: load a good checkpoint or set the initial
condition before going on.

Saving with MPI: every rank writes its complete file as `<file>.tmp`, and the
files are renamed only when all ranks have succeeded, the index last. If a
write fails (a full disk, say), every rank throws, the temporary files are
removed and the earlier checkpoint is whole. The renames of several files are
not one operation: if one of them fails, or the job dies between them, the set
can hold files of two saves. On a failed rename every rank throws, and the new
files that were not renamed stay as `<file>.tmp`; renaming them by hand
completes the new checkpoint. To be safe against this too, save under two
names in turn.

## Bit-identical, with one exception

`tests/test_checkpoint.cpp` runs n steps, saves, runs m more; a second
solver loads and runs the m steps. Populations and all reported fields
agree with max |difference| = 0, on CPU and GPU, and both runs then write
the same checkpoint bytes.

The exception is a body of the immersed boundary method. Its markers add
their forces to the grid in parallel (`Kokkos::atomic_add` in `ibm.hpp`),
so the order of the additions, and with it the last bits, can change
between two runs of the same program when it uses more than one thread or
a GPU. A restarted IBM run then agrees with the uninterrupted one as well
as two uninterrupted runs agree with each other: about $10^{-14}$ after 20
to 40 steps in the test, with 4 threads and on the GPU (the test allows
$10^{-10}$ there). With one CPU thread the order is fixed and the restart
is exact (ctest `checkpoint_serial`).

## Debugging tips

- The error names the header entry: fix that part of the set-up.
- "N values in the file but M in this solver" after a header that fits:
  the geometry, the bodies or the refinement differ.
- To check a restart of your own case, run it once with a save in the
  middle and once from the file, and compare `populations()`.
