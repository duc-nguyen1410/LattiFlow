# ParaView output

How to write files for [ParaView](https://www.paraview.org), a free program that draws flows in 2D and 3D. With
`lf.Simulation` the positions in the files are in metres, the time is in seconds and the values are in SI units:

```python
sim.write_vtk("results/state")                          # the flow now: state.vti

out = sim.vtk_series("results/run")                     # a film: run.pvd and run_<step>.vti
for _ in range(100):
    sim.run(time=0.1)
    out.write(sim)
```

Open the `.pvd` file in ParaView to play the series, or a single `.vti` file. A file holds the velocity, the pressure, every
scalar under its name, with two fluids their phase, and `cell_id`. It is 0 in the fluid, so the threshold `cell_id > 0` shows walls and
bodies. The files also have the layer of boundary cells around the domain. Add the scalars before you call `vtk_series`. Two arguments change what is written:

```python
sim.write_vtk("results/state", fields=("velocity", "density"),        # only these
              extra=("vorticity", "q_criterion", "avg:velocity"))     # and these, computed from the flow
```

`extra` takes any field of the [post-processing](post-processing.md) page by name. `precision="double"` writes 8 bytes per number
in place of 4. Size per cell in single precision: 17 bytes with velocity, pressure and `cell_id`, and 4 more for each scalar; a file of 256³ cells is about 285 MB.

The run manager writes the series on a schedule in place of the loop above:
`run.add_output(sim.vtk_series("results/run"), runner.EveryTime(0.1))`
([Running a simulation](running.md#output)).

```{image} ../pictures/output_files.png
:alt: Four rows: the call in the script, the files it writes, and the program or call that opens them, for a VTK series, an HDF5 series, a NumPy series and checkpoints
:width: 100%
:target: ../_images/output_files.png
```

*The VTK series (first row) beside the other files a run can write. Click the picture to enlarge it.*

**With `lf.Solver`** the files are in lattice units. `spacing`, `origin` and `dt` place them in space and time, and the values stay as they are:

```python
sim.write_vtk("results/state.vti")                 # one snapshot

out = lf.VtkSeries("results/run",                      # results/run.pvd + results/run_<step>.vti
                   fields=("density", "velocity", "pressure", "cell_id"),
                   precision="single",                 # Float32 (default) or "double"
                   spacing=0.01, origin=(0, 0, 0),          # physical grid placement
                   dt=1e-4)                            # physical time per step (ParaView time axis)
for _ in range(100):
    sim.run(500)
    out.write(sim)
```

Here the pressure is (ρ − 1)/3. `lf.VtkSeries` writes lattice units for a `Simulation` too; use `sim.vtk_series` there.

Each `.vti` is VTK XML ImageData with binary data: the cells are points, and a velocity has 3 components (z = 0 in 2D). The time is
stored as `TimeValue`. Files are written under a temporary name and renamed, so
ParaView never reads a half-written snapshot. The format is described in [algorithms/vtk.md](../algorithms/vtk.md).

In C++ the same is in `lattiflow/vtk.hpp`:

```cpp
#include <lattiflow/vtk.hpp>
lattiflow::write_vtk(*sim, "results/state.vti");
lattiflow::VtkSeries out("results/run");   // options via lattiflow::VtkOptions
out.write(*sim);
```

The examples take `--vtk PREFIX`, e.g.
`./build/release/lattiflow_cavity --vtk results/cavity` or
`python examples/cylinder.py --vtk results/cylinder`.

**Refined grids** are written as
a multiblock file `state.vtm` plus one ImageData file per level in
`state/level_<L>.vti`. Each level file covers the bounding box of that
level's blocks with *cell* data (spacing / 2^L); cells that belong to another
level are flagged `vtkGhostType` = 32 (hidden), so ParaView shows every region
at its own resolution and the levels tile the domain without overlap. An
extra cell array `level` colours the refinement. Derived fields
(`extra=("vorticity",)`) are written for every level. The size is at most that of
a uniform grid at the finest level (when the refinement is spread over the
whole domain), usually far less. Try
`python examples/cylinder_refined.py --vtk results/cyl`.
