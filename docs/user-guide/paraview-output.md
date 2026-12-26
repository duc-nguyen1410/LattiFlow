# ParaView output

How to write VTK files. The format is described in [algorithms/vtk.md](../algorithms/vtk.md); the [post-processing guide](../post-guide.md) covers the derived fields that can be written with them.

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

Open the `.pvd` in ParaView to step through the series. Each `.vti` is VTK XML
ImageData with binary data: lattice nodes are points, carrying `density`,
`velocity` (3 components, z = 0 in 2D), optional `pressure` = (ρ − 1)/3, and
`cell_id` (0 = fluid; threshold `cell_id > 0` to show obstacles). The time is
stored as `TimeValue`. Files are written under a temporary name and renamed, so
ParaView never reads a half-written snapshot. Size per point in single
precision: 17 bytes with the default fields (density, velocity, cell_id), 21
with pressure added; a 256³ snapshot is about 285 MB.

The run manager writes the series on a schedule in place of the loop above:
`run.add_output(out, runner.EverySteps(500))`
([Running a simulation](running.md#output)).

```{image} ../pictures/output_files.png
:alt: Four rows: the call in the script, the files it writes, and the program or call that opens them, for a VTK series, an HDF5 series, a NumPy series and checkpoints
:width: 100%
:target: ../_images/output_files.png
```

*The VTK series (first row) beside the other files a run can write. Click the picture to enlarge it.*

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

**Refined grids** (`RefinedSolver.write_vtk`, `VtkSeries.write`) are written as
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
