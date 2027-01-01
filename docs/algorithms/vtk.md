# ParaView output

Source: `src/vtk.cpp`

[← index](README.md) · details: [methods §15](../methods.md#15-output-vtk-files) · API: `include/lattiflow/vtk.hpp`

Writes VTK XML files that ParaView and VisIt open directly. No external
library is needed.

```{image} ../pictures/output_files.png
:alt: Four rows: the call in the script, the files it writes, and the program or call that opens them, for a VTK series, an HDF5 series, a NumPy series and checkpoints
:width: 100%
:target: ../_images/output_files.png
```

*All files of a run; this page is about the first row. Click the picture to enlarge it.*

## Public functions

| Function | Writes |
|---|---|
| `write_vtk(solver, path, options)` | one `.vti` image of the regular solver |
| `write_vtk(refined_solver, path, options)` | a `.vtm` multiblock file plus one `.vti` per level in a folder |
| `VtkSeries::write(solver)` | `prefix_000123.vti` for the current step, then rewrites the `.pvd` time collection |
| `VtkSeries::add(file, t)` | adds an existing file to the collection |

`VtkOptions` selects the fields (density, velocity, pressure, cell id,
scalars) and the precision (Float32 by default, Float64 on request).
`VtkOptions::extra` adds derived fields by name (`Solver::derived`, e.g.
"vorticity", "q_criterion", "liutex", "avg:velocity", "reynolds_stress";
[derivatives.md](derivatives.md)): 2D vectors are padded to 3 components,
2×2 tensors to 3×3, and ":" in a name is written as "_". Both solvers: on a
refined grid each level writes `derived(name, level)`.

## How a file is built

1. `collect()` asks the solver for the chosen fields (`density()`,
   `velocity()`, `scalar()`, `geometry()`), in double, C order.
2. `write_image()` writes the XML header (extent, origin, spacing) and the
   data as raw binary appended after it (little-endian, 64-bit size
   headers): compact and fast.
3. `write_atomically()` writes to `name.tmp` and renames it, so ParaView never
   reads a half-written file.

Conventions:

- Regular solver: cell centres are the points of the image (point data).
  Velocity always has 3 components (z = 0 in 2D) so ParaView's vector tools
  work. Pressure is $p - p_0 = c_s^2(\rho - 1)$ in lattice units.
- Refined solver: each level covers its bounding box with cell data at
  spacing $2^{-L}$; cells the level does not own get `vtkGhostType = 32`
  (hidden), so ParaView shows each region at its finest level ([picture](refined_output.md)). A `level`
  array is added.
- Numbers in XML use the "C" locale with 17 digits.

## Debugging tips

- Colour by `cell_id` to check the geometry and boundary ids.
- Open the `.pvd` file (not the single `.vti`) to get the time series; it is
  rewritten after every snapshot, so a running simulation can be opened.
