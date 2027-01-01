# Bodies: STL meshes and polygons

Source: `src/geometry.cpp`

[← index](README.md) · physics: [methods §10](../methods.md#10-bodies-rasterisation-of-stl-meshes-and-polygons) · API: `include/lattiflow/geometry.hpp`

`add_geometry()` turns a closed surface (triangle mesh in 3D, polygon in 2D)
into grid information: which cells are inside the body, and where the surface
cuts the links of the fluid cells next to it.

```{image} ../pictures/shape_links.png
:alt: Left: a ray along a row of cells crosses the outline of a body four times; right: one fluid cell enlarged, with the fraction of each link that lies in the fluid
:width: 100%
:target: ../_images/shape_links.png
```

*The two steps in 2D: `fill_rows()` finds the cells inside, `make_links()` the links
that the surface cuts. Click the picture to enlarge it.*

## Pipeline

```mermaid
flowchart LR
    A["Mesh / Polygon<br/>(load_stl, sphere_mesh,<br/>circle_polygon)"] --> B["Placement:<br/>x_lattice = s·x + o"]
    B --> C["fill_rows():<br/>ray parity → inside cells"]
    C --> D["make_links():<br/>link fractions q"]
    D --> E["Raster {inside, links}"]
    E --> F{"moving body?"}
    F -- no --> G["add_body(): wall id +<br/>interpolated bounce-back<br/>(boundary.md)"]
    F -- yes --> H["add_ibm_body(): markers<br/>(ibm.md)"]
```

## Shapes

| Function | Result |
|---|---|
| `load_stl(path)` | `Mesh` from binary or ASCII STL. Binary is detected by file size ($84 + 50 \times$ triangles), not by the "solid" header (many binary files start with it too). Duplicate vertices are merged (`vertex_id`). |
| `save_stl(mesh, path)` | binary STL |
| `close_ends(mesh)` | the mesh with a flat lid on every flat end that is open, as in a scanned vessel; an error for a hole that is not flat |
| `sphere_mesh(centre, r, subdivisions)` | icosphere |
| `circle_polygon(centre, r, points)` | regular polygon |

## `detail::rasterize(shape, placement, n, dirs) → Raster`

1. **Place** the shape: $\mathbf{x}_{lattice} = s\,\mathbf{x} + \mathbf{o}$.
2. **Inside cells — `fill_rows()`.** For every row of cell centres along x, a
   ray along +x is intersected with all triangles (2D: edges). Sorting the
   crossings, the cells between the 1st and 2nd, 3rd and 4th, ... crossings are
   inside (even–odd rule). A tiny offset (≈10⁻⁷ cells) keeps the ray off mesh
   edges and vertices, where a crossing could be counted twice. The mesh must
   be watertight; triangle orientation does not matter.
3. **Link fractions — `make_links()`.** For each inside cell s and direction
   k, the fluid cell $\mathbf{f} = \mathbf{s} - \mathbf{c}_k$ gets the fraction
   $q$ of its link $\mathbf{f} \to \mathbf{f} + \mathbf{c}_k$ where the segment
   first meets the surface (Möller–Trumbore ray–triangle test in 3D,
   segment–segment in 2D). Triangles are binned (4×4×4 cells) for speed. A hit
   within 10⁻⁶ beyond an end of the link still counts (`kOnLink`), so round-off cannot
   miss a surface through a cell centre. No hit (grazing link) → $q = ½$; $q$ is kept ≥ 10⁻³.

   A link **over a periodic side** crosses the side at its middle. Its first half sees the
   shape at the fluid cell, its second half the shape at the inside cell on the other side.
   If neither half hits, the part of the shape that goes on beyond the side counts.

**Fluid inside the shape** (`GeometryOptions::fluid_inside`, Python `fluid="inside"`):
`close_ends()` first, then steps 1 and 2 as for a body. `swap_sides()` then takes the
cells outside the shape as the solid ones, and step 3 is the same.

`Raster`:

| Field | Meaning |
|---|---|
| `inside` | cell indices (C order) whose centre is inside |
| `links` | `{cell, dir, q}` for each fluid-cell link that hits the body |

The cells of a body are not wrapped periodically: parts outside the grid are cut off. A body
that crosses a periodic side is therefore given once for each side that it crosses.

The optional last argument `lo` makes the grid a window of a larger lattice
whose cell `lo` is cell (0, 0, 0) of the window. The cells and fractions are
those of the whole lattice, bit for bit. The refined solver uses it to
rasterise a body on every level without arrays of the size of that level.

## What the solver does with it

- **Static body** (`WallMethod::Auto` or `Interpolated`): `add_body()` gives
  the inside cells a new wall id and stores the link fractions in
  `link_row_` / `link_q_`; the kernel then uses `interpolated_bb()`.
  `WallMethod::Staircase` keeps plain bounce-back.
- **Static body on the refined solver**: the same cells and fractions on every
  level, stored per block
  ([refined_step.md](refined_step.md#curved-walls)).
- **Moving body** (a velocity or angular velocity given, or `WallMethod::IBM`):
  the cells stay fluid and the surface becomes IBM markers.

## Openings: `mark_opening()`

An opening is a flat cut through a vessel: centre, normal into the fluid, radius
(`Opening`). The cells up to 2 cells behind the cut get the id of a velocity or
pressure boundary, so an oblique cut is a staircase of whole cells. Around and
behind them, 2 cells of wall close off the rest of the vessel, whose fluid stays at rest.
On the refined solver these are level-0 cells.

## Debugging tips

- "the body covers no cell centre": check the placement (scale, offset) —
  a body smaller than a cell, or outside the grid.
- Holes in the mesh give stripes of wrongly inside/outside cells along x:
  write `cell_id` to VTK and look ([vtk.md](vtk.md)); repair the STL.
