# Shapes on the grid

`Solver.geometry` takes one number per cell: 0 for fluid, or the id of a
boundary. The module `lattiflow.geometry` builds such arrays from shapes, so
a set-up does not start with index arithmetic:

```python
import lattiflow as lf
from lattiflow import geometry

sim = lf.Solver((200, 80), tau=0.8)
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.02, 0.0))
outlet = sim.add_boundary("pressure_extrapolated", density=1.0)

ids = geometry.channel(sim.shape, wall, inlet, outlet)     # walls, inlet, outlet
ids[geometry.circle(sim.shape, (50, 40), 10)] = wall       # a cylinder
sim.geometry = ids
sim.run(1000)
```

The module is plain NumPy. Only `from_stl` calls the compiled code.

## 1. Conventions

- Every function takes the grid `shape` first, `(nx, ny)` or `(nx, ny, nz)`,
  and returns an array of that shape, indexed `a[x, y]` or `a[x, y, z]` like
  `sim.density()`.
- Lengths and positions are in cells. Cell `(i, j)` covers
  `[i, i+1) × [j, j+1)`; its centre is at `(i + 0.5, j + 0.5)`.
- A cell belongs to a shape if its centre is inside. This is the rule of
  `sim.add_geometry(..., method="staircase")`, so both give the same cells.
- **Masks** are boolean arrays, `True` inside the shape. Combine them with
  `|` (union), `&` (intersection) and `~` (complement).
- **Id arrays** are `uint8`: 0 = fluid, 1..127 = an id returned by
  `sim.add_boundary`. (128..255 are porous zones, see
  [Scalars, buoyancy and porous media](scalar-porous-guide.md).)
- `sim.geometry` takes ids and refuses a mask. Paint a mask into an id array
  with `ids[mask] = wall`, or make a new array with `geometry.as_ids(mask, wall)`.

## 2. Shapes

| Function | Shape | Dimension |
|---|---|---|
| `rectangle(shape, lo, hi)` | `lo <= x < hi` on both axes | 2D |
| `box(shape, lo, hi)` | `lo <= x < hi` on the three axes | 3D |
| `circle(shape, centre, radius)` | disc | 2D |
| `sphere(shape, centre, radius)` | ball | 3D |
| `ellipse(shape, centre, radii, angle=0)` | ellipse (2D, may be turned) or ellipsoid along the axes (3D) | 2D, 3D |
| `polygon(shape, vertices)` | polygon from its corners, convex or not | 2D |
| `from_stl(shape, mesh, scale=1, offset=0)` | closed triangle surface | 3D |

```python
import numpy as np
from lattiflow import geometry

shape = (120, 80)
disc = geometry.circle(shape, (40, 40), 15)
slot = geometry.rectangle(shape, (25, 37), (55, 43))
wing = geometry.ellipse(shape, (90, 40), (20, 5), angle=np.radians(-10))
wedge = geometry.polygon(shape, [(60, 10), (80, 10), (60, 25)])

solid = (disc & ~slot) | wing | wedge          # a disc with a slot, a wing and a wedge
print(disc.sum(), np.pi * 15**2)               # 716 cells, exact area 706.9
```

The number of cells of a shape differs from its exact area by a fraction of
the cells on its outline. For a circle of radius 12 cells this is below 1 %;
the tests in `python/tests/test_geometry_module.py` check it for each shape.

```{image} pictures/shape_masks.png
:alt: A small disc drawn over a grid with the cells whose centre is inside filled, and the masks of a slotted disc, a wing and a wedge on a grid of 120 by 80 cells
:width: 100%
:target: _images/shape_masks.png
```

*Left: the rule of §1 for one small disc. Right: the masks of the example above, combined into `solid`.
Click the picture to enlarge it.*

`lattiflow.circle` and `lattiflow.sphere` (without `.geometry`) are something
else: a polygon and a triangle mesh in continuous coordinates, for
`sim.add_geometry`. Use `add_geometry` when the wall should sit at its exact
position between cells (interpolated bounce-back), when the body moves, or
when you want the force on it; use the masks of this module for everything
that is fine as whole cells.

## 3. A channel in one call

`channel(shape, wall, inlet, outlet, axis=0)` returns the id array of a
channel along `axis`: the first and last layer of cells on every other axis
are walls (two plates in 2D, a rectangular duct in 3D), the first layer along
`axis` is the inlet and the last the outlet. Walls take the corners.

```python
ids = geometry.channel((6, 5), wall=1, inlet=2, outlet=3)
print(ids.T[::-1])        # printed with x to the right and y upwards
# [[1 1 1 1 1 1]
#  [2 0 0 0 0 3]
#  [2 0 0 0 0 3]
#  [2 0 0 0 0 3]
#  [1 1 1 1 1 1]]
```

## 4. Random porous media

`porous_media(shape, porosity, radius, overlap=True, seed=0)` places discs
(2D) or spheres (3D) of one radius at random positions until the fraction of
fluid cells has come down to `porosity`, and returns the mask of the solid.

- `overlap=True`: the grains may overlap. Any porosity can be reached.
- `overlap=False`: a packing, no two grains overlap. Grains are placed one
  after the other where there is room, which cannot pack densely: the
  porosity must be at least 0.5 in 2D and 0.65 in 3D, and close to these
  limits the search takes seconds.
- The medium is periodic: a grain that leaves the grid on one side enters on
  the other.
- The same arguments give the same array. Change `seed` for another sample.

```python
solid = geometry.porous_media((200, 100), porosity=0.6, radius=4, seed=3)
print(geometry.porosity(solid))                 # 0.59965

packed = geometry.porous_media((64, 64, 64), porosity=0.7, radius=5, overlap=False, seed=3)
print(geometry.porosity(packed))
```

**How close is the porosity?** The last grain either goes in or stays out,
whichever comes closer, so the result is within `V / N` of the target, with
`V` the volume of one grain and `N` the number of cells. Measured (seed 7):

| Grid | Radius | Grains | Target porosity | Error | Bound `V / N` |
|---|---|---|---|---|---|
| 200 × 100 | 4 | overlapping | 0.3, 0.5, 0.8 | −3.5e-4, −9.5e-4, −6.0e-4 | 2.5e-3 |
| 200 × 100 | 4 | packed | 0.5, 0.7, 0.9 | 5.0e-5, 7.5e-4, −6.5e-4 | 2.5e-3 |
| 64³ | 5 | overlapping | 0.3, 0.5, 0.8 | −6.1e-4, −5.9e-4, −6.4e-4 | 2.0e-3 |
| 64³ | 5 | packed | 0.65, 0.8, 0.9 | 5.7e-4, 1.1e-4, −3.7e-5 | 2.0e-3 |
| 96³ | 4 | overlapping | 0.3, 0.5, 0.8 | 2.3e-5, −7.5e-5, 8.2e-5 | 3.0e-4 |

Smaller grains or a larger grid come closer. Two things the function does
not do: it does not check that the pores connect one side to the other (in
2D they close at low porosity; look at the mask), and packed grains can
touch, which leaves no fluid cell between them.

Flow through a bed of grains in a channel:

```python
sim = lf.Solver((240, 80), tau=0.8)
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.002, 0.0))
outlet = sim.add_boundary("pressure_extrapolated", density=1.0)

ids = geometry.channel(sim.shape, wall, inlet, outlet)
grains = geometry.porous_media(sim.shape, porosity=0.75, radius=5, overlap=False, seed=1)
bed = geometry.rectangle(sim.shape, (60, 1), (180, 79))      # grains only here
ids[grains & bed] = wall
sim.geometry = ids

sim.run(5000)
rho = sim.density()
print("density drop over the bed:", rho[50, 1:-1].mean() - rho[190, 1:-1].mean())
```

The [plotting guide](viz-guide.md) shows this flow (its Figure 1). Grains
resolved as wall cells are the pore-scale picture; for a porous zone
described by a porosity and a permeability per cell, see `sim.add_porous` in
[Scalars, buoyancy and porous media](scalar-porous-guide.md). Several shapes,
each with its own porosity, need one call each:
`sim.add_geometry(shape, porosity=0.4, permeability=50.0)` marks the cells
whose centre is inside the shape (the rule of the masks above) as a new porous
zone ([Porous media in brief](user-guide/porous-media.md)).

## 5. Bodies from STL files

`from_stl(shape, mesh, scale=1.0, offset=0.0)` returns the mask of a closed
triangle surface: an STL file, a `lattiflow.Mesh` or `(vertices, triangles)`.
A mesh point `x` lands at `scale * x + offset` cells, as in `add_geometry`.

```python
ball = lf.sphere(centre=(0, 0, 0), radius=1.0)                    # a mesh of radius 1
mask = geometry.from_stl((32, 32, 32), ball, scale=10, offset=16)
print(mask.sum(), 4 / 3 * np.pi * 10**3)                          # 4224 cells, exact 4188.8
# from a file: geometry.from_stl((32, 32, 32), "part.stl", scale=10, offset=16)
```

The function uses the voxelizer of the library (the one behind
`add_geometry(..., method="staircase")`) and builds a temporary CPU solver of
the grid's size for it, about 160 bytes per cell. It is meant for set-up.
If you only want the body in a simulation, `sim.add_geometry("part.stl")`
does it directly and places the wall at its exact position.

**Flow inside a surface.** `sim.add_geometry("vessel.stl", fluid="inside")`
makes everything outside the surface solid. `sim.mark_opening` cuts an end flat
and lets fluid in or out there, in any direction. A tube along x, in lattice units:

```python
a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
ring = np.c_[np.cos(a), np.sin(a)] * 6 + 8         # radius 6
points = np.r_[np.c_[0 * a + 2, ring], np.c_[0 * a + 30, ring]]
i, j = np.arange(48), (np.arange(48) + 1) % 48
tube = points, np.r_[np.c_[i, j, i + 48], np.c_[j, j + 48, i + 48]]

sim = lf.Solver((32, 16, 16), tau=0.8)
sim.add_geometry(tube, fluid="inside")
inlet = sim.add_boundary("velocity", velocity=(0.02, 0, 0))
outlet = sim.add_boundary("pressure")
sim.mark_opening(inlet, centre=(4, 8, 8), normal=(1, 0, 0), radius=6)
sim.mark_opening(outlet, centre=(28, 8, 8), normal=(-1, 0, 0), radius=6)
sim.run(1000)
```

The tube is a surface that is open at both ends. The normals point into the fluid.

In your own units it is `add_opening` of `lf.Simulation`
([Domains](user-guide/domains.md#a-channel-in-any-direction)).

## 6. Tests

```bash
python -m pytest -q python/tests/test_geometry_module.py
```

The tests check the area or volume of each shape against the exact value,
the porosity against its bound for ten media, that a seed reproduces the
array, that the masks agree with the solver's own voxelizer, every example
in the docstrings, and a flow through a generated bed of grains (mass flux in
equals mass flux out to 0.5 %).
