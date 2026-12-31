# Grid refinement (research solver)

A refined grid puts fine cells only where they are needed. A refined run is
the regular run plus one input, `refine=`: a list of boxes with the level
wanted inside. Everything else (the domain, the fluid, the boundaries, the
bodies, the initial state, the run and the results) is given and read as on
a uniform grid, and the same script without the `refine=` argument is the
uniform run of the same case.

- [`lattiflow.Simulation(..., refine=...)`](#with-simulation-in-your-own-units):
  inputs and results in your own units.
- [`lattiflow.Solver(..., refine=...)`](#with-solver-in-lattice-units): the
  same in lattice units.
- [`lattiflow.RefinedSolver`](#the-class-behind-it-refinedsolver) is the
  class behind both, with `build()` and a few calls of its own.
- [Adaptive refinement](#adaptive-refinement), `refine="adaptive"`: no boxes,
  the finer levels follow the flow during the run.

Level 1 halves the cell size, level 2 halves it again, and so on. Each level
also halves its time step, so the viscosity and the velocities are the same
on every level. The coarsest grid (level 0) is split into blocks of 16 cells
per edge, and every block that a box touches is refined: the refined region
is the box rounded outwards to blocks. Neighbouring blocks differ by at most
one level; blocks are added for that where needed.

## With Simulation, in your own units

The flow past a cylinder of the [quick start](../getting-started/quickstart.md),
with 10 cells across the diameter on the coarsest level, 20 in a box around
the cylinder and its wake, and 40 around the cylinder:

```python
import lattiflow as lf

Re = 100.0                      # Reynolds number = U D / viscosity, with U = D = 1 below

sim = lf.Simulation(
    x=(-5, 15), y=(-2.5, 2.5),  # domain: (min, max) along each axis
    ref_length=1.0, cells=10,   # 10 cells across the diameter on the coarsest level
    ref_velocity=1.0,
    viscosity=1.0 / Re,
    density=1.0,
    periodic=(False, False),
    refine=[((-1.5, -1.5), (12.0, 1.5), 1),    # (lower corner, upper corner, level): the wake
            ((-1.0, -1.0), (1.5, 1.0), 2)])    # level 2 around the cylinder
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))    # inlet
sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)  # outlet
sim.set_velocity((1.0, 0.05))
cylinder = sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5))
print(sim)                    # one line per level: cell size, time step, relaxation time, region

sim.run(time=20.0)
drag, lift = sim.force(cylinder)                           # per unit length of cylinder
print(f"t = {sim.time:.1f}: drag coefficient {2 * drag:.3f}, lift coefficient {2 * lift:+.3f}")
u = sim.velocity()            # on the uniform grid of the finest level
x, y = sim.coordinates()      # the cell centres of that grid
u0 = sim.velocity(level=0)    # on the grid of `cells`
print(u.shape, x.shape, y.shape, u0.shape, sim.cell_size())
```

```text
lattiflow.Simulation(x=(-5, 15), y=(-2.5, 2.5) m, cells=(200, 50) on level 0, levels=3, Units(dx=0.1 m, dt=0.005 s, rho0=1 kg/m^3, tau=0.515, lattice velocity=0.05 (Mach 0.0866), Re=100), device='cpu')
  refined grid: 3 level(s), 172 blocks of 16 x 16 cells, 44032 cells (the uniform grid of level 2 would have 212992)
  level 0: cell size 0.1 m (10 cells across ref_length), time step 0.005 s, tau 0.515, 7168 cells
  level 1: cell size 0.05 m (20 cells across ref_length), time step 0.0025 s, tau 0.53, 20480 cells within x=(-2.2, 12.2), y=(-2.5, 2.5) m
  level 2: cell size 0.025 m (40 cells across ref_length), time step 0.00125 s, tau 0.56, 16384 cells within x=(-1.4, 1.8), y=(-1.6, 1.6) m
  boundary layers added outside the domain to fill whole blocks (level-0 cells; they hold no fluid): x: 3 below, 3 above; y: 6 below, 6 above
t = 20.0: drag coefficient 1.757, lift coefficient -0.339
(2, 800, 200) (800,) (200,) (2, 200, 50) 0.025
```

```{image} ../pictures/refined_blocks.png
:alt: The domain with the cylinder, the two boxes of refine= as dashed lines, and the blocks of the three levels that the program makes from them
:width: 100%
:target: ../_images/refined_blocks.png
```

*The grid of this script, drawn from `sim.blocks`: the two boxes of `refine=` (dashed) and the blocks that
the program makes from them. Each square is one block of 16 × 16 cells. Click the picture to enlarge it.*

- `cells` counts the cells of the coarsest level across `ref_length`. The checks
  of the relaxation time name both ends: the coarsest level has the smallest
  relaxation time (stability), the finest the largest (accuracy);
  `sim.tau(level)` returns it.
- `print(sim)` creates the blocks and shows, for each level, the cell size,
  the time step, the relaxation time, the number of cells and the region it
  covers. `sim.blocks` lists every block as `(level, lower corner, edge
  length)` in your units, for a picture of the grid.
- The grid needs whole blocks. Along a non-periodic axis the front end fills
  the grid up with boundary layers outside the domain (the last line above);
  they hold no fluid and change nothing in the flow. A periodic axis has no
  room for that: its number of coarse cells must be a multiple of 16, and the
  error message names the nearest size.
- `sim.velocity()`, `sim.pressure()`, `sim.density()`, `sim.scalar(i)` and
  `sim["T"]` (a scalar added with `name="T"`)
  return the field on the uniform grid of the finest level over the whole
  domain, and `sim.coordinates()` the cell centres of that grid. Where the
  grid is coarser, the coarse value is repeated. `level=` gives the grid of
  another level instead (finer cells are averaged); `sim.cell_size(level)` is
  its cell size. The conversion to your units is the one of the uniform grid.
- `sim.run(time=...)`, `sim.time` and `sim.force(body)` are as on a uniform
  grid. A step of `run(steps=...)` is a step of the coarsest level.
- `sim.add_geometry(shape)` is the call of the uniform grid with the same
  default: a body at rest gets a no-slip wall at its exact position
  (`method="interpolated"`), measured on the shape with the cell size of the
  level around it. `method="staircase"` marks the cells whose centre is
  inside, with the wall half-way between the cells, so its position is exact
  to half a cell only. `method="ibm"` gives an immersed-boundary body. Put
  the finest level around the body.
- A body must lie inside one level. An interpolated wall needs two cells of
  that level between the surface and the edge of the level, an
  immersed-boundary body three; otherwise the first run stops with an error
  that names the place. A staircase wall may cross the edge of a level only
  along the faces of the coarse cells.
- With a vessel (`fluid="inside"`, [Domains](domains.md#pipes-and-vessels-in-3d)) the blocks
  without fluid are not stored, so they cost no memory and no time; the results are the same.
  `refine=[]` is enough. All blocks are stored with adaptive refinement, two fluids or a
  staircase wall.
- The inputs can come in any order until the first step, as on a uniform
  grid. After the first step the geometry is fixed, and so are the blocks, unless
  [adaptive refinement](#adaptive-refinement) lets them follow the flow. With
  fixed boxes a body that moves, immersed or porous, can still be added during
  the run: its level must cover its path, as above.

The example [`examples/cylinder_refined_si.py`](../../examples/cylinder_refined_si.py)
runs this flow with a picture of the vorticity and the blocks.

**Against the uniform grid.** The same flow for 150 D/U in double precision,
with the mean drag coefficient, the lift amplitude and the Strouhal number
from the second half of the run ([runs](cylinder_refined_si_runs.txt)). The
GPU is an NVIDIA RTX 2000 Ada, the CPU an AMD EPYC 7763 (8 cores, the fastest
of three runs):

| Grid | Cells per diameter at the cylinder | Wall | Cells | Drag coefficient | Lift amplitude | Strouhal number | Solver time, GPU | Solver time, 8 CPU cores |
|---|---|---|---|---|---|---|---|---|
| uniform, `cells=20` | 20 | exact position | 41 004 | 2.0737 | 0.4766 | 0.2388 | 5.0 s | 10.0 s |
| uniform, `cells=20` | 20 | staircase | 41 004 | 2.1310 | 0.5219 | 0.2367 | 4.4 s | – |
| refined, `cells=10`, level 1 | 20 | exact position | 27 136 | 2.0781 | 0.4786 | 0.2386 | 7.5 s | 3.6 s |
| refined, `cells=10`, level 1 | 20 | staircase | 27 136 | 2.1355 | 0.5282 | 0.2365 | 7.2 s | – |
| uniform, `cells=40` | 40 | exact position | 162 004 | 2.0688 | 0.4895 | 0.2398 | 26.1 s | 74.1 s |
| uniform, `cells=40` | 40 | staircase | 162 004 | 2.0971 | 0.5049 | 0.2387 | 25.7 s | – |
| refined, `cells=10`, levels 1 and 2 | 40 | exact position | 44 032 | 2.0670 | 0.4904 | 0.2389 | 16.1 s | 8.8 s |
| refined, `cells=10`, levels 1 and 2 | 40 | staircase | 44 032 | 2.0953 | 0.5136 | 0.2378 | 15.6 s | – |

With the same kind of wall the refined grid follows the uniform grid that is
as fine at the cylinder. With the wall at its exact position, the default,
the drag differs by 0.2 % with 20 cells per diameter and by 0.1 % with 40, the
lift amplitude by 0.4 % and 0.2 %, the Strouhal number by 0.1 % and 0.4 %.
With the staircase wall the drag differs by 0.2 % and 0.1 %, the lift
amplitude by 1.2 % and 1.7 %. The staircase wall itself costs more than the
refinement: against the wall at its exact position the drag is 2.8 % higher with
20 cells per diameter and 1.4 % higher with 40. The drag also oscillates more on
the refined grids: its amplitude is 0.071 against 0.060 and 0.069 against 0.050
(wall at its exact position), close to the 0.075 of the uniform grid with 10
cells per diameter, the size of the cells far from the cylinder.

On a GPU a cell of a refined grid costs more than a cell of a uniform one, so
refinement saves time only when it saves many cells: two extra levels take
62 % of the time of the uniform grid, but with one extra level the uniform
grid is faster, although it has 1.5 times the cells. On a CPU the refined grid
is faster in both cases: it takes 36 % of the time of the uniform grid with
one extra level and 12 % with two. There the refined solver computes the 16
cells of a row together
([how](../algorithms/refined_step.md#rows-on-a-cpu)), the uniform solver one
cell after the other.

**What `Simulation` does on a refined grid.** Every argument and method keeps
its name, meaning, unit and default.

| `Simulation` | On a refined grid |
|---|---|
| constructor: `x`, `y`, `z` or `size`, `ref_length`, `cells`, `ref_velocity`, `viscosity`, `density`, `lattice_velocity`, `periodic`, `device`, `precision`, `lattice`, `collision`, `trt_lambda`, `smagorinsky`, `hrr_sigma`, `forcing` | as on a uniform grid; `cells` is for the coarsest level. |
| `set_boundary` (every kind, with the scalar rules and the wind stress `stress=`) | works; choose the kind of each face before the first step: later a change that would mark boundary cells anew is an error |
| `set_body_force`, `set_gravity` | work, also as a function of time. Set a steady force before the initial state (`set_velocity`): after it, the force starts half a level-0 step late |
| `set_body_force_field` | works: a function of position, or of position and time, is evaluated on every level, an array has shape `(dim, *sim.shape)` (the cells of the coarsest level) and finer cells interpolate it |
| `set_velocity(vector)`, `set_velocity(array)` | work; the array has shape `(dim, *sim.shape)` (the cells of the coarsest level), and a fine cell takes the value of the coarse cell that holds it. `set_velocity(function)` is evaluated on every level |
| `add_geometry(shape, scale, offset, method)` | works, every method; the body must lie inside one level (see above) |
| `add_geometry(..., fluid="inside")`, `add_opening`, `flow_rate(id)`, `surface_shear_stress(id)` | work: flow inside a shape, inlets and outlets in any direction, the flow through them and the stress on the wall. Add the openings before the first step |
| `add_geometry(..., max_level=)` | with adaptive refinement: the level of the blocks around this shape ([below](#adaptive-refinement)); without it an error |
| `add_geometry(..., velocity=, angular_velocity=, spring=, density=)`, `set_body_motion`, `body_position`, `body_history` | work. With fixed boxes the level around the body must cover its whole path, otherwise the run stops and names the place; with adaptive refinement the blocks are made around the body and go with it. One row of `body_history` per time step of the coarsest level |
| `add_geometry(..., scalar=, scalar_bc=)`, `scalar_flux(id, scalar)` | work: [a shape that is warm or gives heat](scalars.md#a-shape-that-is-warm-or-gives-heat) |
| `add_particles` | works: [dye and grains](particles.md) move in the steps of the level they are on, also with adaptive refinement |
| `add_ice`, `liquid_fraction(level=)` | work, in fresh and in salt water. The surface of the [ice](ice.md#small-cells-only-at-the-ice) must stay on the finest level; with adaptive refinement the blocks follow it |
| `add_ice` with a face, `melting_rate` | work on every level: [flat ice](ice.md#flat-ice-that-melts-slowly) can have blocks of several levels beside it. `melting_rate` gives the values in the cells of the finest level |
| `add_geometry(shape, porosity=, permeability=, forchheimer=)` | works; the zone must lie inside one level. With `velocity=`, `angular_velocity=` or `spring=` the porous shape moves like a body, under the rules of the row above ([porous media](porous-media.md#a-porous-shape-that-moves)) |
| `add_scalar(diffusivity, initial, expansion, reference, buoyancy)` | works, also with the finite-volume schemes `"fv"` and `"weno5"`, with `bounds` ([limits](../scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes)) and with `turbulent_prandtl` ([eddy diffusivity](../scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model)). With [`finer=`](scalars.md#finer-cells-for-the-salt-alone) the scalar is that many times finer on every level; not together with ice of a region |
| `set_drag`, `set_rotation` | work |
| `add_scalar(..., background_gradient=, source=)`, `set_scalar_source`, `set_sponge` | work; arrays have shape `sim.shape` (the cells of the coarsest level), and finer cells interpolate them; functions are evaluated on every level. A sponge layer together with `set_rotation`: in 3D |
| `set_scalar(number)`, `set_scalar(array)`, `set_scalar(function)` | work; a function is evaluated on every level; the array has shape `sim.shape` (the cells of the coarsest level), and a fine cell takes the value of the coarse cell that holds it |
| `run(time=)`, `run(steps=)`, `time` | work |
| `velocity()`, `pressure()`, `density()`, `scalar(i)`, `coordinates()` | work: on the uniform grid of the finest level, or of `level=` |
| `force(id)` | works, for every body, every porous shape and the faces of the domain |
| `set_stokes_drift(profile)`, `stokes_drift(level=)` | work, in 3D: every level takes the differences of the drift on its own cell size; `stokes_drift()` comes on the uniform grid of the finest level, or of `level=`, like `velocity()` ([how](../source-sponge-guide.md#87-on-a-refined-grid)) |
| `set_adaptive_refinement(vorticity, max_level, every, scalars)` | only on a refined grid: [adaptive refinement](#adaptive-refinement) |
| `add_phase_field`, `set_phase`, `phase()` | work: [two fluids](#two-fluids-small-cells-around-the-interface). Width and mobility count in cells and time steps of the **finest** level; `phi=` and `pressure=` as arrays have the shape of the finest level |
| `print(sim)`, `tau(level)`, `cell_size(level)`, `blocks`, `levels`, `level_map()` | describe the grid (on a uniform grid: one level, no blocks); `level_map()` gives the level that covers each cell of the field arrays |
| `lattiflow.check(sim)`, `runner.Runner(sim, ...)` with callbacks, `NpzSeries` and `H5Series` output | work |
| `sim.solver` | the `RefinedSolver` below, in lattice units of the coarsest level |

A call that is missing raises an error that names it and says "is not
available on a refined grid yet"; none fails later inside the run.

## Adaptive refinement

With adaptive refinement, also called dynamic refinement, the levels follow the
flow: the solver puts the finer levels where the flow needs them and moves them
along during the run, for instance with the vortices of a wake.
`lf.Simulation(..., refine="adaptive")` turns it on with its defaults. The call
`sim.set_adaptive_refinement()`, on a grid with `refine=[]` or with boxes that
stay refined, also sets the limit, the finest level and the time between two
looks at the flow. It works in 2D and in 3D, with every collision model and
with nearly every input of a fixed refined grid
([what it works with](#what-adaptive-refinement-works-with)):

```python
import lattiflow as lf

sim = lf.Simulation(
    x=(-5, 19), y=(-3, 3), ref_length=1.0, cells=16, ref_velocity=1.0,
    viscosity=1.0 / 100.0, density=1.0, periodic=(False, False),
    refine=[])                                 # a refined grid without fixed boxes
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))
sim.set_boundary("x+", "pressure_extrapolated")
sim.set_boundary("y-", "free_slip")
sim.set_boundary("y+", "free_slip")
sim.set_velocity((1.0, 0.05))
cylinder = sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5))
sim.set_adaptive_refinement(vorticity=0.1, max_level=2)   # the defaults; before the first run

for _ in range(4):
    sim.run(time=10.0)
    drag, lift = sim.force(cylinder)
    print(f"t = {sim.time:4.1f}: drag coefficient {2 * drag:.3f}, lift coefficient {2 * lift:+.3f}, "
          f"{sim.num_cells} cells in {len(sim.blocks)} blocks")
```

```text
t = 10.0: drag coefficient 3.034, lift coefficient +0.116, 105472 cells in 412 blocks
t = 20.0: drag coefficient 1.644, lift coefficient +0.879, 126208 cells in 493 blocks
t = 30.0: drag coefficient 1.420, lift coefficient -0.094, 136960 cells in 535 blocks
t = 40.0: drag coefficient 1.624, lift coefficient -0.220, 130816 cells in 511 blocks
```

![Vorticity behind the cylinder at three times of one period, with the outlines of the blocks](../cylinder_follow.png)

*The wake of a cylinder at Re = 100 at three times of one shedding period
([script](cylinder_follow.py)). Each square is a block of 16 × 16 cells. The
smallest ones (level 2, 64 cells per diameter) move with the vortices.*

```{image} ../pictures/adaptive_refinement.png
:alt: A loop of three steps, run, look at the flow, change the blocks, and three sketches: a block that becomes four, fine blocks that reach downstream, and the blocks that stay
:width: 100%
:target: ../_images/adaptive_refinement.png
```

*What happens during such a run. The points below explain each part. Click the picture to enlarge it.*

- **Where a level is put.** A cell is too large where the velocity changes too
  much across it: where the vorticity times the cell size is above
  `vorticity * ref_velocity`. There the cell size is halved, up to `max_level`.
  A smaller `vorticity` refines more; 0.1 is the default.
- **When.** The solver looks at the flow every `every` seconds. The default is
  the time in which `ref_velocity` crosses two cells of the coarsest level. The
  fine region reaches further by the way that the flow goes until the next time,
  so the vortices do not leave it.
- **What stays.** The boxes of `refine` stay refined, so a region that you know to
  need small cells can be given as before. The blocks around a shape of
  `add_geometry` are on `max_level` from the first step on, with nothing else to
  give: no box and no `refine_near`. Those beside an outlet of the kind
  `"pressure_extrapolated"`, `"outflow"` or `"zero_gradient"` keep the level that
  they have at the start, the coarsest one if no box of `refine` is there: a
  change of the level at such an outlet would send sound through the whole flow.
- **A level for each shape.** `sim.add_geometry(shape, max_level=3)` puts the
  blocks around this shape on exactly that level, above or below the `max_level`
  of `set_adaptive_refinement`, and the rule makes no finer ones there. This holds
  for every kind of shape: a body at rest, a body that moves, a porous shape.
- **Bodies that move.** An immersed body (`velocity=`, a function of time, or
  `spring=`) needs no refined box over its path. The blocks of its level are made
  around it at the start, go with it, and become coarse again behind it. If the
  body became faster since the last look at the flow, the next look comes
  earlier, before the body leaves its blocks.
- **The flow does not notice the change.** Mass and momentum are the same before
  and after, to round-off. Finer cells start from an interpolation of the coarse
  ones, coarser cells from their mean.
- `sim.velocity()` and the other fields come on the grid of the finest level, as
  with fixed boxes. `sim.blocks` and `sim.level_map()` show the grid of the
  moment.

**Against fixed grids.** The case of the picture for 150 D/U, with 16 cells per
diameter on level 0 and 64 on level 2 ([script](cylinder_follow.py),
[runs](cylinder_follow_runs.txt)). Drag, lift and Strouhal number are over whole
periods in the last 60 D/U; the cells are the mean over the run, and the time is
that of an NVIDIA A30.

| Grid | Cells | Cell updates | Time | Drag coefficient | Lift amplitude | Strouhal number |
|---|---|---|---|---|---|---|
| uniform, 64 cells per diameter | 578 340 | 9.14 · 10¹⁰ | 19.4 s | 1.6510 | 0.4209 | 0.1935 |
| level 2 in the whole wake | 400 896 | 5.86 · 10¹⁰ | 30.5 s | 1.6509 | 0.4208 | 0.1935 |
| level 1 in the wake, level 2 around the cylinder | 132 096 | 1.32 · 10¹⁰ | 13.1 s | 1.6514 | 0.4218 | 0.1935 |
| adaptive, `vorticity=0.05` | 176 167 | 2.21 · 10¹⁰ | 19.6 s | 1.6514 | 0.4217 | 0.1935 |
| adaptive, `vorticity=0.1` (the default) | 117 839 | 1.21 · 10¹⁰ | 14.6 s | 1.6514 | 0.4216 | 0.1935 |
| adaptive, `vorticity=0.2` | 72 851 | 5.65 · 10⁹ | 11.1 s | 1.6516 | 0.4227 | 0.1935 |

With the default limit, drag, lift and Strouhal number are those of the uniform
grid to 0.2 %, with 13 % of its cell updates. This rest comes from the outlet, which
acts half a cell of its level inside the domain: with a box of level 2 there as
well, `refine=[((18.5, -3), (19, 3), 2)]`, they are 1.6510, 0.4208 and 0.1935
after 1.44 · 10¹⁰ updates. The boxes of the third row need about as many updates
as adaptive refinement, but they were put there by hand, after a look at the wake;
adaptive refinement found these regions by itself. The time falls less than the
number of updates: on this GPU the uniform solver does 4.7 · 10⁹ updates per
second, the refined one 0.5 to 1.9 · 10⁹, fewer on a smaller grid. Looking at the
flow and changing the blocks takes 7 to 12 % of the time here.

**In 3D.** A sphere at Re = 100 in a box of 16 × 8 × 8 diameters, with 12 cells per
diameter on level 0 and 48 on level 2, for 30 D/U ([script](sphere_follow.py),
[runs](sphere_follow_runs.txt)):

| Grid | Cells | Cell updates | Drag coefficient |
|---|---|---|---|
| level 2 in the whole near wake | 10 485 760 | 1.92 · 10¹¹ | 1.1172 |
| level 1 in the near wake, level 2 around the sphere | 2 572 288 | 2.34 · 10¹⁰ | 1.1179 |
| adaptive, `vorticity=0.05` | 7 733 248 | 1.29 · 10¹¹ | 1.1176 |
| adaptive, `vorticity=0.1` | 5 603 874 | 8.46 · 10¹⁰ | 1.1176 |

The drag is the same to 0.1 %. This flow is steady, and its drag needs the
smallest cells at the surface only, so the boxes are the cheapest here. Adaptive refinement
also puts them into the shear layer around the wake. Looking at the flow and
changing the blocks takes about 5 % of the time.

**When it pays.** When the small scales move through the domain, as vortices do.
For the force on a body in a steady flow boxes around the body are cheaper. One
block is 16 cells of its level wide, so the domain has to be large compared with
the regions that need small cells. Boundary layers count too: in the narrow
channel with no-slip walls at the top of this page (`cells=10`, one block of level 0
is 1.6 diameters wide) adaptive refinement with its defaults refines along both walls
and uses 136 000 to 163 000 cells, as many as the uniform grid (162 004). The two boxes there, 44 032 cells, are the better choice, because you
know that the walls do not matter for the drag of the cylinder and the solver
does not.

(what-adaptive-refinement-works-with)=
**What it works with.** Every input of a fixed refined grid but one: walls,
inlets and outlets, bodies at rest and bodies that move, a body force
(`set_body_force`, also one that changes during the run) and a force per cell
(`set_body_force_field`), scalars of every scheme (`add_scalar`: gravity,
sources, bounds, eddy diffusivity, every boundary rule of a scalar), sponge
layers, drag and rotation (`set_sponge`, `set_drag`, `set_rotation`), porous
shapes, [ice](ice.md), the wind stress and the Stokes drift, every collision model and LES.
Checkpoints, probes, the run manager, VTK, HDF5 and NumPy output work. A change
of the blocks keeps the mass, the momentum and the total of each scalar to
round-off, and a fluid at rest under a force that the pressure balances stays at
rest. **Not yet:** time averages; the run stops at its start with an error that
names them. For two fluids other rules hold: see the next section.

Some rules follow from how the blocks change:

- **Before the first step** come all shapes, also those that move, and the
  initial flow: the blocks of the start are made from both. So give the flow with
  `set_velocity` (`set_fields` of `Solver`); `set_populations` is an error until
  the first step is done. `load_checkpoint` brings the blocks of its file.
- **What you give per cell** (a force per cell, the rate and the targets of a
  sponge layer) is kept in the blocks that stay. In new blocks a function is
  evaluated again at the centres of the new cells, and an array is interpolated
  from the cells of level 0, as when the blocks were first built. A Python
  function is therefore called during `run()`, once per change of the blocks,
  with the positions of the new cells only.
- **A scalar of a finite-volume scheme** (`scheme="fv"`, `"weno5"`) starts its
  time step anew on new blocks, as after `set_scalar()`: the first step after a
  change of the blocks is one flow step long. The cells of a new block get no
  value beyond those that were around them, so bounds are kept.
- **A porous shape** (`add_geometry(shape, porosity=...)`) is held like a body at
  rest: the blocks around it have its level all the time, and the other blocks
  follow the flow through and behind it. A zone of `add_porous`, marked in the
  geometry, keeps the level that it has at the start, with the blocks beside it.
- **A box of `refine` at a shape.** A box that is coarser than the level of the
  shape is refined around the shape. A box that is finer gives a shape without
  `max_level` its level. A finer box and a `max_level` given for the shape
  contradict each other: the run stops at its start and names both.
- **What stops a run.** A body that moves must keep away from blocks of another
  level that do not change: those beside an outlet of the three kinds above, and
  those at a shape with another `max_level`. The error names the body, its level
  and the place. `max_level` of `add_geometry` without adaptive refinement is an
  error too.

**Bodies that move, against fixed boxes.** A cylinder at Re = 100 that oscillates
across a stream (amplitude 0.2 D, frequency f D/U = 0.198), and the same cylinder
on a spring (mass ratio 2, reduced velocity 5, no damping). It has 10 cells per
diameter on level 0 and 40 on level 2, in a domain of 24 × 12.8 diameters
(`Solver`, BGK); the means are over the second half of 60 and of 151 D/U.

| Grid | Drag coefficient | Lift (r.m.s.) | Cell updates | On a spring: amplitude y/D | Cell updates |
|---|---|---|---|---|---|
| adaptive, `max_level=2` | 1.6743 | 0.9034 | 3.11 · 10⁹ | 0.5216 | 8.19 · 10⁹ |
| level 2 in a fixed box that the body never leaves | 1.6741 | 0.9034 | 9.74 · 10⁹ | 0.5216 | 2.44 · 10¹⁰ |
| uniform, 40 cells per diameter | 1.6606 | 0.9056 | 1.98 · 10¹⁰ | 0.5217 | 4.96 · 10¹⁰ |

Adaptive refinement gives the drag and the lift of the fixed box to 0.01 % with
32 % of its cell updates, 16 % of those of the uniform grid. A cylinder that
travels 10 diameters through fluid at rest needs 8 % of the cell updates of the
uniform grid (a fixed box over its path: 31 %), with the mean drag within
0.05 %.

### Small cells where a scalar changes quickly

Salt and dye often have thin layers in water that hardly moves. The rule above looks at the velocity only, so it leaves
these layers on large cells. Three ways give them small cells:

```{image} ../pictures/salt_cells.png
:alt: Three panels with salty water above fresh water and the cells of three grids. Small cells everywhere take 15.9 seconds. Blocks that follow the salt have small cells only where the salt changes and take 13.3 seconds. Small cells for the salt alone, with large cells for the flow and the heat, take 3.6 seconds
:width: 100%
:target: ../_images/salt_cells.png
```

*Three grids for the same run. The run times are those of [the table below](#which-way-is-faster). Click the picture to
enlarge it.*

- **Try [`finer=`](scalars.md#finer-cells-for-the-salt-alone) first.** It gives the salt alone smaller cells, everywhere in
  the box. In our two tests it was about 3 to 4 times as fast as blocks.
- **Blocks that follow the salt** give all fields small cells where the salt changes quickly. Take them where `finer=` does
  not work, for example with an inlet, or where the flow needs small cells there too.

For the blocks, name the scalar, and say how much it may change from one cell to the next:

```python
sim.set_adaptive_refinement(max_level=2, scalars={"S": 0.1})
```

Here the cells get smaller where S changes by more than 0.1 per cell. In this script warm, salty water lies above cold,
fresh water, and the salt sinks in fingers:

```python
import lattiflow as lf
import numpy as np

Ra, Pr, Le = 1e6, 7.0, 100.0     # Rayleigh, Prandtl and Lewis number
nu = (Pr / Ra)**0.5              # viscosity
kappa = (Ra * Pr)**-0.5          # diffusivity of heat, 100 times that of salt

sim = lf.Simulation((1.0, 2.0), ref_length=1.0, cells=64, ref_velocity=0.5,
                    viscosity=nu, density=1.0, periodic=(True, False),
                    refine=[])                           # no fixed boxes
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall")
sim.add_scalar(kappa, name="T", buoyancy=(0.0, 1.0))     # warm water rises
sim.add_scalar(kappa / Le, name="S", buoyancy=(0.0, -0.8),
               scheme="weno5")                           # salty water sinks
sim.set_adaptive_refinement(max_level=2, scalars={"S": 0.1})

def layers(x, y):                # 1 in the upper half, 0 in the lower one
    return 0.5 + 0.5 * np.tanh(50 * (y - 1.0 - 0.01 * np.cos(8 * np.pi * x)))

sim.set_scalar(layers, "T")
sim.set_scalar(layers, "S")

for time in (0.5, 6.0, 12.0):
    sim.run(time=time - sim.time)
    S, y = sim["S"], sim.coordinates()[1]
    sunk = S[:, y < 1.0].sum() / S.sum()                 # in the lower half
    print(f"time {time:4.1f}: {100 * sunk:4.1f} % of the salt has sunk, "
          f"{sim.num_cells} cells")
```

```text
time  0.5:  0.7 % of the salt has sunk, 30720 cells
time  6.0:  5.2 % of the salt has sunk, 43008 cells
time 12.0: 19.9 % of the salt has sunk, 73728 cells
```

```{image} ../pictures/refinement_salt.png
:alt: Four pictures of the salinity in a tall box with the outlines of the blocks. At the times 0.5, 6 and 12 the small blocks lie around the edge of the salt and go with the fingers that sink. In the fourth picture, without scalars, all blocks are large and the edges of the fingers are blurred
:width: 100%
```

*The salinity, salty water in yellow. Each square is a block of 16 × 16 cells. The small blocks go with the salt. Right:
the same run without `scalars=` at time 12. The water moves slowly, so all cells stay large and the salt gets blurred.*

- **The limit** has the unit of the scalar. A smaller one gives more small cells. Several scalars can have one each,
  `{"S": 0.1, "T": 0.2}`.
- **The rule of the velocity** still holds beside it. `vorticity=1e9` turns that one off.
- **Give it after `add_scalar`**, because it needs the name of the scalar. It works with every scheme of a scalar, in 2D and
  in 3D. Two fluids do not take it: there the finest level follows the interface.
- **Together with `finer=`** the salt gets still smaller cells inside the blocks.
- **The total of the salt** stays the same when the blocks change. In between it follows the mass of the water, which changes a
  little where cells of two sizes meet: here by less than one part in a million.

How the blocks change is described in
[docs/algorithms/refined_follow.md](../algorithms/refined_follow.md).

#### Which way is faster?

The case of the script above, with other grids:

| Cells per unit length | Salt in the lower half | Difference | Run time |
|---|---|---|---|
| 256 everywhere | 19.8 % | | 15.9 s |
| 128, the salt 2 times finer | 19.8 % | 0.008 | 3.6 s |
| 64, the salt 4 times finer | 19.5 % | 0.039 | 1.8 s |
| blocks from 64 to 256 | 19.9 % | 0.009 | 13.3 s |
| blocks from 64 to 128, the salt 2 times finer | 19.8 % | 0.011 | 7.3 s |
| blocks from 64 to 256, without `scalars=` | 18.1 % | 0.069 | 0.9 s |
| 64 everywhere | 18.1 % | 0.069 | 0.5 s |

*At time 12, in double precision on an NVIDIA RTX 2000 Ada. Difference: root mean square of the salinity beside the first
row, on 64 × 128 cells. The salinity lies between 0 and 1.*

- **Fewer cells are not always a shorter run.** The blocks have 23 % of the cells of the first row at the start and 56 % at
  the end, but take about 85 % of its time. On a GPU a cell of a refined grid costs more than one of a regular grid
  ([measurements](#with-simulation-in-your-own-units)).
- **On small grids blocks do not pay.** From 32 to 128 cells they took twice as long as 128 cells everywhere.
- **On a larger grid** the order is the same. Compared with 1024 cells everywhere, blocks took a third less time and 512
  cells with `finer=2` took less than a quarter of the time ([second case](../algorithms/fine_scalar.md#accuracy)).
- **In 3D** we have not measured it yet.

## Two fluids: small cells around the interface

Two fluids that do not mix ([two-phase flow](two-phase.md)) need small cells at their
interface. With `add_phase_field()` the finest level of `sim.set_adaptive_refinement()` lies
around the interface and moves with it. This is a bubble that rises, case 1 of the
[rising-bubble benchmark](../examples/rising_bubble.md), in 2D:

```python
import numpy as np
import lattiflow as lf

sim = lf.Simulation(size=(1.0, 2.0), ref_length=0.5, cells=16, ref_velocity=0.7,
                    viscosity=0.01, lattice_velocity=0.02, periodic=(True, False), collision="trt",
                    refine=[])                          # a refined grid without fixed boxes
sim.add_phase_field(density=(100, 1000), surface_tension=24.5)
sim.set_gravity((0, -0.98))
sim.set_adaptive_refinement(max_level=2)                # interface: 4 * 16 cells per diameter
sim.set_phase(distance=lambda x, y: np.hypot(x - 0.5, y - 0.5) - 0.25)
print(sim)
for _ in range(3):
    sim.run(time=1.0)
    bubble = sim.phase() < 0.5
    y = sim.coordinates()[1]
    print(f"t = {sim.time:.0f}: height {(bubble * y).sum() / bubble.sum():.4f}, rise velocity "
          f"{sim.velocity()[1][bubble].mean():.4f}, {len(sim.blocks)} blocks")
```

After the grid that `Simulation` chose, it prints

```text
t = 1: height 0.6652, rise velocity 0.2390, 76 blocks
t = 2: height 0.8832, rise velocity 0.1969, 64 blocks
t = 3: height 1.0735, rise velocity 0.1915, 64 blocks
```

The uniform grid with 64 cells per diameter gives 1.0728 and 0.1912 in the last line, with
twice the cell updates.

The same bubble in 3D, with 32 cells per diameter at the interface:

```python
import numpy as np
import lattiflow as lf

sim = lf.Simulation(size=(1.0, 1.0, 2.0), ref_length=0.5, cells=16,
                    ref_velocity=0.7, viscosity=0.01, lattice_velocity=0.02,
                    periodic=(True, True, False), collision="trt", refine=[])
sim.add_phase_field(density=(100, 1000), surface_tension=24.5)
sim.set_gravity((0, 0, -0.98))
sim.set_adaptive_refinement(max_level=1)   # interface: 2 * 16 cells
sim.set_phase(distance=lambda x, y, z:
              np.sqrt((x - 0.5)**2 + (y - 0.5)**2 + (z - 0.5)**2) - 0.25)
sim.run(time=0.5)
bubble = sim.phase() < 0.5
z = sim.coordinates()[2]
print(f"height {(bubble * z).sum() / bubble.sum():.4f}, rise velocity "
      f"{sim.velocity()[2][bubble].mean():.4f}")
```

It prints `height 0.5904, rise velocity 0.3103` after about 20 seconds on 16 CPU threads. The uniform
grid with these small cells everywhere gives 0.5903 and 0.3098. In 3D a block has 16³ cells, so
refinement pays for bubbles that are many cells wide: in a box of 4 diameters along each axis the
blocks of the start need 61 % of the cell updates of the uniform grid with 32 cells per diameter, and
17 % with 64.

- **What is where.** The finest level, `max_level`, covers the interface and 12 cells
  on each side of it. Every block of a coarser level holds one fluid. A look at
  the flow every few steps (`every`) keeps it so.
- **No `vorticity` here.** The interface alone decides where the cells are small, and
  giving `vorticity` is an error. If the flow needs small cells elsewhere, for instance
  at a wall, add a box with `refine=`; it stays.
- **Cells and time steps are those of the finest level**: the interface width
  (default 4 cells), the mobility (default 0.02 cells² per step), and the warnings about
  the time step. The order of `add_phase_field`, `set_gravity`, `set_adaptive_refinement`
  and `set_phase` does not matter.
- **Without `set_adaptive_refinement()`** the boxes of `refine=` must hold the interface during the whole run, with at
  least 10 of the smallest cells between it and the edge of the finest level: with 8 cells the false
  velocity right after the start was about twice that of a grid with small cells everywhere (two fluids
  at rest, density ratio 1000). The run stops with an error when the interface reaches the edge.
- **The amount of each fluid** stays that of the start: every 8 steps of level 0 it is
  corrected to round-off. In between the largest error in 222 random flows was 2.2 · 10⁻⁴ of it.
- **Lattice velocity.** Take 0.02, as in the example. The error of the model in the amount of fluid,
  which this correction hides, grows with the square of the lattice velocity.
- **Memory at the start.** `sim.set_phase` computes the start pressure on the uniform grid of the
  finest level. This takes 220 bytes of main memory for each of its cells, 3.7 GB for 256³ cells, also
  when the blocks of the run need less.

In case 1 of the benchmark, with 64, 128 and 256 cells per diameter, the blocks need 50, 30 and 16 %
of the cell updates of the uniform grid, and the height of the bubble at the end differs from
it by less than 0.1 %
([table with both cases](../examples/rising_bubble.md#small-cells-only-around-the-interface)).
On a GPU they save time on large grids only: on an NVIDIA A30 the run with 256 cells takes about half
the time of the uniform grid, with 128 cells 1.2 to 1.3 times its time, and with 64 cells 1.6 to 1.9
times ([run times](../examples/rising_bubble.md#run-time)).

Walls with their [contact angle](two-phase.md#the-contact-angle-at-a-wall), moving walls, periodic sides, gravity, a
uniform body force, solid bodies at rest (`add_geometry(..., method="staircase")`), the collision models `"bgk"`,
`"trt"` and `"mrt"`, and both [schemes for the interface](two-phase.md#finite-volumes-for-the-interface) work with it.
Not yet: other bodies, scalars, porous zones, LES, time averages, checkpoints, and what
[two fluids](two-phase.md#results-parameters-and-limits) refuse on a uniform grid too. The error names the input. How it works:
[docs/algorithms/refined_phase.md](../algorithms/refined_phase.md).

## With Solver, in lattice units

`lattiflow.Solver(shape, ..., refine=[...])` takes the inputs of a uniform
`Solver` and the boxes, in cells of the grid given by `shape` (level 0):

```python
import numpy as np
import lattiflow as lf

sim = lf.Solver((384, 96), tau=0.529,                                   # Re = 100
                refine=[((48, 16), (240, 80), 1),            # boxes: (lower, upper, level)
                        ((64, 32), (112, 64), 2)])           # level 2 around the cylinder
wall, cyl = sim.add_boundary("wall"), sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.06, 0))
outlet = sim.add_boundary("pressure_extrapolated")

def geometry(x, y):                       # cell centres, level-0 units, called for every level
    ids = np.zeros(x.shape, np.uint8)
    ids[(y < 1) | (y > 95)] = wall
    ids[x < 1], ids[x > 383] = inlet, outlet
    ids[(x - 80) ** 2 + (y - 48.5) ** 2 <= 64] = cyl
    return ids

sim.geometry = geometry                   # or an id array of shape sim.shape, as on a uniform grid
sim.set_uniform(1.0, (0.06, 0))
sim.run(2000)                             # level-0 time steps
u = sim.velocity()                        # on the uniform grid of the finest level
u1 = sim.velocity(level=1)                # or of another level
force, torque = sim.boundary_force(cyl)   # level-0 lattice units
print(sim)
print(u.shape, u1.shape, force)
```

```text
lattiflow.RefinedSolver(shape=(384, 96), levels=3, blocks=360, device='gpu', precision='double')
(2, 1536, 384) (2, 768, 192) [ 0.05629784 -0.00106543]
```

Without `refine` the call builds the uniform `Solver`, exactly as before.
With `refine` (also an empty list) it returns a `RefinedSolver` set up from
the same inputs: `isinstance(sim, lattiflow.RefinedSolver)` is true, and
`isinstance(sim, lattiflow.Solver)` is false, because the two solvers are
separate classes. `tau` is the relaxation time of level 0, `shape` must be a
multiple of the block size (`block_size=16`, 32 or 64), and a step of `run`
is a step of level 0. There is no call to `build()`: the blocks are created
at the first run or the first read of a result, from everything given until
then, so the calls can come in the order of a uniform script. A change of the
geometry after a result was read creates the blocks again from the inputs,
as long as no step has run.

With no box the result equals that of the uniform `Solver` (velocity and
density bit for bit in double precision; the force on a wall to round-off,
because the sum over the wall links is taken block by block), and with boxes
it equals the same case written with `RefinedSolver` and `build()` bit for
bit (`python/tests/test_simulation_refined.py`).

**The inputs of `Solver` on a refined grid.**

| Input of `Solver` | With `refine=` |
|---|---|
| `shape`, `lattice`, `tau`, `device`, `precision`, `collision` ("bgk", "trt", "mrt", "hrr"), `trt_lambda`, `smagorinsky`, `hrr_sigma` | same; `shape` a multiple of the block size |
| `add_boundary`, `update_boundary`: every kind, inlet profile as an array or a function, `amplitude`, scalar rules, `stress=` of a free-slip face | same; the stress is the same number on every level |
| `sim.geometry = ids` | same: an id array on the level-0 grid; a cell of a finer level takes the id of the level-0 cell that holds its centre. Also a function `f(x, y[, z])` of the cell centres, called for every level, so that curved walls follow the local resolution. Fixed after the first step. |
| `add_geometry(shape)` with `method="auto"` or `"interpolated"`: a body at rest, wall at its exact position | same; the surface must lie inside one level |
| `add_geometry(shape, method="staircase")` | same: the cells of every level whose centre is inside |
| `add_geometry(shape, method="ibm", velocity=, angular_velocity=)`, `set_body_motion` | same; the body runs on one level |
| `add_geometry(spring=...)`, `add_geometry(density=...)`, `body_history` | same: mass, stiffness, `U` and `D` in lattice units of level 0; one row per step of `run`, the force averaged over the steps of the body's level. With fixed blocks the whole path must lie inside that level; with adaptive refinement the blocks go with the body |
| `add_porous`, `update_porous`, `add_geometry(shape, porosity=...)` | same; a zone must lie inside one level. With `velocity=`, `angular_velocity=` or `spring=` the porous shape moves, on one level like an immersed body |
| `set_uniform` | same |
| `set_fields` | same: a number or array for `rho`, a vector or array for `u`, on the level-0 grid (a fine cell takes the value of the level-0 cell that holds its centre); also functions `f(x, y[, z])` of the cell centres, called for every level |
| `populations`, `set_populations` | same; the array is on the uniform grid of the finest level (see below) |
| `set_tau`, `set_scalar_diffusivity` | same: the level-0 value, every level follows |
| `set_brinkman`, `brinkman` | same: an array on the level-0 grid (finer cells interpolate it) or a function ([what it does not work with](combinations.md)) |
| `tau` | differs in form: `tau(level)`, a method, because each level has its own |
| `body_force`, `gravity` | same |
| `set_body_force_field` | same: an array `(dim, *shape)` on the level-0 grid (finer cells interpolate it) or a function |
| `add_scalar`, `set_buoyancy`, `set_scalar` (number, array or function), `scalar`, `total_scalar`, `scalar_diffusivity` | same; an array is given on the level-0 grid |
| `set_drag`, `set_rotation` | same; rates per level-0 time step. In 3D `set_rotation` also takes one vector per plane of z: an array `(nz, 3)` on the level-0 planes (finer levels interpolate it) or a function `f(z)` of the height of the cell centres. Not with immersed bodies, porous zones or two fluids |
| `set_scalar_source`, `set_sponge` | same; rates per level-0 time step, a field is an array on the level-0 grid (finer cells interpolate it) or a function. A sponge layer together with a rotation: in 3D, as on `Solver` |
| `set_reaction`, `set_viscosity`, `lattiflow.formula` | same: the function is evaluated in the cells of every level, also with adaptive refinement; rates per level-0 time step |
| `run(steps)`, `time_step` | same, in steps of level 0 |
| `density()`, `velocity()`, `pressure()`, `scalar(i)` | same names; the arrays are on the uniform grid of the finest level, shape `shape` times `2**(num_levels - 1)` per axis. `level=` gives the grid of another level. |
| `boundary_force(id, centre)` | same, in level-0 lattice units; also for a porous shape or zone (the drag and the pressure of the fluid on its solid matrix) |
| `mass`, `probe`, `run_probes`, `save_checkpoint`, `load_checkpoint`, `write_vtk` (with `extra=`), `num_cells`, `mlups` | same (`probe` and `run_probes` on the finest grid or `level=`) |
| `device_array(name)` | differs in form: `device_array(name, level)`, one level at a time |
| derived fields (`vorticity`, `derived`, ...), reductions, `nusselt`, time averages, spectra | same, on the uniform grid of the finest level or of `level=`. Not yet: `device=True`, `method="moments"`, averages of a derived field |
| `monitor` | same |
| `lattiflow.ecs`: `FlowMap`, `newton`, `stability`, `continuation` | same, one step is a step of level 0 ([what the state holds](../ecs-guide.md#26-refined-grids)). Not yet: `tangent`, `vector_jacobian`, `optimal_perturbation` |
| `add_phase_field`, `set_phase`, `phase` | same ([two fluids](#two-fluids-small-cells-around-the-interface)): the width in cells of the finest level, the other values in units of level 0; `set_phase` takes `phi` and `pressure` as functions of the position in level-0 cells, `f(x, y)` or `f(x, y, z)` |
| adjoint and tangent calls, MPI | not yet |
| – | `set_adaptive_refinement(vorticity, velocity, max_level, every, scalars)`, only on a refined grid: [adaptive refinement](#adaptive-refinement), with the reference velocity in lattice units, `every` in steps and the numbers of the scalars, `scalars={0: 0.1}`; `add_geometry(..., max_level=)` gives the blocks around one shape a level of their own. With two fluids `set_adaptive_refinement(max_level=..., every=...)`. `refine="adaptive"` is an input of `Simulation` only, which knows the reference velocity |

A method of `Solver` that is missing here raises `NotImplementedError` with the text
"Solver.<name> is not available on a refined grid yet".

## The class behind it: RefinedSolver

`lattiflow.RefinedSolver` is a separate solver from `lattiflow.Solver`, which
stays the simplest and fastest choice for uniform grids (teaching, quick 2D
studies); both share the same cell physics and boundary conditions, so their
results are directly comparable. Used directly, it takes the geometry and
the refinement in one call, `build()`, which also refines around chosen
boundaries (`refine_near`):

```python
sim = lf.RefinedSolver((384, 96), tau=0.529, device="gpu")                             # Re = 100
wall, cyl = sim.add_boundary("wall"), sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.06, 0))
outlet = sim.add_boundary("pressure_extrapolated")

def geometry(x, y):                       # cell centres, level-0 units, every level
    ids = np.zeros(x.shape, np.uint8)
    ids[(y < 1) | (y > 95)] = wall
    ids[x < 1], ids[x > 383] = inlet, outlet
    ids[(x - 80) ** 2 + (y - 48.5) ** 2 <= 64] = cyl
    return ids

sim.build(geometry,
          refine=[((48, 16), (240, 80), 1)],     # boxes: (lo, hi, level)
          refine_near={cyl: 2})                   # level 2 around the cylinder
sim.run(30_000)                                   # level-0 time steps
u = sim.velocity()                                # resampled on the finest grid
lev = sim.level_map()                             # which level covers each cell
```

![Vorticity on a refined grid](../cylinder_refined.png)

*`examples/cylinder_refined.py --levels 4 --steps 30000`: level 1 (32 cells per
diameter) over the cylinder and the whole wake, level 2 (64) around the cylinder
and level 3 (128) on it; the blocks are symmetric about the cylinder, and darker
outlines mark finer levels. The top and bottom are free-slip planes, so no
boundary layers grow along them. The vortex street passes from the fine levels
into the coarse grid without visible reflections.*

How it works:
- 2D (D2Q9) and 3D (D3Q19 default, D3Q27): pass a 3D shape and a geometry
  function `f(x, y, z)`.
- The level-0 grid is split into blocks of 16^d cells (`block_size=32` or
  `64` for fewer, larger blocks; in 3D, 32 runs about 25 % faster on the GPU
  because fewer cells sit on block faces, at the price of refining in coarser
  pieces; a build from source needs `-DLATTIFLOW_BLOCK_SIZES="16;32;64"` for
  them). A refined block becomes 2^d blocks of half the cell size. Neighbouring blocks differ by at most one level; this 2:1
  balance is enforced automatically (also across periodic boundaries).
- The refined blocks are chosen by `build()` from boxes and `refine_near`
  (blocks containing cells of a given boundary), with any number of levels (up
  to 8). They stay as they are during the run, unless
  [adaptive refinement](#adaptive-refinement) lets them follow the flow.
- Local time stepping: a level-L cell is updated 2^L times per level-0 step,
  with τ_L = 2^L (τ − ½) + ½ (same viscosity everywhere) and the same lattice
  velocity on every level (acoustic scaling). A body force is scaled per level.
- Each block has a one-cell halo. Neighbours on the same level are read in
  place. A halo cell facing another level is rebuilt from that level's
  pre-collision moments: density, momentum, stress and the third-order
  moments, with the non-equilibrium part rescaled by τΔx between levels
  (Dupuis & Chopard 2003, extended to the third-order Hermite terms that a
  body force produces; on D3Q19, which lacks the corner velocities, these use
  the orthogonal combinations H_abb ± H_acc). Coarse values are interpolated linearly to the fine
  halo positions and in time for the second fine sub-step; fine values are
  averaged onto the coarse halo.
- The geometry function is evaluated on every level, so curved walls follow
  the local resolution. A boundary must not cross a level interface unaligned
  with coarse cells; refine around it with `refine_near` (`build()` reports
  the location otherwise).
- Bodies at rest: `add_geometry(shape)` gives a wall at its exact position by
  interpolated bounce-back, as on `Solver`, in 2D (polygon) and 3D (mesh,
  STL). Call it before `build()`, with `refine_near={id: level}` or a box
  around the body. The surface must lie inside one level, two of its cells
  away from the others (checked). How it works:
  [Curved walls](../algorithms/refined_step.md#curved-walls).
- Immersed (IBM) bodies with prescribed motion: `sim.add_geometry(polygon or
  mesh, velocity=..., angular_velocity=...)` before or after `build()`, and
  `refine_near={body: level}` to refine around it. A body runs on the finest
  level that covers it, at every step of that level, with the same IBM as
  `Solver`; it must stay 3 of its cells inside that level (checked). With
  adaptive refinement the blocks are made around the body and go with it.
  Positions, velocities and `boundary_force()` are in level-0 units. Guide,
  formulas and validation: [docs/refined-ibm-guide.md](../refined-ibm-guide.md);
  example: `examples/cylinder_refined_ibm.py`.
- Spring-mounted bodies: `add_geometry(shape, spring=dict(...))` and
  `body_history(id)`, as on `Solver`, in level-0 units. The body moves with
  the time step of its level. With fixed blocks put a box over the whole path:
  a body that comes closer than 3 cells to the edge of its level stops the run
  with the place.
  Example: `python examples/viv_cylinder.py --refine`.
- Force and torque on walls: `sim.boundary_force(id, centre)` works for every
  no-slip wall or velocity boundary of the geometry function (a channel wall, a
  moving lid, a staircase body; not slip walls), by momentum exchange as on `Solver`, and for IBM bodies.
  Each link between a fluid cell and a cell of that id is counted once, on
  the level of the fluid cell, so a wall may lie on several levels and may
  cross a level interface wherever `build()` accepts it. The result is in
  level-0 lattice units (2D: per level-0 cell of depth): to compare with a
  uniform grid as fine as level L, multiply that grid's force by
  $2^{-(d-1)L}$ and its torque by $2^{-dL}$. A wall gives the value at the
  end of the last level-0 step, as on `Solver`; an IBM body gives the mean
  over the sub-steps of its level. The
  force is not correct on slip walls, as on `Solver`.

  Checks (`tests/test_refined_force.cpp`, CPU, double precision): with one
  level the force and torque equal those of `Solver` (≤ 2·10⁻¹⁴ relative).
  Fluid at rest gives the pressure force ρ/3 per unit area and its torque on
  walls of level 0, 1 and 2, in 2D and 3D, also where a wall crosses an
  interface (≤ 2.1·10⁻¹⁴). In Poiseuille flow with the bottom wall on level 1
  and the top wall on level 0 the two walls together carry the body force
  (6·10⁻¹² relative); each wall carries half of it to 1.4·10⁻⁴ (BGK) or
  6.9·10⁻⁵ (TRT), and exactly the shear stress that the velocity profile has
  at that wall (≤ 7.1·10⁻¹²): the level interface in mid-channel leaves a small
  uniform shear in the flow. A staircase cylinder (12 fine cells across) in
  a channel, started from rest: with level 1 everywhere the force equals the
  uniform fine grid's (2·10⁻¹³); with level 1 only in one block around the
  cylinder the drag differs by at most 0.13 % and the lift by 0.19 % of the
  drag between steps 1000 and 3000. The lift is small there (2.5 % of the
  drag) and differs by 7.6 % of its own value at step 3000: the faces of
  that block are 3.4 and 6.4 level-0 cells from the cylinder. With level 1
  from wall to wall the lift differs by 0.05 %. Keep interfaces away from a
  body when a small force component matters.

Accuracy (all in `tests/test_refined.cpp`): with no refinement the refined
solver reproduces the regular solver bit for bit in double precision; Couette
flow stays exact (≤ 10⁻⁵) with interfaces along or across the shear and for
every block size; Poiseuille flow through interfaces along and across the
flow, and with three levels, keeps the error at the uniform grid's level
(≤ 3.4·10⁻⁴ of u_max vs 1.3·10⁻⁴); the start-up transient matches the series
solution (≤ 3.1·10⁻⁴). The cylinder example (free-slip channel walls,
blockage 1/6) with `--steps 30000` and two levels (level 1 as fine as the
uniform grid, over the cylinder and the whole wake) gives the Strouhal number
and the wake amplitude of the uniform grid to 0.1 % (St 0.1919 against 0.1918,
amplitude 1.367 U against 1.366 U), with 65 % of the cells; `--levels 4`
resolves the cylinder 4 times finer (128 cells per diameter) and gives
St 0.1932 (+0.7 %) and a 1.1 % smaller wake amplitude, with 125 % of the
uniform grid's cells
([runs](../boundaries/cylinder_refined_runs.txt)). With the earlier no-slip
channel walls St was 0.2219: their boundary layers raise the effective
blockage. In 3D
(`tests/test_refined_3d.cpp`, D3Q19 and D3Q27) the refined
solver again matches the regular one exactly without refinement, Couette flow
stays exact (≤ 1.1·10⁻⁵) with interfaces normal to x, y and z, and forced
Poiseuille flow through those interfaces stays within 2.5× the uniform grid's
error (≤ 7.5·10⁻⁴ vs 3.1·10⁻⁴ of u_max).

**Scalars and buoyancy** work as on the regular solver (up to 4 scalars,
D2Q5 / D3Q7, the same boundary options), carried by the flow on every level:

```python
T = sim.add_scalar(kappa, expansion=1.0, reference=0.5)   # before or after build()
sim.set_scalar(lambda x, y: 0.5 + 0.1 * np.sin(x / 10), T)  # number, f(x, y[, z]) or array
sim.gravity = (0, -1e-4)
temp = sim.scalar(T)                                       # finest grid; level=... for others
```

An array for `set_scalar`, or for the velocity profile of an inlet
(`add_boundary("velocity", velocity=array)`), is given on the level-0 grid:
shape `sim.shape` for a scalar, `(dim, *sim.shape)` for a profile. Every cell
of every level takes the value of the level-0 cell that holds its centre.
Nothing is interpolated, so the mean over a level-0 cell is the given value
and values inside a wall or outside an inlet never mix in; fine cells start
in steps of one level-0 cell. Give a function where the field should be
smooth on the fine levels.

The scalar's relaxation time scales per level like the flow's, and its halo
cells across levels are rebuilt from the scalar and its flux (non-equilibrium
part rescaled by τΔx), interpolated like the flow moments. Checked: identical
to the regular solver without refinement (2D and 3D), conduction through an
interface exact to 6·10⁻¹⁰, a diffusing sine mode through a refined band within
0.4 % with the total exactly conserved, and the heated cavity at Ra = 10⁴ with
refined hot / cold walls gives Nu = 2.2446 (de Vahl Davis: 2.243).

**Collision**: `collision="trt"` / `"mrt"` / `"hrr"` and `smagorinsky=Cs` work
as on the regular solver. Between levels the non-equilibrium part is rescaled
with the even and odd relaxation times separately. TRT and MRT keep Λ fixed on
every level for τ ≥ 0.6; below, Λ is at most s(0.1 + 20 s) with s = τ − ½ of the
level, because a larger odd relaxation time makes a shear flow through an
interface unstable ([level coupling](../algorithms/level_coupling.md)). With LES each level uses its own cell as filter
width and the interface rescaling uses the local total τ (Touil, Ricot &
Lévêque 2014); the shear stress of the model then jumps at a level edge
([known issue 38](../known-issues.md#1-wrong-results-hangs-silent-errors)), so keep the edges away from strong
mean shear. Checked: identical to the regular solver without refinement;
forced Poiseuille flow through a refined band has an error of 8–11·10⁻⁵ of
u_max with TRT at τ = 0.8, 1.5 and 2.5, where BGK's grows from 2.4·10⁻⁴ to
1.0·10⁻² (wall slip ∝ τ²); the start-up channel with a refined band differs
from the regular solver by 1.2·10⁻⁴ (BGK: 2.2·10⁻⁴).
HRR (`collision="hrr"`, `hrr_sigma`) is second order through level edges along
and across the flow, with an error of about half of BGK's in a channel, and
keeps a double shear layer at Re = 10⁵ stable on 128 level-0 cells where BGK
ends in NaN ([collision guide, §6.6](../collision-guide.md#66-checks-and-results)).

**Zero-copy arrays and probes**, one level at a time (blocks in the order of
`sim.blocks`):

```python
rho = cupy.from_dlpack(sim.device_array("density", level=1))   # (nblocks, 16, 16)
p = sim.probe([(100, 40), (200, 48)])        # finest-grid cells, finest value there
series = sim.run_probes(1000, [(100, 40)], every=10)   # series["velocity"]: (100, dim, 1)
```

**Scalar sources and sponge layers** take the arguments of `Solver`, after
`build()`:

```python
sim.set_scalar_source(T, rate=1e-5, velocity=(0, -gamma), field=lambda x, y: q0 * (x < 40))
rate = lf.sponge_ramp(sim.shape, {"x+": 60}, rate=0.02)          # array on the level-0 grid
sim.set_sponge(rate, velocity=(U, 0), scalars=[0.0])
```

Rates and sources are per level-0 time step; level L uses them times 2⁻ᴸ per
step of its own, like the body force, so the physical rate is the same on
every level. A per-cell rate, source or target is a function `f(x, y[, z])` of
the position in level-0 cells, evaluated at the cell centres of every level,
or an array on the level-0 grid (shape `sim.shape`), which finer levels read
by linear interpolation between the level-0 cell centres. Layers and source
regions may cross level interfaces. The limits are those of `Solver` (rate
below 2 per level-0 step, no sponge together with immersed bodies), and the
settings are not stored in a checkpoint: set them again before
`load_checkpoint`. Formulas and validation:
[source and sponge guide](../source-sponge-guide.md), section 7.

**A body force that varies in space** is given the same way, in level-0
lattice units, and adds to `body_force`:

```python
sim.set_body_force_field(lambda x, y: (1e-6 * np.sin(k * y), 0 * x))   # or an array (dim, *shape)
```

Set it before the initial state. It is not stored in a checkpoint, and a run
with immersed bodies raises an error.

**Derived fields, reductions and averages** have the names and arguments of
`Solver`, plus `level=`:

```python
w = sim.vorticity()                    # on the uniform grid of the finest level
w0 = sim.vorticity(level=0)            # on the level-0 grid
e = sim.kinetic_energy()               # integral over the fluid, in level-0 cell volumes
sim.start_averaging(("velocity",))
sim.run(1000)
mean = sim.time_average("velocity")    # also as a field: sim.vorticity("avg:velocity")
sim.write_vtk("flow", extra=("vorticity", "q_criterion"))   # every level at its resolution
```

The fields are first put on the uniform grid of `level` (finer cells averaged,
coarser cells interpolated linearly) and then treated as on `Solver`. Arrays
you pass, boxes and plane indices belong to the grid of `level`; `dx`
is the size of a level-0 cell. `nusselt` takes the wall flux on that grid:
where the walls are coarser than the finest level, give `level=` of the walls.
Running averages are not stored in a
checkpoint. Derivatives are first order next to a level interface
and second order elsewhere; measured errors: [refined output](../algorithms/refined_output.md).

**State and parameters between runs**:

```python
sim.set_fields(1.0, lambda x, y: (U * np.sin(k * y), 0 * x))   # or arrays on the level-0 grid
sim.set_tau(0.52)                                  # level-0 value; sim.tau(1) follows
sim.set_brinkman(lambda x, y: 0.1 * (x > 80))      # drag -alpha rho u per level-0 step
f = sim.populations()                              # (nx, ny, 9) on the finest level's grid
sim.set_populations(f)
```

`set_populations` restores a state exactly on one level. With more levels the
values that the levels exchange are derived again from the array, so the run
goes on close to the first one, not bit for bit; `save_checkpoint` gives the
exact restart. With adaptive refinement `set_populations` works after the first
step only ([why](#what-adaptive-refinement-works-with)). The Brinkman field is not
stored in a checkpoint.

## What works and what does not

Calls that a refined grid shares with `Solver` (fields come on the uniform
grid of the finest level, or of `level=...`):

- the front ends `lattiflow.Simulation(..., refine=...)` in your own units
  and `lattiflow.Solver(..., refine=...)` in lattice units;

- walls, moving walls, velocity inlets with a profile (function or level-0
  array) and a time-dependent amplitude, pressure (both kinds),
  convective-outflow and zero-gradient outlets, free slip and partial slip;
- `body_force`, `set_uniform`, `density`, `velocity`, `pressure` (ρ/3),
  `viscosity`, `mass`, `probe`, `run_probes`, `device_array`;
- scalars with buoyancy: `add_scalar`, `set_scalar` (number, function or
  level-0 array), `scalar`, `total_scalar`, and the value, zero-flux, flux,
  Robin and outflow rules at boundaries;
- a body force per cell (`set_body_force_field`), scalar source terms
  (`set_scalar_source`), sponge layers (`set_sponge`) and a Brinkman field
  (`set_brinkman`), see above;
- `set_fields`, `populations`, `set_populations`, `set_tau` and
  `set_scalar_diffusivity`;
- derived fields, reductions, Nusselt numbers, time averages, spectra and
  `monitor`, on the grid of any level;
- porous zones (`add_porous`) and shapes filled with a porous zone
  (`add_geometry(shape, porosity=...)`, polygons in 2D and meshes in 3D), also
  shapes that move or sit on springs like a body;
- bodies at rest with an interpolated or a staircase wall, and
  immersed-boundary bodies with prescribed motion, on springs or free
  (`add_geometry`, `body_history`);
- [dye and grains](particles.md) (`add_particles`) and [ice](ice.md)
  (`add_ice`);
- a scalar on [finer cells than the flow](scalars.md#finer-cells-for-the-salt-alone)
  (`finer=`), also with [flat ice](ice.md#flat-ice-that-melts-slowly), not with ice of a region;
- `boundary_force` on these bodies, on porous shapes and zones and on the
  boundaries of the geometry;
- reactions, viscosities, forces and sources from [your own formulas](own-terms.md),
  evaluated in the cells of every level;
- a wind stress on a free-slip face (`stress=`), the Stokes drift
  (`set_stokes_drift`), a rotation that differs from plane to plane and, in 3D,
  a sponge layer together with a rotation;
- BGK, TRT and MRT collision, with or without Smagorinsky LES, and HRR;
- [adaptive refinement](#adaptive-refinement) (`set_adaptive_refinement`), with
  the inputs of this list but time averages;
- [two fluids](#two-fluids-small-cells-around-the-interface) (`add_phase_field`), on
  fixed boxes or on blocks that follow the interface;
- checkpoints, the run manager (`lattiflow.runner`) with `VtkSeries`,
  `NpzSeries` and `H5Series` output, `write_vtk`, and `lattiflow.check`.

Not yet on refined grids:

- MPI and the adjoint solvers;
- the reference state of `lattiflow.ecs` (`set_reference_state`) and
  `equilibrium="corrected"`;
- [ice](ice.md) of a region together with a scalar on finer cells than the flow (`finer=`).

The two tables above show input by input what works, for `Simulation` and for
`Solver`.

HDF5 output (`runner.H5Series`) and NumPy output (`runner.NpzSeries`) store a
refined run resampled on the uniform grid of the finest level, with one XDMF
file for ParaView; see [Running a simulation](running.md). VTK output keeps
every level at its own resolution: see [Output for ParaView](paraview-output.md). The level
interface is not exactly mass conservative: with flow through a refined region
the total mass drifts by O(Ma²), about −2·10⁻⁹ per level-0 step at u = 0.05.
Pressure boundaries hold the mass fixed; for long runs in closed domains keep
this in mind.
The total of a scalar with the lattice scheme changes a little too where flow
crosses a level edge. Behind a [warm cylinder](../examples/heated_cylinder.md) the
stream carried up to 0.35 % more heat than the cylinder gave, and 0.5 to 0.9 %
more with a level edge half a diameter from it
([known issue 66](../known-issues.md)): keep the edges away from thin layers of a
scalar.
Momentum is not conserved to round-off either: in a box that is periodic in all
directions the mean flow can drift slowly
([known issue 37](../known-issues.md)). For the same reason a steady shear flow
has a small error where a level edge crosses a face that shears the fluid, a
free-slip face with a wind stress or a moving wall
([known issue 44](../known-issues.md)): let a box reach along the whole face, or
keep its edge parallel to the face.
