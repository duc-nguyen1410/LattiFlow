# Grid refinement (research solver)

`lattiflow.RefinedSolver` puts fine cells only where they are needed. It is a
separate solver from `lattiflow.Solver`, which stays the simplest and fastest
choice for uniform grids (teaching, quick 2D studies); both share the same
cell physics and boundary conditions, so their results are directly
comparable.

```python
sim = lattiflow.RefinedSolver((384, 96), tau=0.529, device="gpu", precision="single")  # Re = 100
wall, cyl = sim.add_boundary("wall"), sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.06, 0))
outlet = sim.add_boundary("pressure")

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
  pieces). A refined block becomes 2^d blocks of half the cell size. Neighbouring blocks differ by at most one level; this 2:1
  balance is enforced automatically (also across periodic boundaries).
- Refinement is **static**: chosen once by `build()` from boxes and
  `refine_near` (blocks containing cells of a given boundary). Any number of
  levels (up to 8).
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
- Immersed (IBM) bodies with prescribed motion: `sim.add_geometry(polygon or
  mesh, velocity=..., angular_velocity=...)` before or after `build()`, and
  `refine_near={body: level}` to refine around it. A body runs on the finest
  level that covers it, at every step of that level, with the same IBM as
  `Solver`; it must stay 3 of its cells inside that level (checked).
  Positions, velocities and `boundary_force()` are in level-0 units. Guide,
  formulas and validation: [docs/refined-ibm-guide.md](../refined-ibm-guide.md);
  example: `examples/cylinder_refined_ibm.py`.
- Force and torque on walls: `sim.boundary_force(id, centre)` works for every
  boundary id of the geometry function (a channel wall, a moving lid, a
  staircase body), by momentum exchange as on `Solver`, and for IBM bodies.
  Each link between a fluid cell and a cell of that id is counted once, on
  the level of the fluid cell, so a wall may lie on several levels and may
  cross a level interface wherever `build()` accepts it. The result is in
  level-0 lattice units (2D: per level-0 cell of depth): to compare with a
  uniform grid as fine as level L, multiply that grid's force by
  $2^{-(d-1)L}$ and its torque by $2^{-dL}$. A wall gives the value at the
  end of the last level-0 step, as on `Solver`; an IBM body gives the mean
  over the sub-steps of its level. Curved walls are staircases at the local
  resolution: there is no interpolated bounce-back on refined grids. The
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
blockage 1/6) with `--levels 2` (level 1 as fine as the uniform grid, over the
cylinder and the whole wake) gives the same Strouhal number and wake amplitude
as the uniform grid to the four printed digits (St 0.1918, amplitude 1.365 U),
with 65 % of the cells; the default `--levels 4` resolves the cylinder 4 times
finer (128 cells per diameter) and gives St 0.1931 (+0.7 %) and a 1.2 % smaller
wake amplitude, with 123 % of the uniform grid's cells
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

**Collision**: `collision="trt"` / `"mrt"` and `smagorinsky=Cs` work as on
the regular solver (`"hrr"` is rejected: not validated across levels). Between levels the non-equilibrium part is rescaled with
the even and odd relaxation times separately (TRT keeps Λ fixed on every
level, so τ₋ follows τ₊); with LES each level uses its own cell as filter
width and the interface rescaling uses the local total τ (Touil, Ricot &
Lévêque 2014). Checked: identical to the regular solver without refinement;
forced Poiseuille flow through a refined band has an error of 8–11·10⁻⁵ of
u_max with TRT at τ = 0.8, 1.5 and 2.5, where BGK's grows from 2.4·10⁻⁴ to
1.0·10⁻² (wall slip ∝ τ²); the start-up channel with a refined band differs
from the regular solver by 1.2·10⁻⁴ (BGK: 2.2·10⁻⁴).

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
rate = lattiflow.sponge_ramp(sim.shape, {"x+": 60}, rate=0.02)   # array on the level-0 grid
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

## What works and what does not

Calls that `RefinedSolver` shares with `Solver` (fields come on the uniform
grid of the finest level, or of `level=...`):

- walls, moving walls, velocity inlets with a profile (function or level-0
  array) and a time-dependent amplitude, pressure, convective-outflow and
  zero-gradient outlets, free slip and partial slip;
- `body_force`, `set_uniform`, `density`, `velocity`, `pressure` (ρ/3),
  `viscosity`, `mass`, `probe`, `run_probes`, `device_array`;
- scalars with buoyancy: `add_scalar`, `set_scalar` (number, function or
  level-0 array), `scalar`, `total_scalar`, and the value, zero-flux, flux,
  Robin and outflow rules at boundaries;
- scalar source terms (`set_scalar_source`) and sponge layers (`set_sponge`),
  see below;
- porous zones (`add_porous`) and shapes filled with a porous zone
  (`add_geometry(shape, porosity=...)`, polygons in 2D and meshes in 3D);
- immersed-boundary bodies with prescribed motion;
- `boundary_force` on immersed-boundary bodies and on the bounce-back
  boundaries of the geometry (channel walls, staircase bodies);
- BGK, TRT and MRT collision, with or without Smagorinsky LES;
- checkpoints, the run manager (`lattiflow.runner`) with `VtkSeries`,
  `NpzSeries` and `H5Series` output, `write_vtk`, and `lattiflow.check`.

Not yet on refined grids:

- `set_fields`, `set_tau`, `set_scalar_diffusivity`, `populations` and
  `set_populations`;
- derived fields and statistics (`vorticity`, `derived`, `integrate`, time
  averages, spectra, `monitor`): compute them from the arrays that `velocity`
  and `density` return;
- interpolated bounce-back bodies (static bodies go in the geometry function
  of `build()`, as staircase walls) and spring-mounted bodies;
- the HRR collision (`collision="hrr"` raises a `ValueError`);
- MPI, two-phase flow, the adjoint solvers and `lattiflow.ecs`;
- the SI-units front end `lattiflow.Simulation`.

HDF5 output (`runner.H5Series`) and NumPy output (`runner.NpzSeries`) store a
refined run resampled on the uniform grid of the finest level, with one XDMF
file for ParaView; see [Running a simulation](running.md). VTK output keeps
every level at its own resolution: see [Output for ParaView](paraview-output.md). The level
interface is not exactly mass conservative: with flow through a refined region
the total mass drifts by O(Ma²), about −2·10⁻⁹ per level-0 step at u = 0.05.
Pressure boundaries hold the mass fixed; for long runs in closed domains keep
this in mind.
