# Porous media in brief

```{image} porous_map.png
:alt: The momentum equation inside a porous zone and a channel with a loose zone, a dense zone and a solid body, with a box at each that names the call of Solver that sets it
:width: 100%
:target: ../_images/porous_map.png
```

*The equation inside a porous zone and the calls of `Solver` that set each term.
`Simulation.add_geometry` takes the same quantities in your units.*

Guide with the Guo–Zhao model derived and validated: [docs/scalar-porous-guide.md §5](../scalar-porous-guide.md#5-porous-media).

Two scales:

- **Pore scale**: resolve the solid matrix (e.g. a micro-CT image) as wall
  cells in `geometry`; nothing else is needed.
- **REV scale**: porous *zones* whose cells hold fluid that feels the drag of
  an unresolved matrix (Guo & Zhao 2002, generalized LBM for the
  Brinkman–Forchheimer equation):

  ∂u/∂t + (u·∇)(u/ε) = −∇(εp)/ρ + ν∇²u − εν/K u − εF_ε/√K |u|u + εG

## One call per shape

`add_geometry(shape, porosity=..., permeability=...)` fills a shape with a
porous zone: the cells whose centre is inside it become the zone. Call it
once per shape; every shape has its own porosity and permeability. Two porous
discs in a channel, and a solid cylinder behind them, in SI units:

```python
import lattiflow as lf

sim = lf.Simulation(x=(0, 0.12), y=(0, 0.04), ref_length=0.04, cells=80, ref_velocity=1e-3,
                    viscosity=1e-6, density=1000, periodic=(True, False), collision="trt")
loose = sim.add_geometry(lf.circle((0.03, 0.02), 0.0075), porosity=0.8, permeability=1e-5)   # m^2
dense = sim.add_geometry(lf.circle((0.06, 0.02), 0.0075), porosity=0.4, permeability=5e-7)
cylinder = sim.add_geometry(lf.circle((0.095, 0.02), 0.004))   # no porosity: a solid body
sim.set_body_force(pressure_gradient=(1e-3, 0))                # Pa/m
sim.run(time=100)
u = sim.velocity()[0]                                   # superficial (Darcy) velocity in the zones
print("u in the loose disc %.2e m/s, in the dense disc %.2e m/s" % (u[60, 40], u[120, 40]))
```

It prints 2.21e-05 and 2.42e-06 m/s. Set the boundaries before the zones: a
later `set_boundary` that would paint a face again raises an error. With
`refine=`, a zone must lie inside one level. To change a zone between runs use
`sim.update_porous(loose, porosity=0.8, permeability=K)`. The permeability of a bed of
grains follows from their size: [`porous.ergun`](ready-formulas.md#filters-and-packed-beds-porous).

The same set-up with `Solver`, in lattice units:

```python
import numpy as np
import lattiflow as lf

sim = lf.Solver((240, 80), tau=0.8)
wall = sim.add_boundary("wall")
ids = np.zeros(sim.shape, np.uint8)
ids[:, [0, -1]] = wall
sim.geometry = ids                                      # boundary cells first

loose = sim.add_geometry(lf.circle((60, 40), 15.0), porosity=0.8, permeability=50.0)
dense = sim.add_geometry(lf.circle((120, 40), 15.0), porosity=0.4, permeability=2.0)
cyl = sim.add_geometry(lf.circle((190, 40), 8.0))          # no porosity: a solid body

sim.body_force = (1e-6, 0.0)
sim.run(2000)
u = sim.velocity()                                      # superficial (Darcy) velocity in the zones
print("u in the loose disc %.2e, in the dense disc %.2e" % (u[0, 60, 40], u[0, 120, 40]))
sim.update_porous(dense, porosity=0.4, permeability=1.0)   # change a zone between runs
```

The shape is what a solid body takes: a polygon in 2D (`lattiflow.circle()`
or any (n, 2) array), an STL file, a `lattiflow.Mesh` or `(vertices,
triangles)` in 3D, placed with the same `scale` and `offset`
(`x_lattice = scale * x + offset`). `permeability` is required (K in m² with
`Simulation`, in cells² with `Solver`); `forchheimer` is optional. The call
returns the zone id.

Rules:

- Only fluid cells are taken. Boundary cells and the cells of bodies (ids
  1–127) stay as they are, so a shape may reach into a wall.
- Where two porous shapes overlap, the later call takes the cells.
- A porous shape has no sharp wall: `method="ibm"` or `"interpolated"`
  together with `porosity` raises a `ValueError`.
- Order: `geometry` first (setting it replaces bodies and zones), then porous
  shapes and solid bodies in any order.
- `RefinedSolver.add_geometry(shape, porosity=..., permeability=...)` does
  the same, for a polygon in 2D and a mesh or STL file in 3D: call it before
  `build()`, which marks the cells on every level where its `geometry` gives
  fluid. A shape that moves can be added after `build()` too.

Example with an exact solution:
[examples/porous_channel.py](../../examples/porous_channel.py), flow over and
through a porous bed.

## A porous shape that moves

With `velocity`, `angular_velocity` or `spring` the same call gives a porous
shape that moves like a body, on `Simulation`, `Solver` and `RefinedSolver`, for
example `sim.add_geometry(shape, porosity=0.7, permeability=K, velocity=(U, 0.0))`.
`set_body_motion(id, ...)` changes the motion later. The shape has the calls of
an immersed body: `body_position`, `body_displacement`, `body_velocity`,
`body_history` and `force(id)` (`boundary_force(id)` on `Solver` and
`RefinedSolver`).

- The medium fills the part of each cell that the shape covers, so the force is
  smooth while the shape crosses cells. The drag acts on the velocity of the
  fluid relative to the body.
- `force(id)` is the force of the fluid on the solid matrix: the drag and the
  pressure on the solid part, summed over the shape. It works for a shape or a
  zone at rest too. For a shape that accelerates it holds the reaction to the
  inertia of the fluid in the pores, so the `mass` of `spring=` is the mass of
  the matrix alone.
- `pressure()` gives the pressure of the fluid inside such a shape. Inside a zone
  at rest it gives porosity × pressure.
- On a refined grid the shape lies on one level, under the rules of an immersed
  body: the blocks of that level cover its path, or go with it with
  [adaptive refinement](grid-refinement.md#adaptive-refinement). With fixed boxes
  it can also be added during a run, as on a uniform grid.
- A moving shape must not reach the cells of a porous zone at rest, where two
  drags would act on the fluid: the run stops there.
- Not yet together with a moving porous shape: checkpoints, the adjoint, and the
  features in [this list](combinations.md). Each gives an error.
- A porosity below about 0.3 can make the model unstable at ordinary speeds, for
  zones at rest too ([known issue 43](../known-issues.md)).

**Accuracy.** A shape that moves has an edge one cell wide, on every grid. A zone at rest has a sharp one. Where
fast fluid enters a medium of low porosity, the wide edge gives too small a pressure loss, and a finer grid does not
help ([known issue 64](../known-issues.md)). Force on a disc that moves, against the same disc as a zone at rest in a
stream (the Darcy number is the permeability over the square of the diameter):

| Flow | Porosity | Difference |
|---|---|---|
| Re 100 at Darcy numbers 10⁻² to 10⁻⁴, Re 20 at 10⁻² | 1 and 0.7 | −0.7 to +1.8 % |
| Re 100 at 10⁻³ and 10⁻⁴, Re 20 at 10⁻² | 0.4 | −1.0 to +1.4 % |
| Re 100 at 10⁻² | 0.4 | −6.4 % |
| Re 13 and 26 at 0.08 | 0.4 | −3 to +12 % |
| Re 3, 13 and 26 at 0.2 | 0.25 | +7, +16 and +25 % |
| Re below 0.2, at 0.08 and 0.2 | 0.4 and 0.25 | −2 to −5 % |

For a shape that stays at rest leave `velocity=` out: then it is a zone at rest. Equations and more numbers:
[guide §5.9](../scalar-porous-guide.md#59-a-porous-shape-that-moves).

## Zone ids in the geometry array

`add_porous()` registers a zone without a shape and returns its id; write the
id into the cell ids yourself, like a boundary id. This is the route for
zones given by an array or a formula:

```python
bed = sim.add_porous(porosity=0.4, permeability=2.0)  # K in lattice units (cells²)
ids[(x > 100) & (x < 160)] = bed                       # mark cells like a boundary
sim.geometry = ids
u = sim.velocity()                                    # superficial (Darcy) velocity in the bed
```

Zone ids are 128–255 (boundaries are 1–127); `update_porous()` changes a zone
between runs. The Forchheimer coefficient defaults to Ergun's
F_ε = 1.75/√(150ε³) (`forchheimer=0` for pure Darcy–Brinkman). Porous zones
mix freely with clear fluid, walls, inlets/outlets, scalars and buoyancy (the
body force and buoyancy act as εG inside the zone). On the refined solver the
permeability is given in level-0 units and scaled per level; a zone must lie
inside one level (`build()` reports a zone crossing a level interface).

Accuracy (`tests/test_porous.cpp`): uniform Darcy and Forchheimer flow exact
to 10⁻⁶ on every lattice, precision and device; Brinkman channel within 0.5 %;
clear fluid over a porous layer (velocity and stress continuous at the
interface) within 0.2–0.6 %; a refined porous block matches the regular
solver on the fine grid to 10⁻³. The pressure is continuous at the surface of a
zone, so the pressure drop of a bed across a channel follows Ergun's law: 73.80 Pa
in [this example](../examples/packed_bed.md), exact 73.96 Pa.

Speed: in 3D and double precision, a step takes 2.0 to 2.6 times as long as in a periodic box without a zone
on an RTX 2000 Ada, and 1.2 to 1.9 times on an NVIDIA A100
([what each feature costs](../gpu-guide.md#74-what-each-feature-costs-featurespy)).

Note: with BGK collision the half-way bounce-back wall error inside a thin
Brinkman layer grows with τ (at r = √(ε/K) ≈ 0.9 per cell: 1.5 % at τ = 0.6,
2.6 % at 0.8, 17 % at 1.2; it converges at second order with resolution at
fixed τ). Resolve the Brinkman layer (r Δx ≪ 1) or keep τ small next to walls
in porous zones; on refined grids the fine levels run at larger τ. A
two-relaxation-time collision (`collision="trt"`) reduces this dependence.
