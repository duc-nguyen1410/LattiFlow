# Scalars and buoyancy in brief

Temperature, salinity, concentration, dye.

```python
sim.add_scalar(diffusivity=0.02)               # returns its index (0); D2Q5 in 2D, D3Q7 in 3D
hot   = sim.add_boundary("wall", scalar=1.0)    # wall held at C = 1 (e.g. heated)
inlet = sim.add_boundary("velocity", velocity=(0.05, 0), scalar=0.5)  # inflow at C = 0.5
out   = sim.add_boundary("pressure_extrapolated")  # scalar leaves with the flow
wall  = sim.add_boundary("wall")                 # insulated: no flux
sim.set_scalar(c0)                               # optional: number or array of shape sim.shape
sim.run(1000)
c = sim.scalar()                                 # NumPy, shape sim.shape
```

This is the interface in lattice units. With `Simulation` the coefficients are in your
own units and the scalars have names: `add_scalar(kappa, name="T")`, then `sim["T"]`
([physical units](../units-guide.md), [equations and their terms](equations.md)).

Guide with derivations, validations and pitfalls: [docs/scalar-porous-guide.md](../scalar-porous-guide.md).

```{image} ../pictures/scalar_coupling.png
:alt: A cell of the flow with nine populations and a cell of a scalar with five. An arrow from the flow to the scalar: the mass flux of the flow carries the scalar. An arrow back: buoyancy pushes the flow. Below, the diffusivity from the relaxation time, seven populations in 3D, and up to four scalars
:width: 100%
:target: ../_images/scalar_coupling.png
```

*What `add_scalar` adds to every cell. Click the picture to enlarge it.*

Each scalar solves ∂C/∂t + ∇·(C u) = D ∇²C, carried by the flow. Per
boundary, `scalar_bc` selects `"value"` (Dirichlet, anti-bounce-back),
`"zero_flux"` (bounce-back) or `"outflow"` (zero gradient); `"auto"` (default)
picks zero-flux for walls (value if you pass `scalar=`), value for inlets and
outflow for outlets. With several scalars (up to 4) give one entry per scalar:
`add_boundary("wall", scalar=[1.0, None])` holds scalar 0 at 1 and leaves
scalar 1 insulated; `sim.scalar(1)`, `sim.set_scalar(c, 1)` address scalar 1.
In C++: `Solver::add_scalar()`, `Boundary::scalar_bc[s]` / `scalar_value[s]`.
VTK output includes the scalars automatically (`scalar`, or `scalar0`,
`scalar1`, … when there are several).

## A shape that is warm or gives heat

A shape of `add_geometry` can hold a scalar at a value, like a wall. A warm rod in a cold stream:

```python
import lattiflow as lf
import numpy as np

Re, Pr = 20.0, 0.7               # Reynolds number, Prandtl number of air
kappa = 1 / (Re * Pr)            # diffusivity of heat

sim = lf.Simulation(x=(-5, 15), y=(-5, 5), ref_length=1.0, cells=16,
                    ref_velocity=1.0, viscosity=1 / Re, density=1.0,
                    periodic=(False, True))
sim.add_scalar(kappa, name="T")
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0), scalar={"T": 0.0})
sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)

rod = sim.add_geometry(lf.circle(centre=(0, 0), radius=0.5),
                       scalar={"T": 1.0})                # the warm rod

sim.set_velocity((1.0, 0.0))
sim.run(time=60.0)
heat = sim.scalar_flux(rod, "T")                         # per unit time
print(f"heat {heat:.3f}, Nusselt number {heat / (np.pi * kappa):.2f}")
```

It prints `heat 0.590, Nusselt number 2.63`; with `cells=32` the Nusselt number is 2.58. In a stream much wider than this box
it is 2.46: see the example [warm cylinder in a cool stream](../examples/heated_cylinder.md).

To give the heat in place of the temperature, change the call for the rod:

```python
rod = sim.add_geometry(lf.circle(centre=(0, 0), radius=0.5),
                       scalar={"T": 0.188}, scalar_bc="flux")
```

`scalar` is then the flux through the surface into the fluid, in the unit of the scalar times m/s. For a heat flux in
W/m², divide by the density and the heat capacity of the fluid.

```{image} ../pictures/scalars_warm.png
:alt: Two pictures of the temperature around a round rod in a stream from the left. Left, the rod has one temperature and a warm wake. Right, the same heat leaves every part of the rod evenly, and the air at its back is almost three times as warm as at its front
:width: 100%
```

*The same heat in both runs. Left: the rod is at 1 everywhere. Right: the flux is the same everywhere, and the back gets
warmer than the front.*

- **Which shapes**: solid ones at rest. Not shapes that move, porous ones and `method="ibm"`; a flux needs
  `method="auto"`, the default. A scalar that you do not name does not pass the surface.
- **`scalar_flux`** takes the id of a shape or of a wall, also of [flat ice](ice.md#flat-ice-that-melts-slowly). It is the mean
  over the last steps, because the flux of a single step can jump. In 2D it is per metre of depth.
- **Accuracy.** For the scalars the surface follows the faces of the cells. Between a warm and a cold circle the
  temperature was off by up to 1.4 % of their difference with 7 cells per inner radius and by 0.8 % with 15; the heat was
  right to 0.7 %. The heat of a given flux was up to 3 % too large for circles with 7 to 10 cells per radius, and up to 1.2 %
  from 12 cells on; `scalar_flux` tells the amount that really leaves.

## Finite volumes for a sharp scalar

By default a scalar has populations of its own, like the flow. Keep this default as long as the grid resolves the
scalar: it costs less and works with more features. Finite volumes, fluxes between neighbouring cells, are for a scalar
that the flow carries much faster than it diffuses, such as salt or dye:

```python
sim.add_scalar(1e-4, scheme="weno5", bounds=(0, 1))
```

Take them when the cell Péclet number, speed × cell size / diffusivity, is above about 20. `"weno5"` is the more
accurate scheme, and `"fv"` never leaves the bounds of the start and the walls
([measurements](../scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes)). What works with each kind of scalar:

| Feature | `scheme="lattice"`, the default | `scheme="fv"`, `"weno5"` |
|---|---|---|
| Given values and fluxes at walls, sources, reactions, sponge layers, buoyancy, eddy diffusivity | yes | yes |
| Shapes at rest, averages, refined and adaptive grids | yes | yes |
| A source written with [`lf.formula`](own-terms.md#force-and-source-with-or-without-lf-formula) | yes | no; the same function without `lf.formula` works |
| Diffusivity in lattice units | no fixed limit | at most 1/8 in 2D and 1/12 in 3D, halved with each level of refinement |
| [Checkpoint](checkpoint.md) | yes | on a refined grid only |
| [`lattiflow.ecs`](../ecs-guide.md) | yes | on a uniform grid only |
| Bodies that move, `method="ibm"` | yes | no |
| [Porous](porous-media.md) zones and shapes | yes | no |
| Viscosity per cell, `set_viscosity` | yes | no |
| Optimization with the [adjoint](../adjoint-guide.md) | yes | no |

A call that does not work with such a scalar stops with an error that says so. All pairs of features:
[what works together](combinations.md). The [interface of two fluids](two-phase.md#finite-volumes-for-the-interface)
can move by finite volumes too.

## Finer cells for the salt alone

Salt spreads about 100 times more slowly than heat in water, so its layers are about 10 times thinner. A grid that
resolves the flow and the heat can still blur the salt. With `finer=4` this one scalar gets cells that are 4 times
smaller in each direction. Everything else keeps its cells:

```{image} ../pictures/finer_scalar.png
:alt: Three panels. The heat changes over many cells of the flow and the salt within one, because salt spreads 100 times more slowly. One cell of the flow holds four cells of the salt, and the mass through a side of the cell is shared out to the small sides. The flow and the heat get the mean of the four small cells
:width: 100%
:target: ../_images/finer_scalar.png
```

*Small cells for one scalar, drawn for `finer=2`. Click the picture to enlarge it.*

In this script warm, salty water lies above cold, fresh water. The salty water sinks in fingers:

```python
import lattiflow as lf
import numpy as np

Ra, Pr, Le = 1e6, 7.0, 100.0     # Rayleigh, Prandtl and Lewis number
nu = (Pr / Ra)**0.5              # viscosity
kappa = (Ra * Pr)**-0.5          # diffusivity of heat, 100 times that of salt

sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=64, ref_velocity=0.5,
                    viscosity=nu, density=1.0, periodic=(True, False))
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall")
sim.add_scalar(kappa, name="T", buoyancy=(0.0, 1.0))     # warm water rises
sim.add_scalar(kappa / Le, name="S", buoyancy=(0.0, -0.8),
               scheme="weno5", finer=4)                  # salty water sinks

def layers(x, y):                # 1 in the upper half, 0 in the lower one
    return 0.5 + 0.5 * np.tanh(50 * (y - 0.5 - 0.01 * np.cos(8 * np.pi * x)))

sim.set_scalar(layers, "T")
sim.set_scalar(layers, "S")
sim.run(time=12.0)

S = sim.scalar("S", finer=True)                          # 256 x 256 values
x, y = sim.coordinates(finer=4)
sunk = S[:, y < 0.5].sum() / S.sum()
print(f"{100 * sunk:.1f} % of the salt is in the lower half")
```

It prints `38.9 % of the salt is in the lower half`. With 256 cells for everything it is 39.6 %, and with 64 cells for
everything 36.2 %:

```{image} ../pictures/scalars_finer.png
:alt: Three pictures of the salinity, with fingers of salty water that sink from the upper half. With 64 cells for everything the edges of the fingers are blurred. With the salt on cells 4 times finer they are as sharp as with 256 cells for everything
:width: 100%
```

*The salinity at time 12, salty water in yellow. The cells of the flow are the same in the first two pictures.*

| Cells across the box | Salt in the lower half | Run time |
|---|---|---|
| 64 for everything | 36.2 % | 0.8 s |
| 64, the salt 2 times finer | 38.2 % | 0.8 s |
| 64, the salt 4 times finer | 38.9 % | 1.4 s |
| 128 for everything | 38.7 % | 1.6 s |
| 256 for everything | 39.6 % | 8.3 s |

*Double precision on an NVIDIA RTX 2000 Ada.*

- **Use it** when the grid resolves the flow and the heat, and only the salt is too thin for it. A flow that the grid does
  not resolve stays wrong.
- **The flow, the heat and reactions** see the mean over the small cells. `sim["S"]` and output files give this mean too.
- **It needs** `scheme="weno5"` without `bounds` and `turbulent_prandtl`, and sides that are walls, free-slip or periodic.
  `finer` is 2 or 4, the same for all scalars that have it.
- **On a [refined grid](grid-refinement.md)** the salt is that many times finer than the flow on every level, with fixed
  boxes and with [adaptive refinement](grid-refinement.md#small-cells-where-a-scalar-changes-quickly). Ice of a
  region does not work with it there, [flat ice](ice.md#flat-ice-that-melts-slowly) does.
- **Blocks that follow the salt** are the other way to small cells. They were slower in both cases that we measured
  ([run times](grid-refinement.md#which-way-is-faster)), but they work with inlets and outlets too.
- **Not with** inlets, outlets and `lattiflow.ecs`. A [checkpoint](checkpoint.md) works on a refined grid only.
- **Memory in 3D**: a run with heat and salt needs 1.7 times as much with `finer=2`, and 7 times as much with `finer=4`.
  `print(lf.check(sim))` tells the amount for your run.

It works with [ice in salt water](ice.md#ice-in-salt-water) and with
[shapes that are warm or give off heat or salt](#a-shape-that-is-warm-or-gives-heat) too. The method, with more measurements:
[a scalar on finer cells than the flow](../algorithms/fine_scalar.md).

## Source terms and sponge layers

```python
sim.set_scalar_source(0, rate=1e-5)                    # dC/dt = ... + 1e-5 (per time step)
sim.set_scalar_source(0, velocity=(0, -gamma))         # ... - gamma * v: a background gradient gamma in y
sim.set_scalar_source(0, field=q)                      # ... + q(x), array of shape sim.shape

rate = lf.sponge_ramp(sim.shape, {"x+": 60, "y-": 30, "y+": 30}, rate=0.02)
sim.set_sponge(rate, velocity=(U, 0), scalars=[0.0])   # relax u to (U, 0) and scalar 0 to 0 in the layers
```

`set_scalar_source` adds Q = rate + velocity·ρu + field to the equation of one
scalar, second order in time. `set_sponge` adds −σ ρ (u − u_target) to the
momentum equation and −σ (C − C_target) to the scalars, where σ is the `rate`
array (0 ≤ σ < 2, per time step; zero outside the layers). So the `rate` of a source is an amount added per
time step, and the `rate` of a sponge is how fast a difference to the target disappears. The targets may be
constants or per-cell profiles. Both work on the uniform `Solver` (also with
MPI) and on refined grids; both are set by the script again after `load_checkpoint`. Equations, the
perturbation form for stratified flow, the limit on the rate and validation:
[source and sponge guide](../source-sponge-guide.md).

## Reactions

A source that depends on the scalars themselves is a reaction. With `Simulation`:

```python
sim.add_scalar(1e-3, name="c")
sim.set_reaction("c", lambda c: 2.0 * c * (1 - c))      # growth up to 1
```

How to write and check it: [write your own terms](own-terms.md). Common laws are
[ready to use](ready-formulas.md). Lattice and finite-volume scalars can react, but all scalars
of one reaction are of one kind.

## Give a large constant part as the reference

A temperature of 300 K with differences of 1 K has a large constant part. Give it to
`add_scalar`:

```python
sim.add_scalar(kappa, name="T", reference=300.0)
```

The flow then carries only the difference to it. The values that you set and read stay the
full ones, in kelvin. Without the reference, small changes of the density act on the whole
300 K, and the result is wrong ([known issue 49](../known-issues.md)).
[`lattiflow.check`](preflight.md) warns when it is missing. With buoyancy, `reference` is also
the value at which the fluid feels no force.

## Eddy diffusivity (large-eddy simulation)

```python
sim = lf.Solver((256, 256, 128), tau=0.501, smagorinsky=0.16)   # the flow has nu + nu_t
sim.add_scalar(1e-3, turbulent_prandtl=1.0)                     # the scalar has 1e-3 + nu_t / 1.0
```

`smagorinsky` adds an eddy viscosity ν_t to the flow. A scalar gets an eddy diffusivity ν_t / Pr_t only with
the argument `turbulent_prandtl`, the turbulent Prandtl number Pr_t (for salt: the turbulent Schmidt number).
Without it the scalar keeps D alone. It works for lattice and finite-volume scalars, on regular and refined
grids, and `Simulation.add_scalar` takes the same argument. Which value to take, checks and limits:
[guide §2.9](../scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model).

## Buoyancy: natural and double-diffusive convection

```python
sim.gravity = (0, -1e-4)
T = sim.add_scalar(kappa_T, expansion=1.0, reference=0.5)    # warm fluid rises
S = sim.add_scalar(kappa_S, expansion=-0.5, reference=0.0)   # salty fluid sinks
```

Scalars with a non-zero `expansion` push on the flow through the Boussinesq
force **F** = −**g** Σₛ βₛ (Cₛ − Cₛ,ref), i.e. a density
ρ₀(1 − Σ βₛ (Cₛ − Cₛ,ref)) in the gravity term only (β > 0 for temperature,
β < 0 for salinity). In lattice units the Rayleigh number is
Ra = g β ΔC H³ / (ν D). Keep the free-fall velocity √(g β ΔC H) at or below
about 0.1. In C++: `set_gravity(gx, gy, gz)` and
`set_buoyancy(s, expansion, reference)`.

A density that is no straight line, such as that of water near 4 °C, enters as a formula in the force:
`ocean.buoyancy` for seawater and fresh water ([ready formulas](ready-formulas.md#the-sea-surface-ocean)), or
[a function of your own](own-terms.md#a-buoyancy-water-that-is-heaviest-at-4-c).

![Rayleigh–Bénard convection and salt fingers](../convection.png)

*`examples/rayleigh_benard.py` and `examples/salt_fingers.py`: top, a layer heated from below at Ra = 10⁵; bottom,
warm salty water over cold fresh water. The bottom layer is stably stratified
overall (density ratio 2), yet it convects in fingers because heat diffuses
4× faster than salt. Each picture is from a run with 512 × 128 cells
(`--cells 128`) of 150 000 steps, 9–13 s on the GPU in single precision, made
with an earlier version of the scripts; the scripts now take the Rayleigh,
Prandtl and Lewis numbers and the density ratio and print the Nusselt and
Sherwood numbers ([examples](../examples/index.md)).*

Notes:
- The force uses each scalar's value from the end of the previous scalar
  step (one-step lag, the usual explicit coupling).
- The relaxation time is τ_c = D / c_s² + ½ (c_s² = 1/3 on D2Q5, 1/4 on D3Q7).
  Very small D (τ_c near ½) with sharp fronts gives small over/undershoots;
  in the cylinder example (Péclet 120) the dye stays within −0.02…1.03.
- The scalar is advected with the mass flux ρu, so a uniform scalar stays
  exactly uniform even though the LBM flow is weakly compressible (advecting
  with u let C drift with the density, by about 1 % along a test channel).
- Like the flow, the scalar populations are stored as they are (not shifted,
  also with a `reference`), so single precision loses accuracy when the scalar
  varies little around a large mean; use double precision there.
- The outflow condition is first order: where the flow profile at the outlet
  is not uniform it leaves a thin layer (~10 cells, ≲ 1.5 %) next to the outlet.
