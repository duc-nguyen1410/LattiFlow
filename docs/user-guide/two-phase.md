# Two-phase flow in brief

```{image} two_phase_map.png
:alt: The phase-field equation, the momentum equation and a drop between two walls, with a box at each term that names the call of Solver that sets it
:width: 100%
:target: ../_images/two_phase_map.png
```

*The two equations and the calls of `Solver` that set each term. `add_phase_field`
is one call that takes all its parameters together. `Simulation` has the same calls
in your own units.*

Two immiscible fluids, light and heavy: a
conservative phase field φ (0 light, 1 heavy) tracks the interface
(conservative Allen–Cahn equation) and a velocity-based hydrodynamic
equation holds density ratios up to 1000 (Fakhari et al. 2017;
[docs/methods.md §18](../methods.md#18-two-phase-flow-conservative-phase-field)).
Tutorial with derivations and runnable checks: [docs/multiphase-guide.md](../multiphase-guide.md).
Density and viscosity follow φ, surface tension acts through the chemical
potential, and gravity acts as ρ(φ)g.

## In your own units

A drop of oil, 5 mm across, that rises in water:

```python
import numpy as np
import lattiflow as lf

sim = lf.Simulation(size=(0.02, 0.04), ref_length=5e-3, cells=40, ref_velocity=0.1,   # m, m/s
                    viscosity=1e-5, periodic=(True, False), collision="trt")
sim.add_phase_field(density=(900, 1000),                # kg/m^3: the light fluid, the heavy one
                    viscosity=(5e-5, 1e-5),             # m^2/s
                    surface_tension=0.03)               # N/m
sim.set_gravity((0, -9.81))
sim.set_phase(distance=lambda x, y: np.hypot(x - 0.01, y - 0.01) - 2.5e-3)   # < 0 in the light fluid
sim.run(time=0.2)
oil = 1 - sim.phase()
x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
print(f"after {sim.time:.2f} s the drop is at a height of {(oil * y).sum() / oil.sum():.4f} m")
```

It prints 0.0148 m; the drop started at 0.01 m. `set_phase` takes the distance to the
interface, or `phi=` itself, and starts the fluids at rest with the pressure
that gravity and surface tension give them. Set the boundaries first, then the
two fluids, gravity and `set_phase`. `add_phase_field` warns when the time
step is too long for the surface tension or a viscosity too small for the
density ratio.

## The contact angle at a wall

Water spreads on clean glass and draws together on wax. The angle at which the interface meets a wall depends on
the two fluids and on the material of the wall, so it is an input of the wall. It is given in degrees and
measured in the heavy fluid.

```{image} ../pictures/contact_angle.png
:alt: Three drops of the heavy fluid on a wall. With a contact angle of 60 degrees the drop spreads, with 90 degrees it is half a disc, with 120 degrees it draws together
:width: 100%
:target: ../_images/contact_angle.png
```

*The same amount of fluid at rest on three walls. Click the picture to enlarge it.*

```python
import numpy as np
import lattiflow as lf

# half a disc of water in oil, with a radius of 0.1 mm
R = 1e-4
sim = lf.Simulation(x=(-3 * R, 3 * R), y=(0, 2 * R), ref_length=R, cells=16,
                    ref_velocity=0.55, viscosity=1e-5, lattice_velocity=0.04,
                    periodic=(True, False))
# degrees, measured in the heavy fluid; the default is 90
sim.set_boundary("y-", "wall", contact_angle=60)
sim.set_boundary("y+", "wall")
sim.add_phase_field(density=(900, 1000), viscosity=(1e-5, 1e-6),
                    surface_tension=0.03)
# distance= is above 0 in the heavy fluid
sim.set_phase(distance=lambda x, y: R - np.hypot(x, y))
sim.run(time=0.004)

water = sim.phase() > 0.5
wide, high = water.any(axis=1).sum() / 16, water.any(axis=0).sum() / 16
print(f"{wide:.2f} R wide and {high:.2f} R high")
```

It prints `2.75 R wide and 0.81 R high`. A part of a circle with the same area and an angle of 60° is
2.77 R wide and 0.80 R high.

- **Which angles.** From 45° to 150° a drop at rest in 2D has the angle within 1°, and 30° becomes 28.6°. Outside 30° to
  150° a drop does not keep its angle, and `lattiflow.check` warns. In 3D a drop of 150° needs more cells, because it
  stands on a small circle: with a radius of 14 cells it has 155°, with 20 cells 152°.
- **Which walls.** Every wall has its own angle, and 90° if you give none. `add_boundary` takes it too, and so does
  `add_geometry(..., method="staircase")` for a solid body.
- **During a run.** `sim.update_boundary(plate, contact_angle=120)` changes it. `plate` is the number that
  `set_boundary` returned.
- **Which grids.** Regular and refined grids, in 2D and in 3D.
- **One angle, also in motion.** On many real surfaces the edge of a drop stands steeper while it moves forward than
  while it draws back. Here both have the same angle.

The example [a drop on a wall](../examples/drop_on_a_wall.md) measures the angle of three drops at rest. The rule at
the wall is in the [multiphase guide](../multiphase-guide.md#26-walls-the-contact-angle).

## Small cells only around the interface

The interface needs small cells, the fluid away from it mostly does not. With adaptive
refinement the grid follows the interface, in 2D and in 3D: give `refine=[]` to `Simulation` and call
`sim.set_adaptive_refinement()`. For the drop above:

```python
sim = lf.Simulation(size=(0.02, 0.04), ref_length=5e-3, cells=12, ref_velocity=0.1,
                    viscosity=1e-5, periodic=(True, False), collision="trt", refine=[])
sim.add_phase_field(density=(900, 1000), viscosity=(5e-5, 1e-5), surface_tension=0.03)
sim.set_gravity((0, -9.81))
sim.set_adaptive_refinement(max_level=2)                # interface: 4 * 12 cells per diameter
sim.set_phase(distance=lambda x, y: np.hypot(x - 0.01, y - 0.01) - 2.5e-3)
```

The results are those of a uniform grid with 48 cells per diameter. How many cell updates it
saves, what works with it and the rules are in the
[grid refinement guide](grid-refinement.md#two-fluids-small-cells-around-the-interface).

## Finite volumes for the interface

The flow is always solved by lattice Boltzmann. The interface can move in two ways, and the first call of
`add_phase_field` chooses one:

```python
sim.add_phase_field(density=(900, 1000), viscosity=(5e-5, 1e-5), surface_tension=0.03,
                    scheme="weno5")
```

| | `scheme="lattice"`, the default | `scheme="weno5"` |
|---|---|---|
| What moves the interface | populations of its own, like those of the flow | finite volumes: fluxes between neighbouring cells |
| Numbers stored per cell | 41 in 2D, 81 in 3D | 26 in 2D, 47 in 3D |
| Speed on a GPU, single precision | 1 | 1.3 |
| Speed on a GPU, double precision | 1 | 0.6 in 2D, 0.7 in 3D |
| Speed on a CPU | 1 | about 0.5 |
| Change of the amount of each fluid, single precision | 2 · 10⁻⁴ | 2 · 10⁻⁶ |

*Speed: the same cells everywhere, 1024² and 128³ of them, on an NVIDIA RTX 2000 Ada. Amount: a drop at rest on 128²
cells after 20 000 steps; in double precision both schemes keep it to 2 · 10⁻¹² or better.*

Both solve the same equation. In the [rising bubble](../examples/rising_bubble.md#the-interface-by-finite-volumes) the
numbers of the benchmark differ by at most 0.0007 between them. So take `"weno5"` when the memory is short, or for a
run in single precision on a GPU. On an adaptive grid it runs at 0.7 times the speed in both precisions.

It works with everything else on this page. The mobility must stay below 0.375 cells² per time step, with
`lattice="D3Q27"` below 0.346 (the default is 0.02), and the grid needs at least 3 cells along each axis.

## In lattice units

A heavy drop at rest with `Solver`. The uniform body force `sim.body_force`
comes on top of gravity (`sim.gravity`), e.g. −ρ_heavy·g to take out the weight
of the surrounding fluid.

```python
import numpy as np
import lattiflow as lf

sim = lf.Solver((128, 128), device="cpu", precision="double")
sim.add_phase_field(rho_light=1.0, rho_heavy=1000.0, nu_light=0.1, nu_heavy=0.1,
                    sigma=1e-3, width=4.0, mobility=0.02)
x, y = np.indices(sim.shape) + 0.5 - 64
sim.set_phase(0.5 - 0.5 * np.tanh(2 * (np.hypot(x, y) - 20) / 4.0))  # heavy droplet, R = 20
sim.run(5000)
p = sim.pressure()
print(p[64, 64] - p[2, 2], "vs sigma / R =", 1e-3 / 20)   # 5.02e-05 vs 5e-05
```

With gravity, `Solver` needs a start pressure that balances the weight of the
two fluids, `set_phase(phi, pressure=...)`, or the run starts with sound waves.
For layers this is the hydrostatic pressure. Beside a bubble or a drop the
columns of cells have different weights, and the pressure of each column alone
is no balance: with a light bubble the rise velocity comes out wrong. `Simulation.set_phase`
computes a balanced pressure by itself.

## Results, parameters and limits

`phase()`, `pressure()`, `density()` (ρ(φ)) and `velocity()` return the
fields. Four examples: the
[rising bubble](../examples/rising_bubble.md) of Hysing et al. (2009) at
density ratios of 10 and 1000, [a drop on a wall](../examples/drop_on_a_wall.md), the
[Rayleigh–Taylor instability](../examples/rayleigh_taylor.md) and a
[dam break](../examples/dam_break.md), compared with measurements.

Parameters, in cells and time steps: interface width W = 4–5, mobility
0.01–0.05, both kinematic viscosities ≥ 0.005 and interface velocities well
below 0.1. `Simulation` takes the width in m (default 4 cells) and the
mobility in m²/s (default 0.02 cells² per step). For density ratios above 10
use `collision="trt"`: BGK was unstable at ratios of 100 and 1000 with a drop at rest at kinematic
viscosities of 0.01 and less, and at 1000 with a moving drop at 0.015,
while TRT and MRT ran at both ratios down to 0.003, the smallest tried. Walls work, at rest or
moving; pressure boundaries, porous zones, scalars,
IBM or interpolated bodies, LES and probes are not
supported with a phase field yet (the solver says so). The flow populations
use `collision=` (BGK, TRT, MRT; not HRR); the populations of φ use BGK.

```{image} ../pictures/phase_interface.png
:alt: Left, a heavy drop on a grid of cells with a blurred edge. Right, the phase field along a cut through the edge: it rises from 0 in the light fluid to 1 in the heavy fluid, and from 0.12 to 0.88 over the width W of 4 cells
:width: 100%
:target: ../_images/phase_interface.png
```

*What the interface width W means: φ goes from 0.12 to 0.88 over W cells. Click the picture to enlarge it.*

## Accuracy

The scripts are in `docs/multiphase/`, the tests in
`python/tests/test_multiphase.py`.

- Laplace law, static droplet (W = 4), density ratios 1 to 1000: pressure jump at most
  1.4 % too high at R = 12 and 0.3 % at R = 32;
  spurious currents 2·10⁻⁶ (ratio 1) to 10⁻⁸ (ratio 1000) for σ = 10⁻³;
  ∫φ conserved to 10⁻¹².
- Contact angle of drops at rest in 2D, as large as half a disc of 24 cells in radius: within 1° from 45° to 150° at a
  density ratio of 1, and from 60° to 150° at 1000. 30° comes out as 28.6°. Liquid that the walls draw into a gap 20 cells
  wide is pulled with the force of theory within 1 %.
- Oscillating drop, R = 32, against the exact linear theory with viscosity: period 2.5 to 4 %
  too long at density ratio 1, 1.4 % at 10 and 0.4 % at 100.
- Layered Poiseuille, viscosity ratio 10: 0.1 % from the diffuse-interface
  solution, 4–8 % from the sharp-interface one (the interface is W cells thick).
- Rayleigh–Taylor, At = 0.5: growth rate within 0.4 % of linear theory for an interface of
  4 cells, late bubble speed within 3 % of Goncharov's potential-flow value at Re = 256.
- Rising bubble of Hysing et al. (2009), 256 cells across the bubble
  ([details](../examples/rising_bubble.md)). Case 1, ratio 10: peak rise
  velocity 0.2405 against 0.2419, height at t = 3 1.0788 against 1.081.
  Case 2, ratio 1000: first peak 0.2496 against 0.2502 to 0.2524, second peak
  0.2301 against 0.2393 to 0.2440, height at t = 3 1.1237 against 1.125 to
  1.138.
