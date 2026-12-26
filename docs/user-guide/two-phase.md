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

## Small cells only around the interface

The interface needs small cells, the fluid away from it mostly does not. In 2D adaptive
refinement lets the grid follow the interface: give `refine=[]` to `Simulation` and call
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
fields. Two examples: the
[Rayleigh–Taylor instability](../examples/rayleigh_taylor.md) and the
[rising bubble](../examples/rising_bubble.md) of Hysing et al. (2009) at
density ratios of 10 and 1000.

Parameters, in cells and time steps: interface width W = 4–5, mobility
0.01–0.05, both kinematic viscosities ≥ 0.005 and interface velocities well
below 0.1. `Simulation` takes the width in m (default 4 cells) and the
mobility in m²/s (default 0.02 cells² per step). For density ratios above 10
use `collision="trt"`: BGK was unstable at ratios of 100 and 1000 with a drop at rest at kinematic
viscosities of 0.01 and less, and at 1000 with a moving drop at 0.015,
while TRT and MRT ran at both ratios down to 0.003, the smallest tried. Walls (also
moving) give a 90° contact angle; pressure boundaries, porous zones, scalars,
IBM or interpolated bodies, LES and probes are not
supported with a phase field yet (the solver says so). The flow populations
use `collision=` (BGK, TRT, MRT; not HRR); φ uses BGK.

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
