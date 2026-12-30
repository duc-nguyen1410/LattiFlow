# Dye and grains

Put particles into the flow and see where it takes them. **Dye** has no weight and goes with the flow: ink, smoke,
plankton that drifts. **Grains** are small spheres with a weight: sand and silt sink, light beads rise. Both take one
call, `add_particles`.

```{image} ../pictures/particles.png
:alt: Three panels. A point of dye between four cell centres takes their velocity, weighted by the distance, and goes with it. On a grain act the drag of the water, its weight less that of the water in its place, and the push of water that speeds up. At the edges: through a periodic side both go on, along a wall dye slides and a grain stays, behind an outlet both have left
:width: 100%
:target: ../_images/particles.png
```

*How a particle moves, and what happens at the edges. Click the picture to enlarge it.*

The flow does not feel the particles, and they do not feel each other.

## Dye: a line that winds up

A box of fluid whose lid moves to the right. When the flow is steady, a straight line of dye goes in:

```python
import lattiflow as lf
import numpy as np

sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=64, ref_velocity=1.0,
                    viscosity=0.01, density=1.0, periodic=(False, False))
for side in ("x-", "x+", "y-"):
    sim.set_boundary(side, "wall")
sim.set_boundary("y+", "wall", velocity=(1.0, 0.0))  # the lid moves
sim.run(time=20.0)                              # until the flow is steady

y = np.linspace(0.02, 0.98, 5000)               # a line of dye, 5000 points
start = np.stack([np.full(5000, 0.5), y], axis=1)

dye = sim.add_particles(start)                  # your dye

sim.run(time=10.0)
x = dye.positions()                             # shape (5000, 2)

def length(x):
    return np.hypot(*np.diff(x, axis=0).T).sum()

print(f"the line was {length(start):.2f} long and is now {length(x):.2f} long")
```

It prints `the line was 0.96 long and is now 8.51 long`.

```{image} ../pictures/particles_dye.png
:alt: The line of dye at four times. It is straight at the start, bends around the centre of the vortex and has wound up into a spiral at time 10
:width: 100%
```

*The line at four times. The flow no longer changes, but the dye still does.*

- **The start** is an array with one row per particle, `(n, 2)` or in 3D `(n, 3)`, in the units of your script.
- **Call it when you like**, once or several times, after the walls and shapes are set. Each call returns its own
  particles. A start point in a wall, in a body or outside the domain is an error.
- **`positions()`** has the rows in the order of the start.

## Grains: sand that sinks

A diameter and a density make grains of the particles. They need the density of the fluid, which goes to `Simulation`,
and the gravity:

```python
import lattiflow as lf

nu, g = 1e-6, 9.81               # viscosity of water (m2/s), gravity (m/s2)
d, rho = 1e-4, 2650.0            # a grain of sand: diameter (m), density (kg/m3)

sim = lf.Simulation((0.01, 0.05), ref_length=0.01, cells=20, ref_velocity=0.01,
                    viscosity=nu, density=1000.0, periodic=(True, False))
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall")
sim.set_gravity((0, -g))

sand = sim.add_particles([(0.005, 0.045)], diameter=d, density=rho)

sim.run(time=2.0)
speed = (0.045 - sand.positions()[0, 1]) / sim.time
stokes = (rho / 1000.0 - 1) * g * d**2 / (18 * nu)
print(f"it sinks at {1000 * speed:.2f} mm/s, "
      f"by the formula of Stokes at {1000 * stokes:.2f}")
```

It prints `it sinks at 7.96 mm/s, by the formula of Stokes at 8.99`.

The formula of Stokes holds for very small grains only. The solver corrects the drag with the law of Schiller and
Naumann, which holds up to a Reynolds number of the grain of 800:

```{image} ../pictures/particles_sand.png
:alt: The speed at which quartz grains sink in still water against their diameter, from 0.02 to 0.25 millimetres. The dots of the runs lie on the curve with the corrected drag, which falls below the formula of Stokes for grains above about 0.1 millimetres
:width: 100%
```

*Quartz in still water, from runs of this script with other diameters. The dots lie on the law to 0.6 %.*

A grain with a density below that of the fluid rises.

## At walls, sides and outlets

| Place | Dye | Grains |
|---|---|---|
| periodic side | goes through; `positions()` goes on counting, so `positions() - start` is the way it has gone | the same |
| wall, body at rest | does not enter it and moves along it | stays where it touches, for good, also under a ceiling |
| inlet, outlet | has left the flow and stays just outside | the same; at an inlet it stays on the face |
| body that moves or falls | is no wall for it: a few points may get into the body | the same |

## Save them and look at them

In the files of a [run](running.md), next to the fields:

```python
from lattiflow import runner

run = runner.Runner(sim, stop_time=sim.time + 5.0)
run.add_output(runner.NpzSeries("dye", {"dye": lambda s: dye.positions()}),
               runner.EveryTime(1.0))
run.run()
```

For ParaView, `dye.write_vtk("dye.vtp")` writes the points of this moment. A [checkpoint](checkpoint.md) holds the
particles too: add the same ones before `load_checkpoint`.

## Range and limits

The numbers are right as long as a grain is small and slow. `run` warns when one of these is passed:

| | Limit |
|---|---|
| Diameter | half a cell |
| Reynolds number of a grain, from its speed through the fluid | 800 |
| Way in one time step | one cell |

- **The time step** needs no care: a grain may take a thousandth of a step to reach its speed.
- **Left out**: lift, the slower fall close to a wall, the change of the density of the fluid with temperature or salt,
  and the history of the motion. The last one makes grains of about the density of the fluid slower to reach their
  speed.
- **Refined grids** work, also with blocks that follow the flow.
- **Not in one run** with porous zones, the adjoint and `lattiflow.ecs`. Grains also not with two fluids,
  `set_viscosity`, `set_rotation` and the argument `buoyancy=` of a scalar; give the scalar `expansion=` in its place.
  All pairs: [what works together](combinations.md).

**Cost.** On a workstation GPU a thousand particles take 3 to 4 % of the time of a step with a million cells (2D). A
hundred thousand take a little more than the step itself.

## See also

- Examples: [dye in convection rolls](../examples/dye_in_convection.md),
  [sand and silt in convection rolls](../examples/settling_grains.md), which checks the grains against a known result.
- [Particles in the flow](../algorithms/particles.md): the equation of a grain, term by term, and the scheme.
- API: {py:meth}`add_particles <lattiflow.units.Simulation.add_particles>`,
  {py:class}`Particles <lattiflow.particles.Particles>`.
