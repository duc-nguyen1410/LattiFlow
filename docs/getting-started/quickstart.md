# Quick start

## A first simulation in Python

Water at 1 cm/s past a cylinder of 1 cm diameter in a channel 20 cm long and
5 cm high (Reynolds number 100). Sizes, velocities and results are in SI
units:

```python
import lattiflow

sim = lattiflow.Simulation(
    size=(0.2, 0.05),         # channel: length and height (m)
    length=0.01, cells=20,    # 20 cells across the cylinder diameter (m)
    velocity=0.01,            # reference velocity (m/s)
    viscosity=1e-6,           # kinematic viscosity of water (m^2/s)
    density=1000.0,           # density (kg/m^3)
    periodic=(False, False))  # no periodic axis: the y faces are walls
sim.set_boundary("x-", "velocity", velocity=(0.01, 0.0))   # inlet (m/s)
sim.set_boundary("x+", "pressure", pressure=0.0)           # outlet (Pa)
sim.set_velocity((0.01, 0.0))                              # initial velocity (m/s)
cylinder = sim.add_body(lattiflow.circle(centre=(0.05, 0.0255), radius=0.005))
print(sim)                    # the cell size, time step and relaxation time it chose

sim.run(time=60.0)            # seconds
u = sim.velocity()            # m/s, NumPy array of shape (2, 400, 100)
p = sim.pressure()            # Pa, relative to the outlet
drag, lift = sim.force(cylinder)                           # N per metre of cylinder
print(f"t = {sim.time:.1f} s: drag {drag:.3e} N/m, lift {lift:.3e} N/m")
```

`Simulation` chooses the cell size and the time step, warns when the choice
is inaccurate or unstable, and builds the solver. The
[physical units guide](../units-guide.md) explains what it wraps and how the
conversion works.

## The lower level: lattice units

`Simulation` is a front end over `Solver`, which works in lattice units: the
cell size, the time step and the density are 1, sizes are in cells and
velocities in cells per time step. Everything the library can do is reached
through `Solver`; the same kind of flow set up on it directly:

```{include} ../../readme.md
:relative-images:
:relative-docs: docs/
:start-after: "## Quick start"
:end-before: "This needs the Python package"
```

This needs the Python package: [Installation](installation.md) sets it up.

## Using it from Python

```{include} ../../readme.md
:relative-images:
:relative-docs: docs/
:start-after: "## Using it from Python"
:end-before: "## Using it from C++"
```

## Using it from C++

```{include} ../../readme.md
:relative-images:
:relative-docs: docs/
:start-after: "## Using it from C++"
:end-before: "### MPI (several CPUs or GPUs)"
```

## Where to go next

- The [example gallery](../examples/index.md) has complete cases.
- The [user guide](../user-guide/index.md) derives each method and ends in
  checks that run from a fresh clone.
- The [Python API](../api/python.md) lists every class and function.
