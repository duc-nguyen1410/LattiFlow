# Domains: boxes, bends and pipes

The grid is always a box of square cells, in 2D or 3D. A domain of another form lies inside
this box: everything outside the channel is solid.

```{image} ../pictures/domains_curved.png
:alt: Three flows inside curved walls, coloured by the speed, with the solid in grey. A ring between two cylinders, the inner one turns; a channel that bends by 90 degrees with the flow in at the bottom and out at the left; the cross section of a round pipe
:width: 100%
:target: ../_images/domains_curved.png
```

*Three domains with curved walls; grey is solid, darker blue is faster. The script of the bend is below.
Click the picture to enlarge it.*

| Domain | How to build it |
|---|---|
| channel, cavity, box | the sides of the box: `periodic=` and `set_boundary` ([Equations and their terms](equations.md)) |
| bend, ring, pipe, vessel | the solid around the channel as a shape: `add_geometry` |
| channels from a picture or a scan of a sample | an array that marks the solid cells: `set_geometry`; these walls have steps |
| a wall that moves | `add_geometry` with `velocity`, `angular_velocity` or `spring` ([Bodies](bodies.md)) |

A curved wall of `add_geometry` is not a staircase: it acts at its exact place between the cells.
LattiFlow has no grid that follows a curved wall, and no cylinder or sphere coordinates.

## A channel that bends

The channel lies between the radii 1 m and 2 m. Two shapes make the solid around it. A shape may
reach out of the box.

```python
import numpy as np
import lattiflow as lf

sim = lf.Simulation(x=(0, 2.25), y=(0, 2.25), ref_length=1.0, cells=48,
                    ref_velocity=1.5, viscosity=1 / 40, density=1.0,
                    periodic=(False, False), collision="trt")

def inflow(x, y):                       # a parabola between x = 1 and x = 2
    return 0 * x, np.where((x > 1) & (x < 2), 6 * (x - 1) * (2 - x), 0.0)

sim.set_boundary("y-", "velocity", velocity=inflow)
sim.set_boundary("x-", "pressure")      # outlet
sim.set_boundary("x+", "wall")
sim.set_boundary("y+", "wall")

t = np.linspace(-0.1, np.pi / 2 + 0.1, 200)
arc = np.c_[2 * np.cos(t), 2 * np.sin(t)]
sim.add_geometry(np.r_[arc, [(-0.5, 3), (3, 3), (3, -0.5)]])  # outside radius 2
sim.add_geometry(lf.circle((0, 0), 1.0))                      # inside radius 1
sim.run(time=25)

u, v = sim.velocity()
flow_in, flow_out = v[:, 2].sum() / 48, -u[2, :].sum() / 48
print("flow in %.3f, flow out %.3f m2/s" % (flow_in, flow_out))
```

It prints `flow in 0.997, flow out 1.000 m2/s`. Inlets and outlets are sides of the box, so let the channel end at a side.

## Pipes and vessels in 3D

`add_geometry` takes an STL file. The file must hold the **wall**, a closed solid, and not the
space inside it.

A scan of a vessel often gives only the surface of the space inside. Put a box around it and
join the two surfaces: what lies between them is then solid.

```python
import numpy as np
import lattiflow as lf

def wall_around(inside, margin):
    """The solid between a box and the closed surface `inside`."""
    v, t = inside.vertices, inside.triangles
    lo, hi = v.min(0) - margin, v.max(0) + margin
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
               for z in (lo[2], hi[2])]
    sides = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return lf.Mesh(np.r_[v, corners], np.r_[t, np.array(sides) + len(v)])
```

With `vessel = lf.load_stl("vessel.stl")` the call is `sim.add_geometry(wall_around(vessel, 1.0))`.
Take a margin that reaches out of the box of the simulation.

## How exact it is

| Flow with an exact solution | Cells | Largest error |
|---|---|---|
| between two cylinders, the inner one turns, Re 100 | 16 across the gap | 0.45 % of the speed of the wall |
| | 32 across the gap | 0.40 % |
| round pipe in 3D, Re 100, wall made with `wall_around` | 16 across the pipe | 0.29 % of the largest speed |
| | 32 across the pipe | 0.15 % |

The first two cells next to the turning cylinder are left out: a wall that moves acts on the cells
around it. Script: [domains_runs.py](../pictures/domains_runs.py).

One limit: where a curved wall crosses a **periodic** side of the box, the first layer of cells at this
side does not get the exact place of the wall. In the pipe the error there is 1 to 2 % of the largest
speed, with 16 to 32 cells across. The table holds the middle of the pipe.
