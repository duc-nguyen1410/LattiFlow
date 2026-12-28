# Domains: boxes, bends, pipes and vessels

The grid is always a box of square cells, in 2D or 3D. A domain of another form lies inside
this box: everything outside the channel is solid.

```{image} ../pictures/domains_curved.png
:alt: Four flows coloured by the speed, with the solid in grey. A ring between two cylinders, the inner one turns; a channel that bends by 90 degrees with the flow in at the bottom and out at the left; a slanted channel with a flat cut at each end; the cross section of a round pipe
:width: 100%
:target: ../_images/domains_curved.png
```

*Four domains inside a box; grey is solid, darker blue is faster. The scripts of the two in the middle are
below. Click the picture to enlarge it.*

| Domain | How to build it |
|---|---|
| channel, cavity, box | the sides of the box: `periodic=` and `set_boundary` ([Equations and their terms](equations.md)) |
| bend, pipe, vessel, a channel in any direction | its outline (2D) or its surface (3D): `add_geometry(shape, fluid="inside")` |
| an inlet or outlet that is not at a side of the box | a flat cut across the channel: `add_opening` |
| ring, or a flow around bodies | the solid parts as shapes: `add_geometry(shape)` |
| channels from a picture or a scan of a sample | an array that marks the solid cells: `set_geometry`; these walls have steps |
| a wall that moves | `add_geometry` with `velocity`, `angular_velocity` or `spring` ([Bodies](bodies.md)) |

A curved wall of `add_geometry` is not a staircase: it acts at its exact place between the cells.
LattiFlow has no grid that follows a curved wall, and no cylinder or sphere coordinates.

## A channel that bends

The channel lies between the radii 1 m and 2 m. Its outline is one closed line. The two ends of the outline
reach out of the box, so the channel ends at two sides of the box: the inlet and the outlet.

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
arc = np.c_[np.cos(t), np.sin(t)]
channel = np.r_[2 * arc, arc[::-1]]     # one closed line
sim.add_geometry(channel, fluid="inside")
sim.run(time=25)

u, v = sim.velocity()
flow_in, flow_out = v[:, 2].sum() / 48, -u[2, :].sum() / 48
print("flow in %.3f, flow out %.3f m2/s" % (flow_in, flow_out))
```

It prints `flow in 0.997, flow out 1.000 m2/s`.

## A channel in any direction

This channel ends inside the box. An opening is a flat cut across it. Give the middle of the cut, the normal
that points **into** the channel, and half the width of the cut; then a velocity or a pressure.

```python
import numpy as np
import lattiflow as lf

angle = np.radians(30)
along = np.array([np.cos(angle), np.sin(angle)])
across = np.array([-along[1], along[0]])     # at right angles
channel = [s * along + w * across for s, w in
           [(-2, -0.5), (2, -0.5), (2, 0.5), (-2, 0.5)]]

sim = lf.Simulation(x=(-2, 2), y=(-2, 2), ref_length=1.0, cells=32,
                    ref_velocity=1.5, viscosity=1 / 40, density=1.0,
                    periodic=(False, False), collision="trt")
sim.add_geometry(channel, fluid="inside")
inlet = sim.add_opening(-1.5 * along, along, 0.5,
                        velocity=1.0, profile="parabolic")
outlet = sim.add_opening(1.5 * along, -along, 0.5, pressure=0.0)
sim.run(time=25)

flow_in, flow_out = sim.flow_rate(inlet), -sim.flow_rate(outlet)
print("flow in %.3f, flow out %.3f m2/s" % (flow_in, flow_out))
```

It prints `flow in 0.999, flow out 0.998 m2/s`. `velocity=` is the mean speed through the cut. The channel
goes on behind the cuts; the fluid there stays at rest.

## Pipes and vessels in 3D

In 3D the shape is a closed surface of triangles: an STL file, for example from a scan, or a `lattiflow.Mesh`.
The calls are the same.

```{image} ../pictures/vessel_steps.png
:alt: Three steps. 1, a closed surface: the fluid is inside, the rest is solid. 2, flat cuts at the ends with their normals, a velocity at the inlet and a pressure at the other four ends. 3, only the blocks of cells at the vessel are stored
:width: 100%
:target: ../_images/vessel_steps.png
```

*The vessel of the example [blood in a branching artery](../examples/branching_vessel.md), which draws its own
surface and runs as it is. Click the picture to enlarge it.*

- The surface of a scan is often open at its ends. Flat ends are closed for you; any other hole is an error.
- With `refine=[]` only the blocks of cells at the vessel are stored, so a large box around a thin vessel
  costs little ([grid refinement](grid-refinement.md)).
- The wall is rigid and at rest.
- If the file holds the wall itself, a solid with a hole, leave out `fluid="inside"`.

## How exact it is

| Flow with an exact solution | Cells | Largest error |
|---|---|---|
| between two cylinders, the inner one turns, Re 100 | 16 across the gap | 0.45 % of the speed of the wall |
| | 32 across the gap | 0.40 % |
| channel at 30 degrees between two openings, Re 40 | 16 across the channel | 2.25 % of the largest speed |
| | 32 across the channel | 1.25 % |
| round pipe in 3D, Re 100 | 16 across the pipe | 0.29 % of the largest speed |
| | 32 across the pipe | 0.15 % |

The first two cells next to the turning cylinder are left out: a wall that moves acts on the cells
around it. In the slanted channel the last half width before each opening is left out: a slanted cut consists
of whole cells, and its place is right to about half a cell. Script:
[domains_runs.py](../pictures/domains_runs.py).

One limit: where a curved wall crosses a **periodic** side of the box, the first layer of cells at this
side does not get the exact place of the wall. In the pipe the error there is 1 to 2 % of the largest
speed, with 16 to 32 cells across. The table holds the middle of the pipe.
