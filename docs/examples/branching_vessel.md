# Blood in a branching artery

An artery 3 mm wide branches twice. Blood enters in beats and leaves through four ends. The vessel is given
by its surface, as a scan gives it, and the blood flows inside. The script draws this surface itself, so you
need no file.

![The speed of the blood in the branching artery during one beat, and the speed at the inlet in time](../branching_vessel.gif)

*One beat. Above: the speed in the plane of the centre lines. Below: the mean speed at the inlet.*

The walls are rigid and the shape is invented: an example for research and teaching, not for medical
decisions.

## Problem formulation

The viscosity $\nu$ of blood depends on the shear rate $\dot\gamma$:

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\frac{\nabla p}{\rho} + \nabla \cdot \bigl(\nu(\dot\gamma)\,(\nabla \mathbf u + \nabla \mathbf u^T)\bigr),
\qquad \nabla \cdot \mathbf u = 0 .
$$

| | |
|---|---|
| Vessel | the first piece has the diameter $D$ = 3 mm and is 13 mm long; two forks, four ends |
| Radii behind a fork | Murray's law, $r^3 = r_1^3 + r_2^3$; the ends have $r$ = 1.04, 0.91, 0.91 and 0.91 mm |
| Blood | density 1060 kg/m³, viscosity by the [Carreau law](../user-guide/ready-formulas.md#blood-bio) |
| Inlet | parabolic profile with the mean speed $U\,(1 + 0.6 \sin(2\pi t / T))$, $U$ = 0.1 m/s (`--speed`), $T$ = 0.8 s; it starts from rest within a tenth of a beat |
| Outlets | the same pressure at all four ends |
| Reynolds number | 92 at the mean speed, 148 at the largest inflow |
| Grid | 12 cells across the first piece (`--cells`), 7 to 8 across the ends |
| Length of the run | 1.25 beats (`--beats`). The end is the largest inflow of the second beat |

### The set-up in three steps

```{image} ../pictures/vessel_steps.png
:alt: Three steps. 1, a closed surface: the fluid is inside, the rest is solid. 2, flat cuts at the ends with their normals, a velocity at the inlet and a pressure at the other four ends. 3, only the blocks of cells at the vessel are stored
:width: 100%
:target: ../_images/vessel_steps.png
```

*The vessel seen from above. Click the picture to enlarge it.*

```{literalinclude} ../../examples/branching_vessel.py
:language: python
:start-at: sim = lf.Simulation(x=(lo[0]
:end-at: sim.set_viscosity(bio.carreau())
```

- **Surface.** Here `vessel` holds the corners and the triangles. For an STL file in millimetres write
  `sim.add_geometry("artery.stl", scale=1e-3, fluid="inside")`. The wall acts at its exact place between the
  cells.
- **Ends.** An opening takes either `velocity=` or `pressure=`, a number or a function of time. The vessel may
  go on behind the cut; the blood there stays at rest.
- **Grid.** `refine=[]` divides the box into blocks of 16 × 16 × 16 cells. Blocks without fluid need no memory
  and no time. The picture shows the grid with `--cells 16`: 112 of 624 blocks are stored. With `--cells 32`
  it is 343 of 3000.

## Reference

This vessel has no exact solution. Two estimates with long straight tubes help to judge the result:

- **How the flow splits.** The pressure drop in a tube of the length $L$ and the radius $r$ grows with
  $L / r^4$. The table below has the shares that the lengths and radii of the script give.
- **Stress on the wall.** At the largest inflow, 0.16 m/s, a steady flow of the same blood pulls at the wall
  with 1.72 Pa. This value is the same in every piece if the flow splits like $r^3$.

The wall and the openings are also tested alone, against the exact flow in a slanted channel and in a pipe:
[test_openings.py](../../python/tests/test_openings.py) and
[test_fluid_inside.py](../../python/tests/test_fluid_inside.py).

## Result

```{image} ../branching_vessel.png
:alt: Left: the speed in the plane of the centre lines at the largest inflow, with the share of the blood at each end. Right: the shear stress on the wall of the vessel, seen from above
:width: 100%
```

*The largest inflow of the second beat, with 16 cells across. Left: the speed, and the share of the blood that
leaves through each end. Right: the shear stress on the wall. It is low where the vessel widens before a fork,
and high on the inner walls right behind it.*

| | 12 cells | 16 cells | Straight tubes |
|---|---|---|---|
| Share of the four ends, from top to bottom | 34.4, 20.2, 21.3, 22.5 % | 33.3, 21.3, 21.2, 23.0 % | 34.2, 21.6, 21.2, 23.0 % |
| All four ends together | 98.4 % | 98.7 % | 100 % |
| Stress on the wall, middle value | 1.61 Pa | 1.62 Pa | 1.72 Pa |
| Stress on the wall, 99 % of the triangles below | 3.64 Pa | 4.06 Pa | |

The run with 12 cells is the default, the one with 16 made the pictures. The middle value of the stress is the same
on both grids; the high values at the forks still grow with the number of cells. The script gets these numbers with
two calls:

```python
sim.flow_rate(inlet)               # m³/s that enter; below 0 at an outlet
sim.surface_shear_stress(wall)     # Pa, one vector for each triangle
```

The blood that enters is 99 % of the mean speed times the area of the vessel, because the cut consists of
whole cells. Of this blood 1 to 2 % does not arrive at the ends: a curved wall at its exact place (interpolated
bounce-back) loses a little fluid. A staircase wall, `add_geometry(..., method="staircase")`, loses nothing, but its
place is less exact.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/branching_vessel.py
# the picture and the film of this page
python examples/branching_vessel.py --device gpu --cells 16 --gif branching_vessel.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `12` | cells across the first piece |
| `--beats` | `1.25` | length of the run in beats |
| `--speed` | `0.1` | mean speed at the inlet (m/s) |
| `--gif` | | also save a film of the last beat under this name |

The default command prints, besides its progress lines:

```text
125784 triangles, 83 blocks of 16 x 16 x 16 cells
enters 1.1171 ml/s; leaves through the four ends: 34.4 %, 20.2 %, 21.3 %, 22.5 %, in all 98.4 %
largest speed 0.317 m/s, stress on the wall: middle value 1.61 Pa, 99 % below 3.64 Pa
saved build/branching_vessel.png
```

It takes about 80 s on 8 threads of a CPU. The command for the film takes about a minute on a GPU
(NVIDIA RTX 2000 Ada). The script also warns that the relaxation time is close to 0.5; both runs stay stable.

## References

- C. D. Murray, The physiological principle of minimum work: I. The vascular system and the cost of blood volume,
  *Proc. Natl. Acad. Sci. USA* **12**, 207-214 (1926),
  [doi:10.1073/pnas.12.3.207](https://doi.org/10.1073/pnas.12.3.207)

## See also

- [Domains](../user-guide/domains.md): boxes, bends, pipes and vessels;
  [ready formulas](../user-guide/ready-formulas.md#blood-bio) for blood.
- API: {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`add_opening <lattiflow.units.Simulation.add_opening>`,
  {py:meth}`set_viscosity <lattiflow.units.Simulation.set_viscosity>`,
  {py:meth}`flow_rate <lattiflow.units.Simulation.flow_rate>`,
  {py:meth}`surface_shear_stress <lattiflow.units.Simulation.surface_shear_stress>`,
  {py:func}`lattiflow.bio.pulse`, {py:func}`lattiflow.bio.carreau`.
- Related: [blood in a narrowed vessel](blood_vessel.md) in 2D, with exact profiles;
  [a body from an STL file](stl_body.md), with the flow outside.
- Source: [examples/branching_vessel.py](../../examples/branching_vessel.py)
