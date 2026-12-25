# Channel with a porous bed

A channel has a porous layer, for example a bed of grains, on its lower wall.
A pressure gradient pushes fluid through the bed and over it. The script runs
three Darcy numbers and compares the velocity profile of each with the exact
solution of the Brinkman equation.

![Velocity profiles over and through a porous bed for three Darcy numbers, on the exact solution](../porous_channel.png)

*Velocity against height for the three Darcy numbers of the default command,
on a linear scale and on a logarithmic one. Symbols: LattiFlow with 64 cells
across the channel; lines: the exact solution; grey: the bed. The script
saves this picture as `build/porous_channel.png`.*

![Velocity field in the channel at the end of the three runs, with the top of the bed](../porous_channel_field.png)

*The velocity field at the end of each of the three runs, at
$t = 2\, H^2 / \nu$: colours from 0 to $0.05\, G H^2 / \nu$ and arrows on
the simulated piece of the channel, 4 cells long and 64 high. Dashed: the top
of the bed. The flow is steady and the same at every $x$. Saved by
`python examples/porous_channel.py --snapshot porous_channel_field.png` on a
CPU.*

## Problem formulation

A channel of height $H$ lies between two walls at rest. The lower part,
$0 \le y \le a$, is a porous bed with the porosity $\varepsilon$ (the fluid
fraction) and the permeability $K$. The grains are not resolved: in the bed
the fluid feels a drag proportional to its velocity. A pressure gradient
drives the flow; $G$ is this gradient divided by the density. The flow is
steady and parallel to the walls, so only the velocity $u(y)$ along the
channel remains. It is the volume of fluid that crosses a unit area per unit
time, also in the bed, and it obeys

$$
\begin{aligned}
\text{above the bed:} \quad & 0 = \nu\, u'' + G, \\
\text{in the bed:} \quad & 0 = \frac{\nu}{\varepsilon}\, u'' - \frac{\nu}{K}\, u + G
\qquad \text{(Brinkman)},
\end{aligned}
$$

with $u = 0$ on both walls and $u$ and $u'$ continuous at the top of the bed.
With lengths in $H$ and velocities in $U = G H^2 / \nu$ the equations hold
one input for each run, the Darcy number, next to $\varepsilon$ and $a / H$:

$$
0 = u'' + 1 \quad \text{above the bed}, \qquad
0 = u'' - \frac{\varepsilon}{Da}\, u + \varepsilon \quad \text{in the bed},
\qquad Da = \frac{K}{H^2} .
$$

Deep in the bed $u = Da$: Darcy's law. Near its top the fluid above drags the
fluid in the bed along, over a distance of about $\sqrt{Da / \varepsilon}$.

| | |
|---|---|
| Domain | height $H = 1$; the length along the channel is four cells, because nothing changes along $x$ |
| Grid | 64 cells across the height (`--cells`): 4 × 64 cells, lattice D2Q9, collision TRT |
| Faces `x-`, `x+` | periodic |
| Faces `y-`, `y+` | walls at rest |
| Bed | the zone $0 \le y \le a$ with $a = 0.5\,H$ (`--layer`), porosity $\varepsilon = 0.6$ (`--porosity`), no drag quadratic in the velocity (`forchheimer=0`) |
| Darcy numbers | $Da = 10^{-2},\ 10^{-3},\ 3 \times 10^{-4}$ (`--darcy`), one run for each |
| Initial state | fluid at rest |
| Viscosity | $\nu = U H / \text{cells}$. $u / U$ does not depend on it; this value puts the relaxation time at 0.8 for every `--cells` |
| Pressure gradient | $G = \nu\, U / H^2$, given as a body force |
| `ref_length`, `ref_velocity` | $H$ and $U / 2$: `ref_velocity` is 0.05 cells per time step, so $U$ is 0.1 cells per step. The fluid stays below $U / 8$, the largest speed without a bed |
| Length of each run | 2 $H^2 / \nu$ (`--time`), the time in which viscosity acts across the channel: 81 920 time steps with 64 cells |

`lf.Simulation` builds the channel, the walls and the pressure gradient. The
bed is a shape, here a polygon, that `add_geometry` fills with a porous zone
because it gets a porosity and the permeability $K = Da\, H^2$. The function
that runs one Darcy number:

```{literalinclude} ../../examples/porous_channel.py
:language: python
:pyobject: simulate
```

## Reference

The reference is the exact solution of the two equations above. In the bed
it is $Da\,(1 - \cosh r y) + B \sinh r y$ with $r = \sqrt{\varepsilon / Da}$,
and above the bed $(1 - y^2) / 2 + C\,(y - 1)$, with $y$ in $H$ and $u$ in
$U$. The two constants $B$ and $C$ follow from the two conditions at the top
of the bed. The script computes it:

```{literalinclude} ../../examples/porous_channel.py
:language: python
:pyobject: exact
```

## Result

The numbers of the default command, with 64 cells across the channel. The
error is the largest difference between the profile and the exact solution
over all cells, as a fraction of the largest exact velocity.

| Darcy number | $u$ halfway down the bed: LattiFlow | exact | Darcy's law | Flow rate: LattiFlow | exact | Largest error |
|---|---|---|---|---|---|---|
| $10^{-2}$ | 1.1581 × 10⁻² | 1.1579 × 10⁻² | 1.0000 × 10⁻² | 0.02538 | 0.02538 | 0.035 % |
| $10^{-3}$ | 1.0141 × 10⁻³ | 1.0143 × 10⁻³ | 1.0000 × 10⁻³ | 0.01387 | 0.01385 | 0.21 % |
| $3 \times 10^{-4}$ | 3.0004 × 10⁻⁴ | 3.0005 × 10⁻⁴ | 3.0000 × 10⁻⁴ | 0.01213 | 0.01209 | 0.44 % |

These numbers are from a run of the default command on a CPU made for this
page (the printed lines are under [Run it](#run-it)). Velocities are in $U$
and the flow rate, the mean of $u$ over the height, in $U H$. For the
largest Darcy number the layer that the fluid above drags along reaches
halfway down the bed, so the velocity there is 16 % above Darcy's law; for
the two others it is Darcy's law to within 1.5 %.

The error grows as the Darcy number falls, because the layer at the top of
the bed, of thickness $\sqrt{Da / \varepsilon}$, becomes thin next to a cell:
for $Da = 3 \times 10^{-4}$ it is 1.4 cells with 64 cells across the channel.

| Case | Cells across $H$ | Largest error | Number from |
|---|---|---|---|
| $Da = 10^{-2}$ and $10^{-3}$, the short run of the test (`--cells 32 --darcy 1e-2 1e-3`) | 32 | 0.14 % and 0.82 % | comment in `python/tests/test_examples.py`, `test_porous_channel` |
| The same two Darcy numbers, default | 64 | 0.035 % and 0.21 % | the run made for this page |

With half the cell size the error falls by a factor of about 4 for both Darcy
numbers (computed here from the two rows).

## Run time

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/porous_channel.py` | CPU (threads not stated) | 4 × 64, three runs | 2 $H^2 / \nu$ each (81 920 steps) | 7 s | card of the [examples page](index.md) |
| The same command | 8 CPU threads of a workstation that ran other jobs | 4 × 64, three runs | the same | 20 s | the run made for this page |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/porous_channel.py
```

The short run of the test, with two Darcy numbers on a coarser grid:

```bash
python examples/porous_channel.py --cells 32 --darcy 1e-2 1e-3
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `64` | cells across the channel height $H$ |
| `--time` | `2` | length of each run in $H^2 / \nu$ |
| `--darcy` | `1e-2 1e-3 3e-4` | Darcy numbers $K / H^2$, one run for each |
| `--porosity` | `0.6` | porosity $\varepsilon$ of the bed |
| `--layer` | `0.5` | thickness of the bed in $H$ |
| `--snapshot PATH` | off | also save a picture of the velocity field at the end of each run |

The script prints the Darcy number at the start of each run, a progress line
about every two seconds, and then one result line per Darcy number. These
are the result lines of the default command in the run on a CPU made for
this page:

```text
Da = 0.01: in the bed u = 1.1581e-02 (exact 1.1579e-02, Darcy's law 1.0000e-02), flow rate 0.02538 (exact 0.02538), largest error 3.5e-04 of u_max
Da = 0.001: in the bed u = 1.0141e-03 (exact 1.0143e-03, Darcy's law 1.0000e-03), flow rate 0.01387 (exact 0.01385), largest error 2.1e-03 of u_max
Da = 0.0003: in the bed u = 3.0004e-04 (exact 3.0005e-04, Darcy's law 3.0000e-04), flow rate 0.01213 (exact 0.01209), largest error 4.4e-03 of u_max
saved build/porous_channel.png
```

It writes `build/porous_channel.png` under the current folder.

## References

The reference is an exact solution that the script computes; the page uses
no value from a paper.

## See also

- Guides: [porous media](../user-guide/porous-media.md) for porous zones and
  shapes, the Forchheimer drag and zones on refined grids; the
  [scalar and porous guide](../scalar-porous-guide.md) and
  [methods](../methods.md), section 9, for the model; the
  [validation list](../resources/validation.md) for the tests of porous
  zones.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_body_force <lattiflow.units.Simulation.set_body_force>`,
  {py:meth}`lattiflow.Solver.add_geometry`,
  {py:class}`lattiflow.runner.Runner`.
- Related: [water between two plates](channel_physical.md), a channel without
  a bed.
- Source: [examples/porous_channel.py](../../examples/porous_channel.py)
