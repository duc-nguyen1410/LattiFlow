# Flow past a cylinder

A stream flows past a cylinder between two walls at Re = 100. The wake sheds
vortices in turn from each side, the von Kármán vortex street. The script
measures the drag coefficient and the Strouhal number of the shedding.

![Vorticity behind a cylinder at Re = 100](../cylinder.gif)

*Vorticity during the last 12 $D / U$ of the run, saved with `--gif`. The still
picture of the same run is [cylinder.png](../cylinder.png).*

## Problem formulation

A cylinder of diameter $D$ stands in a channel. Fluid enters at the speed $U$.
The one input is the Reynolds number $Re = U D / \nu$. With lengths in $D$,
velocities in $U$ and times in $D / U$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0 .
$$

So the script gives $1 / Re$ to `lf.Simulation` as the viscosity. The centre of
the cylinder is the origin.

| | |
|---|---|
| Domain | $-5 \le x \le 15$, $-2.5 \le y \le 2.5$: a channel of height $H = 5\,D$ (`--height`) |
| Grid | 40 cells across the diameter (`--cells`): 800 × 200 cells, lattice D2Q9 |
| Face `x-`, the inlet | given velocity: $\mathbf u = (1, 0)$ |
| Face `x+`, the outlet | given pressure: $p = 0$ (kind `"pressure_extrapolated"`) |
| Faces `y-`, `y+` | walls at rest: $\mathbf u = 0$. The blockage is $D / H = 0.2$ |
| Cylinder | a circle of radius 0.5 with a wall at rest, placed at its exact position (interpolated wall) |
| Initial state | $\mathbf u = (1, 0.05)$ everywhere; the small cross-flow starts the vortex shedding |
| Reynolds number | $Re = U D / \nu = 100$ (`--re`) |
| Viscosity | $\nu = 1 / Re = 0.01$, the coefficient in front of $\nabla^2 \mathbf u$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the diameter $D$, the inflow speed $U$ and the density |
| Length of the run | 90 $D / U$ (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/cylinder.py
:language: python
:start-at: half = args.height / 2
:end-before: "# Run, sampling the force"
```

The script reads the force on the cylinder every 0.05 $D / U$. The drag and
lift coefficients are the two components of the force per unit length over
$\rho U^2 D / 2$:

```{literalinclude} ../../examples/cylinder.py
:language: python
:start-at: sample = 0.05
:end-before: frames = []
```

The results come from the second half of the run, after the wake has
developed: the mean drag coefficient, the lift amplitude (half the range of
the lift coefficient) and the Strouhal number $St = f D / U$, with $f$ the
frequency of the lift:

```{literalinclude} ../../examples/cylinder.py
:language: python
:start-at: late = slice(
:end-before: "else:"
```

## Reference

The script holds no reference value. Its docstring gives the Strouhal number
of a cylinder without walls at Re = 100, $St = 0.164$ to $0.166$, from
Williamson (1996), listed under [References](#references). The
[validation list](../resources/validation.md) holds the same range. The value
was not read in the paper again for this page.

The walls of the channel raise the Strouhal number, by more the larger the
blockage $D / H$. The repository has no reference for the channel of this
example, so the comparison below shows how the result approaches the value
without walls as the walls move away. It is not an error of the method.

A second number for a cylinder far from any wall is in the validation list:
the spectral-element code nekecs gives $St = 0.167108$ for the periodic orbit
of the wake at Re = 100 in a domain of 59 $D$ × 49 $D$ (row of
`examples/ecs_cylinder_orbit.py`).

## Result

| Quantity | Run | LattiFlow | Reference | Difference | Number from |
|---|---|---|---|---|---|
| Strouhal number, blockage 0.2 (the default) | 800 × 200 cells, 90 $D / U$ | 0.240 | 0.164 to 0.166, no walls | 45 % above 0.166 | caption in the [quick start](../getting-started/quickstart.md), [validation list](../resources/validation.md) |
| Strouhal number, blockage 0.1 (`--height 10`) | grid not stated | 0.191 | the same | 15 % above | [validation list](../resources/validation.md) |
| Strouhal number, blockage 0.05 (`--height 20`) | grid not stated | 0.176 | the same | 6 % above | [validation list](../resources/validation.md) |
| Mean drag coefficient, blockage 0.2 | 800 × 200 cells, 90 $D / U$ | 2.07 | none in the repository | | caption in the [quick start](../getting-started/quickstart.md) |

The differences are computed here from the two columns.

The same set-up run for 150 $D / U$ in double precision gives a mean drag
coefficient of 2.0688, a lift amplitude of 0.4895 and a Strouhal number of
0.2398 ([grid refinement guide](../user-guide/grid-refinement.md), row
"uniform, `cells=40`"; the log is
[cylinder_refined_si_runs.txt](../user-guide/cylinder_refined_si_runs.txt)).

```{note}
The numbers of the table were measured with the outlet kind `"pressure"`. The script
now uses `"pressure_extrapolated"`, which holds the pressure half a cell away
from where `"pressure"` holds it. The default command, run again with it on a
GPU in double precision, printed a drag coefficient of 2.067, a lift amplitude
of 0.520 and a Strouhal number of 0.240: the drag and the Strouhal number of the
table, to its digits.
```

The test `test_cylinder` runs 10 cells per diameter for 20 $D / U$ and passes
if the drag coefficient lies between 1.5 and 2.6 (measured: 2.028, comment in
`python/tests/test_examples.py`).

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/cylinder.py` | 8 CPU threads of a workstation that ran other jobs | 800 × 200 | 90 $D / U$ | 4 min | card of the [examples page](index.md) |
| LattiFlow, `examples/cylinder.py`, single precision | GPU, RTX 2000 Ada | 800 × 200 | 90 $D / U$ (72 000 steps) | 3.4 s, with 1 800 readings of the force | caption in the [quick start](../getting-started/quickstart.md) |
| LattiFlow, the same set-up, double precision | GPU, RTX 2000 Ada | 800 × 200 | 150 $D / U$ (120 000 steps) | 28.9 s (26.1 s in the solver) | [cylinder_refined_si_runs.txt](../user-guide/cylinder_refined_si_runs.txt), `uniform40_interpolated` |
| LattiFlow, the same set-up, double precision | 8 cores of an AMD EPYC 7763 | 800 × 200 | 150 $D / U$ (120 000 steps) | 76.9 s (74.1 s in the solver) | the same file, second group |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/cylinder.py
```

The run that the docstring names, on a GPU and with the animation of the last
12 $D / U$ (48 frames):

```bash
python examples/cylinder.py --device gpu --gif cylinder.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--re` | `100` | Reynolds number |
| `--time` | `90` | length of the run in $D / U$ |
| `--cells` | `40` | cells across the cylinder diameter |
| `--height` | `5` | channel height in diameters |
| `--vtk PREFIX` | off | write a ParaView time series `PREFIX.pvd` and `PREFIX_*.vti` (100 snapshots) |
| `--gif PATH` | off | also save an animation of the vorticity |

The script prints the set-up that `Simulation` chose, a progress line about
every two seconds, the number of steps with the speed, and the results. These
are the result lines of the default command in a run on a GPU in double
precision:

```text
drag coefficient 2.067 (mean), lift coefficient +-0.520
Strouhal number St = f D / U = 0.240  (blockage D/H = 0.20)
saved cylinder.png
```

It writes `cylinder.png` in the current folder; with `--gif` also the
animation, and with `--vtk` the ParaView files.

## References

Williamson, C. H. K. (1996). Vortex dynamics in the cylinder wake. *Annual
Review of Fluid Mechanics* **28**, 477–539.
[doi:10.1146/annurev.fl.28.010196.002401](https://doi.org/10.1146/annurev.fl.28.010196.002401)

## See also

- Guides: the [quick start](../getting-started/quickstart.md), whose first
  simulation is this set-up; [physical units](../units-guide.md) for
  `Simulation`; [bodies](../user-guide/bodies.md) for `add_geometry` and the
  force; [running a simulation](../user-guide/running.md) for the run manager;
  [ParaView output](../user-guide/paraview-output.md) for `--vtk`;
  [grid refinement](../user-guide/grid-refinement.md) for the same flow on
  refined grids.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`force <lattiflow.units.Simulation.force>`,
  {py:func}`lattiflow.circle`, {py:class}`lattiflow.runner.Runner`,
  {py:func}`lattiflow.post.strouhal`, {py:class}`lattiflow.VtkSeries`.
- Related: [the same cylinder, warm, in a wide stream](heated_cylinder.md); the notebook
  [N03, cylinder wake](../../notebooks/N03_cylinder_wake.ipynb); on the
  [examples page](index.md), the cylinder on refined grids, the long run in
  two jobs and the unstable steady wake of the same cylinder.
- Source: [examples/cylinder.py](../../examples/cylinder.py)
