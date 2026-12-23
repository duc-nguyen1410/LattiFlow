# Refined grid in your own units

The flow past a cylinder at Re = 100, set up like any `lf.Simulation`, with
one more argument: `refine=`, a list of boxes in which the cells are smaller.
The result is compared with the uniform grid that is as fine at the cylinder.

![Vorticity behind a cylinder on two refinement levels with the block outlines](../cylinder_refined_si.png)

*The picture that the script saves: the vorticity with the outlines of the
blocks, darker for the finer level. This one is from a run with two levels on
a GPU in single precision, as its title says.*

## Problem formulation

The flow is that of [flow past a cylinder](cylinder.md), with the same
inputs. A cylinder of diameter $D$ stands in a channel, and fluid enters at
the speed $U$. The one input is the Reynolds number $Re = U D / \nu$. With
lengths in $D$, velocities in $U$ and times in $D / U$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0 .
$$

The one extra input is `refine=`, a list of boxes (lower corner, upper corner,
level) in the coordinates of the domain. Level 1 halves the cell size, level 2
halves it again. Each level also halves its time step, so the viscosity and
the velocities are the same on every level. The coarsest grid is split into
blocks of 16 × 16 cells, and every block that a box touches is refined.

| | |
|---|---|
| Domain | $-5 \le x \le 15$, $-2.5 \le y \le 2.5$: a channel of height $H = 5\,D$, the centre of the cylinder at the origin |
| Grid, level 0 | 10 cells across the diameter (`--cells`): 200 × 50 cells, lattice D2Q9 |
| Level 1 | the box $-1.5 \le x \le 12$, $-1.5 \le y \le 1.5$, around the cylinder and along the wake: 20 cells across the diameter |
| Level 2, with `--levels 3` | the box $-1 \le x \le 1.5$, $-1 \le y \le 1$, around the cylinder: 40 cells across the diameter |
| Cells | 27 136 on two levels, in 106 blocks; 44 032 on three levels, in 172 blocks |
| Face `x-`, the inlet | given velocity: $\mathbf u = (1, 0)$ |
| Face `x+`, the outlet | given pressure: $p = 0$ (kind `"pressure_extrapolated"`) |
| Faces `y-`, `y+` | walls at rest: $\mathbf u = 0$. The blockage is $D / H = 0.2$ |
| Cylinder | a circle of radius 0.5 with a wall at rest, placed at its exact position (interpolated wall), as on the uniform grid. It must lie inside one level |
| Initial state | $\mathbf u = (1, 0.05)$ everywhere; the small cross-flow starts the vortex shedding |
| Reynolds number | $Re = U D / \nu = 100$ (`--re`) |
| Viscosity | $\nu = 1 / Re = 0.01$, the coefficient in front of $\nabla^2 \mathbf u$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the diameter $D$, the inflow speed $U$ and the density |
| Time step and relaxation time | level 0: 0.005 $D / U$ and 0.515; level 1: 0.0025 and 0.53; level 2: 0.00125 and 0.56 |
| Length of the run | 60 $D / U$ (`--time`): 12 000 time steps of level 0 |

The numbers of cells and blocks, the time steps and the relaxation times are
what `print(sim)` shows; the [grid refinement guide](../user-guide/grid-refinement.md)
has that output for three levels.

The calls that set this up. Without the `refine=` argument the same lines are
the uniform run with `--cells` cells per diameter:

```{literalinclude} ../../examples/cylinder_refined_si.py
:language: python
:start-at: "boxes = [((-1.5, -1.5), (12.0, 1.5), 1)]"
:end-before: "# Run, sampling the force"
```

The force on the cylinder and the results are read as on a uniform grid: the
mean drag coefficient, the lift amplitude (half the range of the lift
coefficient) and the Strouhal number $St = f D / U$, from the second half of
the run.

```{literalinclude} ../../examples/cylinder_refined_si.py
:language: python
:start-at: late = slice(len(t) // 2, None)
:end-before: "else:"
```

Fields come back on the uniform grid of the finest level, or of the level
that is asked for. For the picture each region takes the vorticity from the
velocity on the grid of its own level:

```{literalinclude} ../../examples/cylinder_refined_si.py
:language: python
:pyobject: vorticity
```

## Reference

A refined grid has no result of its own to be right about. It should give
what the uniform grid with the same cell size at the cylinder gives, with
fewer cells. So the reference is the same set-up without `refine=`: 20 cells
per diameter for the two levels of the default, 40 for three levels.

The repository holds these runs in the
[grid refinement guide](../user-guide/grid-refinement.md), section "Against
the uniform grid", with the log
[cylinder_refined_si_runs.txt](../user-guide/cylinder_refined_si_runs.txt):
150 $D / U$ each in double precision, results from the second half of the
run.

For the flow itself, the Strouhal number of this channel against that of a
cylinder without walls, see [flow past a cylinder](cylinder.md).

## Result

| Quantity, after 150 $D / U$ | Cells per diameter at the cylinder | Refined grid | Uniform grid | Difference | Number from |
|---|---|---|---|---|---|
| Number of cells | 20 | 27 136 | 41 004 | 66 % of the cells | [grid refinement guide](../user-guide/grid-refinement.md) |
| Mean drag coefficient | 20 | 2.0752 | 2.0736 | 0.08 % | the same guide |
| Lift amplitude | 20 | 0.4836 | 0.4788 | 1.0 % | the same guide |
| Strouhal number | 20 | 0.2390 | 0.2391 | less than 0.1 % | the same guide |
| Number of cells | 40 | 44 032 | 162 004 | 27 % of the cells | the same guide |
| Mean drag coefficient | 40 | 2.0645 | 2.0691 | 0.2 % | the same guide |
| Lift amplitude | 40 | 0.4903 | 0.4908 | 0.1 % | the same guide |
| Strouhal number | 40 | 0.2395 | 0.2401 | 0.2 % | the same guide |

The guide states the differences of the drag, the lift and the Strouhal
number; the shares of the cells are computed here from the two columns. All
rows have the wall of the cylinder at its exact position, the default. The
guide has the same comparison with a staircase wall, and notes that the drag
oscillates more on the refined grids: its amplitude is 0.07 against 0.04 on
the uniform grids.

The default command runs 60 $D / U$ only. It prints a drag coefficient of
2.058 and a Strouhal number of 0.239; the lift amplitude has not settled by
then (docstring of `examples/cylinder_refined_si.py`).

```{note}
The runs of the table were measured with the outlet kind `"pressure"`. The
script now uses `"pressure_extrapolated"`, which holds the pressure half a
cell away from where `"pressure"` holds it. The two numbers of the default
command are those of the script as it is now: a run on a CPU in double
precision made for this page printed a drag coefficient of 2.058, a lift
amplitude of 0.552 and a Strouhal number of 0.239.
```

The test `test_cylinder_refined_si` runs 10 $D / U$ and passes if the grid has
27 136 cells on 2 levels and the drag coefficient lies between 1.5 and 2.6
(measured: 1.922, at the start of the run; comment in
`python/tests/test_examples.py`).

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| Lattiflow, `python examples/cylinder_refined_si.py` | 8 CPU threads of a workstation that ran other jobs | 2 levels, 27 136 cells | 60 $D / U$ | about 20 s | docstring of `examples/cylinder_refined_si.py`, card of the [examples page](index.md) |
| Lattiflow, the same grid, double precision | 8 CPU threads | 2 levels, 27 136 cells | 150 $D / U$ (30 000 steps of level 0) | 34.3 s (33.7 s in the solver) | [cylinder_refined_si_runs.txt](../user-guide/cylinder_refined_si_runs.txt), `refined10_L1_interpolated` |
| Lattiflow, uniform, 20 cells per diameter | 8 CPU threads | 41 004 cells | 150 $D / U$ (60 000 steps) | 65.7 s (63.9 s in the solver) | the same file, `uniform20_interpolated` |
| Lattiflow, three levels, double precision | 8 CPU threads | 3 levels, 44 032 cells | 150 $D / U$ (30 000 steps of level 0) | 88.8 s (88.0 s in the solver) | the same file, `refined10_L1L2_interpolated` |
| Lattiflow, uniform, 40 cells per diameter | 8 CPU threads | 162 004 cells | 150 $D / U$ (120 000 steps) | 475.3 s (472.0 s in the solver) | the same file, `uniform40_interpolated` |
| Lattiflow, two levels, staircase wall | GPU, RTX 2000 Ada | 2 levels, 27 136 cells | 150 $D / U$ | 8.9 s (6.1 s in the solver) | the same file, `refined10_L1_staircase` |
| Lattiflow, three levels, staircase wall | GPU, RTX 2000 Ada | 3 levels, 44 032 cells | 150 $D / U$ | 17.0 s (14.6 s in the solver) | the same file, `refined10_L1L2_staircase` |
| Lattiflow, uniform, 20 and 40 cells per diameter | GPU, RTX 2000 Ada | 41 004 and 162 004 cells | 150 $D / U$ | 6.7 s and 49.4 s (6.2 s and 45.0 s in the solver) | the same file, `uniform20_interpolated` and `uniform40_interpolated` |

On the CPU the refined grids take about half and about a fifth of the time
of the uniform grid that is as fine at the cylinder (computed here from the
rows above). On the GPU the grid with one extra level is not faster than the
uniform grid on this small case, although it has two thirds of the cells;
with two extra levels it takes a third of the time
([grid refinement guide](../user-guide/grid-refinement.md)).

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/cylinder_refined_si.py
```

The longer and finer run that the docstring names, for a GPU: three levels
and 150 $D / U$.

```bash
python examples/cylinder_refined_si.py --levels 3 --time 150 --device gpu
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--re` | `100` | Reynolds number |
| `--time` | `60` | length of the run in $D / U$ |
| `--cells` | `10` | cells across the cylinder diameter on the coarsest level |
| `--levels` | `2` | 2 or 3: with 3 the second box around the cylinder is added |
| `--gif PATH` | off | also save an animation of the vorticity during the last 12 $D / U$ (48 frames) |

The script prints the set-up that `Simulation` chose with one line per level,
a progress line about every two seconds, the number of steps and cells with
the time, and the results. This is the output of the default command in a run
on a CPU made for this page, without the progress lines and the line with the
steps and the time:

```text
lattiflow.Simulation(x=(-5, 15), y=(-2.5, 2.5) m, cells=(200, 50) on level 0, levels=2, Units(dx=0.1 m, dt=0.005 s, rho0=1 kg/m^3, tau=0.515, lattice velocity=0.05 (Mach 0.0866), Re=100), device='cpu')
  refined grid: 2 level(s), 106 blocks of 16 x 16 cells, 27136 cells (the uniform grid of level 1 would have 53248)
  level 0: cell size 0.1 m (10 cells across ref_length), time step 0.005 s, tau 0.515, 8704 cells
  level 1: cell size 0.05 m (20 cells across ref_length), time step 0.0025 s, tau 0.53, 18432 cells within x=(-2.2, 12.2), y=(-1.6, 1.6) m
  boundary layers added outside the domain to fill whole blocks (level-0 cells; they hold no fluid): x: 3 below, 3 above; y: 6 below, 6 above
drag coefficient 2.058 (mean), lift coefficient +-0.552
Strouhal number St = f D / U = 0.239  (blockage D/H = 0.20)
saved cylinder_refined_si.png
```

The refined region is the box rounded outwards to whole blocks: level 1
reaches from $x = -2.2$ to 12.2 and from $y = -1.6$ to 1.6.

It writes `cylinder_refined_si.png` in the current folder, and with `--gif`
also the animation.

## References

This page names no paper: the reference is the uniform grid. The paper for
the Strouhal number of a cylinder is on the page
[flow past a cylinder](cylinder.md#references).

## See also

- Guides: [grid refinement](../user-guide/grid-refinement.md#with-simulation-in-your-own-units)
  for `refine=`, what `Simulation` does on a refined grid, and the comparison
  with the uniform grid; [physical units](../units-guide.md#refined-grids);
  [how a curved wall is placed on a refined grid](../algorithms/refined_step.md#curved-walls);
  the [quick start](../getting-started/quickstart.md), whose first simulation
  is this flow on a uniform grid.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`force <lattiflow.units.Simulation.force>`,
  {py:meth}`velocity <lattiflow.units.Simulation.velocity>`,
  {py:meth}`level_map <lattiflow.units.Simulation.level_map>`,
  {py:meth}`cell_size <lattiflow.units.Simulation.cell_size>`,
  {py:attr}`blocks <lattiflow.units.Simulation.blocks>`,
  {py:func}`lattiflow.circle`, {py:class}`lattiflow.runner.Runner`,
  {py:func}`lattiflow.post.strouhal`, {py:func}`lattiflow.viz.vorticity`.
- Related: [flow past a cylinder](cylinder.md), the same flow on a uniform
  grid; the [cylinder on a refined grid](cylinder_refined.md) with
  `RefinedSolver` in lattice units; the
  [immersed cylinder on a refined grid](cylinder_refined_ibm.md); the
  [double-diffusive wake on a refined grid](double_diffusive_wake.md); the
  notebook [N07, refined grids](../../notebooks/N07_refined_grids.ipynb).
- Source: [examples/cylinder_refined_si.py](../../examples/cylinder_refined_si.py)
