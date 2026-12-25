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
run, outlet kind `"pressure_extrapolated"` as in the script.

For the flow itself, the Strouhal number of this channel against that of a
cylinder without walls, see [flow past a cylinder](cylinder.md).

## Result

| Quantity, after 150 $D / U$ | Cells per diameter at the cylinder | Refined grid | Uniform grid | Difference | Number from |
|---|---|---|---|---|---|
| Number of cells | 20 | 27 136 | 41 004 | 66 % of the cells | [grid refinement guide](../user-guide/grid-refinement.md) |
| Mean drag coefficient | 20 | 2.0781 | 2.0737 | 0.2 % | the same guide |
| Lift amplitude | 20 | 0.4786 | 0.4766 | 0.4 % | the same guide |
| Strouhal number | 20 | 0.2386 | 0.2388 | 0.1 % | the same guide |
| Number of cells | 40 | 44 032 | 162 004 | 27 % of the cells | the same guide |
| Mean drag coefficient | 40 | 2.0670 | 2.0688 | 0.1 % | the same guide |
| Lift amplitude | 40 | 0.4904 | 0.4895 | 0.2 % | the same guide |
| Strouhal number | 40 | 0.2389 | 0.2398 | 0.4 % | the same guide |

The guide states the differences of the drag, the lift and the Strouhal
number; the shares of the cells are computed here from the two columns. All
rows have the wall of the cylinder at its exact position, the default. The
guide has the same comparison with a staircase wall, and notes that the drag
oscillates more on the refined grids: its amplitude is 0.071 against 0.060
with 20 cells per diameter and 0.069 against 0.050 with 40.

The default command runs 60 $D / U$ only. It prints a drag coefficient of
2.058 and a Strouhal number of 0.239; the lift amplitude has not settled by
then (docstring of `examples/cylinder_refined_si.py`).

The test `test_cylinder_refined_si` runs 10 $D / U$ and passes if the grid has
27 136 cells on 2 levels and the drag coefficient lies between 1.5 and 2.6
(measured: 1.922, at the start of the run; comment in
`python/tests/test_examples.py`).

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/cylinder_refined_si.py` | 8 CPU threads of a workstation that ran other jobs | 2 levels, 27 136 cells | 60 $D / U$ | about 20 s | docstring of `examples/cylinder_refined_si.py`, card of the [examples page](index.md) |
| LattiFlow, two levels | GPU, RTX 2000 Ada | 2 levels, 27 136 cells | 150 $D / U$ | 11.1 s (7.5 s in the solver) | [cylinder_refined_si_runs.txt](../user-guide/cylinder_refined_si_runs.txt), `refined10_L1_interpolated` |
| LattiFlow, uniform, 20 cells per diameter | GPU, RTX 2000 Ada | 41 004 cells | 150 $D / U$ | 7.0 s (5.0 s in the solver) | the same file, `uniform20_interpolated` |
| LattiFlow, three levels | GPU, RTX 2000 Ada | 3 levels, 44 032 cells | 150 $D / U$ | 21.0 s (16.1 s in the solver) | the same file, `refined10_L1L2_interpolated` |
| LattiFlow, uniform, 40 cells per diameter | GPU, RTX 2000 Ada | 162 004 cells | 150 $D / U$ | 28.9 s (26.1 s in the solver) | the same file, `uniform40_interpolated` |
| LattiFlow, two levels | 8 cores of an AMD EPYC 7763 | 2 levels, 27 136 cells | 150 $D / U$ | 4.8 s (3.6 s in the solver) | the same file, `refined10_L1_interpolated` |
| LattiFlow, uniform, 20 cells per diameter | 8 cores of an AMD EPYC 7763 | 41 004 cells | 150 $D / U$ | 11.5 s (10.0 s in the solver) | the same file, `uniform20_interpolated` |
| LattiFlow, three levels | 8 cores of an AMD EPYC 7763 | 3 levels, 44 032 cells | 150 $D / U$ | 10.1 s (8.8 s in the solver) | the same file, `refined10_L1L2_interpolated` |
| LattiFlow, uniform, 40 cells per diameter | 8 cores of an AMD EPYC 7763 | 162 004 cells | 150 $D / U$ | 76.9 s (74.1 s in the solver) | the same file, `uniform40_interpolated` |

Double precision throughout. With two extra levels the refined grid takes
62 % of the solver time of the uniform grid that is as fine at the cylinder on
the GPU, and 12 % on the CPU (computed here from the rows above). With one extra
level it takes 36 % on the CPU. On the GPU the uniform grid is then faster on
this small case, although it has 1.5 times the cells: there a cell of a
refined grid costs more ([grid refinement guide](../user-guide/grid-refinement.md)).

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
  grid; the [cylinder on a refined grid](cylinder_refined.md), compared with
  a uniform grid of the same cell size at the cylinder; the
  [immersed cylinder on a refined grid](cylinder_refined_ibm.md); the
  [double-diffusive wake on a refined grid](double_diffusive_wake.md); the
  notebook [N07, refined grids](../../notebooks/N07_refined_grids.ipynb).
- Source: [examples/cylinder_refined_si.py](../../examples/cylinder_refined_si.py)
