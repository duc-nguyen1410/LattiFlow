# Cylinder on a refined grid

The flow past a cylinder at Re = 100 is computed twice: on a uniform fine
grid, and on a coarse grid with finer blocks around the cylinder and its wake.
The script prints the wake velocity, the Strouhal number, the number of cells
and the solver time of both runs next to each other.

![Vorticity behind a cylinder on a refined grid, with the outlines of the blocks](../cylinder_refined.gif)

*Vorticity on the refined grid with two levels during the second half of a
run of 60 $D / U$, saved with `--gif` (the second command under
[Run it](#run-it)). The squares are the blocks of 16 × 16 cells; the darker
ones are the finer level. The still picture
[cylinder_refined.png](../cylinder_refined.png) is of a run with four levels.*

## Problem formulation

A cylinder of diameter $D$ stands in a channel, and fluid enters at the speed
$U$. The one input is the Reynolds number $Re = U D / \nu$. With lengths in
$D$, velocities in $U$ and times in $D / U$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0 .
$$

The script gives lengths in $D$ and velocities in $U$, as in these equations,
and `lf.Simulation` chooses the time step. The coarsest grid (level 0) is split
into blocks of 16 × 16 cells, and every block that a refinement box touches is
refined. Each finer level halves the cell size and the time step.

| | |
|---|---|
| Domain | a channel 24 $D$ long and 6 $D$ high (blockage 1/6), with the boundary cells of the coarse grid, one layer $D / 16$ wide on each side; the cylinder 5 $D$ from the inlet, $D / 32$ off the centre line so that the shedding starts |
| Uniform grid | 32 cells across the diameter: 766 × 190 = 145 540 cells with the boundary cells, lattice D2Q9 |
| Refined grid, level 0 | 16 cells across the diameter: 384 × 96 cells with the boundary cells |
| Level 1 (32 cells per diameter) | a box from 2 $D$ in front of the cylinder to 2 $D$ before the outlet, 4 $D$ high |
| Level 2 (64 cells per diameter), with `--levels 3` or `4` | a box 4 $D$ long and 3 $D$ high around the cylinder |
| Level 3 (128 cells per diameter), with `--levels 4` | a box 2 $D$ × 2 $D$ on the cylinder |
| Face `x-`, the inlet | given velocity $\mathbf u = (U, 0)$ |
| Face `x+`, the outlet | given pressure (kind `"pressure_extrapolated"`) |
| Faces `y-`, `y+` | free slip: symmetry planes, so no boundary layers grow along them |
| Cylinder | the cells whose centre lies inside the circle are wall cells (`method="staircase"`) |
| Initial state | $\mathbf u = (U, 0)$ everywhere |
| Reynolds number | $Re = 100$ (`--re`) |
| Inflow | $U$ = 0.06 cells per time step, on every level (`lattice_velocity=0.06`) |
| Viscosity | $\nu = 1 / Re = 0.01$ |
| Length of the run | 4000 level-0 time steps = 15 $D / U$ (`--steps`); the uniform grid makes twice as many steps |

`--levels` is the resolution option. The coarsest grid itself is fixed,
because the refinement boxes are placed on its blocks. With the default two
levels the cells at the cylinder have the size of the cells of the uniform
grid.

Both runs are set up by the same function. The refined one has one more
argument, `refine`, a list of boxes, each a lower corner, an upper corner and a
level:

```{literalinclude} ../../examples/cylinder_refined.py
:language: python
:start-at: "def channel("
:end-before: "def strouhal("
```

Both runs record the velocity at a point 2 $D$ behind the cylinder during the
second half of the run. From it the script prints the mean streamwise
velocity over $U$ (negative inside the recirculation zone), the peak-to-peak
range of the cross-stream velocity over $U$, and the Strouhal number
$St = f D / U$ of the shedding, counted from the upward zero crossings of the
cross-stream velocity. With fewer than three crossings the wake does not shed
yet and the script prints `nan`.

### Adaptive refinement: levels that follow the wake

With `--adaptive` the refined grid gets no boxes. One call,
`set_adaptive_refinement`, puts the finer levels, up to `--levels`, where the
velocity changes quickly from cell to cell, and the blocks move with the vortices
([guide](../user-guide/grid-refinement.md#adaptive-refinement)):

```{literalinclude} ../../examples/cylinder_refined.py
:language: python
:start-at: "ref = channel(16"
:end-before: "M = 1"
```

![Vorticity behind the cylinder, with the outlines of blocks that follow the vortices](../cylinder_refined_follow.gif)

*Vorticity with `--adaptive` and three levels in the second half of a run of
60 $D / U$, saved with `--gif` (the last command under [Run it](#run-it)). The
smallest blocks (64 cells per diameter) are at the cylinder and on the young
vortices.*

## Reference

The reference is the uniform grid of the same run: the two grids have the same
cell size at the cylinder, so the refined run should give the same numbers
with fewer cells. The comparison is between grids. The channel is 6 $D$ high,
so these numbers are not those of a cylinder in an unbounded stream, and the
repository holds no published value for this channel.

## Result

All runs in double precision, with two levels unless the row says otherwise.

| Case | Uniform grid | Refined grid | Difference | Number from |
|---|---|---|---|---|
| Cells | 145 540 | 95 232 in 372 blocks | 65 % of the uniform grid | every run with two levels |
| Default, 15 $D / U$: mean $u / U$ at the probe | −0.3822 | −0.3823 | | own run, GPU |
| Default: range of $v / U$ at the probe; the wake does not shed yet, $St$ is printed as `nan` | 0.0174 | 0.0180 | | the same run |
| `--steps 16000`, 60 $D / U$: $St$ | 0.1843 | 0.1843 | 0 | own run, GPU |
| `--steps 16000`: range of $v / U$ | 1.3234 | 1.3232 | −0.02 % | the same run |
| `--steps 30000`, 112 $D / U$: $St$ | 0.1918 | 0.1919 | +0.05 % | own run, GPU |
| `--steps 30000`: range of $v / U$ | 1.3660 | 1.3668 | +0.06 % | the same run |
| `--steps 30000 --levels 4`: cells | 145 540 | 181 248 in 708 blocks | 125 % of the uniform grid | own run, GPU |
| `--steps 30000 --levels 4`: $St$ | 0.1918 | 0.1932 | +0.7 % | the same run |
| `--steps 30000 --levels 4`: range of $v / U$ | 1.3660 | 1.3510 | −1.1 % | the same run |
| `--steps 16000 --levels 3 --adaptive`: cells at the end | 145 540 | 133 632 in 522 blocks | 92 % of the uniform grid | own run, GPU |
| `--steps 16000 --levels 3 --adaptive`: $St$ | 0.1843 | 0.1852 | +0.5 % | the same run |
| `--steps 16000 --levels 3 --adaptive`: range of $v / U$ | 1.3234 | 1.3164 | −0.5 % | the same run |
| Short run of the test (`--steps 1000`): mean $u / U$ | 0.3360 | 0.3379 | | own run, CPU |

The differences are computed here from the two columns.

In the default run the wake is still symmetric: it has not started to shed,
and the script says so. The run of 16 000 steps and the run of 30 000 steps
give different numbers on both grids alike: the mean velocity at the probe is
−0.066 in the shorter run and +0.095 in the longer one, so the wake is not
yet the same in the two halves that are measured.

With four levels the cylinder has 128 cells across its diameter, four times as
many as on the uniform grid, and with `--adaptive` and three levels 64, twice as
many. These rows compare two resolutions; the rows with two levels compare two
grids of the same cell size at the cylinder. Drag and lift with levels that
follow the wake, against grids of the same cell size at the cylinder, are in the
[guide](../user-guide/grid-refinement.md#adaptive-refinement).

## Run time

Times measured for this case, with the source of each.

| Run | Hardware | Wall time | Number from |
|---|---|---|---|
| Default, both grids | 8 cores of an AMD EPYC 7H12, double precision, built from source | 8.5 s | own run |
| `--steps 16000`, both grids | the same | 31 s | own run |
| `--levels 4 --steps 30000`, both grids | the same | 122 s | own run |
| `--steps 16000`: solver time of the uniform and of the refined grid | the same | 20.8 s and 8.0 s | own run |
| Default: the same two times | the workstation GPU, double precision, while other jobs ran | 4.6 s and 7.1 s | own run |
| `--steps 16000`: the same two times | the same | 30.5 s and 45.9 s | own run |

On the CPU the refined grid is faster: it has 65 % of the cells, and the refined
solver computes the 16 cells of a row together ([rows on a
CPU](../algorithms/refined_step.md#rows-on-a-cpu)). On the GPU these grids are
too small for that: the extra kernel launches of the refined solver take most of
the time ([performance](../resources/performance-details.md)).

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/cylinder_refined.py
```

The longer run in which the wake sheds, with the animation shown above (about
50 frames), and the run with four levels, for a GPU:

```bash
python examples/cylinder_refined.py --steps 16000 --gif cylinder_refined.gif
python examples/cylinder_refined.py --levels 4 --steps 30000 --device gpu
```

Adaptive refinement, with the second animation:

```bash
python examples/cylinder_refined.py --adaptive --levels 3 --steps 16000 --gif cylinder_refined_follow.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single`; `single` needs a build that includes single precision |
| `--re` | `100` | Reynolds number |
| `--steps` | `4000` | level-0 time steps |
| `--levels` | `2` | number of levels: 2, 3 or 4 |
| `--adaptive` | off | adaptive refinement: no boxes, the finer levels follow the wake |
| `--gif PATH` | off | also save an animation of the vorticity on the refined grid |
| `--vtk PREFIX` | off | write a ParaView time series of the refined run: `PREFIX.pvd` and one file per level, 30 snapshots |

The script prints progress lines for each grid and then the table of results.
These are the lines of the second command, from the run in the table
above:

```text
Re = 100, 16000 level-0 steps, double on gpu
            wake u/U  wake v p-p/U      St     cells  solver s
uniform      -0.0657        1.3234  0.1843    145540     30.54
refined      -0.0663        1.3232  0.1843     95232     45.93
refined grid: 2 levels, 372 blocks, 65% of the uniform grid's cells
saved cylinder_refined.png
```

It writes `cylinder_refined.png` in the current folder, the vorticity with the
outlines of the blocks, and with `--gif` also the animation.

## See also

- Guides: [grid refinement](../user-guide/grid-refinement.md), with the
  picture of the run with four levels;
  [ParaView output](../user-guide/paraview-output.md) for `--vtk`; the
  [validation list](../resources/validation.md).
- API: {py:class}`lattiflow.VtkSeries`.
- Related: [refined grid in your own units](cylinder_refined_si.md), with the
  wall of the cylinder at its exact position and no-slip channel walls;
  [immersed cylinder on a refined grid](cylinder_refined_ibm.md);
  [flow past a cylinder](cylinder.md) on a uniform grid.
- Source: [examples/cylinder_refined.py](../../examples/cylinder_refined.py)
