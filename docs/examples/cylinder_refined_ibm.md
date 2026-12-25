# Immersed cylinder on a refined grid

A cylinder at Re = 100 stands in a channel as an immersed body. The grid is
coarse, with one finer level around the cylinder and its near wake, and the
points that carry the cylinder lie on the finer level. The script prints the
drag coefficient, the amplitude of the lift coefficient and the Strouhal
number. With `--moving` the cylinder is towed through fluid at rest instead.

![Drag and lift of an immersed cylinder on a refined and on a uniform grid, and the force on an oscillating cylinder](../refined_ibm/validation.png)

*From the [guide to immersed bodies on refined grids](../refined-ibm-guide.md)
(its Figure 1), made by
[docs/refined_ibm/plot_validation.py](../refined_ibm/plot_validation.py) for a
set-up close to this example. (a) Drag and lift of the cylinder at Re = 100,
refined grid (dashed) against uniform grid (solid). (b) In-line force on an
oscillating cylinder and its position. The example saves a picture only with
`--snapshot`, the next one.*

![Vorticity behind the immersed cylinder at the end of the default run, with the outlines of the blocks of the two levels](../cylinder_refined_ibm.png)

*The vorticity at the end of the default run, after 20 000 level-0 time steps
($t = 120\, D / U$), in $U / D$ on a fixed range of −3 to 3, sampled on the
level-1 grid. The squares are the 180 blocks of 16 × 16 cells, the darker
ones on level 1; grey: the cylinder. The wake sheds vortices, and they pass
from the finer level to the coarser one near $x = 8.4\, D$. Saved by
`python examples/cylinder_refined_ibm.py --snapshot cylinder_refined_ibm.png`
on a GPU; the run printed the numbers of the first row under
[Result](#result).*

## Problem formulation

A cylinder of diameter $D$ stands in a channel between two walls, and fluid
enters at the speed $U$. With lengths in $D$, velocities in $U$ and times in
$D / U$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u + \mathbf f, \qquad \nabla \cdot \mathbf u = 0,
  \qquad Re = \frac{U D}{\nu} .
$$

$\mathbf f$ is the force of the immersed boundary method. The cylinder is not
cut out of the grid: points on its surface push the fluid next to them to the
velocity of the surface, which is zero for the cylinder at rest and $(U, 0)$
for the towed one. The force of the fluid on the body follows from these
forces.

The script gives lengths in $D$ and velocities in $U$, as in these equations,
and `lf.Simulation` chooses the time step. Level 1 has half the cell size and
half the time step of the coarse grid (level 0).

| | |
|---|---|
| Domain | 384 × 64 level-0 cells: a channel 38.4 $D$ long and 6.4 $D$ high, with its layer of boundary cells |
| Cylinder | diameter 10 level-0 cells = 20 cells of level 1, 6 $D$ from the inlet, $D / 20$ off the centre line; an immersed body (`method="ibm"`) on level 1 |
| Level 1 | a box from 2 $D$ in front of the cylinder to 8 $D$ behind it, 4 $D$ high (`refine=`) |
| Face `x-`, the inlet | given velocity $\mathbf u = (U, 0)$ |
| Face `x+`, the outlet | given pressure (kind `"pressure_extrapolated"`) |
| Faces `y-`, `y+` | walls at rest |
| Initial state | $\mathbf u = (U, 0)$ everywhere |
| Reynolds number | 100, fixed in the script |
| Inflow | $U$ = 0.06 cells per time step, on both levels (`lattice_velocity=0.06`) |
| Viscosity | $\nu = 1 / Re = 0.01$; relaxation times 0.518 on level 0 and 0.536 on level 1 |
| Length of the run | 20 000 level-0 time steps = 120 $D / U$ (`--steps`) |

With `--moving` the fluid starts at rest, the inlet velocity is zero, and the
cylinder starts 4 $D$ from the inlet and moves along the channel at the speed
$U$. The box of level 1 covers its whole path. The run is cut to 4733 time
steps, 28.4 $D$ of path, so that the cylinder stops 6 $D$ before the outlet.

The calls that set this up:

```{literalinclude} ../../examples/cylinder_refined_ibm.py
:language: python
:start-at: "sim = lf.Simulation("
:end-before: "print(f"
```

The force on the cylinder is read every 10 level-0 time steps. From the
second half of the run the script prints the mean drag coefficient
$C_D = 2 F_x / (\rho U^2 D)$, the amplitude of the lift coefficient
$C_L = 2 F_y / (\rho U^2 D)$ as half its peak-to-peak range, and the Strouhal
number $St = f D / U$ from the upward zero crossings of $C_L$. For the towed
cylinder the drag is the force against the motion, and no Strouhal number is
printed.

## Reference

The script holds no reference value. The
[guide to immersed bodies on refined grids](../refined-ibm-guide.md), section
5.2, compares a refined and a uniform grid for a set-up close to this one,
with its own script `docs/refined_ibm/cylinder_re100.py`: the same Reynolds
number, inflow, channel height and cylinder with 20 cells of level 1 across
it, in a channel 24 $D$ long, over 30 000 time steps. Its values for $D$ = 20
are

| Grid | $C_D$ | Lift amplitude | $St$ |
|---|---|---|---|
| uniform, 480 × 128 | 1.8571 | 0.4258 | 0.2198 |
| refined, 2 levels | 1.8504 | 0.4251 | 0.2183 |

Both lie above the values of a cylinder in an unbounded stream because of the
channel walls, as the guide states: the comparison is between grids.

## Result

| Case | $C_D$ | Lift amplitude | $St$ | Number from |
|---|---|---|---|---|
| Default: cylinder at rest, 20 000 time steps | 1.8490 | 0.4297 | 0.2186 | own run, GPU, double precision |
| Refined grid of the guide, section 5.2 | 1.8504 | 0.4251 | 0.2183 | [guide](../refined-ibm-guide.md), file `docs/refined_ibm/re100_D20.csv` |
| Difference of the default from it | −0.08 % | +1.1 % | +0.1 % | computed here |
| `--moving`: towed cylinder, 4730 time steps | 1.4887 | 0.1375 | not printed | own run, GPU, double precision |

The lift amplitude is 1 % larger than in the guide because here the channel
walls have the corner cells that they share with the inlet and the outlet, as
in every `Simulation`, while the guide's script gives these cells to the inlet
and the outlet; with the corners set as in the guide this script prints 1.8497,
0.4252 and 0.2188.

The default has 180 blocks and the towed case 372, each of 16 × 16 cells; in
both the body is on level 1. The towed cylinder moved 283.8 level-0 cells,
which is $U$ times the 4730 time steps.

For the towed cylinder the repository holds no reference. Its run covers 28
diameters of path from rest, and the second half of it is measured.

The test of the example runs 1000 time steps and checks only that the script
ends without an error: the wake has not developed by then.

## Run time

Times measured for this case, with the source of each.

| Run | Hardware | Wall time | Number from |
|---|---|---|---|
| Default | not stated | 55 s | card of the [examples page](index.md), `examples/README.md` |
| Default | the workstation GPU, double precision, while other jobs ran | 187 s | own run |
| `--moving` | the same | 58 s | own run |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md).

```bash
python examples/cylinder_refined_ibm.py
```

The towed cylinder, and the default on a GPU:

```bash
python examples/cylinder_refined_ibm.py --moving
python examples/cylinder_refined_ibm.py --device gpu
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--steps` | `20000` | level-0 time steps |
| `--moving` | off | towed cylinder in fluid at rest |
| `--snapshot PATH` | off | also save a picture of the vorticity at the end (needs `matplotlib`) |

The script prints the grid, progress lines and the results. This is the
output of the default command without the progress lines, from the run
in the table above:

```text
2 levels, 180 blocks, body on level 1, tau_0 = 0.5180, tau_1 = 0.5360
mean C_D (second half) = 1.8490, C_L amplitude = 0.4297
St = 0.2186
```

It writes no file.

## References

Wang, Z., Fan, J. & Luo, K. (2008). Combined multi-direct forcing and
immersed boundary method for simulating flows with moving particles.
*International Journal of Multiphase Flow* **34**, 283–302.
[doi:10.1016/j.ijmultiphaseflow.2007.10.004](https://doi.org/10.1016/j.ijmultiphaseflow.2007.10.004)

This is the forcing scheme of the immersed boundary method, as cited in the
[guide](../refined-ibm-guide.md), section 9.

## See also

- Guides: [immersed bodies on refined grids](../refined-ibm-guide.md) for the
  method, its validation and its limits;
  [bodies](../user-guide/bodies.md);
  [grid refinement](../user-guide/grid-refinement.md).
- API: {py:func}`lattiflow.circle`.
- Related: [cylinder on a refined grid](cylinder_refined.md), the cylinder as
  wall cells; [oscillating cylinder](oscillating_cylinder.md), an immersed
  body with a given motion on a uniform grid;
  [vortex-induced vibration](viv_cylinder.md), an immersed body on a spring.
- Source: [examples/cylinder_refined_ibm.py](../../examples/cylinder_refined_ibm.py)
