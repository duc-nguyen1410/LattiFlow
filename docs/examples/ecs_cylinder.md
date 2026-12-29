# Unstable steady wake and its eigenmode

At Re = 100 the steady wake behind a cylinder is unstable, and time stepping
only shows vortex shedding. `examples/ecs_cylinder.py` finds the steady wake
by Newton–Krylov and its leading eigenvalues by Arnoldi, and compares the
length of the recirculation and the leading eigenvalue with the
spectral-element code nekecs. A second script finds the shedding cycle as a
periodic orbit. These runs are made for a GPU.

![Steady wake at Re = 100 found by Newton and its leading eigenmode](../ecs_cylinder_mode.png)

*Vorticity of the steady wake at Re = 100 with the edge of the recirculation
(top), and the real and imaginary parts of its leading eigenmode. Drawn by
`examples/ecs_cylinder_mode.py --D 20` from the output of a run with 20 cells
across the diameter (the second and third commands under [Run it](#run-it)).*

## Problem formulation

A cylinder of diameter $D$ stands in a stream of speed $U$. With lengths in
$D$, velocities in $U$ and times in $D / U$ the flow obeys

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0,
  \qquad Re = \frac{U D}{\nu} .
$$

A steady solution exists at every $Re$: a wake that is symmetric about the
axis, with a closed recirculation behind the cylinder. Above a critical
Reynolds number it is unstable, and time stepping leaves it. The script finds
and tests it directly:

1. **Newton–Krylov** (`ecs.newton`) solves $x = F^T(x)$. The state $x$ holds
   the populations of all fluid cells, and $F^T$ is the flow map: $T$ time
   steps of the solver from the state $x$. This is the Jacobian-free
   Newton–Krylov method (Knoll & Keyes 2004) applied to a time stepper.
2. **Arnoldi** (`ecs.stability`, after Arnoldi 1951) finds the leading
   eigenvalues $\mu$ of the Jacobian of $F^T$ at that state. A disturbance
   that grows as $e^{\lambda t}$ has $\mu = e^{\lambda T}$, so
   $\lambda = \ln \mu / T$. The script prints $\lambda$ in units of $U / D$:
   the real part is the growth rate, the imaginary part the angular
   frequency.

The script gives `lf.Simulation` the viscosity $1 / Re$, with lengths in $D$
and velocities in $U$. The number of cells across the diameter sets the cell
size, and the inflow speed in cells per step the time step. `lattiflow.ecs`
takes this simulation.

| | |
|---|---|
| Domain | $-14.5 \le x \le 44.5$, $\lvert y \rvert \le 24.5$: 59 $D$ long and 49 $D$ wide, the cylinder at the origin. This is the domain of the nekecs case |
| Grid | 20 cells across the diameter (`--diameter`): 1180 × 980 cells, lattice D2Q9 |
| Inlet and the two side faces | given velocity $(1, 0)$ in units of $U$ |
| Outlet | given pressure, $p = 0$ (kind `"pressure"`) |
| Cylinder | a circle of diameter $D$ with the interpolated wall (`method="interpolated"`) |
| Reynolds number | $Re = 100$ (`--re`) |
| Inflow speed | $U$ = 0.1 cells per step (`--velocity`): a Mach number of 0.173, and $D / U = 200$ steps for 20 cells |
| Viscosity | $1 / Re = 0.01$ in units of $U D$ (relaxation time 0.56) |
| First guess for Newton | 60 $D / U$ of time stepping from the uniform flow $(1, 0)$ (`--warmup`) |
| Flow-map time | $T = 1\, D / U$ (`--period`), made an odd number of steps: 201 |
| Newton | tolerance $10^{-10}$ of the norm of the state (`--tol`), 60 Krylov vectors (`--krylov`), at most 8 iterations (`--newton-iter`) |
| Arnoldi | at most 80 steps (`--arnoldi`), until 4 modes have a residual below $10^{-6}$ |
| Unknowns | 10 365 912 for 20 cells across the diameter |

With `--refine 1` or `--refine 2` the cells of `--diameter` are kept only in
boxes around the cylinder and its wake: $-3 \le x \le 20$, $|y| \le 3$, and for
the second level also $-1.5 \le x \le 8$, $|y| \le 1.5$. Outside a box the
cells are twice as large. The domain is then rounded up to whole blocks of 16
cells.

The grid, the boundaries and the cylinder:

```{literalinclude} ../../examples/ecs_cylinder.py
:language: python
:start-at: "# ---- geometry: nekecs domain"
:end-before: steps_per_unit = 1 / sim.units.dt
```

Newton, from the state after the warm-up:

```{literalinclude} ../../examples/ecs_cylinder.py
:language: python
:start-at: fmap = ecs.FlowMap(sim)
:end-before: t_newton = time.time() - t
```

After Newton the script makes checks that do not use Newton. It applies the
flow map 1, 2, 4 and 8 times and a single time step, and prints how far the
state moves. It prints the largest antisymmetric part of the cross-stream
velocity on the axis, which is zero for a symmetric wake. It prints the
recirculation length, from the rear of the cylinder to the point on the axis
where the streamwise velocity changes sign, and the drag coefficient.

Then Arnoldi:

```{literalinclude} ../../examples/ecs_cylinder.py
:language: python
:start-at: st = ecs.stability(fmap, r.x, steps
:end-before: log.info(f"Arnoldi
:dedent: 4
```

**The shedding cycle as a periodic orbit.** `examples/ecs_cylinder_orbit.py`
sets up the same domain and grid. It steps in time from a uniform flow with a
small kick until the shedding is regular (150 $D / U$), estimates the period
from the upward zero crossings of the cross-stream velocity 3 $D$ behind the
cylinder, and gives this to `ecs.newton` with `search_period=True`: Newton
then solves for the state and the period together. Arnoldi gives the Floquet
multipliers of the orbit.

## Reference

The reference is [nekecs](https://github.com/duc-nguyen1410/nekecs), a
spectral-element code built on Nektar++, on the same domain with
$\mathbf u = (1, 0)$ on the inlet and the side faces and $p = 0$ at the
outlet. The docstrings of the two scripts quote these values from its
documentation:

| Quantity at Re = 100 | nekecs |
|---|---|
| Recirculation length of the steady wake | 6.19 $D$ |
| Leading eigenvalue of the steady wake | $\lambda = 0.127049 \pm 0.740684\,i$ in $U / D$ |
| Period of the shedding orbit | $T = 5.98417083\ D / U$ ($St = 0.167108$) |
| Floquet multipliers of the orbit | 1 (shift along the orbit), 0.649, $0.579 \pm 0.146\,i$ |

The values are as quoted in the repository. They were not read in nekecs
again for this page.

## Result

**Steady wake**, `examples/ecs_cylinder.py`:

| Case | LattiFlow | nekecs | Difference | Number from |
|---|---|---|---|---|
| 20 cells across the diameter, $T = 1\, D / U$: recirculation length | 6.35 $D$ (6.351 in the log) | 6.19 $D$ | +2.6 % | [ECS guide](../ecs-guide.md), section 4.7 |
| The same run: leading eigenvalue in $U / D$ | $0.1242 \pm 0.7311\,i$ ($0.124253 \pm 0.731110\,i$ in the log) | $0.1270 \pm 0.7407\,i$ | growth −2.2 %, frequency −1.3 % | the same two files |
| The same run: Newton | converged in 6 iterations; residual $5.1 \cdot 10^{-11}$ of the norm of the state | | | own run |
| The same run: antisymmetric part of $v$ on the axis | $2.3 \cdot 10^{-9}\, U$ | | | the same run |
| 32 cells across the diameter, $T = 2\, D / U$: leading eigenvalue in $U / D$ | $0.12531 \pm 0.73337\,i$ | $0.1270 \pm 0.7407\,i$ | growth −1.4 %, frequency −1.0 % | [ECS guide](../ecs-guide.md), section 4.7 |

The run is of 15 December 2026 on the workstation GPU, with a version of the
script that did not yet print the drag coefficient. The Ritz residual of the leading pair
in that run is $1.4 \cdot 10^{-4}$ after 80 Arnoldi steps.

**The same wake on a refined grid.** The ECS guide compares two runs with 32
cells across the diameter on the finest level, one uniform and one with
`--refine 1` (the fifth command under [Run it](#run-it), and the same without
`--refine 1`). The numbers are those of its section 4.7:

| | Uniform | Two levels | Difference |
|---|---|---|---|
| Cells | 2 960 384 | 869 120 | 29 % of the cells |
| Drag coefficient | 1.1088 | 1.1089 | +0.01 % |
| Recirculation length in $D$ | 6.331 | 6.331 | below 0.01 % |
| $\lambda$ in $U / D$ | $0.12531 \pm 0.73337\,i$ | $0.12532 \pm 0.73342\,i$ | +0.01 %, +0.01 % |
| Relative residual of Newton, 7 iterations | $3.5 \cdot 10^{-11}$ | $2.4 \cdot 10^{-11}$ | |

The two grids agree with each other far better than with nekecs, so the
difference from nekecs does not come from the refinement.

**Shedding orbit**, `examples/ecs_cylinder_orbit.py`, 20 cells across the
diameter:

| Case | Period in $D / U$ | Strouhal number | From nekecs, 5.98417 | Number from |
|---|---|---|---|---|
| Uniform grid, outlet `pressure` (the default) | 5.99953 | 0.166680 | +0.26 % | [validation list](../resources/validation.md) |
| Uniform grid, `--outlet pressure_extrapolated` | 6.00049 | 0.166653 | +0.27 % | own run |
| `--refine 1 --outlet pressure_extrapolated` | 5.99915 | 0.166690 | +0.25 % | own run |

Newton converged in 2 iterations in each of the three runs, to a residual
between $4 \cdot 10^{-12}$ and $2 \cdot 10^{-11}$ of the norm of the state.
The differences of the last two rows are computed here.

```{note}
The Floquet multipliers of the orbit do not yet match nekecs. The multiplier
of the shift along the orbit comes out as 1 (0.999999 in the second run of
the table). Sound modes of the lattice Boltzmann method lie above the
physical multipliers, and Arnoldi finds them first; 0.649 and
$0.579 \pm 0.146\,i$ of nekecs are not reached. This is an open item of the
[ECS guide](../ecs-guide.md), section 10.
```

The ECS guide follows both solutions in the Reynolds number with
[docs/ecs/cylinder_branches.py](../ecs/cylinder_branches.py) (its section
4.8): the steady wake loses its stability at $Re_c = 45.74$ with
$St_c = 0.1182$, against 46.05 and 0.1191 from nekecs.

![Cylinder wake: leading eigenvalue of the steady wake against Re, and the Strouhal numbers of the linear mode and of the shedding orbit](../ecs/cylinder_branches.png)

*From the [ECS guide](../ecs-guide.md) (its Figure 5), made by
[docs/ecs/cylinder_branches.py](../ecs/cylinder_branches.py) with 20 cells
across the diameter. Left: growth rate of the leading eigenvalue of the
steady wake; the dashed line is the Hopf point. Right: frequency of that
eigenvalue (circles) and of the shedding orbit (squares).*

The same two branches on a refined grid, with 20 cells across the diameter
around the cylinder and in the wake and 10 elsewhere (`--refine 1 --outlet
pressure_extrapolated`), from Re 40 to 100:

![Cylinder wake on the uniform grid and on two levels: growth rate and Strouhal numbers, and their differences from nekecs](../ecs/cylinder_branches_refined.png)

*Top: growth rate and Strouhal numbers of nekecs (lines), of the uniform grid
(filled symbols) and of two levels (open symbols). Bottom: the differences
from nekecs.*

From Re 60 on the two grids agree to 0.0002 $U/D$ in the growth rate, 0.03 %
in the frequency and 0.08 % in the period, with 30 % of the values in the
state. At lower Re they differ, and $Re_c$ is 45.87 on two levels, because the
outlet is another one: with the outlet of the uniform run the refined grid
gives $Re_c = 45.73$ and the same eigenvalues and periods as the uniform grid.
The numbers at each Re are in section 4.8 of the guide.

## Run time

Times measured for these scripts on a GPU, with the source of each.
The workstation ran other jobs at the same time, so the times are indicative.

| Run | Hardware | Parts | Whole script | Number from |
|---|---|---|---|---|
| `ecs_cylinder.py`, 20 cells across the diameter | the workstation GPU, with CuPy | warm-up 62 s, Newton 426 s, Arnoldi 66 s | 604 s | own run |
| The same | a GPU (not named), with CuPy | | about 7 min | card of the [examples page](index.md), [validation list](../resources/validation.md) |
| `ecs_cylinder.py --diameter 32 --period 2`, uniform and with `--refine 1` | the workstation GPU | Newton 1715 s and 413 s, Arnoldi 511 s and 101 s | | [ECS guide](../ecs-guide.md), section 4.7 |
| `ecs_cylinder_orbit.py`, 20 cells across the diameter | the workstation GPU, with CuPy | time stepping 109 s, Newton 469 s, Arnoldi 158 s | 750 s | own run |
| The same | a GPU (not named) | | about 25 min | [validation list](../resources/validation.md) |

On two levels Newton is 4.2 times and Arnoldi 5.0 times faster than on the
uniform grid of the same finest cell size (third row).

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). `lattiflow.ecs` needs
SciPy. On a GPU the Krylov vectors are kept on the GPU when CuPy is
installed. The pictures need `matplotlib`. No short run on a CPU is stated
for these scripts: with 8 cells across the diameter at Re = 100 the
relaxation time is 0.524 and the time stepping is not stable.

```bash
python examples/ecs_cylinder.py --device gpu
python examples/ecs_cylinder.py --diameter 20 --modes 10 --device gpu
python examples/ecs_cylinder_mode.py --D 20
python examples/ecs_cylinder_modes.py --D 20
python examples/ecs_cylinder.py --diameter 32 --refine 1 --period 2 --newton-iter 12 --krylov 40 --arnoldi 55 --device gpu
```

The first command is the default: 20 cells across the diameter, one mode
saved. The second saves 10 modes; the third draws the figure at the top of
this page from its output, and the fourth draws the 10 modes. The fifth is
the run on two levels of the ECS guide.

The shedding orbit, on a uniform grid and on two levels, and the Floquet
multipliers again from a saved orbit with more Arnoldi steps:

```bash
python examples/ecs_cylinder_orbit.py --diameter 20 --device gpu
python examples/ecs_cylinder_orbit.py --diameter 20 --refine 1 --outlet pressure_extrapolated --device gpu
python examples/ecs_cylinder_orbit.py --state cyl_orbit_D20 --arnoldi 120 --device gpu
```

On two levels the coarse cells have a relaxation time of 0.53, too close to
1/2 for the outlet `pressure`; the second command therefore uses
`pressure_extrapolated`.

Options of `ecs_cylinder.py`:

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--diameter` | `20` | cells across the diameter, on the finest level |
| `--refine` | `0` | 1 or 2: finer levels around the cylinder and its wake |
| `--velocity` | `0.1` | inflow speed in cells per step |
| `--re` | `100` | Reynolds number |
| `--warmup` | `60` | time stepping before Newton, in $D / U$ |
| `--period` | `1` | flow-map time $T$ in $D / U$ |
| `--tol` | `1e-10` | tolerance of Newton, relative to the norm of the state |
| `--krylov` | `60` | Krylov vectors per Newton iteration |
| `--newton-iter` | `8` | largest number of Newton iterations |
| `--arnoldi` | `80` | largest number of Arnoldi steps; 0 skips the stability |
| `--modes` | `1` | leading modes to save, one per conjugate pair |
| `--tag` | none | suffix of the name of the output folder |

`ecs_cylinder_orbit.py` has `--device`, `--diameter`, `--refine`,
`--velocity`, `--re`, `--tol`, `--krylov` and `--newton-iter` with the same
meaning (the tolerance is `1e-9`), and:

| Option | Default | Meaning |
|---|---|---|
| `--outlet` | `pressure` | kind of the outlet: `pressure` or `pressure_extrapolated` |
| `--warmup` | `150` | time stepping before the probe, in $D / U$ |
| `--probe-periods` | `6` | shedding periods for the estimate of the period |
| `--arnoldi` | `40` | largest number of Arnoldi steps; 0 skips the multipliers |
| `--state FOLDER` | off | results folder of an earlier run: only the Floquet multipliers |

`ecs_cylinder_mode.py` and `ecs_cylinder_modes.py` have `--re` (100), `--D` (20),
`--tag`, `--xlim` and `--ylim`: the Reynolds number, the diameter and the suffix
that name the folder, and the part of the domain to draw, in $D$.

`ecs_cylinder.py` prints a log with the time of each line, and writes it to
the output folder. These lines are from the run of the first row of the
result table, without the times and the lines of each Newton iteration:

```text
lattiflow.Solver(shape=(1180, 980), lattice='D2Q9', tau=0.56, device='gpu', precision='double')  D=20 U=0.1 Re=100.0 nu=0.02000 tau=0.5600 Ma=0.173, 200 steps per D/U
state size 10365912, flow map 201 steps = 1.0050 D/U, tol 5.339e-08 (relative 1e-10)
Newton converged in 6 steps, 426 s; relative residuals 4.11e-04, 2.14e-05, 3.64e-07, 2.16e-08, 2.75e-09, 3.62e-10, 5.05e-11
symmetry: max |v(y) + v(-y)| / U on the centreline 2.29e-09; recirculation length 6.351 D (nekecs 6.19 D)
Arnoldi 66 s; leading eigenvalues (D/U units):
  +0.124253 -0.731110i   |mu| 1.133006   residual 1.4e-04
  +0.124253 +0.731110i   |mu| 1.133006   residual 1.4e-04
nekecs: +0.127049 +- 0.740684i
```

That run was made before the script used `Simulation`. The script as it is now
describes the `Simulation` in its first lines and prints the drag coefficient
at the end of the line that begins with `symmetry`. Both forms solve the same
problem in the same cells: with 8 cells across the cylinder, and with 16 on a
refined grid (`--re 40`), they print the same digits.

It writes the folder `cyl_re<Re>_D<diameter>/` in the current folder, here `cyl_re100_D20/`
(with `--refine` also `_refine<levels>` at the end): `log.txt`, `results.json`,
`state.npy` (the steady state), `leading_mode.npy` and `fields.npz` (the
velocity of the steady wake and of the modes). The two plotting scripts write
`mode.png` and `modes.png` there. `ecs_cylinder_orbit.py` writes
`cyl_orbit_D20/` with `log.txt`, `results.json` and `state.npy`.

## References

Arnoldi, W. E. (1951). The principle of minimized iterations in the solution
of the matrix eigenvalue problem. *Quarterly of Applied Mathematics* **9**(1),
17–29. [doi:10.1090/qam/42792](https://doi.org/10.1090/qam/42792)

Knoll, D. A. & Keyes, D. E. (2004). Jacobian-free Newton–Krylov methods: a
survey of approaches and applications. *Journal of Computational Physics*
**193**(2), 357–397.
[doi:10.1016/j.jcp.2003.08.010](https://doi.org/10.1016/j.jcp.2003.08.010)

Software: [nekecs](https://github.com/duc-nguyen1410/nekecs), the
spectral-element reference for the cylinder.

## See also

- Guides: [exact coherent structures in brief](../workflows/ecs-usage.md) for
  the order of the calls; the [ECS guide](../ecs-guide.md) for the flow map
  (section 2), Newton–Krylov and periodic orbits (section 3), Arnoldi and
  this validation (section 4), the bifurcation diagram of the wake (section
  4.8) and the open items (section 10); the
  [algorithm page](../algorithms/ecs.md).
- Related: [onset of convection by Newton and Arnoldi](ecs_onset.md), a
  short example of the same two calls that runs on a CPU;
  [flow past a cylinder](cylinder.md), the shedding by time stepping.
- Source: [examples/ecs_cylinder.py](../../examples/ecs_cylinder.py),
  [examples/ecs_cylinder_mode.py](../../examples/ecs_cylinder_mode.py),
  [examples/ecs_cylinder_modes.py](../../examples/ecs_cylinder_modes.py),
  [examples/ecs_cylinder_orbit.py](../../examples/ecs_cylinder_orbit.py)
