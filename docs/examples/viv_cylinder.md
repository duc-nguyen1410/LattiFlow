# Vortex-induced vibration

A cylinder on a spring stands in a stream at Re = 100 and can move across it.
The vortices it sheds push it up and down. The script prints the amplitude of
the motion and its frequency over the natural frequency of the spring.

![Vorticity behind a spring-mounted cylinder that moves across the stream](../viv/viv_cylinder.gif)

*Vorticity and the cylinder during the last 15 $D / U$ of a run with 24 cells
per diameter over 150 $D / U$, saved with `--gif` (the second command under
[Run it](#run-it)). The part shown is $-5 \le x \le 15$, $-4 \le y \le 4$. The
script saves no still picture.*

## Problem formulation

A cylinder of diameter $D$ and mass $m$ per unit length stands in a stream of
speed $U$. A spring of stiffness $k$ holds it, and it can move across the
stream only. With lengths in $D$, velocities in $U$, times in $D / U$ and the
density of the fluid as 1, the fluid obeys

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0,
$$

and the displacement $y$ of the cylinder is that of a mass on a spring driven
by the lift force $F_y$ of the fluid:

$$
m\, \ddot y + c\, \dot y + k\, y = F_y .
$$

The inputs are four numbers:

$$
Re = \frac{U D}{\nu}, \qquad
m^* = \frac{m}{\rho\, \pi D^2 / 4}, \qquad
\zeta = \frac{c}{2 \sqrt{k m}},
$$

$$
U^* = \frac{U}{f_n D} \ \text{ with } \ f_n = \frac{1}{2 \pi} \sqrt{\frac{k}{m}} .
$$

$m^*$ is the mass of the cylinder over the mass of the fluid it displaces.
$U^*$ is the reduced velocity, with $f_n$ the natural frequency of the spring
without fluid. $\zeta$ is the damping ratio. When the shedding frequency comes
close to $f_n$ the motion locks on to it and the amplitude is large.

| | |
|---|---|
| Domain | $-10 \le x \le 20$, $-10 \le y \le 10$: 30 $D$ long and 20 $D$ wide, the cylinder at the origin, 10 $D$ from the inlet |
| Grid | 12 cells across the diameter (`--cells`): 360 × 240 cells, lattice D2Q9 |
| Faces `x-`, `y-`, `y+` | given velocity: $\mathbf u = (1, 0)$, the free stream |
| Face `x+`, the outlet | given pressure (kind `"pressure_extrapolated"`) |
| Cylinder | a circle of radius 0.5 as an immersed boundary (`method="ibm"`), on a spring, free along $y$ only |
| Initial state | $\mathbf u = (1, 0)$ everywhere; the cylinder starts with the velocity 0.1 $U$ across the stream, which starts the shedding sooner |
| Reynolds number | $Re = 100$ (`--re`) |
| Mass ratio | $m^* = 10$ (`--mstar`) |
| Reduced velocity | $U^* = 5$ (`--ustar`) |
| Damping ratio | $\zeta = 0$ (`--damping`) |
| Viscosity | $\nu = 1 / Re = 0.01$ |
| Mass, stiffness, damping coefficient | $m = m^* \pi / 4 = 7.854$, $k = m\, (2 \pi / U^*)^2 = 12.40$, $c = 2 \zeta \sqrt{k m} = 0$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the diameter $D$, the free stream $U$ and the density |
| Time step | the free stream moves 0.05 cells per time step (`--U`, given as `lattice_velocity`) |
| Length of the run | 60 $D / U$ (`--time`): 14 400 time steps |

With `--refine` the cells of `--cells` are kept in the box $-3 \le x \le 8$,
$-4 \le y \le 4$ around the cylinder and its near wake, and the rest of the
domain is twice as coarse. The outlet is then the convective one (`"outflow"`),
because the pressure outlet was unstable in the larger cells
([known issues](../known-issues.md), number 23).

The calls that set this up:

```{literalinclude} ../../examples/viv_cylinder.py
:language: python
:start-at: cells, boxes = args.D, None
:end-before: print(sim)
```

`body_history` returns the motion of the cylinder, one row per time step. The
results come from the last third of the run. The frequency $f$ is counted from
the upward zero crossings of the displacement, and the amplitude $A$ is half
the mean peak-to-peak displacement of the cycles between them:

```{literalinclude} ../../examples/viv_cylinder.py
:language: python
:start-at: h = sim.body_history(cyl)
:end-before: print(f"{steps} steps on
```

## Reference

The script holds no reference value. The repository compares it with published
amplitudes in a sweep over the reduced velocity: [docs/viv](../viv/README.md)
with the file `viv_sweep.csv`, and the
[validation list](../resources/validation.md). The runs of the sweep are finer
and longer than the default: 20 cells per diameter, and 100 $D / U$ at
Re = 150 or 120 $D / U$ at Re = 100.

- Re = 150, $m^* = 8 / \pi$, $\zeta = 0$: the amplitude at $U^*$ = 3 to 8 for
  the case of Ahn & Kallinderis, as computed by Qin, Kolahdouz & Griffith
  (2021), section 4.5. They give the largest amplitude of each run. Their
  domain is 40 $D$ long and as wide as ours, with 80 cells per diameter. The
  values are in the column `lit_A_over_D` of `viv_sweep.csv`.
- Re = 100, $m^* = 10$, the numbers of the default: $A / D$ = 0.49 at
  $U^* = 6$ from Menon & Mittal (2020), their Figure 4, and the start of the
  large motion near $U^* \approx 4.6$ from Cheng, Lien & Dowell (2024).

For the default itself, $U^* = 5$ with motion across the stream only, the
repository has no published value. The validation list also quotes 0.55 to
0.57 at $U^* = 5$ for a cylinder that is free along both axes, without naming
the source; it is not used here.

The values at Re = 150 were read in the paper. Those at Re = 100 are as
quoted in the repository; they were not read in the papers again for this
page. The papers are listed under [References](#references).

## Result

**Against published values.** The amplitude $A / D$ for Re = 150, $m^* = 8 / \pi$ and no damping, and its difference from the
published value:

| $U^*$ | Published | 20 cells per diameter | 40 cells per diameter |
|---|---|---|---|
| 3 | 0.075 | 0.073 (−2.7 %) | |
| 4 | 0.551 | 0.563 (+2.2 %) | 0.560 (+1.6 %) |
| 5 | 0.520 | 0.521 (+0.2 %) | 0.526 (+1.2 %) |
| 6 | 0.459 | 0.443 (−3.5 %) | 0.460 (+0.2 %) |
| 7 | 0.370 | 0.336 (−9.2 %) | 0.367 (−0.8 %) |
| 8 | 0.084 | 0.078 (−7.1 %) | |

- **$U^*$ = 4 to 7, large motion:** every cycle has the same size. With 40 cells the amplitude is within 1.6 % of the
  published values. At $U^* = 7$ the number of cells matters most.
- **$U^*$ = 3 and 8, small motion:** the size changes from cycle to cycle. The table gives the mean, the paper the largest
  value; our largest values are 0.080 and 0.105.
- **The time step matters too.** With 20 cells and a stream of 0.08 cells per step (`--U 0.08`) in place of 0.05, the
  amplitude at $U^*$ = 5 and 6 is 0.501 and 0.421. With 0.03 it is 0.446 at $U^* = 6$.

At Re = 100 and $m^* = 10$, with 20 cells per diameter, the amplitude at $U^* = 6$ is 0.495 (published: 0.49, +1.0 %).
At $U^* = 4.5$ the motion is still small after 120 $D / U$ (at most 0.152) and grows slowly; at $U^* = 5$ it is large
(0.561). The published start of the large motion is near 4.6.

**The default run is short.** It has 12 cells per diameter and ends at 60 $D / U$, when the motion still grows:

| Re = 100, $m^* = 10$, $U^* = 5$ | $A / D$ | $f / f_n$ |
|---|---|---|
| default: 12 cells, 60 $D / U$ | 0.380 | 0.932 |
| 20 cells, 120 $D / U$ | 0.561 | 0.969 |
| 24 cells, 150 $D / U$ (the second command under [Run it](#run-it)) | 0.563 | 0.970 |

All other numbers are in [`docs/viv/viv_sweep.csv`](../viv/README.md).

![Amplitude and frequency of the motion against the reduced velocity, with published amplitudes, and the motion in time inside and outside lock-in](../viv/viv.png)

*From [docs/viv](../viv/README.md), made by
[docs/viv/plot_viv.py](../viv/plot_viv.py) from the two CSV files next to it.
(a) Amplitude against the reduced velocity, with the published values. The
crosses are runs with 40 cells per diameter, the others have 20. (b) The
frequency of the motion over $f_n$: it stays close to 1 for $U^*$ of about 4
to 7. (c) The motion in time at Re = 150 for $U^* = 4$ and $U^* = 8$.*

On a refined grid the motion is that of the uniform grid: for the numbers of the default with 16 cells across the cylinder on
the finer of two levels, over 100 $D / U$, the amplitude differs by −0.02 % and the frequency by +0.01 %, with 37 % of the
cells ([guide to immersed bodies on refined grids](../refined-ibm-guide.md#410-spring-mounted-bodies)).

## Run time

Times measured for this case, and where each number comes from.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, default | 8 CPU threads of a workstation that ran other jobs | 360 × 240 | 60 $D / U$ (14 400 steps) | about 30 s | docstring of `examples/viv_cylinder.py` |
| LattiFlow 0.2.0, `--cells 24 --time 150` | a workstation GPU | 720 × 480 | 150 $D / U$ (72 000 steps) | 5.5 min | a run for the animation of that version |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The animation needs
`matplotlib` and Pillow.

```bash
python examples/viv_cylinder.py
```

The finer and longer run that the docstring names, for a GPU, with the
animation (50 frames); the same run on a refined grid; and one point of the
sweep at Re = 150 ([docs/viv](../viv/README.md)):

```bash
python examples/viv_cylinder.py --cells 24 --time 150 --device gpu \
    --gif viv_cylinder.gif
python examples/viv_cylinder.py --cells 24 --time 150 --device gpu --refine
python examples/viv_cylinder.py --ustar 4 --mstar 2.546 --re 150 \
    --cells 20 --time 100 --device gpu
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--ustar` | `5` | reduced velocity $U / (f_n D)$ |
| `--mstar` | `10` | mass ratio $m / (\rho\, \pi D^2 / 4)$ |
| `--damping` | `0` | damping ratio $\zeta$ |
| `--re` | `100` | Reynolds number |
| `--cells` (or `--D`) | `12` | cells across the cylinder diameter |
| `--U` | `0.05` | free stream in cells per time step |
| `--time` (or `--periods`) | `60` | length of the run in $D / U$ |
| `--refine` | off | cells twice as large outside a box around the cylinder |
| `--out FILE` | off | save the motion in time as a `.npz` file |
| `--gif PATH` | off | also save an animation of the vorticity |

The script prints the set-up that `Simulation` chose, the numbers of the case,
a progress line about every two seconds, the number of steps with the speed,
and the result line: the amplitude, the largest amplitude of a cycle, the
frequency over $f_n$ and in units of $U / D$, and the root mean square of the
lift coefficient. This is the output of the default command in a run on a CPU
made for this page, without the progress lines and the line with the steps
and the speed:

```text
lattiflow.Simulation(x=(-10, 20), y=(-10, 10) m, cells=(360, 240), Units(dx=0.0833333 m, dt=0.00416667 s, rho0=1 kg/m^3, tau=0.518, lattice velocity=0.05 (Mach 0.0866), Re=100), device='cpu')
Re = 100, m* = 10, U* = 5, D = 12 cells
A/D = 0.380 (largest 0.407), f/f_n = 0.932, f D/U = 0.1865, C_L rms = 0.914
```

It writes no file by default; with `--out` the motion in time, and with
`--gif` the animation.

## References

Cheng, Z., Lien, F.-S. & Dowell, E. H. (2024). A unified framework for
prediction of vortex-induced vibration based on the nonlinear data-driven
identification of general wake oscillator modeling. Preprint,
[arXiv:2406.04538](https://arxiv.org/abs/2406.04538).

Menon, K. & Mittal, R. (2020). On the initiation and sustenance of
flow-induced vibration of cylinders: insights from force partitioning.
*Journal of Fluid Mechanics* **907**, A37.
[doi:10.1017/jfm.2020.854](https://doi.org/10.1017/jfm.2020.854)

Qin, J., Kolahdouz, E. M. & Griffith, B. E. (2021). An immersed
interface-lattice Boltzmann method for fluid-structure interaction. *Journal
of Computational Physics* **428**, 109807.
[doi:10.1016/j.jcp.2020.109807](https://doi.org/10.1016/j.jcp.2020.109807).
The repository cites its preprint of 2020,
[arXiv:2003.12186](https://arxiv.org/abs/2003.12186).

## See also

- Guides: [bodies](../user-guide/bodies.md), section "Spring-mounted bodies",
  for the mount and its limits;
  [physical units](../units-guide.md#moving-and-spring-mounted-bodies) for the
  same call in SI units;
  [methods, section 13.1](../methods.md#131-spring-mounted-bodies-fluidstructure-interaction)
  for the equations and the time integration;
  [grid refinement](../user-guide/grid-refinement.md) for `--refine`;
  [docs/viv](../viv/README.md) for the data of the sweep.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`set_velocity <lattiflow.units.Simulation.set_velocity>`,
  {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`body_history <lattiflow.units.Simulation.body_history>`,
  {py:func}`lattiflow.circle`, {py:class}`lattiflow.runner.Runner`,
  {py:class}`lattiflow.runner.EveryTime`, {py:func}`lattiflow.viz.vorticity`.
- Related: [flow past a cylinder](cylinder.md), the same cylinder at rest;
  the [oscillating cylinder](oscillating_cylinder.md), a body with a given
  motion; the
  [immersed cylinder on a refined grid](cylinder_refined_ibm.md).
- Source: [examples/viv_cylinder.py](../../examples/viv_cylinder.py)
