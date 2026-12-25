# Rising bubble

A round bubble of light fluid starts at rest near the bottom of a box filled
with a heavier fluid, and rises. The script runs the two test cases of the
benchmark of Hysing et al. (2009) and prints the quantities of the benchmark
next to its reference values. In case 1 the surface tension keeps the bubble
in one piece, an ellipse with a flat lower side. In case 2 the bubble is 1000
times lighter than the fluid around it and the surface tension is weak: long
thin tails grow at its lower edge.

![Phase field of a bubble rising in a box, next to its height, rise velocity and circularity in time](../rising_bubble.gif)

![The same for the second test case: the bubble takes the shape of a cap with two long thin tails](../rising_bubble_case2.gif)

*Case 1 (top) and case 2 (bottom) with 128 cells across the bubble: the phase
field (red: heavy fluid, blue: the bubble) over 3 time units, and the three
benchmark quantities as they are measured. The black points are the reference
values of Hysing et al. (2009). Saved with `--gif` (the commands under
[Run it](#run-it)).*

```{note}
Two-phase flow with a moving interface is an experimental feature: see the
[feature status](../feature-status.md).
```

## Problem formulation

A box of width 1 and height 2 holds a heavy fluid (density $\rho_h$, dynamic
viscosity $\mu_h$) and a bubble of light fluid ($\rho_l$, $\mu_l$) of
diameter $D = 0.5$ with its centre at $(0.5, 0.5)$. Gravity $g$ points down
and the surface tension is $\sigma$. With the velocity $U = \sqrt{g D}$ the
numbers of the two test cases are

| | | Case 1 | Case 2 |
|---|---|---|---|
| Reynolds number | $Re = \rho_h U D / \mu_h$ | 35 | 35 |
| Eötvös number, gravity against surface tension | $Eo = \rho_h U^2 D / \sigma$ | 10 | 125 |
| Density ratio | $\rho_h / \rho_l$ | 10 | 1000 |
| Ratio of the dynamic viscosities | $\mu_h / \mu_l$ | 10 | 100 |

The benchmark gives the cases in values: $\rho_h = 1000$, $\mu_h = 10$ and
$g = 0.98$ in both, so $U = 0.7$; $\rho_l = 100$, $\mu_l = 1$,
$\sigma = 24.5$ in case 1 and $\rho_l = 1$, $\mu_l = 0.1$, $\sigma = 1.96$
in case 2. The script uses the same values, and its lengths and times compare
directly with the benchmark.

The phase field $\phi$ is 0 in the bubble and 1 in the heavy fluid. The
density and the dynamic viscosity follow it,
$\rho(\phi) = \rho_l + \phi\, (\rho_h - \rho_l)$ and
$\mu(\phi) = \mu_l + \phi\, (\mu_h - \mu_l)$, and the equations are

$$
\begin{aligned}
\rho(\phi) \Bigl( \frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u \Bigr)
  &= -\nabla p + \nabla \cdot \bigl[ \mu(\phi)\, (\nabla \mathbf u + \nabla \mathbf u^{\mathsf T}) \bigr]
     + \mathbf F_\sigma - \rho(\phi)\, g\, \mathbf e_y, \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial \phi}{\partial t} + \nabla \cdot (\phi\, \mathbf u)
  &= M\, \nabla \cdot \Bigl[ \nabla \phi - \frac{4 \phi (1 - \phi)}{W}\, \mathbf n \Bigr],
  \qquad \mathbf n = \frac{\nabla \phi}{|\nabla \phi|} .
\end{aligned}
$$

The second one is the conservative Allen–Cahn equation. It keeps the
interface at the width $W$, here 4 cells, with the mobility $M$, here 0.02
in lattice units (cell size and time step 1). Both belong to the model of
the interface and not to the benchmark, whose interface is sharp.
$\mathbf F_\sigma$ is the force of the surface tension. The
[multiphase guide](../multiphase-guide.md) derives both (its sections 2.2
and 3.3).

| | |
|---|---|
| Domain | $0 \le x \le 1$, $0 \le y \le 2$ |
| Grid | 64 cells across the diameter $D$ (`--cells`): 128 × 256 cells, lattice D2Q9, double precision |
| Faces `y-`, `y+` | walls at rest (no slip), as in the benchmark |
| Faces `x-`, `x+` | periodic; free-slip walls in the benchmark (see below) |
| Initial state | fluid at rest; the bubble as the profile $\phi = \tfrac12 + \tfrac12 \tanh\bigl(2 (r - D/2) / W\bigr)$ with $r$ the distance from $(0.5, 0.5)$; the pressure is the one that the two fluids at rest take at once under gravity and surface tension |
| Densities | $\rho_h = 1000$; $\rho_l$ from the density ratio |
| Viscosities | $\mu_h = \rho_h U D / Re = 10$; $\mu_l$ from the ratio of the viscosities. The kinematic viscosities $\mu / \rho$ are both 0.01 in case 1; in case 2 that of the bubble is 0.1 |
| Surface tension | $\sigma = \rho_h U^2 D / Eo$ |
| Collision | TRT; BGK blows up at density ratios of 100 and more at small viscosities ([two-phase flow](../user-guide/two-phase.md)) |
| Interface | width $W$ = 4 cells, mobility 0.02 in lattice units |
| Gravity | `set_gravity((0, -g))`: with a phase field it is the force $\rho(\phi)\, \mathbf g$ |
| `ref_length`, `ref_velocity`, `density` | the diameter $D$ = 0.5, the speed $U$ = 0.7 and the density $\rho_l$ |
| Time step | $U$ is 0.02 cells per time step (`lattice_velocity`): 4480 steps per time unit with 64 cells |
| Length of the run | 3 time units (`--time`): 13 440 time steps |

**The side walls.** The benchmark has free-slip walls at the sides. A
free-slip wall cannot be combined with a phase field yet (the solver says
so when the run starts), so the sides are periodic here. For a flow that is
the same on the left and on the right of the line $x = 0.5$ the two are the
same condition: with periodic sides such a flow has no velocity through the
sides and no shear on them. The bubble starts on that line and the flow
keeps the symmetry up to a small error, which the script prints: the phase
field of the two halves differs by at most 2.6·10⁻³ in case 1 and 5.5·10⁻³
in case 2 at the end of the runs below.

`lf.Simulation` takes the two fluids with `add_phase_field` and gravity with
`set_gravity`. `set_phase` puts the fluids in place from the distance to the
surface of the bubble, negative inside, and computes the start pressure.
The option `--follow` gives a refined grid instead of a uniform one: `refine=[]`
starts it without fixed boxes, `follow` puts its finest level around the
interface, and `cells` counts the cells of the coarsest level:

```{literalinclude} ../../examples/rising_bubble.py
:language: python
:start-at: Re, Eo, rho_ratio, mu_ratio =
:end-before: print(sim)
```

The benchmark defines three quantities of the bubble, the region
$\Omega_2$ that the light fluid fills:

$$
y_c = \frac{\int_{\Omega_2} y \, dA}{\int_{\Omega_2} dA}, \qquad
V_c = \frac{\int_{\Omega_2} v \, dA}{\int_{\Omega_2} dA}, \qquad
c = \frac{\text{perimeter of the circle with the area of the bubble}}{\text{perimeter of the bubble}} ,
$$

the height of the centre of mass, the rise velocity ($v$ is the vertical
velocity) and the circularity, which is 1 for a circle and smaller for any
other shape. The script takes the line $\phi = 1/2$ as the surface of the
bubble. It cuts the grid of cell centres into triangles and joins the points
where $\phi = 1/2$ on their edges: the straight pieces give the area, the
centre of mass and the perimeter. The rise velocity is the mean over the
cells with $\phi < 1/2$. It measures 140 times per time unit:

```{literalinclude} ../../examples/rising_bubble.py
:language: python
:pyobject: measure
```

For the circle at the start this gives a circularity of 0.9997 with 64
cells across the diameter (1 is exact).

## Reference

Hysing et al. (2009) computed both cases with three codes (TP2D, FreeLIFE,
MooNMD; two finite-element level-set codes and one with a moving grid) on
several grids each. The values below were read for this page in the
authors' report of the paper (MOX report 23/2008, the same text; the table
and section numbers are those of the report).

**Case 1.**

| Quantity | TP2D | FreeLIFE | MooNMD | Range stated in the text |
|---|---|---|---|---|
| Largest rise velocity $V_{c,max}$ | 0.2417 | 0.2421 | 0.2417 | 0.2419 ± 0.0002 |
| Its time | 0.9213 | 0.9313 | 0.9239 | between 0.921 and 0.932 |
| Smallest circularity $c_{min}$ | 0.9013 | 0.9011 | 0.9013 | 0.9012 ± 0.0001 |
| Its time | 1.9041 | 1.8750 | 1.9000 | "around t = 1.9" |
| Centre of mass at the end, $y_c(3)$ | 1.0813 | 1.0799 | 1.0817 | 1.081 ± 0.001 |

**Case 2.** The rise velocity has two peaks.

| Quantity | TP2D | FreeLIFE | MooNMD | Range used here |
|---|---|---|---|---|
| First peak of the rise velocity | 0.2524 | 0.2514 | 0.2502 | 0.2502 to 0.2524 |
| Its time | 0.7332 | 0.7281 | 0.7317 | 0.728 to 0.733 |
| Second peak | 0.2434 | 0.2440 | 0.2393 | 0.2393 to 0.2440 |
| Its time | 2.0705 | 1.9844 | 2.0600 | 1.98 to 2.07 |
| Centre of mass at the end, $y_c(3)$ | 1.1380 | 1.1249 | 1.1376 | 1.125 to 1.138 |
| Smallest circularity | 0.5869 | 0.4647 | 0.5144 | none |

The three columns are the finest grid of each code (Tables XII and XVI of the
report); the ranges of case 1 are from its section 4.4. In case 2 the three
codes agree until the tails are long and thin. After that the tails break in
two of the codes and not in the third, so there is no agreed value of the
circularity. The script prints the ranges and draws them as the black points
of the pictures. The benchmark also gives the curves in time as data files on
its [web page](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/bubble/bubble_reference.html);
the repository does not hold them, so the comparison here is with the values
of the tables only.

## Result

Runs of the script on the workstation GPU made for this page, with the
defaults but for `--case` and `--cells`. The differences from the middle of
the reference range are computed here from the printed numbers.

### Case 1

![Surface of the bubble at four times and the three benchmark quantities in time](../rising_bubble.png)

*The line $\phi = 1/2$ at $t$ = 0, 1, 2, 3 and the three quantities in time
with 128 cells across the bubble (`build/rising_bubble.png` of that run).
The black points are the reference ranges.*

| Cells across $D$ | Grid | $V_{c,max}$ (time) | $c_{min}$ (time) | $y_c(3)$ |
|---|---|---|---|---|
| 32 | 64 × 128 | 0.2405 (0.893), −0.6 % | 0.8988 (2.021), −0.3 % | 1.0682, −1.2 % |
| 64 (default) | 128 × 256 | 0.2407 (0.907), −0.5 % | 0.8962 (1.950), −0.6 % | 1.0749, −0.6 % |
| 128 | 256 × 512 | 0.2410 (0.914), −0.4 % | 0.8960 (1.921), −0.6 % | 1.0786, −0.2 % |
| 256 | 512 × 1024 | 0.2417 (0.929), −0.1 % | 0.8966 (1.914), −0.5 % | 1.0804, −0.1 % |
| Reference | | 0.2419 ± 0.0002 (0.921 to 0.932) | 0.9012 ± 0.0001 (about 1.9) | 1.081 ± 0.001 |

With 256 cells the largest rise velocity, its time and the height at the end
lie in the reference ranges. The smallest circularity stays about 0.5 % below
the reference on the three finer grids.

### Case 2

![Surface of the bubble with its two thin tails at four times and the three quantities in time](../rising_bubble_case2.png)

*The same for case 2 with 128 cells across the bubble. The rise velocity has
two reference points, one for each peak.*

| Cells across $D$ | Grid | First peak of $V_c$ (time) | Second peak (time) | $c$ at $t = 3$ | $y_c(3)$ |
|---|---|---|---|---|---|
| 32 | 64 × 128 | 0.2540 (0.743) | 0.2202 (1.643) | 0.491 | 1.0966 |
| 64 | 128 × 256 | 0.2516 (0.707) | 0.2252 (1.850) | 0.480 | 1.1067 |
| 128 | 256 × 512 | 0.2510 (0.729) | 0.2315 (1.964) | 0.477 | 1.1184 |
| 256 | 512 × 1024 | 0.2499 (0.714) | 0.2352 (2.014) | 0.478 | 1.1279 |
| Reference | | 0.2502 to 0.2524 (0.728 to 0.733) | 0.2393 to 0.2440 (1.98 to 2.07) | none | 1.125 to 1.138 |

From 64 cells on the first peak is in the reference range or at its lower
edge. After it the tails grow, and they are thin: the second peak and the
height at the end rise with every grid. With 256 cells the height is in the
reference range and the second peak is 1.7 % below it. The tails do not break
here, as in one of the three reference codes.

The default command on 8 CPU threads printed the same result line as the
GPU run with 64 cells, but for the last digit of the area change. The short
runs of the tests (`--cells 16 --time 1`) give $V_{c,max}$ = 0.2377 and
$y_c(1)$ = 0.6485 in case 1 and a first peak of 0.2583 at $t$ = 0.750 in
case 2 (comments in `python/tests/test_examples.py`).

### Small cells only around the interface

With `--follow` only the interface has the small cells, and the blocks of the
grid move with the bubble
([how to use it](../user-guide/grid-refinement.md#two-fluids-small-cells-around-the-interface)).
The table compares this with the uniform grid that has the same cells everywhere.
"Cells across $D$" are those at the interface; far away from it the cells are
four times as large.

FOLLOWTABLE

FOLLOWTEXT

### What the numbers say, and their limits

- **Start pressure.** `set_phase` starts from the pressure that the two fluids
  at rest take at once under gravity and surface tension. From the hydrostatic
  pressure of each column of cells, as an earlier version of this script did,
  the start sets off sound waves: the fluid of the model is slightly
  compressible, and the fluids hardly damp the waves. In case 1 they were 4 to
  8 times stronger in $V_c$ (rms 0.0030 to 0.0034 on the four grids, now
  0.0004 to 0.0009), and in case 2 the first peak came out 17 % too high
  (0.294 with 64 cells). The [multiphase guide](../multiphase-guide.md),
  section 6.4, has the comparison.
- **Interface.** The interface is 4 cells thick on every grid, which is 1/8,
  1/16, 1/32 and 1/64 of the diameter, and the surface tension of the model
  acts across that thickness.
- **Area of the bubble.** The area inside the line $\phi = 1/2$ changes over
  the run by +0.07 %, +0.38 %, +0.49 % and +0.58 % on the four grids in case 1,
  and by −1.60 %, +0.26 %, +0.79 % and +1.01 % in case 2 (printed as "area
  change"). The amount of light fluid, the sum of $1 - \phi$ over the cells,
  changes by at most 5·10⁻⁹ %: the phase-field equation conserves it, and it
  is the shape of the profile across the interface that changes a little.
- **Time step and interface parameters**, with 64 cells (changed one at a time
  in a copy of the script). The first line is the script as it is:

  | | Case 1: $V_{c,max}$, $c_{min}$, $y_c(3)$ | Case 2: first peak, second peak, $y_c(3)$ |
  |---|---|---|
  | as in the script | 0.2407, 0.8962, 1.0749 | 0.2516, 0.2252, 1.1067 |
  | `lattice_velocity=0.01`, twice the steps | 0.2421, 0.8944, 1.0771 | 0.2516, 0.2263, 1.1077 |
  | mobility 0.01 instead of 0.02 | 0.2374, 0.9004, 1.0710 | 0.2515, 0.2241, 1.1057 |
  | mobility 0.05 | 0.2421, 0.8942, 1.0773 | 0.2515, 0.2261, 1.1091 |
  | interface 5 cells wide | 0.2387, 0.9001, 1.0715 | 0.2519, 0.2203, 1.1018 |

  The largest changes are 2.2 % in a velocity (the second peak of case 2 with
  the wider interface) and 0.4 % in the height at the end.
- **Mach number.** $U$ is 0.02 cells per step, a Mach number of 0.035; the
  largest rise velocity is about a third of $U$.
- **Symmetry.** The phase fields of the left and the right half differ by at
  most 2.6·10⁻³ (case 1) and 5.5·10⁻³ (case 2) at the end of the runs. The set-up
  is symmetric, so this is an error of the computation, and it is what makes
  the periodic sides stand for the free-slip walls only approximately.
- **Relaxation time.** In case 2 with 128 cells and more, the relaxation time
  of the light fluid is above 2 (2.69 with 128 cells) and `Simulation` warns
  about it. The kinematic viscosity of the bubble is ten times that of the
  fluid around it, so its relaxation time grows fastest with the grid. The
  results above are with that value.

## Run time

Times measured for this example.

| Command | Hardware | Grid | Steps | Wall time |
|---|---|---|---|---|
| `python examples/rising_bubble.py` | 8 CPU threads of a workstation that ran other jobs | 128 × 256 | 13 440 | 38 s |
| `--cells 32 --device gpu` | the workstation GPU, shared with other jobs | 64 × 128 | 6720 | 3 s |
| `--cells 64 --device gpu` | the same | 128 × 256 | 13 440 | 11 s (case 1), 8 s (case 2) |
| `--cells 128 --device gpu` | the same | 256 × 512 | 26 880 | 65 s (case 1), 69 s (case 2) |
| `--cells 256 --device gpu` | the same | 512 × 1024 | 53 760 | 597 s (case 1), 541 s (case 2) |

The other jobs were there during all of these runs, so the times are upper
bounds.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/rising_bubble.py              # case 1
python examples/rising_bubble.py --case 2     # case 2, density ratio 1000
```

The finer runs, for a GPU, with the animations at the top of this page (61
frames, 20 per time unit):

```bash
python examples/rising_bubble.py --cells 128 --device gpu --gif rising_bubble.gif
python examples/rising_bubble.py --case 2 --cells 128 --device gpu --gif rising_bubble_case2.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--case` | `1` | test case of the benchmark, `1` or `2` |
| `--cells` | `64` | cells across the diameter of the bubble (an even number); the grid is 2 × `cells` by 4 × `cells` |
| `--time` | `3` | length of the run in time units of the benchmark |
| `--follow` | off | small cells only around the interface, in blocks that follow it; `--cells` are then the cells across the diameter at the interface, a multiple of 32 |
| `--gif PATH` | off | also save an animation of the phase field next to the curves |

The script prints the set-up that `Simulation` chose, the numbers of the
case, a progress line about every two seconds, the three quantities at each
half time unit, the number of steps with the speed, the result line and the
reference ranges. This is the output of the default command on a CPU, without
the progress lines:

```text
lattiflow.Simulation(x=(0, 1), y=(0, 2) m, cells=(128, 256), Units(dx=0.0078125 m, dt=0.000223214 s, rho0=100 kg/m^3, tau=0.609714, lattice velocity=0.02 (Mach 0.0346), Re=35), device='cpu')
  two fluids: light 100 kg/m^3 and 0.01 m^2/s (tau 0.6097), heavy 1000 kg/m^3 and 0.01 m^2/s (tau 0.6097); surface tension 24.5 N/m; interface 0.03125 m wide (4 cells), mobility 0.00546875 m^2/s
rising bubble, case 1: Re = 35, Eo = 10, density ratio 10, viscosity ratio 10, D = 64 cells
t = 0.5: y_c = 0.5537, V_c = 0.1934, circularity 0.9992
t = 1.0: y_c = 0.6669, V_c = 0.2388, circularity 0.9721
t = 1.5: y_c = 0.7813, V_c = 0.2178, circularity 0.9157
t = 2.0: y_c = 0.8841, V_c = 0.1962, circularity 0.8964
t = 2.5: y_c = 0.9799, V_c = 0.1889, circularity 0.9111
t = 3.0: y_c = 1.0749, V_c = 0.1919, circularity 0.9213
13440 steps: 13 MLUPS in the solver, 37.6 s total
result: V_c,max = 0.2407 at t = 0.907, c_min = 0.8962 at t = 1.950, y_c(3) = 1.0749, area change +0.377 %, c(0) = 0.9997
sum of 1 - phi (the light fluid) changed by +1.2e-09 %; left and right halves: phi differs by at most 1.8e-04
reference (Hysing et al. 2009): V_c,max = 0.2419 +- 0.0002 at t = 0.921 to 0.932, c_min = 0.9012 +- 0.0001 at t = 1.9, y_c(3) = 1.081 +- 0.001
saved build/rising_bubble.csv
saved build/rising_bubble.png
```

It writes `build/rising_bubble.png` (the picture above) and
`build/rising_bubble.csv` (time, $y_c$, $V_c$, circularity and area at
every measurement) under the current folder, and with `--gif` also the
animation.

## References

Hysing, S., Turek, S., Kuzmin, D., Parolini, N., Burman, E., Ganesan, S. &
Tobiska, L. (2009). Quantitative benchmark computations of two-dimensional
bubble dynamics. *International Journal for Numerical Methods in Fluids*
**60**, 1259–1288.
[doi:10.1002/fld.1934](https://doi.org/10.1002/fld.1934). The set-up and the
reference values on this page were read in the authors' report of the same
title, MOX-Report No. 23/2008, Politecnico di Milano (definitions in its
section 2, values in its Tables XII and XVI and section 4.4), and the set-up also on
the [web page of the benchmark](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/bubble/bubble_configurations.html).

## See also

- Guides: [two-phase flow](../user-guide/two-phase.md) for `add_phase_field`
  and what does not combine with a phase field; the
  [multiphase guide](../multiphase-guide.md) for the model, its parameters
  and its validation; [methods](../methods.md), section 18.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_gravity <lattiflow.units.Simulation.set_gravity>`,
  {py:meth}`add_phase_field <lattiflow.units.Simulation.add_phase_field>`,
  {py:meth}`set_phase <lattiflow.units.Simulation.set_phase>`,
  {py:meth}`phase <lattiflow.units.Simulation.phase>`,
  {py:class}`lattiflow.runner.Runner`.
- Related: the [Rayleigh–Taylor instability](rayleigh_taylor.md), the other
  two-phase example; the scripts in
  [docs/multiphase](../multiphase/README.md).
- Source: [examples/rising_bubble.py](../../examples/rising_bubble.py)
