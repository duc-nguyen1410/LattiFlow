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

These grids have the same cells everywhere. [Two more films](#small-cells-only-around-the-interface)
show a grid whose small cells follow the surface of the bubble.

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
  &= -\nabla p + \nabla \cdot \bigl[ \mu(\phi)\, (\nabla \mathbf u + \nabla \mathbf u^{\mathsf T}) \bigr] \\
  &\quad {} + \mathbf F_\sigma - \rho(\phi)\, g\, \mathbf e_y, \\
\nabla \cdot \mathbf u &= 0, \\
\frac{\partial \phi}{\partial t} + \nabla \cdot (\phi\, \mathbf u)
  &= M\, \nabla \cdot \Bigl[ \nabla \phi - \frac{4 \phi (1 - \phi)}{W}\, \mathbf n \Bigr], \\
\mathbf n &= \frac{\nabla \phi}{|\nabla \phi|} .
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
The option `--adaptive` gives a refined grid instead of a uniform one: `refine=[]`
starts it without fixed boxes, `set_adaptive_refinement` puts its finest level around the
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
c = \frac{2 \sqrt{\pi A}}{P} ,
$$

the height of the centre of mass, the rise velocity ($v$ is the vertical
velocity) and the circularity: the perimeter of the circle with the area $A$ of
the bubble over its perimeter $P$, which is 1 for a circle and smaller for any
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
| 32 | 64 × 128 | 0.2394 (0.900), −1.0 % | 0.9068 (1.986), +0.6 % | 1.0653, −1.5 % |
| 64 (default) | 128 × 256 | 0.2397 (0.907), −0.9 % | 0.9022 (1.943), +0.1 % | 1.0727, −0.8 % |
| 128 | 256 × 512 | 0.2402 (0.907), −0.7 % | 0.9012 (1.943), 0.0 % | 1.0767, −0.4 % |
| 256 | 512 × 1024 | 0.2405 (0.921), −0.6 % | 0.9015 (1.929), 0.0 % | 1.0788, −0.2 % |
| Reference | | 0.2419 ± 0.0002 (0.921 to 0.932) | 0.9012 ± 0.0001 (about 1.9) | 1.081 ± 0.001 |

From 128 cells on the smallest circularity is right. With 256 cells the largest rise
velocity comes at the right time and is 0.6 % low, and the height at the end is 0.2 % low.
From grid to grid the height gains 0.0074, 0.0040 and 0.0021, about half as much each time;
continued, that leads to the reference value. The rise velocity settles near 0.241, about
0.4 % low. $V_c$ is the mean velocity in the bubble. From $t = 1$ on it is on average 0.35 %
lower than the speed of the centre of mass on the finest grid: the fluids of the model are slightly
compressible, and the bubble grows by 0.55 % on its way up.

### Case 2

![Surface of the bubble with its two thin tails at four times and the three quantities in time](../rising_bubble_case2.png)

*The same for case 2 with 128 cells across the bubble. The rise velocity has
two reference points, one for each peak.*

| Cells across $D$ | Grid | First peak of $V_c$ (time) | Second peak (time) | $c$ at $t = 3$ | $y_c(3)$ |
|---|---|---|---|---|---|
| 32 | 64 × 128 | 0.2526 (0.771) | 0.2166 (1.643) | 0.496 | 1.0900 |
| 64 | 128 × 256 | 0.2515 (0.707) | 0.2203 (1.636) | 0.485 | 1.1026 |
| 128 | 256 × 512 | 0.2508 (0.721) | 0.2264 (1.836) | 0.481 | 1.1141 |
| 256 | 512 × 1024 | 0.2496 (0.743) | 0.2301 (1.979) | 0.483 | 1.1237 |
| Reference | | 0.2502 to 0.2524 (0.728 to 0.733) | 0.2393 to 0.2440 (1.98 to 2.07) | none | 1.125 to 1.138 |

From 64 cells on the first peak is in the reference range or at its lower
edge. After it the tails grow, and they are thin: the second peak and the
height at the end rise with every grid and have not settled yet. With 256 cells the height is
0.1 % below the reference range and the second peak 3.8 % below it. The tails do not break
here, as in one of the three reference codes.

The default command on 8 CPU threads printed the same result line as the
GPU run with 64 cells, but for the last digit of the area change. The short
runs of the tests (`--cells 16 --time 1`) give $V_{c,max}$ = 0.2366 and
$y_c(1)$ = 0.6463 in case 1 and a first peak of 0.2554 at $t$ = 0.764 in
case 2 (comments in `python/tests/test_examples.py`).

### Small cells only around the interface

With `--adaptive` only the interface has the small cells, and the blocks of the
grid move with the bubble
([how to use it](../user-guide/grid-refinement.md#two-fluids-small-cells-around-the-interface)).

![White outlines of blocks on the rising bubble: the smallest ones lie along its surface and move with it, the largest ones far away](../rising_bubble_adaptive.gif)

![The same for the second test case: the smallest blocks also follow the two long thin tails](../rising_bubble_case2_adaptive.gif)

*Case 1 (top) and case 2 (bottom) on a grid with five sizes of cells: 256 cells across the
bubble at the interface, and cells 16 times as large far away from it (`--max-level 4`). Each
white square is a block of 16 × 16 cells. The title counts the blocks: 376 at the start, at the
end 424 in case 1 and 544 in case 2, whose tails need more of them. The blocks at the bottom and
the top reach beyond the walls, where the picture ends. Saved with `--gif` (the last two commands
under [Run it](#run-it)).*

The table compares `--adaptive` with the uniform grid that has the same cells everywhere.
"Cells across $D$" are those at the interface; far away from it the cells are
four times as large (`--max-level 2`, the default).

| Case | Cells across $D$ | Cell updates, of the uniform grid | Largest $V_c$ (case 2: first peak) | Smallest $c$ (case 2: at $t = 3$) | $y_c(3)$ | Largest difference of $y_c(t)$ / $V_c(t)$ |
|---|---|---|---|---|---|---|
| 1 | 64 | 50 % | 0.2401 (0.2397) | 0.9024 (0.9022) | 1.0734 (1.0727) | 0.0007 / 0.0011 |
| 1 | 128 | 30 % | 0.2403 (0.2402) | 0.9014 (0.9012) | 1.0774 (1.0767) | 0.0007 / 0.0007 |
| 1 | 256 | 16 % | 0.2405 (0.2405) | 0.9016 (0.9015) | 1.0795 (1.0788) | 0.0007 / 0.0005 |
| 2 | 64 | 57 % | 0.2521 (0.2515) | 0.484 (0.485) | 1.1038 (1.1026) | 0.0012 / 0.0025 |
| 2 | 128 | 34 % | 0.2510 (0.2508) | 0.480 (0.481) | 1.1149 (1.1141) | 0.0008 / 0.0017 |
| 2 | 256 | 18 % | 0.2498 (0.2496) | 0.482 (0.483) | 1.1245 (1.1237) | 0.0008 / 0.0006 |

*With `--adaptive`; in brackets the uniform grid. The last column compares the curves over the whole
run, $V_c$ after $t$ = 0.1.*

The difference is small beside the error of the grid itself: with twice the cell size everywhere the
curve $y_c(t)$ of the uniform grid moves by 0.002 to 0.013. The area of the bubble changes by at most
0.3 % (uniform: up to 1.0 %), because the light fluid that the
finest level loses at its edge is given back at the interface
([how](../algorithms/refined_phase.md#the-amount-of-light-fluid)).

Even larger cells far away save little here. The runs of the two films (on an NVIDIA A100) took
16 % and 18 % of the cell updates of the uniform grid, as in the table, and their results differ
from those in the table by at most one in the last digit. Most of the work is in the smallest
blocks, and these are the same: at the start of case 1 they take 12.5 % of the updates of the
uniform grid, and all blocks together 14.8 %.

### The interface by finite volumes

With `--scheme weno5` finite volumes move the interface, and the flow stays lattice Boltzmann
([the two schemes](../user-guide/two-phase.md#finite-volumes-for-the-interface)).

![Case 2 twice, each with the blocks of its grid and the three curves in time. On the left lattice Boltzmann moves the interface, on the right finite volumes. Both bubbles look the same](../rising_bubble_two_schemes.gif)

*Case 2 with 128 cells across the bubble at the interface and five sizes of cells. Left: the interface moved by
lattice Boltzmann. Right: by finite volumes. The films of the two runs are put beside each other here.*

| Case | Cells across $D$ and grid | Largest $V_c$ (case 2: first peak) | Smallest $c$ (case 2: at $t = 3$) | $y_c(3)$ | Change of the area | Time in the solver |
|---|---|---|---|---|---|---|
| 1 | 64 | 0.2397 / 0.2397 | 0.9022 / 0.9021 | 1.0727 / 1.0727 | +0.36 / +0.23 % | 4.9 / 6.4 s |
| 1 | 64, `--adaptive` | 0.2401 / 0.2402 | 0.9024 / 0.9022 | 1.0734 / 1.0733 | −0.02 / −0.03 % | 2.8 / 3.6 s |
| 2 | 64 | 0.2515 / 0.2516 | 0.4846 / 0.4853 | 1.1026 / 1.1029 | +0.35 / +0.08 % | 4.6 / 6.3 s |
| 2 | 64, `--adaptive` | 0.2521 / 0.2521 | 0.4844 / 0.4846 | 1.1038 / 1.1038 | −0.29 / −0.30 % | 3.0 / 3.8 s |
| 2 | 128, `--adaptive --max-level 4` | 0.2510 / 0.2511 | 0.4798 / 0.4798 | 1.1149 / 1.1150 | −0.06 / −0.06 % | 11.3 / 15.9 s |

*Each entry: first the default, then `--scheme weno5`. NVIDIA RTX 2000 Ada, double precision.*

The numbers of the benchmark differ by at most 0.0007. On the uniform grid the area of the bubble changes less with finite
volumes. A run takes 27 to 41 % more time with them. In single precision they are the faster scheme on this GPU
([speeds](../user-guide/two-phase.md#finite-volumes-for-the-interface)).

### What the numbers say, and their limits

- **Start pressure.** `set_phase` starts from the pressure that the two fluids
  at rest take at once under gravity and surface tension. From the hydrostatic
  pressure of each column of cells, as an earlier version of this script did,
  the start sets off sound waves: the fluid of the model is slightly
  compressible, and the fluids hardly damp the waves. In case 2 with 64 cells they are 8 times
  stronger in $V_c$ from that start (rms 0.0078 against 0.0010), and the first peak comes out 15 % too high
  (0.289). The [multiphase guide](../multiphase-guide.md),
  section 6.4, has the comparison.
- **Interface.** The interface is 4 cells thick on every grid, which is 1/8,
  1/16, 1/32 and 1/64 of the diameter, and the surface tension of the model
  acts across that thickness.
- **Area of the bubble.** The area inside the line $\phi = 1/2$ changes over
  the run by +0.10 %, +0.36 %, +0.47 % and +0.55 % on the four grids in case 1,
  and by −1.43 %, +0.35 %, +0.82 % and +1.02 % in case 2 (printed as "area
  change"). The amount of light fluid, the sum of $1 - \phi$ over the cells,
  changes by at most 5·10⁻⁹ %: the phase-field equation conserves it, and it
  is the shape of the profile across the interface that changes a little.
- **Time step and interface parameters**, with 64 cells (changed one at a time
  in a copy of the script). The first line is the script as it is:

  | | Case 1: $V_{c,max}$, $c_{min}$, $y_c(3)$ | Case 2: first peak, second peak, $y_c(3)$ |
  |---|---|---|
  | as in the script | 0.2397, 0.9022, 1.0727 | 0.2515, 0.2203, 1.1026 |
  | `lattice_velocity=0.01`, twice the steps, with the same mobility in m²/s | 0.2399, 0.9022, 1.0730 | 0.2513, 0.2208, 1.1024 |
  | mobility 0.01 instead of 0.02 cells² per step | 0.2378, 0.9059, 1.0686 | 0.2513, 0.2200, 1.1019 |
  | mobility 0.05 | 0.2415, 0.9002, 1.0752 | 0.2514, 0.2206, 1.1041 |
  | mobility 0.1 | 0.2415, 0.8998, 1.0759 | 0.2515, 0.2208, 1.1053 |
  | interface 5 cells wide | 0.2389, 0.9041, 1.0701 | 0.2514, 0.2180, 1.0985 |

  The time step hardly matters. The largest changes are 1 % in a velocity (the second peak of
  case 2 with the wider interface) and 0.4 % in the height at the end. A larger mobility brings
  case 1 closer to the benchmark: with 0.05 the rise velocity is 0.2 % low instead of 0.9 %, and with
  128 cells and 0.1 it is 0.3 % low, the circularity is right and the height is 0.2 % low.
- **Mach number.** $U$ is 0.02 cells per step, a Mach number of 0.035; the
  largest rise velocity is about a third of $U$.
- **Symmetry.** The phase fields of the left and the right half differ by at
  most 1.7·10⁻³ (case 1) and 3.8·10⁻³ (case 2) at the end of the runs. The set-up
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
| `python examples/rising_bubble.py` | 8 CPU threads of a workstation that ran other jobs | 128 × 256 | 13 440 | 22 s |
| the same | 8 cores of an AMD EPYC 7H12, alone on the machine | 128 × 256 | 13 440 | 16 s |
| `--cells 32 --device gpu` | the workstation GPU, shared with other jobs | 64 × 128 | 6720 | 3 s |
| `--cells 64 --device gpu` | the same | 128 × 256 | 13 440 | 11 s (case 1), 8 s (case 2) |
| `--cells 128 --device gpu` | the same | 256 × 512 | 26 880 | 65 s (case 1), 69 s (case 2) |
| `--cells 256 --device gpu` | the same | 512 × 1024 | 53 760 | 597 s (case 1), 541 s (case 2) |

The other jobs were there during all of these runs, so the times are upper
bounds.

With `--adaptive` the small cells are only around the interface. This is the time in the solver on an
NVIDIA A30 that runs nothing else, without the output (two runs each):

| Cells across $D$ | Uniform grid | `--adaptive`, case 1 | `--adaptive`, case 2 |
|---|---|---|---|
| 64 | 0.4 to 0.5 s | 0.8 to 0.9 s | 0.8 s |
| 128 | 2.4 to 2.6 s | 2.9 to 3.1 s | 3.0 to 3.1 s |
| 256 | 17.5 to 17.6 s | 8.9 to 9.4 s | 9.6 to 10.0 s |

The blocks start more kernels, and each start takes time on a GPU. So they save time with 256 cells
across the bubble, where the uniform grid has 512 × 1024 cells, and cost time with 64 and 128. The
results of these runs are in the [table above](#small-cells-only-around-the-interface).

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

With the small cells only around the interface, and the two films that show the blocks of the grid:

```bash
python examples/rising_bubble.py --cells 128 --adaptive --device gpu
python examples/rising_bubble.py --cells 256 --adaptive --max-level 4 \
    --device gpu --gif rising_bubble_adaptive.gif
python examples/rising_bubble.py --case 2 --cells 256 --adaptive --max-level 4 \
    --device gpu --gif rising_bubble_case2_adaptive.gif
```

With the interface moved by finite volumes; the second run is the right half of the film with both schemes, and
without `--scheme weno5` it is the left half:

```bash
python examples/rising_bubble.py --scheme weno5
python examples/rising_bubble.py --case 2 --cells 128 --adaptive --max-level 4 \
    --scheme weno5 --device gpu --gif rising_bubble_weno5.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--case` | `1` | test case of the benchmark, `1` or `2` |
| `--cells` | `64` | cells across the diameter of the bubble (an even number); the grid is 2 × `cells` by 4 × `cells` |
| `--time` | `3` | length of the run in time units of the benchmark |
| `--adaptive` | off | adaptive refinement: small cells only around the interface, in blocks that follow it; `--cells` are then the cells across the diameter at the interface |
| `--max-level` | `2` | with `--adaptive`: how often the cell size is halved up to the interface. Far away the cells are 4 times as large as at the interface with `2`, 16 times with `4`. `--cells` must be a multiple of 32 with `2`, of 64 with `3` and of 128 with `4` |
| `--scheme` | `lattice` | what moves the interface: lattice Boltzmann (`lattice`) or finite volumes (`weno5`) |
| `--gif PATH` | off | also save an animation of the phase field next to the curves, with `--adaptive` also of the blocks of the grid |

The script prints the set-up that `Simulation` chose, the numbers of the
case, a progress line about every two seconds, the three quantities at each
half time unit, the number of steps with the speed, the result line and the
reference ranges. This is the output of the default command on a CPU, without
the progress lines:

```text
lattiflow.Simulation(x=(0, 1), y=(0, 2) m, cells=(128, 256), Units(dx=0.0078125 m, dt=0.000223214 s, rho0=100 kg/m^3, tau=0.609714, lattice velocity=0.02 (Mach 0.0346), Re=35), device='cpu')
  two fluids: light 100 kg/m^3 and 0.01 m^2/s (tau 0.6097), heavy 1000 kg/m^3 and 0.01 m^2/s (tau 0.6097); surface tension 24.5 N/m; interface 0.03125 m wide (4 cells), mobility 0.00546875 m^2/s
rising bubble, case 1: Re = 35, Eo = 10, density ratio 10, viscosity ratio 10, D = 64 cells
t = 0.5: y_c = 0.5530, V_c = 0.1917, circularity 0.9993
t = 1.0: y_c = 0.6655, V_c = 0.2389, circularity 0.9740
t = 1.5: y_c = 0.7800, V_c = 0.2178, circularity 0.9207
t = 2.0: y_c = 0.8827, V_c = 0.1964, circularity 0.9024
t = 2.5: y_c = 0.9781, V_c = 0.1878, circularity 0.9153
t = 3.0: y_c = 1.0727, V_c = 0.1912, circularity 0.9243
13440 steps: 21 MLUPS in the solver, 22.4 s total
result: V_c,max = 0.2397 at t = 0.907, c_min = 0.9022 at t = 1.943, y_c(3) = 1.0727, area change +0.359 %, c(0) = 0.9997
sum of 1 - phi (the light fluid) changed by +1.2e-09 %; left and right halves: phi differs by at most 1.9e-04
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
- Related: the [Rayleigh–Taylor instability](rayleigh_taylor.md) and
  [a drop on a wall](drop_on_a_wall.md), the other two-phase examples; the scripts in
  [docs/multiphase](../multiphase/README.md).
- Source: [examples/rising_bubble.py](../../examples/rising_bubble.py)
