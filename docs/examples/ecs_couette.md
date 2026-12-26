# Equilibria of plane Couette flow

Plane Couette flow has steady solutions other than the laminar one. They were
found with spectral codes and are stored in the Channelflow database. This
page reconverges the lower-branch equilibrium EQ1 and the upper-branch
equilibrium EQ2 with `lattiflow.ecs` on the lattice Boltzmann solver, compares
the solutions and their leading eigenvalues with the spectral reference, and
ends with a bifurcation diagram of EQ1 to EQ11.

```{note}
This page reports work in progress on the development version. The
reference state and the corrected equilibrium of D3Q19 are experimental. The
database fields are not part of the repository: download the field of the
equilibrium from [channelflow.ch](https://www.channelflow.ch) first.
```

## Problem formulation

Two walls at $y = \pm h$ move with the velocities $\pm U$ along $x$. Lengths
are in $h$, velocities in $U$ and times in $h / U$. The laminar flow is
$\mathbf{U} = y\,\hat{\mathbf{x}}$. As in the reference and in Channelflow, the
problem is written for the fluctuation $\mathbf{u} = (u, v, w)$ about it, with
the total velocity $\mathbf{u}_{\rm tot} = y\,\hat{\mathbf{x}} + \mathbf{u}$:

$$
\frac{\partial \mathbf{u}}{\partial t}
+ y \frac{\partial \mathbf{u}}{\partial x} + v\,\hat{\mathbf{x}}
+ \mathbf{u} \cdot \nabla \mathbf{u}
= -\nabla p + \frac{1}{Re} \nabla^2 \mathbf{u},
\qquad \nabla \cdot \mathbf{u} = 0,
\qquad Re = \frac{U h}{\nu},
$$

with $\mathbf{u} = 0$ at $y = \pm 1$ and periodic boundaries along $x$ and
$z$. The case is set up in this form:

```python
sim = lf.Simulation(x=(0, Lx), y=(-1, 1), z=(0, Lz), ref_length=2.0, cells=32,
                    ref_velocity=1.0, viscosity=1.0 / Re, periodic=(True, False, True),
                    background_velocity=lambda x, y, z: (y, 0.0 * y, 0.0 * y),  # laminar flow
                    lattice="D3Q27", collision="hrr", hrr_sigma=0.9)
sim.set_boundary("y-", "wall", total=False)   # the fluctuation is zero on the wall
sim.set_boundary("y+", "wall", total=False)
sim.set_velocity(u, total=False)              # set the fluctuation
u = sim.velocity(total=False)                 # read it
```

Inside, the solver steps the populations of the total flow; the fluctuation
is what is set, read and solved for.

| | Reference | Here |
|---|---|---|
| Reynolds number | 400 | 400 |
| Box $L_x \times 2h \times L_z$ | $2\pi/1.14 \times 2 \times 4\pi/5$ = 5.5116 × 2 × 2.5133 | 5.5 × 2 × 2.5 (whole cells) |
| Grid | 32 × 35 × 32 Fourier–Chebyshev points | 66 × 24 × 30 and 88 × 32 × 40 cells |
| Mach number of the walls | 0 (incompressible) | 0.17 |

The quantities compared are those of Gibson, Halcrow & Cvitanović (2008),
with $V = 2 L_x L_z$ and $A = L_x L_z$:

$$
\|\mathbf{u}\|^2 = \frac{1}{V}\int \mathbf{u}\cdot\mathbf{u}\, dV, \qquad
E = \frac{1}{V}\int \tfrac12 |\mathbf{u}_{\rm tot}|^2 dV, \qquad
D = \frac{1}{V}\int |\nabla \times \mathbf{u}_{\rm tot}|^2 dV, \qquad
I = 1 + \frac{1}{2A}\int \left(
\left.\frac{\partial u}{\partial y}\right|_{y=1}
+ \left.\frac{\partial u}{\partial y}\right|_{y=-1} \right) dx\, dz .
$$

$D$ is the dissipation and $I$ the energy input by the walls; both are 1 for
laminar flow and they are equal for every equilibrium.

## How it is computed

1. The laminar flow is converged on the lattice and set as the reference
   state (`sim.set_reference_state()`): from then on the state that
   `lattiflow.ecs` sees is the difference of the populations from those of
   laminar flow, the fluctuation, and it is exactly zero for laminar flow.
2. The fluctuation field of the database is interpolated to the cell centres
   and used as the first guess.
3. Newton–Krylov (`ecs.newton`) converges the equilibrium of the flow map over
   $T = 10\,h/U$, in the subspace of the symmetries $s_1$ and $s_2$ of the
   box. The flow map is averaged over two periods of the longest sound wave,
   which removes the weakly damped sound modes from the Krylov space.
4. Arnoldi (`ecs.stability`) gives the leading eigenvalues in each of the
   four symmetry classes.

## How to run

`<ref>` is the folder with the database field of the equilibrium (one `*.asc`
and one `*.geom` file). The run times below are on a GPU.

```bash
# EQ1 on D3Q27, 24 cells across the gap, Newton only
python docs/ecs/couette_equilibria.py --eq 1 --reference <ref> --cells 24 --device gpu \
    --lattice D3Q27 --collision hrr --hrr-sigma 0.9 --tag q27_eq1_N24 --arnoldi 0
# 32 cells, from the 24-cell state
python docs/ecs/couette_equilibria.py --eq 1 --reference <ref> --cells 32 --device gpu \
    --lattice D3Q27 --collision hrr --hrr-sigma 0.9 --start-velocity q27_eq1_N24.npz \
    --tag q27_eq1_N32 --arnoldi 0
# its eigenvalues, 8 per symmetry class
python docs/ecs/couette_equilibria.py --eq 1 --reference <ref> --cells 32 --device gpu \
    --lattice D3Q27 --collision hrr --hrr-sigma 0.9 --start q27_eq1_N32.npz \
    --tag q27_eq1_N32_stability --arnoldi 80
# EQ1 on D3Q19 with the corrected equilibrium
python docs/ecs/couette_equilibria.py --eq 1 --reference <ref> --cells 24 --device gpu \
    --collision trt --equilibrium corrected --tag q19c_eq1_N24
```

```bash
# unstable eigenvalues of another solution, here EQ4, from its converged state: 10 eigenvalues per symmetry class
python docs/ecs/couette_equilibria.py --eq 4 --reference <ref> --cells 32 --device gpu \
    --lattice D3Q27 --collision hrr --hrr-sigma 0.9 --start q27_eq4_N32.npz \
    --tag q27_eq4_N32_stability --arnoldi 120 --nconv 10
```

For EQ2 use `--eq 2` and its database field. `--laminar-stability 60` gives the
leading eigenvalues of laminar flow, among them the streak rate of the next
section.

## The lattice matters

On the default lattice D3Q19 the equilibrium found is balanced but is not the
one of the database, and it moves away from it on a finer grid. The cause is
a property of that lattice: with the standard equilibrium one fourth-order
moment has a term in the square of the velocity that the Maxwell distribution
and the D3Q27 lattice do not have. In a shear flow this term lets streamwise
streaks drive rolls, which the Navier–Stokes equations do not allow for
disturbances without streamwise variation. The decay rate of the slowest
streak about laminar flow shows it (the viscous value is $-0.02196$):

| Cells across the gap | D3Q19, MRT | D3Q27, HRR with `hrr_sigma=0.9` |
|---|---|---|
| 24 | $+0.00597$ | $-0.02282$ (3.9 % off) |
| 32 | $-0.00506$ | $-0.02233$ (1.7 % off) |
| 48 | $-0.01139$ | $-0.02207$ (0.5 % off) |

Two ways around it are used below.

- **D3Q27.** The collision is HRR with `hrr_sigma=0.9`, because BGK and TRT on
  D3Q27 are numerically unstable at the moving walls with fewer than 48 cells
  across the gap at this Reynolds number.
- **D3Q19 with a corrected equilibrium** (experimental option
  `equilibrium="corrected"`). It adds the missing part of the fourth-order
  moment and leaves mass, momentum and momentum flux unchanged. With BGK or
  TRT the streak rate is then $-0.02198$, $-0.02197$ and $-0.02197$ at 24, 32
  and 48 cells (0.1 % off). With MRT an error remains (29 % at 24 cells, 7 %
  at 48), so TRT is used.

## The solution

```{figure} ../ecs/couette_eq1_fields.png
:alt: Velocity of EQ1 in the midplane and averaged along the stream, from the database, from LattiFlow and their difference
:width: 100%

EQ1 at Re = 400. Top: streamwise velocity without the laminar part in the
midplane $y = 0$. Bottom: its average along $x$ (colours) with the rolls
(arrows). Left: the spectral field of the database. Middle: LattiFlow on
D3Q27 with 32 cells across the gap. Right: the difference, on the same colour
scale.
```

| Run | $\|\mathbf{u}\|$ | $E$ | $I$ | $D$ | Field difference |
|---|---|---|---|---|---|
| Database (spectral) | 0.209125 | 0.136296 | 1.42926 | 1.42926 | |
| D3Q27 HRR, 24 cells | 0.209744 (+0.3 %) | 0.134999 (−1.0 %) | 1.46461 (+2.5 %) | 1.42474 (−0.3 %) | 0.021 |
| D3Q27 HRR, 32 cells | 0.209701 (+0.3 %) | 0.135599 (−0.5 %) | 1.44645 (+1.2 %) | 1.42840 (−0.06 %) | 0.011 |
| D3Q19 corrected, TRT, 24 cells | 0.209605 (+0.2 %) | 0.135685 (−0.4 %) | 1.43575 (+0.5 %) | 1.42660 (−0.2 %) | 0.005 |
| D3Q19 corrected, TRT, 32 cells | 0.209301 (+0.08 %) | 0.135864 (−0.3 %) | 1.43348 (+0.3 %) | 1.42832 (−0.07 %) | 0.0035 |
| D3Q19 MRT, 24 cells | 0.231736 (+10.8 %) | 0.134612 (−1.2 %) | 1.54369 (+8.0 %) | 1.53494 (+7.4 %) | 0.196 |
| D3Q19 MRT, 32 cells | 0.258059 (+23.4 %) | 0.134060 (−1.6 %) | 1.64145 (+14.8 %) | 1.63535 (+14.4 %) | 0.264 |

- The database row is our evaluation of the stored spectral field with the
  definitions above; Gibson, Halcrow & Cvitanović (2008) give $D = 1.429$.
- "Field difference" is $\|\mathbf{u} - \mathbf{u}_{\rm db}\| /
  \|\mathbf{u}_{\rm db}\|$ on the points of the database.
- Newton converged in every run to a residual below $2 \cdot 10^{-9}$
  relative to the state.
- For an exact equilibrium $I$ and $D$ are equal; the difference measures the
  error of the wall shear on the grid. It is 0.040 and 0.018 on D3Q27 at 24
  and 32 cells, and 0.009 and 0.005 on the corrected D3Q19.
- Both routes come closer to the database on the finer grid. The standard
  D3Q19 moves away from it.

## Leading eigenvalues

Eigenvalues are per $h/U$. The classes are named by the action of
$(s_1, s_2, s_3)$ on the eigenvector, S for symmetric and A for antisymmetric,
as in the reference. The reference lists one unstable eigenvalue, real and in
the class S, S, S.

| Class | Reference | D3Q27 HRR, 32 cells | D3Q19 corrected, TRT, 24 cells | D3Q19 MRT, 24 cells |
|---|---|---|---|---|
| S, S, S | $+0.0501205$ | $+0.050577$ | $+0.050252$ | $+0.044585$ |
| | $-0.0239353$ | $-0.026135$ | $-0.024462$ | $-0.012450 \pm 0.014649i$ |
| | $-0.0335130$ | $-0.036355$ | $-0.033053$ | $-0.025239$ |
| S, A, A | $-0.0069308$ | $-0.007240$ | $-0.006779$ | $-0.002971 \pm 0.003116i$ |
| | $-0.0097953$ | $-0.010172$ | $-0.010181$ | $-0.015307$ |
| A, S, A | $-0.0020054$ | $-0.002384$ | $-0.002009$ | $+0.018802$ |
| | $-0.0135925$ | $-0.014945$ | $-0.013894$ | $-0.006857$ |
| A, A, S | $-0.0065977$ | $-0.004941$ | $-0.005711$ | $+0.024760$ |
| Unstable directions | 1 | 1 | 1 | 3 |

- Both routes give one unstable direction, real and in the class S, S, S, as
  in the reference. The unstable eigenvalue is 0.9 % high on D3Q27 and 0.3 %
  high on the corrected D3Q19.
- The stable eigenvalues listed agree within 4 % on the corrected D3Q19 and
  within 19 % on D3Q27, except the one of the class A, A, S, which is 13 % and
  25 % too small in magnitude.
- On the standard D3Q19 the equilibrium has three unstable directions instead
  of one, and the leading eigenvalue is 11 % low: the same lattice error as in
  the table of streak rates.
- The two zero eigenvalues of the translations along $x$ and $z$ are left out.
- The reference values are in
  [`docs/ecs/couette_eq1_reference_eigenvalues.csv`](../ecs/couette_eq1_reference_eigenvalues.csv);
  they were read from the arXiv version of the paper and are not yet compared
  with the journal print.

## The upper branch, EQ2

The same procedure from the database field of EQ2, on D3Q27 with HRR.

```{figure} ../ecs/couette_eq2_fields.png
:alt: Velocity of EQ2 in the midplane and averaged along the stream, from the database, from LattiFlow and their difference
:width: 100%

EQ2 at Re = 400, panels as for EQ1; LattiFlow on D3Q27 with 32 cells across
the gap.
```

| Run | $\|\mathbf{u}\|$ | $E$ | $I$ | $D$ | Field difference |
|---|---|---|---|---|---|
| Database (spectral) | 0.385806 | 0.078037 | 3.04367 | 3.04367 | |
| D3Q27 HRR, 24 cells | 0.392943 (+1.8 %) | 0.074943 (−4.0 %) | 3.40284 (+11.8 %) | 3.06021 (+0.5 %) | 0.057 |
| D3Q27 HRR, 32 cells | 0.387219 (+0.4 %) | 0.077011 (−1.3 %) | 3.21415 (+5.6 %) | 3.02054 (−0.8 %) | 0.025 |
| D3Q27 HRR, 48 cells | 0.385743 (−0.02 %) | 0.077784 (−0.3 %) | 3.09788 (+1.8 %) | 3.02481 (−0.6 %) | 0.0095 |
| D3Q19 MRT, 24 cells | 0.457615 (+18.6 %) | 0.062568 (−19.8 %) | 4.60188 (+51 %) | 4.30940 (+42 %) | 0.286 |

Unstable eigenvalues against the reference (Gibson, Halcrow & Cvitanović 2008,
table 2):

| Class | Reference | D3Q27 HRR, 32 cells | 48 cells |
|---|---|---|---|
| A, A, S | $+0.0555837$ | $+0.063131$ | $+0.059094$ |
| S, S, S | $+0.0325292 \pm 0.107043i$ | $+0.038758 \pm 0.125508i$ | $+0.035302 \pm 0.114822i$ |
| S, A, A | $+0.0160591 \pm 0.039238i$ | $+0.009187 \pm 0.049096i$ | $+0.013925 \pm 0.042836i$ |
| S, A, A | $+0.0152926 \pm 0.284177i$ | $+0.008524 \pm 0.355267i$ | $+0.015456 \pm 0.348824i$ |
| A, S, A | $+0.0106036$ | $+0.009560$ | $+0.010295$ |
| Unstable directions | 8 | 8 | 8 |

- The number of unstable directions and their classes agree on both grids. The
  values differ by 10 to 45 % on 32 cells and by 1 to 13 % on 48, except the
  frequency of the fourth line: EQ2 has thinner layers at the walls than EQ1,
  and the wall shear rate $I$ is still 5.6 % high at 32 cells.
- The frequency of the fourth line does not go towards the printed 0.284: the
  two grids extrapolate to 0.344. A flow map over $T$ gives a frequency only up
  to its sign and a multiple of $2\pi/T$. With $T = 10$, a frequency of 0.344
  comes out as $2\pi/10 - 0.344 = 0.284$, so the printed value is probably
  folded. The paper does not give the $T$ of its flow map.
- The same happens here: with the default, 10 $h/U$ and the window of the
  average, frequencies above 0.287 are folded, and this pair comes out as 0.221
  and 0.227. Its value on 32 cells is from a run with `--time 7`. On 48 cells it
  was unfolded with the formula of the averaged flow map, which gives the same
  as `--time 7` on 32 cells. The other eigenvalues do not depend on `--time`.

## Bifurcation diagram, EQ1 to EQ11

The solutions come in pairs, a lower and an upper one, that meet at a turning point (fold)
in the Reynolds number. Each branch was followed from its solution at Re = 400 with
pseudo-arclength continuation (`ecs.continuation(..., arclength=True)`), on D3Q27 with
HRR, and is compared with the turning points and the dissipation $D$ of Gibson, Halcrow &
Cvitanović (2009).

![Dissipation against Reynolds number for all branches](../ecs/couette_bifurcation.png)

*Dissipation $D$ (laminar flow: 1) against the Reynolds number. Full lines: LattiFlow with 48
cells across the gap, the finest grid. Dashed lines: the published branches, drawn from the
curve data of figure 10 in the arXiv version of Gibson, Halcrow & Cvitanović (2009). Squares:
the solutions in table 1 of the paper.*

The tables also give the values on 32 cells, to show how much they still change with the grid.

| Turning point | 32 cells | 48 cells | Published | Difference on the finest grid |
|---|---|---|---|---|
| EQ1 / EQ2 | 222.3 | 220.4 | 218.5 | +0.9 % |
| EQ7 / EQ8 | 249.9 | 240.2 | 235 | +2.2 % |
| EQ9 from EQ4 | 389.7 | 376.6 | 370 | +1.8 % |
| EQ3 / EQ4 | 381.0 | 370.5 | 364 | +1.8 % |
| EQ10 / EQ11 | 338.0 | 357.6 | 348 | +2.8 % |
| EQ5 / EQ6 | another state | 350.3 | 326 | +7.4 % |

| Dissipation $D$ at Re = 400 | 32 cells | 48 cells | Published | Difference on the finest grid |
|---|---|---|---|---|
| EQ1 | 1.428 | 1.430 | 1.429 | +0.1 % |
| EQ2 | 3.021 | 3.025 | 3.044 | −0.6 % |
| EQ3 | 1.334 | 1.321 | 1.318 | +0.2 % |
| EQ4 | 1.441 | 1.448 | 1.454 | −0.4 % |
| EQ5 | another state | 2.088 | 2.020 | +3.4 % |
| EQ7 | 1.287 | 1.265 | 1.252 | +1.0 % |
| EQ9 | 1.417 | 1.404 | 1.404 | 0.0 % |
| EQ10 | 2.149 | 2.442 | 2.373 | +2.9 % |
| EQ11 | 3.219 | 3.339 | 3.432 | −2.7 % |

On the finer grid the solutions at Re = 400 are as close to the published ones as on the coarser
grid, or closer. The turning points also move towards the published values and end up at most
2.8 % away, except EQ5/EQ6. EQ10/EQ11 goes from 2.9 % below the published turning point to
2.8 % above it, so it is not converged with the grid yet.

Two branches turn more than once. EQ8 turns back at Re 390 and again at Re 319; figure 10 of
the paper shows the same two turns at Re 364 and 303, with the largest dissipation 5.2 there
and 5.1 here. EQ6 turns at $D$ = 3.2, Re 355, and again at Re 329, while the published curve
ends at $D$ = 3.2, Re 336. Whether the rest of our branch remains on a finer grid is open.
At $D$ = 2.818 our EQ6 is at Re 352 and the published one at Re 330. Newton started from the
published one at that Re does not converge: the residual stays at 3 × 10⁻³ on 48 cells.

With 32 cells Newton started from EQ5 ends in another state, 28 % away from it. EQ8 is
not in the table, because the printed one gives it the same digits as EQ2; read from figure 10,
its $D$ at Re = 402 is 1.77, and here it is 1.81.

## Unstable eigenvalues, EQ1 to EQ11

For each solution Arnoldi gave the leading eigenvalues in every symmetry class. The table counts
the unstable ones and compares the counts with table 1 of Gibson, Halcrow & Cvitanović (2009),
read from the arXiv version. A complex pair counts as two, and the two zero eigenvalues of the
translations are left out. Each entry gives all unstable eigenvalues / those with all symmetries
of the solution, and in brackets how many more are marginal.

| Solution | Re | 32 cells | 48 cells | 64 cells | Published |
|---|---|---|---|---|---|
| EQ1 | 400 | 1 / 1 | – | – | 1 / 1 |
| EQ2 | 400 | 8 / 2 | 8 / 2 | – | 8 / 2 |
| EQ3 | 400 | 4 / 2 | 4 / 2 | – | 4 / 2 |
| EQ4 | 400 | 6 / 3 | 6 / 3 | – | 6 / 3 |
| EQ5 | 400 | – | 11 / 4 | – | 11 / 4 |
| EQ6 | 350.8 | – | 18 / 5 | – | – |
| EQ6 | 352 | – | 21 / 7 | – | 19 / 6 |
| EQ6 | 354.3 | – | 27 / 7 | – | – |
| EQ7 | 400 | 3 / 1 | 3 / 1 | – | 3 / 1 |
| EQ8 | 400 | 15 / 2 | 13 / 2 (+4 / 0) | 13 / 2 (+2 / 0) | 15 / 2 |
| EQ8 | 270 | 16 / 0 | 14 / 0 (+7 / 2) | – | – |
| EQ9 | 400 | 5 / 3 | 5 / 3 | – | 5 / 3 |
| EQ10 | 400 | 8 / 6 | 10 / 7 | – | 10 / 7 |
| EQ11 | 400 | 11 / 7 | 8 / 4 (+7 / 6) | 13 / 8 | 13 / 10 |

- *Marginal* is an eigenvalue that is closer to zero than the error of its growth rate, estimated
  from the next coarser grid at second order. It is neither stable nor unstable here.
- The counts are the published ones for EQ1 to EQ5, EQ7, EQ9 and EQ10, each on the finest grid
  used for it. *EQ10* needs 48 cells: on 32 its dissipation is 12 % lower, and two of the ten
  unstable directions are missing.
- *EQ8* has two marginal pairs on 48 cells. On 64 cells one of them is stable,
  $-0.0017 \pm 0.005i$ (error 0.0008). The growth rate of the other one, with the frequency 0.10,
  rises with the grid, from $-0.0086$ to $-0.0027$ and $-0.0008$, at second order towards
  $+0.002$. With this pair the count is the published 15. The 15 on 32 cells is not the same: there
  the first pair is unstable.
- Table 1 prints no Reynolds number for EQ8, so by its caption it is 400. This fits: at Re = 400,
  behind the two turns of the branch, the norm here is 0.199, 0.184 and 0.180 on the three grids,
  at second order towards 0.174, and the printed one is 0.176. The field in the database is another
  point of the branch, at Re = 270, with other counts.
- *EQ6* was counted at three points, because the count changes fast along its branch: 18, 21 and
  27 at $D$ = 2.69, 2.83 and 3.07. The published 19 is at $D$ = 2.82 and Re = 330. The turning
  point is at Re = 350 here instead of 326, so equal dissipation is compared, not equal Re.
  EQ6 was computed on 48 cells only, so these counts have no error; three of the pairs at $D$ = 3.07
  have growth rates below 0.004.
  Between the first two points a pair with all symmetries becomes unstable, from
  $-0.0019 \pm 0.194i$ to $+0.0067 \pm 0.190i$. The paper reports such a pair at Re = 335, still
  stable but nearly marginal, and suspects a Hopf bifurcation just beyond.
- In the symmetric subspace EQ6 has 5 before this change and 7 after it, and 6 in the paper. EQ5
  and EQ6 meet at one turning point, where one real eigenvalue changes sign. Complex ones change
  sign in pairs. So the 4 of EQ5 become 5 or 7, and 6 needs a second real one. The cause of this
  difference is open.
- *EQ11* has the published total of 13 on 64 cells, but 8 of them are symmetric instead of 10. A
  further symmetric pair lies almost at zero, $-0.0009 \pm 0.090i$. With it the counts would be 15
  and 10. The cause of this difference is open too. The dissipation is 6 %, 3 % and 1.4 % below
  the published one on the three grids.
- As for EQ2, frequencies above 0.287 come out folded. This changes the frequency given here and,
  slightly, the growth rate, not the solution. EQ2 is counted on 32 cells in the run with
  `--time 7`.
- The dissipation and the smallest unstable and largest stable growth rate of each solution are in
  [`docs/ecs/couette_unstable.csv`](../ecs/couette_unstable.csv).

## Run time

| Run | Hardware | Newton | Time |
|---|---|---|---|
| D3Q27 HRR, 66 × 24 × 30 | the workstation GPU, shared, double precision | 5 iterations | 473 s |
| D3Q27 HRR, 88 × 32 × 40 | the same | 3 iterations | 1227 s |
| D3Q19 corrected, TRT, 66 × 24 × 30 | the same | 5 iterations | 968 s |
| EQ2, D3Q27 HRR, 88 × 32 × 40 | the same | 4 iterations | 512 s |
| D3Q19 MRT, 66 × 24 × 30 | the same | 5 iterations | 149 s |
| D3Q19 MRT, 88 × 32 × 40 | the same | 6 iterations | 1018 s |

## Limits

- The fields above are for EQ1 and EQ2. The unstable eigenvalues were counted on 32 cells only
  for EQ1 and on 48 cells only for EQ5 and EQ6, so without an error.
- In the bifurcation diagram the branches EQ5/EQ6 and EQ10/EQ11 are not converged with the grid.
- EQ2 was not computed on the corrected D3Q19, and there are no eigenvalues on the
  corrected D3Q19 at 32 cells.
- The corrected equilibrium is experimental: D3Q19 on a uniform grid only, and
  at 24 cells one decay rate of a mode that varies along the stream (Re 40)
  is less accurate with it (3.2 % off, against 0.7 % with the standard
  equilibrium).
- The Mach number is 0.17. Halving it on D3Q19 changed the norm by 0.7 %.
- The box is 0.2 % shorter and 0.5 % narrower than the reference cell, because
  the cells are cubes.
- HRR with `hrr_sigma=0.9` has an error of its own in the stress, which grows
  as the relaxation time approaches 1/2.

## References

- J. F. Gibson, J. Halcrow & P. Cvitanović (2008). Visualizing the geometry of
  state space in plane Couette flow. *Journal of Fluid Mechanics*.
  [doi:10.1017/S002211200800267X](https://doi.org/10.1017/S002211200800267X),
  [arXiv:0705.3957](https://arxiv.org/abs/0705.3957).
- J. F. Gibson, J. Halcrow & P. Cvitanović (2009). Equilibrium and travelling-wave
  solutions of plane Couette flow. *Journal of Fluid Mechanics* 638.
  [doi:10.1017/S0022112009990863](https://doi.org/10.1017/S0022112009990863),
  [arXiv:0808.3375](https://arxiv.org/abs/0808.3375).
- The Channelflow database of invariant solutions of plane Couette flow,
  [channelflow.ch](https://www.channelflow.ch), from which the fields of the
  equilibria were taken.
