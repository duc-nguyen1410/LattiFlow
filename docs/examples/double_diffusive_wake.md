# Double-diffusive wake on a refined grid

A stream at Re = 100 passes a cylinder in water with background gradients of
heat and salt. Only the perturbations about the background are computed, on a
grid that is refined around the cylinder and its wake. The script prints the
mean drag coefficient, the rms lift coefficient and the Strouhal number. The
page describes two cases: the default, with equal diffusivities of heat and
salt, and salt that diffuses 100 times more slowly than heat, which needs the
`weno5` scheme for the salt.

![Salinity perturbation in the vortex street behind a cylinder in a double-diffusive background](../double_diffusive_wake.gif)

*Perturbation of the salinity, $S'$, over the last 28 $D / U$ of a run with
three refinement boxes (64 cells across the cylinder) and equal diffusivities,
saved with `--gif` (the last command under [Run it](#run-it)). The part shown
is $-3 \le x \le 26$, $-5 \le y \le 5$. The still picture of the same run,
with the vorticity, $T'$ and $S'$, is
[double_diffusive_wake.png](../double_diffusive_wake.png).*

## Problem formulation

A cylinder of diameter $D$ stands in a stream of speed $U$. The water is cold
and fresh above, warm and salty below: the background temperature and the
background salinity both fall with height, at the rates $T_y$ and $S_y$. Salt
makes the layering stable, heat makes it unstable, and the density is stable
as a whole. The inputs are five numbers:

$$
Re = \frac{U D}{\nu}, \qquad
Pr = \frac{\nu}{\kappa_T}, \qquad
\tau = \frac{\kappa_S}{\kappa_T}, \qquad
R_\rho = \frac{\beta\, S_y}{\alpha\, T_y}, \qquad
Ri = \frac{g\, (\beta\, S_y - \alpha\, T_y)\, D^2}{U^2},
$$

the Reynolds number, the Prandtl number, the diffusivity ratio, the density
ratio (salt over heat, as used here) and the Richardson number. $\alpha$ and
$\beta$ are the expansion coefficients of heat and salt.

The script computes the perturbations $T'$ and $S'$ about the background. With
lengths in $D$, velocities in $U$, times in $D / U$, and $T'$ and $S'$
measured by the buoyancy they cause (in $U^2 / D$), the equations are

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \frac{1}{Re}\, \nabla^2 \mathbf u + (T' - S')\, \mathbf e_y,
  \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T'}{\partial t} + \mathbf u \cdot \nabla T'
  &= \frac{1}{Re\, Pr}\, \nabla^2 T' + G_T\, v, \\
\frac{\partial S'}{\partial t} + \mathbf u \cdot \nabla S'
  &= \frac{\tau}{Re\, Pr}\, \nabla^2 S' + G_S\, v,
\end{aligned}
$$

with $v$ the vertical velocity and

$$
G_T = \frac{Ri}{R_\rho - 1}, \qquad G_S = R_\rho\, G_T .
$$

The last term of each scalar equation is the transport of the background by
the vertical velocity. `add_scalar` adds it when it is given
`background_gradient`.

| | |
|---|---|
| Domain | $-20 \le x \le 40$, $-20 \le y \le 20$: 60 $D$ long and 40 $D$ high, the cylinder at the origin |
| Grid | 8 cells across the diameter on the coarsest level (`--cells`): 480 × 320 cells there, lattice D2Q9 for the flow |
| Refinement | `--levels` boxes (1, 2 or 3), each with half the cell size of the one around it: $-5 \le x \le 30$, $\lvert y \rvert \le 5$; $-3 \le x \le 14$, $\lvert y \rvert \le 3$; $-1.5 \le x \le 8$, $\lvert y \rvert \le 2$. The default, one box, gives 16 cells across the cylinder; three boxes give 64 |
| Face `x-`, the inlet | given velocity $\mathbf u = (1, 0)$, $T' = S' = 0$ |
| Face `x+`, the outlet | convective outflow (kind `"outflow"`) |
| Faces `y-`, `y+` | free slip |
| Cylinder | a circle of radius 0.5, at rest |
| Sponge layers | at the outlet (8 $D$ wide), the bottom and the top (5 $D$ wide each), rate 1: they pull the flow to $(1, 0)$ and $T'$, $S'$ to 0 |
| Initial state | fluid at rest, $S' = 0$, and a warm patch $T' = 0.1 \exp(-((x + 3)^2 + (y + 0.3)^2) / 0.5)$ in front of the cylinder, which starts the vortex shedding |
| Start | a uniform force and the inlet bring the stream from 0 to $U$ in 8 $D / U$ as $\tfrac12 (1 - \cos(\pi t / 8))$ |
| Reynolds number | $Re = 100$ (`--reynolds`) |
| Prandtl number | $Pr = 7$ (`--prandtl`) |
| Diffusivity ratio | $\tau = 1$ (`--tau`) |
| Density ratio | $R_\rho = 2$ (`--density-ratio`) |
| Richardson number | $Ri = 0.1$ (`--richardson`) |
| Viscosity | $\nu = 1 / Re = 0.01$ |
| Diffusivities | $\kappa_T = \nu / Pr$, $\kappa_S = \tau\, \kappa_T$ |
| Background gradients | $G_T = 0.1$, $G_S = 0.2$: `background_gradient=(0, -G_T)` and `(0, -G_S)` |
| Buoyancy | `buoyancy=(0, 1)` for $T'$ and `(0, -1)` for $S'$: the term $(T' - S')\, \mathbf e_y$ |
| Scheme of the salt | `"lattice"`, or `"weno5"` when $\tau < 0.1$; `--scheme` sets it by hand and also takes `"fv"` |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the diameter $D$, the stream $U$ and the density |
| Length of the run | 60 $D / U$ (`--time`): 9600 time steps of the coarsest level |

Three choices keep sound waves out of the drag and the lift. The method
carries sound waves, and an incompressible flow has none. The flow starts
from rest and is brought to the speed $U$ smoothly: a sudden start sends out a
pulse that comes back from the inlet and shakes the cylinder. The outlet is
the convective one. And a warm patch starts the shedding, not a cross-flow.

The calls that set this up:

```{literalinclude} ../../examples/double_diffusive_wake.py
:language: python
:start-at: nu = 1.0 / args.reynolds
:end-before: print(sim)
```

All of this is `lf.Simulation`. One call goes through `sim.solver`: during the
smooth start the inlet velocity changes in every time step, and
`update_boundary` of the solver sets it, with the factor `amplitude`. After
the start the script switches the force off and puts the sponge layers in:

```{literalinclude} ../../examples/double_diffusive_wake.py
:language: python
:start-at: "# The smooth start"
:end-before: history, frames = [], []
```

The force on the cylinder is sampled every 0.1 $D / U$. With $\rho = U = D =
1$ the drag and lift coefficients are twice the two components of the force.
The results are taken over the second half of the run. The Strouhal number
$St = f D / U$ is counted from the upward zero crossings of the lift:

```{literalinclude} ../../examples/double_diffusive_wake.py
:language: python
:start-at: "# Drag, lift and Strouhal number"
:end-before: "try:"
```

### Salt that diffuses slowly: `--tau 0.01`

With $\tau = 0.01$ the salt diffuses 100 times more slowly than heat, so
$\nu / \kappa_S = Pr / \tau = 700$. The lattice scheme for a scalar did not
carry this case on the default grid: with `--tau 0.01 --scheme lattice` the
run ended with a total mass that was not a number between the time steps 2000
and 3000 of 9600. The scheme `"weno5"` is a finite-volume scheme (WENO5-Z)
for sharp scalars at a high cell Péclet number
([algorithm](../algorithms/weno_scalar.md),
[feature status](../feature-status.md)). The script chooses it for the
salt when $\tau < 0.1$; the heat stays on the lattice scheme. Nothing else
changes. `--scheme fv` takes the other finite-volume scheme, which keeps the
bounds of a scalar and smooths its fronts more
([which one to choose](../scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes)).

## Reference

The repository holds no reference value for this flow: no published drag, lift
or Strouhal number for a cylinder in a double-diffusive background is quoted
in its files. What can be compared is one case at two resolutions, the
two cases with each other, and the refined with a uniform grid.

## Result

All runs: Re = 100, Pr = 7, Ri = 0.1, $R_\rho = 2$, double precision, on the
workstation GPU; the two cases with 64 cells across the cylinder on an NVIDIA
A30.

| Case | Cells across the cylinder | Averaged over | Drag coefficient | rms lift coefficient | Strouhal number | Number from |
|---|---|---|---|---|---|---|
| Default: $\tau = 1$, scheme `lattice`, `--time 60` | 16 | $t$ = 30 to 60 | 1.117 | 0.150 | 0.1502 | own run |
| `--tau 0.01`, scheme `weno5`, `--time 60` | 16 | $t$ = 30 to 60 | 1.125 | 0.164 | 0.1504 | own run |
| `--tau 0.01 --scheme fv`, `--time 60` | 16 | $t$ = 30 to 60 | 1.121 | 0.162 | 0.1502 | own run |
| `--levels 3 --time 250`, scheme `lattice` (the animation) | 64 | $t$ = 125 to 250 | 1.063 | 0.157 | 0.1456 | own run |
| `--tau 0.01 --levels 3 --time 400`, scheme `weno5` | 64 | $t$ = 200 to 400 | 1.074 | 0.172 | 0.1461 | own run |
| `--tau 0.01 --levels 3 --time 400 --scheme fv` | 64 | $t$ = 200 to 400 | 1.071 | 0.169 | 0.1462 | own run |
| `--tau 0.01 --scheme lattice`, `--time 60` | 16 | | not finite | | | own run |
| Short run of the test, `--time 10` | 16 | $t$ = 5 to 10 | 1.380 | 0.026 | none yet | own run |

- At the same resolution and over the same time, the slow salt changes the
  drag by +0.7 %, the rms lift by +9 % and the Strouhal number by +0.1 %
  (first and second row; the differences are computed here).
- With 64 cells across the cylinder and a run of 400 $D / U$ the drag is
  4.5 % lower, the rms lift 5 % higher and the Strouhal number 2.9 % lower
  than with 16 cells and 60 $D / U$ (fourth and second row). The two runs
  differ in resolution and in the time of averaging, so this is not a
  convergence test.
- A run of 10 $D / U$ ends 2 $D / U$ after the smooth start. The lift does
  not cross zero upwards twice in the 5 $D / U$ of averaging, and the script
  prints `nan` for the Strouhal number.

The refined grid of the default has 235 776 cells in 921 blocks of 16 × 16;
a uniform grid with the cell size of the box would have 666 624. With three
boxes it has 430 848 cells in 1683 blocks against 10 665 984.

### Refined against uniform grid, `weno5` against `fv`

The case $\tau = 0.01$ over $t$ = 200 to 400, with boxes and on a uniform
grid with the cell size of the second box. The uniform run is the same case
without `refine=`; the script has no option for it.

| Salt | Grid | Cells across the cylinder | Drag coefficient | rms lift coefficient | Strouhal number |
|---|---|---|---|---|---|
| `weno5` | uniform | 32 | 1.0725 | 0.1683 | 0.1459 |
| `weno5` | `--levels 2` | 32 | 1.0724 | 0.1685 | 0.1459 |
| `weno5` | `--levels 3` | 64 | 1.0743 | 0.1723 | 0.1461 |
| `fv` | uniform | 32 | 1.0700 | 0.1667 | 0.1460 |
| `fv` | `--levels 2` | 32 | 1.0698 | 0.1669 | 0.1460 |
| `fv` | `--levels 3` | 64 | 1.0714 | 0.1693 | 0.1462 |

- With two boxes the forces are those of the uniform grid: to 0.02 % in the
  drag, 0.11 % in the rms lift and 0.01 % in the Strouhal number, with
  314 112 cells instead of 2 457 600.
- From 32 to 64 cells across the cylinder the drag and the Strouhal number
  change by 0.2 %, the rms lift by 2.2 % (`weno5`) and 1.5 % (`fv`).
- `fv` against `weno5`: drag −0.2 to −0.3 %, rms lift −1 to −2 %, Strouhal
  number +0.05 % at most. The rms of $S'$ over $\lvert y \rvert < 3$ is 0.6 % lower for
  $1 < x < 8$, about 1.5 % for $8 < x < 14$ and 4 to 6 % for $14 < x < 30$, where
  the refined grids have cells of $D / 16$.
- The averages still move a little: from the first to the second half of this time the
  drag falls by 0.3 % and the rms lift by 0.7 to 1.0 % in every run. The differences between
  the runs are the same in both halves, to 0.02 % in the drag and 0.3 % in the rms lift.
- No grid here resolves the salt: at a strain rate of $U / D$ a filament of
  salt becomes $\sqrt{\kappa_S D / U} = 0.004\, D$ thin, and the finest cells are
  $0.016\, D$ wide. The scheme sets the width of the filaments; the forces hardly
  depend on it.

### No false salt at the faces between the levels

![Fluctuation of the salinity with the refinement boxes, and its second differences for two schemes](../double_diffusive_wake_faces.png)

*Top: $S'$ minus its time mean at $t = 400$, scheme `fv`, three boxes (dashed). Middle: the
second difference of $S'$ from cell to cell at the same moment (sum over the two
directions). A line of false salt along a box would show here; only the wake
does. Bottom: the same for the scheme `lattice` at $t = 16$, in a run whose $S'$ then
reaches 14 instead of 0.2.*

The straight edge at $\lvert y \rvert \approx 1.8$ in the top picture is the outer edge of the vortex street in the time mean,
which is subtracted there. The uniform grid, which has no faces, has the same edge, at the same height to $0.03\, D$.

As a number: the second difference of $S'$ in the first row of cells on each side of a
face over that in the third to fifth row on each side, on cells of the coarser level on
both sides (rms along the face and over the moments of the run). A ratio of 1 means
that the face cannot be seen.

| Salt | Faces ahead of the cylinder | Faces at the sides | Faces behind it, where the wake leaves a box |
|---|---|---|---|
| `weno5`, $t$ = 200 to 400 | 0.96 to 1.00 | 0.66 to 0.97 | 1.05 and 1.08 |
| `fv`, $t$ = 200 to 400 | 0.96 to 1.00 | 0.68 to 1.15 | 1.10 and 1.14 |
| `lattice`, $t = 9$ | 14 to 31 | 0.8 to 1.4 | the wake is not there yet |

In the time mean of $S'$, in which the vortices cancel, the two faces behind the cylinder can
be seen: 2 to 3 (`weno5`) and 3 to 8 times (`fv`) the second difference inside a
level. It is at most $1.1 \cdot 10^{-4}\, U^2 / D$, 0.2 % of the rms of $S'$ there.

## Run time

Times of the whole command, with the source of each. The workstation ran other
jobs at the same time; the times on it are upper bounds. The steps are those of the coarsest level.

| Command | Hardware | Cells | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| default | the workstation GPU, double precision | 235 776 | 60 $D / U$ (9600 steps) | 82 s | own run |
| default | 8 cores of an AMD EPYC 7H12, alone on the machine | 235 776 | 60 $D / U$ (9600 steps) | 110 s | own run |
| default | 8 CPU threads, all processors busy with other jobs | 235 776 | 60 $D / U$ (9600 steps) | 512 s | own run |
| `--tau 0.01` (scheme `weno5`) | the workstation GPU, double precision | 235 776 | 60 $D / U$ (9600 steps) | 209 s | own run |
| `--levels 3 --time 250 --gif` | A30, double precision | 430 848 | 250 $D / U$ (40 000 steps) | 96 s | own run |
| `--tau 0.01 --levels 3 --time 400 --gif` | A30, double precision | 430 848 | 400 $D / U$ (64 000 steps) | 321 s | own run |
| `--time 10` | 8 CPU threads | 235 776 | 10 $D / U$ (1600 steps) | 46 s | own run |

The salt on the scheme `weno5` makes the same run 2.5 times longer here (209 s
against 82 s).

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/double_diffusive_wake.py
```

The case with slow salt; the same with three boxes, for a GPU, with an
animation (40 frames); and the command of the animation at the top of this
page:

```bash
python examples/double_diffusive_wake.py --tau 0.01
python examples/double_diffusive_wake.py --tau 0.01 --levels 3 --time 400 --device gpu --gif double_diffusive_wake_tau001.gif
python examples/double_diffusive_wake.py --levels 3 --time 250 --device gpu --gif double_diffusive_wake.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--reynolds` | `100` | Reynolds number $U D / \nu$ |
| `--prandtl` | `7` | Prandtl number $\nu / \kappa_T$ |
| `--tau` | `1` | diffusivity ratio $\kappa_S / \kappa_T$ |
| `--scheme` | by $\tau$ | how the salt is carried: `lattice`, `weno5` or `fv`; without the option `weno5` if $\tau < 0.1$, else `lattice` |
| `--richardson` | `0.1` | Richardson number |
| `--density-ratio` | `2` | density ratio $R_\rho > 1$ |
| `--cells` | `8` | cells across the diameter on the coarsest level |
| `--levels` | `1` | number of refinement boxes: 1, 2 or 3 |
| `--time` | `60` | length of the run in $D / U$; more than 8, the length of the smooth start |
| `--gif PATH` | off | also save an animation of $S'$ over the last 28 $D / U$ |

The script prints the set-up that `Simulation` chose, the numbers of the case,
a progress line about every two seconds, and the result line. This is the
output of the default command on the GPU, without the progress lines:

```text
lattiflow.Simulation(x=(-20, 40), y=(-20, 20) m, cells=(480, 320) on level 0, levels=2, Units(dx=0.125 m, dt=0.00625 s, rho0=1 kg/m^3, tau=0.512, lattice velocity=0.05 (Mach 0.0866), Re=100), device='gpu')
  scalar T: the perturbation about a background with gradient (0.0, -0.1) per m
  scalar S: the perturbation about a background with gradient (0.0, -0.2) per m
  refined grid: 2 level(s), 921 blocks of 16 x 16 cells, 235776 cells (the uniform grid of level 1 would have 666624)
  level 0: cell size 0.125 m (8 cells across ref_length), time step 0.00625 s, tau 0.512, 143616 cells
  level 1: cell size 0.0625 m (16 cells across ref_length), time step 0.003125 s, tau 0.524, 92160 cells within x=(-5, 31), y=(-5, 5) m
  boundary layers added outside the domain to fill whole blocks (level-0 cells; they hold no fluid): x: 7 below, 7 above; y: 7 below, 7 above
Double-diffusive wake, Re = 100, Pr = 7, tau = 1, Ri = 0.1, R_rho = 2: 16 cells across the cylinder, salt by scheme lattice
t = 30 to 60: drag coefficient 1.117, rms lift coefficient 0.150, Strouhal number 0.1502
saved double_diffusive_wake.png
```

It writes `double_diffusive_wake.png` in the current folder: the vorticity,
$T'$ and $S'$ at the end of the run. With `--gif` it also writes the
animation.

## References

The page uses no value from the literature.

## See also

- Guides: [source terms and sponge layers](../source-sponge-guide.md) for the
  background gradients and `sponge_ramp`;
  [heat, salt and other scalars](../user-guide/scalars.md);
  [grid refinement](../user-guide/grid-refinement.md);
  [equations and their terms](../user-guide/equations.md); the algorithm pages
  on the [WENO5-Z scalar](../algorithms/weno_scalar.md) and the
  [convective outflow](../algorithms/outflow.md);
  [known issues](../known-issues.md), number 23, on the pressure outlet at a
  relaxation time close to 1/2, seen on the coarsest level of this flow.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`set_body_force <lattiflow.units.Simulation.set_body_force>`,
  {py:meth}`sponge_ramp <lattiflow.units.Simulation.sponge_ramp>`,
  {py:meth}`set_sponge <lattiflow.units.Simulation.set_sponge>`,
  {py:meth}`force <lattiflow.units.Simulation.force>`,
  {py:class}`lattiflow.runner.Runner`.
- Related: [cylinder on a refined grid in SI units](cylinder_refined_si.md);
  [lee waves](lee_waves.md) and
  [salt fingers in a background gradient](salt_fingers_gradient.md), which
  also compute perturbations about a background.
- Source: [examples/double_diffusive_wake.py](../../examples/double_diffusive_wake.py)
