# Open outlets and moving walls: a tutorial

This guide explains two changes to LattiFlow's flow boundaries:

- a **convective outflow** (`BoundaryType::Outflow`, Python `"outflow"`), an
  outlet that sends back 3.5 times less sound than the pressure outlet and
  disturbs a wake crossing it slightly less;
- **moving walls that use the local fluid density** in their momentum term,
  instead of a fixed density of 1.

It shows why the old schemes go wrong, derives the new ones step by step with
the same formulas and names as the code, and gives a short script that
reproduces the before and after numbers:

```bash
python docs/boundaries/outflow_check.py      # about 20 s on a CPU; writes outflow_check.png
```

The code is in `include/lattiflow/detail/cell/boundary.hpp` (short reference:
[algorithms/outflow.md](../algorithms/outflow.md)); the physics summary is
[methods §6.1–6.2](../methods.md#61-convective-outflow-boundarytypeoutflow).

```{image} ../pictures/open_outlets.png
:alt: Four rows, one per kind of open outlet: a sketch of the last fluid cell and the outlet cell, the name of the kind, what it holds at the edge and what it suits
:width: 100%
:target: ../_images/open_outlets.png
```

*The four kinds of open outlet at a glance. This guide is about the third one, the convective
outflow; the others are in the [walls, inlets and outlets](boundary-guide.md#5-zero-gradient-outlet-and-pressure-inlet)
and in [methods §6](../methods.md#6-boundary-conditions). Click the picture to enlarge it.*

**Contents**

1. [The problem](#1-the-problem)
2. [Where the populations come from](#2-where-the-populations-come-from)
3. [The convective outflow, step by step](#3-the-convective-outflow-step-by-step)
4. [Storing the ghost values](#4-storing-the-ghost-values)
5. [Moving walls with the local density](#5-moving-walls-with-the-local-density)
6. [Checks and results](#6-checks-and-results)
7. [Using it from Python and C++](#7-using-it-from-python-and-c)
8. [Limits, pitfalls and debugging](#8-limits-pitfalls-and-debugging)
9. [References](#9-references)

---

## 1. The problem

### 1.1 The pressure outlet reflects

LattiFlow's pressure outlet (`"pressure"`) is the anti-bounce-back rule
(methods §6): it fixes the density at the outlet to `density` (default 1).
In a weakly compressible LBM, density is pressure, $p = c_s^2 \rho$ with
$c_s^2 = 1/3$. A sound wave reaching a boundary where the pressure is held
fixed must have zero pressure disturbance there, which is only possible if a
reflected wave of opposite sign cancels it: an open pipe end. In the pulse
test of §6 (a density bump of amplitude $\varepsilon/2$ running into the
outlet at a mean flow of 0.05) the pressure outlet sends back **62 %** of
the amplitude.

```{image} ../pictures/outlet_pulse.png
:alt: Two channels with an outlet on the right, each before and after a pulse of pressure meets the outlet. The pressure outlet sends back 62 percent of the pulse, upside down. The convective outflow sends back 18 percent and a low tail
:width: 100%
:target: ../_images/outlet_pulse.png
```

*The pressure along the last 240 cells of the channel, computed with the setup of §6.1: 150 steps after the start, and
after 650 steps. Per cent of the height at the start; viscosity lowers the pulse on its way. Click the picture to
enlarge it.*

Sound in an LBM is not only a curiosity. Starting a simulation impulsively,
vortex shedding, and any change of the inflow all make pressure waves. With
a velocity inlet on one side (which reflects completely) and a pressure
outlet on the other, they bounce back and forth and decay only through
viscosity. Behind a body, the outlet also holds the pressure of the wake at
a fixed value, which changes the wake if the outlet is close.

### 1.2 What an outlet should do instead

In the continuous problem the outlet is not a physical boundary: the flow
simply continues. What leaves should leave, and nothing should come back. The
classic way to write this (Orlanski 1976) is to assume that every quantity
$\phi$ near the outlet is carried out with some speed $U_c$:

$$
\frac{\partial \phi}{\partial t} + U_c\,\frac{\partial \phi}{\partial n} = 0, \tag{1}
$$

with $n$ the outward normal. Anything that obeys (1) passes the outlet
unchanged. In LBM this is applied to the populations themselves (the
convective boundary condition, CBC; Yang 2013 compares it with other LBM
outlets, Lou, Guo & Shi 2013 use it for two-phase flow).

### 1.3 Moving walls give the fluid the wrong momentum

The half-way bounce-back for a wall moving with $\mathbf{u}_w$ is (methods §6)

$$
f_{\bar i}(\mathbf{x}) = f^*_i(\mathbf{x}) - 2 w_i \rho_w \frac{\mathbf{c}_i\cdot\mathbf{u}_w}{c_s^2}. \tag{2}
$$

Before this change $\rho_w$ was the boundary's `density`, 1 by default. §5
shows that the wall then gives the fluid next to it the velocity
$u_w\,\rho_w/\rho$ instead of $u_w$. With buoyancy or gravity the density
next to a wall is not 1: in the travelling-convection-roll test of the ECS
layer it is 0.985, and the rolls drifted faster than the plates that
carry them (+1.59 %).

## 2. Where the populations come from

LattiFlow streams by pulling: the new population of fluid cell $\mathbf{x}$
in direction $i$ is the post-collision population of the cell upstream,

$$
f_i(\mathbf{x}, t+1) = f^*_i(\mathbf{x} - \mathbf{c}_i, t).
$$

If $\mathbf{x} - \mathbf{c}_i$ is a boundary cell, it holds no fluid and
`apply_boundaries()` must supply $f_i(\mathbf{x})$ instead. Each boundary type
is a rule for these **unknown populations**. Boundary cells are never
collided or updated themselves.

At an outlet on the right ($x$ = last column), the unknown populations of the
last fluid column are those with $c_{ix} = -1$: three in D2Q9, five in D3Q19,
nine in D3Q27.

## 3. The convective outflow, step by step

### 3.1 The ghost node

Apply (1) to each unknown population, $\phi = f^*_i$. We need its value at
the outflow cell $\mathbf{x}_g = \mathbf{x} - \mathbf{c}_i$ at the new time.
The outflow cell is treated as a **ghost node**: it keeps its own value of
$f^*_i$, called $g_i$, from one step to the next (§4 shows where). The
population entering the fluid is then

$$
f_i(\mathbf{x}, t+1) = g_i(t+1).
$$

### 3.2 Discretizing the convection

Discretize (1) at the ghost node, in time with one implicit (backward Euler)
step and in space with the upwind difference along the link, from the fluid
cell $\mathbf{x}$ (inside) to the ghost $\mathbf{x}_g$ (outside), one lattice
spacing in each direction the link moves:

$$
\frac{g_i^{\text{new}} - g_i^{\text{old}}}{\Delta t}
+ \lambda_i\,\frac{g_i^{\text{new}} - f^*_i(\mathbf{x})}{\Delta x} = 0 .
$$

In lattice units $\Delta t = \Delta x = 1$. Solving for $g_i^{\text{new}}$:

$$
g_i^{\text{new}} = \frac{g_i^{\text{old}} + \lambda_i\, f^*_i(\mathbf{x})}{1 + \lambda_i}. \tag{3}
$$

The convection speed is the local flow speed out of the domain along the
link,

$$
\lambda_i = \max\bigl(0,\; -\mathbf{c}_i \cdot \mathbf{u}(\mathbf{x})\bigr), \tag{4}
$$

with $\mathbf{u}(\mathbf{x}) = \sum_j \mathbf{c}_j f^*_j / \rho$ the velocity of
the fluid cell from its own post-collision populations (the same velocity the
pressure outlet uses). $-\mathbf{c}_i$ points out of the domain, so
$-\mathbf{c}_i\cdot\mathbf{u}$ is the outward speed: $u_n$ on the straight
links, $u_n$ plus the tangential velocity along the link on diagonal links.

Why these choices:

- **Implicit**: (3) is a weighted average of $g^{\text{old}}$ and
  $f^*_i(\mathbf{x})$ with weights $1/(1+\lambda)$ and $\lambda/(1+\lambda)$,
  both between 0 and 1. It cannot overshoot for any $\lambda \ge 0$, so it is
  stable whatever the flow speed.
- **Upwind along the link**: the only interior value needed is
  $f^*_i(\mathbf{x})$, which the cell already has. No second cell along the
  normal is read, which keeps the scheme local to one cell (and simple on a
  refined grid, §4.2).
- **$\max(0, \cdot)$**: where fluid flows **into** the domain through the
  outlet along this link (backflow, e.g. a vortex crossing it),
  $\lambda = 0$ and the ghost value is kept as it is. Nothing from inside is
  copied outwards against the flow. (In the code, `convective_outflow()`
  returns $g_i^{\text{old}}$ for these links, also skipping the pull of §3.3:
  letting the ghost follow the interior during backflow made the cylinder
  wake with the outlet $4D$ behind the body blow up.)

### 3.3 Holding the mean density

Equation (3) alone has a weakness that shows up in the cylinder test (§6.3):
it imposes **no** density. With a velocity inlet the mean density of the
domain is then free. The inlet (bounce-back (2) with the inlet's `density`
$\rho_{in}$, default 1) fixes the momentum $\rho u$ coming in, not the
velocity: if the domain density drifts to $\rho$, the inflow speed becomes
$U \rho_{in}/\rho$. Every density level is a steady solution, so a drift
caused by the start-up transient never goes away. In the cylinder test the
density at the outlet settled at 0.98–0.99 and the Strouhal number and drag
came out 1.4–1.9 % too high at every outlet distance, $30D$ included.

The fix is a weak pull of the ghost values towards the reference density
$\rho_0$ (the boundary's `density`, default 1). Add to (1) a relaxation term
with rate $\kappa$ towards the interior population rescaled to the density
$\rho_0$,
$f^*_i(\mathbf{x})\,\rho_0/\rho(\mathbf{x})$ (same velocity, density
$\rho_0$):

$$
\frac{\partial g_i}{\partial t} + \lambda_i\,(g_i - f^*_i)
= -\kappa\,\Bigl(g_i - \frac{\rho_0}{\rho}\, f^*_i\Bigr).
$$

The same implicit step gives the formula in the code (`convective_outflow()`):

$$
\boxed{\;g_i^{\text{new}} = \frac{g_i^{\text{old}} + \lambda_i\, f^*_i(\mathbf{x})
+ \kappa\,\dfrac{\rho_0}{\rho(\mathbf{x})}\, f^*_i(\mathbf{x})}{1 + \lambda_i + \kappa},
\qquad f_i(\mathbf{x}) = g_i^{\text{new}}\;} \tag{5}
$$

with $\kappa$ = `BcEntry::relax` = 0.03 per time step (fixed in
`make_bc_entry()`). Properties:

- still a weighted average (weights $1, \lambda, \kappa$), so stable for all
  $\lambda \ge 0$;
- in a steady state $g = g^{\text{old}}$, and (5) gives
  $g = f^*_i\,(\lambda + \kappa\rho_0/\rho)/(\lambda + \kappa)$: the only steady
  state with zero normal gradient ($g = f^*$) has $\rho = \rho_0$ at the
  outlet;
- $\kappa$ is smaller than typical $\lambda$ (the outflow speed, 0.05–0.1),
  so on the time scale of waves and vortices the outlet still acts mostly as
  the convective condition; on long time scales it behaves like a pressure
  outlet. This is the same idea as the "partially non-reflecting" pressure
  relaxation of characteristic boundary conditions (Rudy & Strikwerda 1980;
  Poinsot & Lele 1992), here applied to the populations.

**Choosing $\kappa$.** We measured the three tests of §6 for several values
(`reflection.py` and `cylinder_outflow.py` with the value patched in; errors
against the long domains of §6; also in `outflow_kappa_scan.csv`):

| $\kappa$ | pulse $R$ | vortex: $u$ error | vortex: $p$ error | cylinder $L = 6D$: St, $C_d$ error |
|---|---|---|---|---|
| 0 | 0.151 | 0.0188 | 0.158 | +1.77 %, +1.41 % |
| 0.003 | 0.135 | 0.0148 | 0.123 | −0.45 %, −0.16 % |
| 0.01 | **0.104** | 0.0074 | 0.081 | −0.45 %, −0.18 % |
| **0.03** | 0.178 | **0.0054** | **0.036** | −0.47 %, −0.18 % |
| 0.1 | 0.344 | 0.0206 | 0.101 | not run |
| pressure outlet | 0.617 | 0.0062 | 0.041 | −0.65 %, −0.24 % |

(Rows 0.003–0.1 were measured before the backflow rule above was added; it
does not act in the pulse and vortex tests, where the flow never reverses.)
Any $\kappa > 0$ removes the density drift. Without the pull ($\kappa = 0$)
the vortex error is three to four times that of the pressure outlet; we
checked that this is not a mean-pressure drift (the pressure errors are
measured after removing the mean, and splitting them into the part that is
uniform across the channel and the rest shows that most of the error is the
local, non-uniform part: the vortex is distorted while it crosses the
outlet). The pull lets the ghost values follow the cell next to them faster
(rate $\lambda + \kappa$ instead of $\lambda$) and towards the right density,
and that removes most of the distortion. Too strong a pull (0.1) makes the
outlet act like a pressure outlet again. We chose $\kappa = 0.03$, the value
with the smallest vortex error, because wakes are what the outflow is for;
it reflects sound 3.5 times less than the pressure outlet, though not as
little as $\kappa = 0.01$. Note that $\kappa$ is a rate per time step: on a
refined grid it acts per step of each level.

### 3.4 What it costs

The density and velocity of the cell are computed once, and only for cells
that have an outflow (or pressure, or moving-wall) neighbour; walls at rest
skip this pass entirely. Per unknown link the outflow adds one read
($g^{\text{old}}$) and one write ($g^{\text{new}}$).

## 4. Storing the ghost values

### 4.1 Regular grid

The populations live in two arrays, `f_` (read) and `f_next_` (written),
swapped after each step. Both have a slot for every cell and direction,
boundary cells included, and boundary slots are otherwise never used. So the
ghost value $g_i$ of the outflow cell $\mathbf{x}_g$ is simply stored in the
outflow cell's own slot $(\mathbf{x}_g, i)$:

| | where | when |
|---|---|---|
| $g_i^{\text{old}}$ | `f_(x_g, i)`: read by the pull as the "upstream population" (`nbr_f(i)`) | during the step |
| $g_i^{\text{new}}$ | `f_next_(x_g, i)`: written by the `ghost(i, v)` callback | during the step; read in the next step |

This is race-free: the slot $(\mathbf{x}_g, i)$ is written only by the one
fluid cell $\mathbf{x} = \mathbf{x}_g + \mathbf{c}_i$ (each slot has exactly
one downstream cell along its own direction), and it is written into the
other buffer than the one being read. Both buffers are initialised with the
same populations (`fill_uniform` / `fill_from_fields` fill boundary cells
too), so the first step starts from the initial state.

Other passes that rebuild the populations at the boundary (for output,
forces or the ECS layer) call `apply_boundaries()` with `NoGhost`, which
writes nothing; they compute the same $g^{\text{new}}$ from the same input,
so they agree with the time step.

### 4.2 Refined grid

In the `RefinedSolver` each block of $B^d$ cells has a one-cell halo.
`read_up()` reads the upstream population from the same-level neighbour block
if there is one, otherwise from the block's own halo. `write_up()` is its
mirror image and writes $g_i^{\text{new}}$ to the same place. Halo cells with a
boundary id are no longer rebuilt by `HaloFill` (they were set to the rest
state before; only their id is ever read for walls and pressure outlets), so
ghost values in a halo also persist from step to step. This works at any
level and where the outlet crosses a level interface.

## 5. Moving walls with the local density

### 5.1 Where the wall term comes from

Half-way bounce-back reflects a population that hits the wall:
$f_{\bar i}(\mathbf{x}) = f^*_i(\mathbf{x})$, where $\bar i$ is the opposite
direction. For a moving wall, the reflected population must carry the wall's
momentum. Demand that the rule holds exactly for the equilibrium of fluid
moving with the wall, density $\rho$, velocity $\mathbf{u}_w$. To first order
in $\mathbf{u}$,

$$
f^{eq}_i = w_i \rho\Bigl(1 + \frac{\mathbf{c}_i\cdot\mathbf{u}}{c_s^2}\Bigr),
\qquad
f^{eq}_{\bar i} - f^{eq}_i = -2 w_i \rho\,\frac{\mathbf{c}_i\cdot\mathbf{u}_w}{c_s^2},
$$

since $\mathbf{c}_{\bar i} = -\mathbf{c}_i$ and $w_{\bar i} = w_i$. This is (2)
with $\rho_w = \rho$, **the density of the fluid at the wall**. In the code
(`bounce_back()`) the populations are indexed by the direction that arrives
at the fluid cell, so the sign flips:
`f[i] = f_opp + 6 w_i rho_w (c_i . u_w)`, with $6 = 2/c_s^2$.

### 5.2 What a fixed density does

If $\rho_w = 1$ is used where the fluid has density $\rho$, the wall adds the
momentum of fluid of density 1 moving at $\mathbf{u}_w$; the fluid of density
$\rho$ next to it ends up moving at

$$
u \approx u_w\,\frac{\rho_w}{\rho}.
$$

For $\rho = 0.985$ that is $u_w (1 + 1.5\,\%)$: the measured drift excess
of the travelling rolls (+1.59 %) is this error.

### 5.3 The change

A `Wall` with a non-zero velocity now sets `BcEntry::local_rho`, and
`apply_boundaries()` uses

$$
\rho_w = \rho(\mathbf{x}) = \sum_j f^*_j(\mathbf{x}),
$$

the density of the fluid cell next to the wall, from the same pass that
gives the outlet its velocity. The wall force (momentum exchange) uses the
same $\rho_w$, so force and flow stay consistent.

One exception keeps mass conserved. Next to a flat moving wall the terms of
the links into one cell cancel (one link has $+c_x u_w$, its mirror
$-c_x u_w$), so they add no mass whatever $\rho_w$ is. In a cell where a
moving wall meets a static one, such as the top corners of a lid-driven
cavity, one of the pair comes from the static wall and the term adds mass
$\pm 6 w_i \rho_w u_w$. With a fixed $\rho_w$ the two corners add equal and
opposite amounts; with the local density they would not (the corner
densities differ), and the cavity's mass drifted by 1.5 % in 64 000 steps.
So `moving_links_balanced()` checks whether the terms of a cell cancel, and
only then uses the local density; otherwise it keeps the boundary's
`density`, as before.

What does **not** change:

- walls at rest: the term is zero, results are bit-identical;
- velocity inlets (`"velocity"`) keep their `density` (default 1): an inlet
  imposes a mass flux, which is what the fixed density gives;
- mass: conserved exactly where it was before (see the exception above).

## 6. Checks and results

All numbers below come from scripts in `docs/boundaries/`. `outflow_check.py`
is the quick one (two small cases, before and after, about 20 s on a CPU);
the others are the full validation runs.

![pulse and Couette check](outflow_check.png)

### 6.1 Acoustic pulse (`outflow_check.py`, `reflection.py`, `test_boundaries.cpp`)

A quasi-1D channel, 600 cells long, mean flow 0.05 from a velocity inlet to
the outlet, density bump $\varepsilon\, e^{-(x-400)^2/64}$. The right-going
half leaves through the outlet; at step 650 we measure what came back.

| outlet | reflected / incident amplitude $R$ (D2Q9, D3Q19, D3Q27) |
|---|---|
| pressure (before) | 0.617 |
| outflow (now) | 0.178 |

The three lattices give the same numbers to four digits (the test is
one-dimensional). The figure shows where the difference comes from: the
pressure outlet sends back a sharp inverted copy of the pulse; the outflow
sends back a small dip and a long, low tail, the slow return of the outlet
density to $\rho_0$ through the pull of §3.3.

### 6.2 Vortex crossing the outlet (`reflection.py`)

A Gaussian vortex (radius 10 cells, peak speed 0.01) in a mean flow of 0.05
crosses the outlet of a 400 × 200 channel. While it crosses (steps 1800 to
2700), the fields in $x < 380$ are compared with the same flow in a channel
1600 cells long, whose outlet is too far away to matter by then. The
largest difference is what the outlet sends back, relative to the vortex's
peak speed and to its pressure dip ($p$ with its mean removed):

| outlet | $u$ error | $p$ error |
|---|---|---|
| pressure (before) | 0.0062 | 0.041 |
| outflow without the pull ($\kappa = 0$) | 0.0188 | 0.158 |
| outflow (now, $\kappa = 0.03$) | 0.0054 | 0.036 |

The pressure outlet is already good for a slow vortex (its pressure dip is
tiny: $\Delta p / p \approx 10^{-4}$); the outflow is about 13 % better.
Without the pull the outflow was three to four times worse (§3.3 explains
why and how we checked that it is not a mean-pressure drift).
**Which outlet to pick:** for wakes and vortices both are good and the
outflow is slightly better; for sound, start-up transients and flows with
pressure waves the outflow reflects 3.5 times less; when the outlet pressure
itself matters (a prescribed pressure drop) use the pressure outlet.

### 6.3 Cylinder wake at Re = 100 (`cylinder_outflow.py`)

Cylinder of diameter $D = 30$ cells, $U = 0.06$, channel $8D$ high with walls,
inlet $5D$ in front of the cylinder, outlet $L D$ behind it. The reference is
the pressure outlet at $L = 30$: St = 0.2015, $C_d$ = 1.699.

| outlet $L/D$ | pressure: St, $C_d$ error | outflow: St, $C_d$ error |
|---|---|---|
| 30 | reference (St 0.2015, $C_d$ 1.699) | +0.02 %, +0.02 % |
| 10 | +0.13 %, +0.07 % | +0.25 %, +0.22 % |
| 6 | −0.65 %, −0.24 % | −0.46 %, −0.18 % |
| 4 | −1.94 %, −0.09 % | −2.29 %, −0.50 % |
| 3 | no shedding, $C_d$ −13.9 % | −1.41 %, +0.41 % |

Both outlets stay within 1 % down to $L = 6D$; the outflow is slightly
closer there. At $L = 4D$ neither does (the outflow is a little worse in
St). At $L = 3D$ the pressure outlet suppresses the shedding altogether,
while the outflow still gives St within 1.4 % and $C_d$ within 0.4 %. So
the outflow does not let the domain be much shorter than the pressure outlet
does for this wake at low Mach number; what it buys is robustness at very
short distances and much less reflected sound. Before the density pull of
§3.3 the outflow was 1.4–1.9 % off at every $L$, $30D$ included (inflow
speed drift).

### 6.4 Moving walls

| case | fixed density 1 (before) | local density (now) |
|---|---|---|
| Couette flow, density 0.97–1.03 across the gap, max error of $u/U$ (`outflow_check.py`, `test_boundaries.cpp`) | 3.0e-2 | 9.4e-4 |
| travelling convection rolls, drift excess over the plate speed (`moving_plates_drift.py`, `test_ecs.py`) | +1.59 % | −0.11 % |

The Couette error before is the density at the lid, $1/0.97 - 1 = 3\,\%$,
exactly as §5.2 predicts. The remaining −0.11 % of the rolls is a
discretisation error, not an error of the wall term: it falls with
resolution. Measured from the phase speed of the rolls' Fourier mode
(`moving_plates_phase.py`; the same −0.106 % as the Newton search):

| case ($U = 0.01$ unless noted) | drift / $U$ − 1 |
|---|---|
| BGK, $\tau = 0.8$, $H$ = 16 / 32 / 64 | −0.106 / −0.082 / −0.028 % |
| BGK, $\tau = 0.8$, $U = 0.005$ | −0.106 % |
| BGK, $H = 16$, $\tau$ = 0.65 / 0.7 / 0.789 / 0.9 | −0.416 / −0.360 / −0.145 / +0.362 % |
| TRT ($\Lambda = 3/16$), $H = 16$, $\tau$ = 0.65 / 0.8 / 0.9 | −0.673 / −0.244 / +0.326 % |
| scalar pattern only (no gravity, uniform flow), $\tau$ = 0.65 / 0.789 / 0.8 | −0.234 / −0.001 / +0.025 % |

It does not depend on $U$ (not a Mach-number effect), and TRT with the
wall-exact $\Lambda = 3/16$ is no better (not the wall slip of bounce-back).
The scalar alone drifts by the third-order (dispersion) error of the
lattice Boltzmann advection, $\propto (\tau^2 - \tau + \tfrac16)(k\,\Delta x)^2$:
it vanishes at $\tau = \tfrac12 + 1/\sqrt{12} = 0.789$ and falls four times
when $H$ doubles. The rolls keep −0.145 % at that $\tau$, so the flow's own
advection error adds to it; we did not separate it further. For a drift
within 0.05 % use $H \ge 64$ cells (or, at $H = 16$,
$\tau$ near 0.82 with BGK and 0.84 with TRT, interpolated from the table).

## 7. Using it from Python and C++

Python: pick the outflow where you would put a pressure outlet. Its
`density` is the reference density $\rho_0$ of §3.3 (default 1).

```python
import numpy as np
import lattiflow as lf

s = lf.Solver((400, 122), tau=0.56)
wall = s.add_boundary("wall")
inlet = s.add_boundary("velocity", velocity=(0.06, 0))
outlet = s.add_boundary("outflow")              # instead of "pressure"
ids = np.zeros(s.shape, np.uint8)
ids[:, 0] = ids[:, -1] = wall
ids[0, 1:-1] = inlet
ids[-1, 1:-1] = outlet
s.geometry = ids
s.add_geometry(lf.circle((90, 61.3), 10))
s.set_uniform(1.0, (0.06, 0))
s.run(1000)
```

The same in C++:

```cpp
auto wall   = sim->add_boundary({lattiflow::BoundaryType::Wall});
auto inlet  = sim->add_boundary({lattiflow::BoundaryType::Velocity, {0.06, 0.0, 0.0}});
auto outlet = sim->add_boundary({lattiflow::BoundaryType::Outflow});
```

The `RefinedSolver` takes the same arguments. A moving wall needs nothing
new: `add_boundary("wall", velocity=(U, 0))` now uses the local density. To
get the old behaviour of a moving wall (fixed density) for comparison, make
the moving boundary a `"velocity"` boundary with the same velocity: it is the
same bounce-back with the fixed `density`
(`moving_plates_drift.py --old` does this).

## 8. Limits, pitfalls and debugging

**Supported**: D2Q9, D3Q19, D3Q27; `Solver` and `RefinedSolver` (any level,
also across a level interface); any face of the box and any shape of outflow
region painted into `geometry`, since the rule is per link. Scalars at an
outflow default to `ScalarBC::Outflow` (zero gradient), as at a pressure
outlet.

**A fixed pressure at τ close to ½.** The rule of `"pressure"` starts a
cell-to-cell oscillation at the outlet when τ is close to ½ (a cylinder wake
with 8 cells across the cylinder at Re = 100, τ = 0.512, ends in NaN after
40 D/U). Use this outflow, or `"pressure_extrapolated"` if the pressure must
be fixed (methods §6); both stay stable there. The second one reflects sound
almost as `"pressure"` does (0.59 and 0.62 of the amplitude of the test pulse
in §1.1) and holds the density half a cell outside the face.

**Not supported** (an error is raised): the MPI solver (ghost values are not
exchanged between ranks), the phase-field solver. The ghost values are not
part of an ECS `FlowMap` state: an ECS search with an outflow would see a
map that depends on hidden state (on a refined grid `FlowMap` raises
`NotImplementedError`; use a `"pressure"` or `"zero_gradient"` outlet). ECS problems are periodic or walled, so
this does not arise in practice.

**Pitfalls**

- Use it **with a velocity inlet** (or another boundary that fixes the mass
  flux). With two outflows, or an outflow and only walls, nothing fixes the
  flow rate except the weak pull to $\rho_0$.
- **Backflow** (fluid entering through the outlet over large parts of it)
  freezes the ghost values of those links (no convection, no pull to
  $\rho_0$). Put the outlet where the flow leaves, as with any outlet.
- **Mean density**: watch `density()` next to the outlet. A few $10^{-3}$
  away from $\rho_0$ during start-up is normal; a steady offset means the flow
  rate is not what the inlet asked for.
- **Not a perfect absorber**: it reflects much less sound than the pressure
  outlet but not nothing (§6.1); in a long run with a closed inlet the
  remaining waves still need viscosity to die out.
- **Initial state**: the ghost values start as the initial populations of
  the outflow cells. Initialise the outflow cells with the flow (e.g.
  `set_uniform(1, U)`) rather than at rest.
- **Moving walls in old results**: results with moving walls next to fluid
  of density $\ne 1$ (buoyancy, gravity, strong pressure gradients) change.
  With density 1 at the wall (a lid-driven cavity at low Mach number) the
  change is of the order of the density variations, $O(\mathrm{Ma}^2)$.
- **Known limitation: sheared flow at the outlet.** The ghost value of link
  $i$ is "zero gradient along $\mathbf c_i$": $g_i \approx f^*_i(\mathbf x)$
  stands for $f^*_i(\mathbf x - \mathbf c_i)$. For a diagonal link the
  outflow cell $\mathbf x - \mathbf c_i$ is in the neighbouring row, so in a
  flow sheared along the outlet the two diagonal links of a cell carry the
  equilibrium difference $\mp 3 w_i\rho\,\partial_t u_n$ (the tangential
  derivative of the normal velocity) with opposite signs. Their mass and
  normal momentum cancel, but they add a tangential momentum
  $\approx 6 w_i \rho\,\partial_t u_n$ per step, which pushes fluid towards
  the fastest stream. In a Poiseuille channel (160 × 32, $U = 0.02$,
  $\tau = 0.8$, BGK or HRR) the centreline speed is 1.48 $U$ upstream and
  rises from about one channel height before the outlet to 1.64 $U$ in the
  last columns (centreline / section mean: 1.5 + 0.002 in the developed
  part, + 0.010 at $H$ to $H/2$ before the outlet, + 0.16 at the outlet;
  pressure outlet: + 0.030), with a transverse velocity of up to 0.1 $U$.
  The flux is exact at every section. Driving the channel by a body force
  instead of a pressure drop gives the same rise, so it is not the missing
  pressure gradient. Keep about one channel height of flow you do not
  evaluate in front of an outflow placed across a boundary layer or a
  sheared jet; wakes and vortices crossing the outlet (§6.2, §6.3) are not
  affected at the accuracy shown there. Where the profile at the outlet
  itself matters, use the pressure outlet (+ 0.030).

  Taking $g_i$ from the fluid cell in the ghost's own row,
  $f^*_i(\mathbf x - \mathbf c_{i,t})$, was tried (December 2026) and is
  not adopted. It lowers the rise at the outlet from + 0.16 to + 0.004,
  but the vortex of §6.2 then leaves with errors of 0.021 (velocity) and
  0.12 (pressure) instead of 0.0054 and 0.036. Eight further settings that
  keep the own-row value and change the density correction all leave a
  pressure error of 0.043 to 0.086 for that vortex; the closest one has a
  rise of + 0.002 (the developed value), a pulse reflection of 0.094 (§6.1) and a pressure error
  of 0.043. The present form is therefore kept, and
  `test_outflow.py::test_outflow_channel` pins its values.

**Debugging tips**

- Reflections: run `reflection.py` with your lattice and compare against the
  CSV in this folder.
- Wrong flow rate or Strouhal number: print the mean density next to the
  outlet; compare with $\rho_0$.
- A NaN that starts at the outlet while vortices cross it: look for strong
  backflow there (negative $u_n$ over much of the outlet). The cylinder
  test runs stably down to $L = 3D$; an earlier version that let ghost
  values follow the interior during backflow blew up at $4D$ (§3.2).
- Refined grids: an outlet crossing a level interface keeps its ghost values
  in the halos; if a refined case gives a jump at the outlet, check that
  `make_tables()` still skips boundary halo entries.

## 9. References

- Orlanski I. (1976) A simple boundary condition for unbounded hyperbolic
  flows. *J. Comput. Phys.* 21, 251. (Title, author, year, DOI
  10.1016/0021-9991(76)90023-1 checked; content from memory, unverified.)
- Lou Q., Guo Z., Shi B. (2013) Evaluation of outflow boundary conditions
  for two-phase lattice Boltzmann equation. *Phys. Rev. E* 87, 063301.
  (Title, authors, year and DOI 10.1103/PhysRevE.87.063301 checked; that the
  convective condition there has exactly the form (3) is from memory,
  unverified.)
- Yang Z. (2013) Lattice Boltzmann outflow treatments: convective conditions
  and others. *Comput. Math. Appl.* 65, 160. (Title, author, year and DOI
  10.1016/j.camwa.2012.11.012 checked; content unverified.)
- Rudy D. H., Strikwerda J. C. (1980) A nonreflecting outflow boundary
  condition for subsonic Navier–Stokes calculations. *J. Comput. Phys.* 36,
  55. (Title, authors, year, DOI 10.1016/0021-9991(80)90174-6 checked;
  content from memory, unverified.)
- Poinsot T. J., Lele S. K. (1992) Boundary conditions for direct
  simulations of compressible viscous flows. *J. Comput. Phys.* 101, 104.
  (Title, authors, year, DOI 10.1016/0021-9991(92)90227-P checked;
  content from memory, unverified.)
- Ladd A. J. C. (1994) Numerical simulations of particulate suspensions via
  a discretized Boltzmann equation. Part 1. *J. Fluid Mech.* 271, 285 (the
  moving-wall bounce-back (2)).
- Krüger T. et al. (2017) *The Lattice Boltzmann Method: Principles and
  Practice.* Springer. (Chapter 5 discusses the wall density in moving-wall
  bounce-back; chapter from memory, unverified.)
