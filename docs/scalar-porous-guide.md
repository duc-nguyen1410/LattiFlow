# Scalars, buoyancy and porous media in LattiFlow: a guide

This guide explains three features that change what the flow carries or
feels:

- **passive scalars**: temperature, salinity, a concentration or a dye,
  carried by the flow and diffusing (§2–§3);
- **Boussinesq buoyancy**: scalars that push back on the flow through
  gravity, for natural convection (§4);
- **porous zones**: cells whose fluid feels the drag of an unresolved solid
  matrix, after Guo & Zhao (2002) (§5).

Each part starts from the equation we want to solve and builds the lattice
Boltzmann scheme step by step, with a derivation behind every formula. Every
formula is the one the code uses: each section names the file and function,
and [`check_formulas.py`](scalar_porous/check_formulas.py) checks one time
step of LattiFlow against an independent NumPy implementation of the
formulas of this guide, to round-off. Every number and figure comes from a
script in [`docs/scalar_porous/`](scalar_porous/) that you can run again.

Short versions of this material: [methods §7–§9](methods.md#7-scalar-transport),
[algorithms/scalar.md](algorithms/scalar.md) and
[algorithms/forcing.md](algorithms/forcing.md).

**Contents**

1. [Overview](#1-overview)
2. [Passive scalars](#2-passive-scalars)
3. [Validation of the scalar solver](#3-validation-of-the-scalar-solver)
4. [Boussinesq buoyancy](#4-boussinesq-buoyancy)
5. [Porous media](#5-porous-media)
6. [Usage: Python and C++](#6-usage-python-and-c)
7. [Pitfalls and debugging](#7-pitfalls-and-debugging)
8. [Where the code differs from the literature](#8-where-the-code-differs-from-the-literature)
9. [References](#9-references)

**Running the scripts.** Build LattiFlow first ([Installation](getting-started/installation.md)), then
run from the repository root inside the conda environment:

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
export PYTHONPATH=$PWD/build/release/python        # the Python module of your build
python docs/scalar_porous/check_formulas.py        # code = formulas of this guide
```

`build/release` is the directory that `bash scripts/build.sh` creates. If you
built elsewhere, point `PYTHONPATH` there. The validation scripts run on the
CPU with 8 threads (`lattiflow.initialize(num_threads=8)`: on small grids
more threads are slower), except the convection runs, which use the GPU if
there is one.

| Script | What it does | Time |
|---|---|---|
| [`check_formulas.py`](scalar_porous/check_formulas.py) | one step of LattiFlow vs NumPy (scalars, walls, buoyancy, porous) | 2 s |
| [`diffusion_gaussian.py`](scalar_porous/diffusion_gaussian.py) | Gaussian diffusion, convergence order (Fig. 1) | 18 s |
| [`advection_diffusion.py`](scalar_porous/advection_diffusion.py) | Gaussian in a uniform flow (Fig. 2) | 18 s |
| [`rayleigh_benard.py`](scalar_porous/rayleigh_benard.py) | convection onset and heated cavity (Fig. 3) | 6 s on a GPU |
| [`porous_channel.py`](scalar_porous/porous_channel.py) | Brinkman channel, Darcy and Forchheimer (Fig. 4) | 18 s |
| [`checkerboard.py`](scalar_porous/checkerboard.py) | decay of a grid-scale pattern against τ_s (§7) | 1 s |
| [`units.py`](scalar_porous/units.py) | lattice parameters from Ra, Pr and H (§4.3) | instant |
| [`which_scheme.py`](scalar_porous/which_scheme.py) | the schemes at six diffusivities against an exact solution (§2.8) | 45 s |
| `example_*.py`, [`scalar_porous_example.cpp`](scalar_porous/scalar_porous_example.cpp) | the usage examples of §6 | seconds |

Each validation script writes a CSV file and a PNG next to itself;
`--plot` redraws the figure from the CSV without running.

**Units.** Everything is in lattice units: $\Delta x = \Delta t = 1$. The flow
lattice has $c_s^2 = 1/3$; the scalar lattices have their own $c_s^2$ (§2.1).

---

## 1. Overview

| Feature | Equation solved | Turn it on (Python) | Code |
|---|---|---|---|
| scalar | $\partial_t C + \nabla\cdot(C\mathbf u) = D\nabla^2 C$ | `s = sim.add_scalar(D)` | `scalar.hpp` |
| several scalars | one equation each (at most 4) | call `add_scalar` again | `ScalarSet` |
| buoyancy | force $\mathbf F = -\mathbf g\sum_s\beta_s(C_s - C_{0,s})$ on the flow | `sim.gravity = g`, `add_scalar(D, expansion=β, reference=C0)` | `Forcing`, `KokkosSolver::forcing()` |
| porous zone | Brinkman–Forchheimer equation for the superficial velocity | `z = sim.add_porous(ε, K)`, mark cells with `z` | `porous_flow()` in `forcing.hpp` |

All three run inside the same fused kernel as the flow
(`StreamCollide` in `time_step.hpp`). For every fluid cell, in this order:

1. stream and apply the boundaries of the flow populations $f_i$;
2. compute ρ and **u** (with the porous drag in a porous zone);
3. collide the flow, with the force (body force + buoyancy, + drag);
4. for each scalar: stream $h_i$, apply the scalar boundaries, collide with
   the mass flux ρ**u** of step 2.

So the scalars see the velocity of the *same* time step, and the flow sees
the scalars of the *previous* step (§4.2).

---

## 2. Passive scalars

### 2.1 The problem and the lattice

A scalar $C(\mathbf x, t)$ — a temperature, a concentration — is carried by
the flow and diffuses:

$$
\partial_t C + \nabla\cdot(C\mathbf u) = \nabla\cdot(D\nabla C). \tag{S1}
$$

LattiFlow solves (S1) with a second set of populations $h_i$, one set per
scalar, on its own lattice. A scalar needs only its zeroth moment
$C = \sum_i h_i$ to be conserved and its first moment (the flux) to be right;
it does not need the second-order isotropy that the momentum equation needs.
So a small lattice is enough:

| Flow lattice | Scalar lattice | Velocities $\mathbf c_i$ | Weights $w_i$ | $c_s^2 = \sum_i w_i c_{ix}^2$ |
|---|---|---|---|---|
| D2Q9 | **D2Q5** | rest, (±1, 0), (0, ±1) | 1/3, 1/6 × 4 | **1/3** |
| D3Q19, D3Q27 | **D3Q7** | rest, the 6 face neighbours | 1/4, 1/8 × 6 | **1/4** |

The choice is automatic: the scalar lattice follows the flow lattice
(`SS` in `solver_impl.hpp`; `D2Q5`, `D3Q7` in `stencils.hpp`). Note the
**different sound speed of D3Q7**, $c_s^2 = 1/4$: the same diffusivity gives
a different relaxation time in 2D and 3D.

```{image} pictures/scalar_coupling.png
:alt: A cell of the flow with nine populations and a cell of a scalar with five. An arrow from the flow to the scalar: the mass flux of the flow carries the scalar. An arrow back: buoyancy pushes the flow. Below, the diffusivity from the relaxation time, seven populations in 3D, and up to four scalars
:width: 100%
:target: _images/scalar_coupling.png
```

*The two sets of populations of one cell. §2.2 to §2.4 derive the upper arrow, §4 the lower one. Click the picture
to enlarge it.*

The weights satisfy the three lattice sums that the derivation below needs:

$$
\sum_i w_i = 1, \qquad \sum_i w_i c_{i\alpha} = 0, \qquad
\sum_i w_i c_{i\alpha}c_{i\beta} = c_s^2\delta_{\alpha\beta}, \qquad
\sum_i w_i c_{i\alpha}c_{i\beta}c_{i\gamma} = 0. \tag{S2}
$$

(The odd sums vanish because every velocity has its opposite.)

### 2.2 The equilibrium

We want the scheme to reproduce (S1). Section 2.3 shows that it does if the
equilibrium has the moments

$$
\sum_i h_i^{eq} = C, \qquad \sum_i \mathbf c_i h_i^{eq} = C\mathbf j, \qquad
\sum_i \mathbf c_i\mathbf c_i h_i^{eq} = c_s^2 C\,\mathbf I ,
$$

where $\mathbf j$ is the advecting velocity. The simplest function with these
moments is linear in $\mathbf j$:

$$
h_i^{eq} = w_i\,C\left(1 + \frac{\mathbf c_i\cdot\mathbf j}{c_s^2}\right),
\qquad \mathbf j = \rho\mathbf u. \tag{S3}
$$

Check with (S2): $\sum_i h_i^{eq} = C$; $\sum_i c_{i\alpha} h_i^{eq} =
C\, j_\beta \sum_i w_i c_{i\alpha}c_{i\beta}/c_s^2 = C j_\alpha$;
$\sum_i c_{i\alpha}c_{i\beta}h_i^{eq} = c_s^2 C\delta_{\alpha\beta}$ (the
$\mathbf j$ term has three $\mathbf c$'s and vanishes).

The equilibrium has no $\mathbf u\mathbf u$ term. That makes it simple and
cheap, and it costs a small, known error (§2.3).

If the scalar has a reference value $C_0$ (`add_scalar(reference=)`), the flux carries only $C - C_0$:
$h_i^{eq} = w_i\left[C + (C - C_0)\,\mathbf c_i\cdot\mathbf j/c_s^2\right]$ ([why](algorithms/scalar.md)).

**Code:** `scalar_feq()` in `include/lattiflow/detail/cell/scalar.hpp`.

### 2.3 Collision, and where the diffusivity comes from

Each scalar relaxes to (S3) with its own BGK rate (scalars always use BGK;
the `collision=` option of the solver acts on the flow only):

$$
h_i(\mathbf x + \mathbf c_i, t+1) = h_i - \frac{1}{\tau_s}\left(h_i - h_i^{eq}\right). \tag{S4}
$$

**Chapman–Enskog in four lines.** Expand $h_i = h_i^{(0)} + \epsilon h_i^{(1)} +
\epsilon^2 h_i^{(2)}$ with $h_i^{(0)} = h_i^{eq}$, time derivatives
$\partial_t = \epsilon\partial_{t_1} + \epsilon^2\partial_{t_2}$ and gradients
$\nabla = \epsilon\nabla_1$, and Taylor-expand the left side of (S4)
(Krüger et al. 2017, ch. 8, does this in detail). Writing
$\mathcal D_i = \partial_{t_1} + \mathbf c_i\cdot\nabla_1$:

- order ε: $\mathcal D_i h_i^{(0)} = -h_i^{(1)}/\tau_s$. Summed over $i$
  (collision conserves $C$, so $\sum_i h_i^{(1)} = 0$):
  $\partial_{t_1}C + \nabla_1\cdot(C\mathbf j) = 0$;
- the first moment of the same equation gives the non-equilibrium flux
  $\sum_i \mathbf c_i h_i^{(1)} = -\tau_s\left[\partial_{t_1}(C\mathbf j) + c_s^2\nabla_1 C\right]$;
- order ε²: $\partial_{t_2}C + \left(1 - \frac{1}{2\tau_s}\right)\nabla_1\cdot\sum_i\mathbf c_i h_i^{(1)} = 0$.

Put together ($\epsilon$ back to 1):

$$
\partial_t C + \nabla\cdot(C\mathbf j) =
\nabla\cdot\left[\left(\tau_s - \tfrac12\right)\left(c_s^2\nabla C + \partial_t(C\mathbf j)\right)\right]. \tag{S5}
$$

The first term on the right is diffusion with

$$
\boxed{D = c_s^2\left(\tau_s - \tfrac12\right)}, \qquad
\tau_s = \frac{D}{c_s^2} + \frac12 , \qquad
\omega_s = \frac{1}{\tau_s}. \tag{S6}
$$

The second term is the error of the linear equilibrium. In a uniform flow
$\partial_t(C\mathbf j) = \mathbf j\,\partial_t C \approx -\mathbf j(\mathbf j\cdot\nabla C)$,
so the scheme diffuses with the tensor

$$
\mathbf D_{eff} = \left(\tau_s - \tfrac12\right)\left(c_s^2\,\mathbf I - \mathbf j\mathbf j\right):
\qquad D_\parallel = D\left(1 - \frac{U^2}{c_s^2}\right),\quad D_\perp = D \tag{S7}
$$

along and across a flow of speed $U$. The relative error is $U^2/c_s^2$:
0.3 % at $U = 0.03$, 3 % at $U = 0.1$ on D2Q5, 4 % on D3Q7. Section 3.2
measures it. (Chopard, Falcone & Latt 2009 discuss this term and how to
remove it with a correction; LattiFlow does not correct it.)

**Code:** $\omega_s$ = `1 / (diffusivity / SS::cs2 + 0.5)` in `add_scalar()`
(`solver_scalars.hpp`); the relaxation in `ScalarSet::update()` (`scalar.hpp`).

### 2.4 Coupling to the flow: the mass flux ρu

The advecting velocity in (S3) is $\mathbf j = \rho\mathbf u$, the mass flux
of the flow at the same cell and the same time step, with $\mathbf u$
including the Guo half-force (`flow_cell()` returns it; the kernel passes
`rho * ux, ...` to `ScalarSet::update()`, `time_step.hpp`). By (S5) the
scheme solves

$$
\partial_t C + \nabla\cdot(C\rho\mathbf u) = D\nabla^2 C .
$$

Why ρ**u** and not **u**? The LBM flow is weakly compressible: in a steady
flow it conserves mass exactly, $\nabla\cdot(\rho\mathbf u) = 0$, but
$\nabla\cdot\mathbf u = -\mathbf u\cdot\nabla\rho/\rho = O(Ma^2) \neq 0$.
With $\mathbf u$ a uniform scalar would see a spurious source
$C\nabla\cdot\mathbf u$ and drift; with ρ**u** a uniform scalar stays
exactly uniform ([measured](user-guide/scalars.md): a 1 % drift along a channel with
$\mathbf u$). Since $\rho = 1 + O(Ma^2)$, the two differ by $O(Ma^2)$ in the
advection speed, the same order as the compressibility error of the flow.

In a porous zone $\mathbf u$ is the superficial velocity (§5); the scalar is
advected with it, with no porosity factor (§5.7).

### 2.5 Boundary conditions

Boundary cells are not updated. For a fluid cell $\mathbf x$ whose upstream
neighbour $\mathbf x - \mathbf c_i$ is a boundary cell, the incoming
population $h_i(\mathbf x)$ is built from the cell's own post-collision
populations $h^*$ of the previous step. The wall sits half-way between the
two cells. Let $\bar i$ be the opposite direction.

| Condition | Rule (`scalar_boundary()`) | Physical meaning |
|---|---|---|
| zero flux | $h_i = h^*_{\bar i}$ | bounce-back: insulated wall, impermeable |
| value $C_w$ | $h_i = -h^*_{\bar i} + 2w_iC_w$ | anti-bounce-back: fixed temperature or concentration |
| outflow | $h_i = h^*_i$ (own cell) | zero normal gradient, first order |

Why these work:

- **Zero flux.** The flux through the wall along link $i$ is
  $h^*_{\bar i} - h_i$ (what leaves minus what comes back). Bounce-back
  makes it zero on every link, so neither diffusion nor advection carries
  $C$ through the wall; $\sum C$ is conserved in a closed box
  (`total_scalar()`).
- **Value.** At the wall the populations are close to equilibrium. The sum
  of a pair of opposite equilibria is $h_i^{eq} + h_{\bar i}^{eq} = 2w_iC$:
  the $\mathbf j$ term of (S3) is odd and cancels (and $\mathbf j = 0$ at a
  resting wall anyway). Setting $h_i + h^*_{\bar i} = 2w_iC_w$ therefore
  imposes $C = C_w$ at the half-way point. Between a hot and a cold wall it
  gives the exact linear profile (`tests/test_scalar.cpp`, item 3; the
  Python test `test_heated_wall_shorthand_and_vtk` checks it to 10⁻⁶).
- **Outflow.** Copying the cell's own outgoing population is a zero-gradient
  extrapolation; it is first order and leaves a thin layer where the outflow
  is not uniform ([notes](user-guide/scalars.md): ≲ 1.5 % over ~10 cells).

The scalar condition is chosen **per boundary id and per scalar**
(`Boundary::scalar_bc[s]`, `scalar_value[s]`). Defaults (`ScalarBC::Auto`,
`make_bc_entry()` in `boundary_table.hpp`):

| Boundary type | Default scalar condition |
|---|---|
| wall | zero flux; in Python, a wall given `scalar=` holds that value |
| velocity inlet | value (`scalar`, default 0) |
| pressure or convective outlet | outflow |

The scalar rules do not use the wall velocity: a moving wall carries no
scalar flux of its own (its normal velocity is zero). The flow and the
scalars use the same cell ids, so a boundary always acts on both.

**Code:** `scalar_boundary()` in `scalar.hpp`; `make_bc_entry()` in `boundary_table.hpp`.

### 2.6 Several scalars

Call `add_scalar()` up to `kMaxScalars` = 4 times. Each scalar has its own
populations, its own diffusivity (so its own $\tau_s$), its own boundary
conditions and, optionally, its own buoyancy. All of them are advected by
the same ρ**u** and are updated one after another in the fused kernel. The
cost per scalar is about 5 (2D) or 7 (3D) more populations per cell to read
and write, against 9, 19 or 27 for the flow.

Boundary values for several scalars are given per scalar:

```python
T = sim.add_scalar(0.02)                     # index 0: temperature
S = sim.add_scalar(0.005)                    # index 1: salinity
hot = sim.add_boundary("wall", scalar=[1.0, None])   # T held at 1, S insulated
```

### 2.7 Initial state and outputs

- `add_scalar()` starts the scalar at 0 everywhere.
- `set_scalar(c)` (a number or an array) sets $h_i = h_i^{eq}(C, \rho\mathbf u)$
  with the current flow, ρ**u** taken from the stored populations
  ($\rho\mathbf u = \mathbf j^* - \mathbf F/2$, `fill_scalar()`). Set the flow first if it is not at rest.
  Starting at equilibrium omits the diffusive flux; this start-up error
  decays within a few $\tau_s$ steps.
- `scalar(s)` returns $C = \sum_i h_i$; boundary cells report their boundary
  value (`cell_scalar()`).
- `total_scalar(s)` is $\sum C$ over the fluid cells, accumulated in double.
- `populations(s)` / `set_populations(h, s)` read and write the raw $h_i$.

### 2.8 Sharp scalars: the finite-volume schemes

A scalar of very low diffusivity, such as salt beside heat (diffusivity ratio
0.01), keeps fronts one or two cells wide. At a cell Peclet number
$|u|\Delta x / D \gg 1$ the lattice scalar is then close to $\tau_s = 1/2$ and
oscillates around the fronts. For such a scalar choose a finite-volume
scheme:

```python
S = sim.add_scalar(D_S, expansion=-1.0, scheme="weno5")   # or "fv"
```

| `scheme=` | Values at the cell faces | What it does |
| --- | --- | --- |
| `"weno5"` | WENO-Z, fifth order | keeps fronts and small waves best, with small over- and undershoots |
| `"weno5"` with `bounds=(0, 1)` | WENO-Z, held between the limits that you give | the same, and no value outside the limits |
| `"fv"` | MUSCL with the limiter of van Albada, second order | keeps the bounds by itself: a scalar that starts in $[0, 1]$ stays there. It blurs a front more than `"weno5"` and flattens narrow maxima and minima |

**Limits for the values.** `bounds=(lower, upper)` holds a finite-volume scalar between two limits, in the unit of
the scalar; `None` on one side means no limit there:

```python
S = sim.add_scalar(D_S, expansion=-1.0, scheme="weno5", bounds=(0, 1))
C = sim.add_scalar(D_C, scheme="weno5", bounds=(0, None))        # a concentration: never below 0
```

The flow and the diffusion then take no value out of the limits, on regular and refined grids. The total is kept, and
where the scalar is smooth it is as accurate as without limits, also at a maximum that touches one. The scalar is
moved and never cut off: values that start outside, or that a wall, an inlet, a source or a background gradient puts
there, stay until the flow mixes them. So choose limits that hold for the initial values, the walls and the inlets,
and none for a scalar that a source or a wall with a given flux must take out of them. For example salt fingers
between two layers at a diffusivity ratio of 0.01 (Rayleigh number $10^7$ of the width, Prandtl number 7, density ratio
1.2, 128 × 256 cells, 40 free-fall times, double precision), where the exact salinity stays between 0 and 1:

| `add_scalar(...)` of the salt | smallest value | largest value |
| --- | --- | --- |
| `scheme="weno5"` | −0.092 | 1.104 |
| `scheme="weno5", bounds=(0, 1)` | $-4\cdot10^{-19}$ | $1 + 4\cdot10^{-15}$ |
| `scheme="fv"` | 0 | $1 + 4\cdot10^{-14}$ |

How it works:
[algorithms/weno_scalar.md](algorithms/weno_scalar.md#bounds-for-the-other-schemes).

**Finer cells for one scalar.** With `finer=2` or `4` a scalar with `"weno5"` gets cells that many times finer than those of the
flow, for salt that the grid of the flow does not resolve: [usage](user-guide/scalars.md#finer-cells-for-the-salt-alone),
[method and accuracy](algorithms/fine_scalar.md).

`lf.FiniteVolume` chooses others, for example
`scheme=lf.FiniteVolume(advection=lf.UpwindBiased(order=3))`;
[algorithms/weno_scalar.md](algorithms/weno_scalar.md#face-fluxes) lists them.

A finite-volume scalar stores one value $C$ per cell and updates it conservatively,
$d(\rho C)/dt = Q - \sum_\text{faces}(J C_f - D\,\partial C/\partial n)$, with
$J$ the mass that the links of the lattice carry through a face and $C_f$ the value at the face from the upwind side.
A Runge-Kutta step advances it once every $m$ flow steps ($m \le 16$, chosen so that in
the fastest cell at most half of the mass is exchanged in the meantime), and
the flow feels its buoyancy at the middle of each window. Sources
(`set_scalar_source`) and buoyancy work as for a lattice scalar, and the two
kinds mix: heat on the lattice, salt by finite volumes. Details:
[algorithms/weno_scalar.md](algorithms/weno_scalar.md).

```{image} pictures/fv_scalar.png
:alt: A row of cells with one value each, the flux through one face with the value at the face, the cells that two schemes use, and a window of flow steps followed by one scalar step
:width: 100%
:target: _images/fv_scalar.png
```

*A finite-volume scalar in one picture: the flux through a face, the cells that each scheme reads for the
value at the face, and the window of flow steps. Click the picture to enlarge it.*

[`example_weno5.py`](scalar_porous/example_weno5.py) carries a blob with an
edge 0.015 box widths thick around a periodic box until it is back in place ($N = 128$, cell
Peclet number about 600) with the three schemes:

```bash
python docs/scalar_porous/example_weno5.py       # about 10 s on the CPU
```

```text
lattice  min -2.11e-01  max 1.1495  difference from the start 0.128  total 1167.641844
weno5    min -1.52e-11  max 1.0000  difference from the start 0.040  total 1167.641844
fv       min +9.02e-26  max 0.9990  difference from the start 0.136  total 1167.641844
start    total 1167.641844  (the exact solution is the start, smoothed by diffusion over sqrt(2 kappa t) = 0.97 cells)
```

The lattice scalar leaves $[0, 1]$ by 0.21. `"weno5"` keeps the edge best; `"fv"` keeps the bounds,
but the edge, about four cells wide here, gets wider. A comparison of all schemes with a harder
shape, a slotted disc: [algorithms/weno_scalar.md](algorithms/weno_scalar.md#which-scheme).

**Which scheme for which diffusivity.** Two numbers decide: the cell Peclet number
$|\mathbf u|\Delta x / D$ of the fastest flow, and how many cells the thinnest front or the shortest wave has.

| Take | when | what the runs below gave |
| --- | --- | --- |
| `"lattice"`, the default | the cell Peclet number stays below about 20 and fronts are at least 5 cells wide | error 0.3 to 1.3 %, undershoot up to 0.0005 of the jump; costs least |
| `"weno5"` | the cell Peclet number is larger: salt beside heat, dye | the smallest error at every diffusivity, 0.03 to 1.4 %; a wave of 13 cells or more loses less than 1 % per wavelength travelled |
| `"weno5"` with `bounds=(lower, upper)` | the same, and a value outside the limits does harm, such as a negative concentration | the errors and losses of `"weno5"` to every printed digit, and no value outside beyond round-off |
| `"fv"` | bounds without giving limits, and accuracy matters less | no value outside; errors as large as those of `"lattice"`; the same loss of a wave only from about 50 cells on |

[`which_scheme.py`](scalar_porous/which_scheme.py) carries the same blob twice around the box with
six diffusivities and compares it with the exact solution, which stays between 0 and 1. The error is the root mean
square of the difference over that of the exact solution; `lowest` is the smallest value, and `bounds` is `"weno5"` with
`bounds=(0, 1)`:

```bash
python docs/scalar_porous/which_scheme.py        # about 45 s on 8 CPU threads
```

```text
cell Peclet        D | lattice: error  lowest |   weno5: error  lowest |  bounds: error  lowest |      fv: error  lowest
        1.9    3e-02 |         0.31 % +0.0000 |         0.03 % +0.0000 |         0.03 % +0.0000 |         0.22 % +0.0000
        5.6    1e-02 |         0.45 % +0.0000 |         0.03 % +0.0000 |         0.03 % +0.0000 |         0.83 % +0.0000
       18.6    3e-03 |         1.33 % -0.0005 |         0.04 % +0.0000 |         0.04 % +0.0000 |         2.26 % +0.0000
       55.9    1e-03 |         3.80 % -0.0497 |         0.16 % -0.0000 |         0.16 % -0.0000 |         5.22 % +0.0000
      186.3    3e-04 |         8.17 % -0.1525 |         0.71 % -0.0000 |         0.71 % -0.0000 |         9.01 % +0.0000
      559.0    1e-04 |        11.28 % -0.2078 |         1.39 % -0.0000 |         1.39 % -0.0000 |        11.31 % +0.0000
```

The limiter of `"fv"` cuts the crest of every wave that the flow carries through the grid, also of a smooth one. The
table gives the part of its amplitude that a sine wave loses for each wavelength travelled in a uniform stream (mean of
the first five), and the error of a growth rate that follows from it: salt fingers (Ra = $10^5$, Pr = 7, Le = 100, density ratio 2) that grow
in uniform gradients while a stream carries them slowly sideways, against linear theory.

| Cells per wave | Loss, `"lattice"` | `"weno5"` | `"fv"` | Growth rate, `"lattice"` | `"weno5"` | `"fv"` |
| --- | --- | --- | --- | --- | --- | --- |
| 13 | 0.1 % | 0.6 % | 30 % | −2.1 % | +0.2 % | −96 % |
| 26 | 0.05 % | 0.04 % | 6.3 % | −0.3 % | +0.6 % | −15 % |
| 51 | 0.02 % | 0.00 % | 0.7 % | +0.2 % | +0.4 % | −1.1 % |
| 102 | 0.01 % | 0.00 % | 0.08 % | +0.3 % | +0.4 % | +0.2 % |

With `bounds=(-1, 1)`, which the crests of the sine touch, `"weno5"` loses the same as without.

At Le = 2230 `"fv"` gives −94 % with 13 cells, and the other numbers change by at most 0.2 % of the rate. The 0.2 to
0.4 % that remain with 102 cells belong to the flow and the heat on their lattices; they grow with the square of
the lattice velocity, 0.025 here (0.05 for the losses). Without the stream nothing is carried across the grid, and
`"fv"` and `"weno5"` agree to 0.006 % ([algorithms/weno_scalar.md](algorithms/weno_scalar.md#validation)).

In two flows with salt that diffuses 100 times more slowly than heat:

| | Reference | `"weno5"` | `"fv"` | `"lattice"` |
| --- | --- | --- | --- | --- |
| [Unbounded salt fingers](examples/salt_fingers_unbounded.md), Sherwood number after 40 periods, 64 cells across the box | 2304 (spectral code) | 2172 | 1639 | 3297 |
| the same with a time step 3 times smaller | | 2190 | 1649 | 3337 |
| the same, 128 cells and the first time step | | 2268 | 2168 | 2548 |
| the same, 128 cells and the smaller time step | | 2273 | 2172 | not run |
| [Double-diffusive wake](examples/double_diffusive_wake.md), 64 cells across the cylinder: drag coefficient | none | 1.074 | 1.071 | |
| the same: rms lift coefficient | none | 0.172 | 0.169 | |
| the same: largest $\lvert S' \rvert$ after 16 $D/U$ | none | 0.21 | 0.19 | 14 |

The salt fingers run with `forcing="first_order"`; with the usual force term of the flow the salt flux depends more on the
time step ([methods §5.1](methods.md#51-steady-flow-and-the-time-step-forcingfirst_order)).
`"fv"` stays further away from the spectral code on both grids, because it flattens the thin maxima and minima of
the salinity. The forces on the cylinder hardly feel the scheme; the fluctuations of the salinity are 0.6 % weaker
with `"fv"` in the near wake and 4 to 6 % weaker 14 to 30 diameters behind the cylinder. The lattice scalar cannot
carry this salt: with 16 cells across the cylinder its run ends with values that are not finite.

When not to use a finite-volume scheme:

- where the grid resolves the scalar (first row of the table) the lattice scheme is accurate enough and costs less;
- it needs `diffusivity <= 1/(4 dim)`, on a refined grid
  `1/(4 dim 2^L)` with the finest level $L$;
- there is an error with immersed (IBM) bodies, porous zones, a viscosity per cell, the adjoint and the exact tangent steps of
  `lattiflow.ecs` (`tangent`, `vector_jacobian`, `optimal_perturbation`); the
  rest of `lattiflow.ecs` takes finite-volume scalars on a regular grid, best with `"weno5"`
  ([ECS guide §2.7](ecs-guide.md#27-the-scheme-of-a-finite-volume-scalar)); MPI does not offer it;
- it has no populations; `Solver` cannot save it in a checkpoint
  (`RefinedSolver` can);
- `"weno5"` without `bounds` can leave the initial range, by about $10^{-6}$
  and less near a front, and by a few percent in the row of cells at a
  fixed-value wall when plumes that the grid does not resolve hit it. `bounds=(0, 1)` or `"fv"` prevents it.

It works with every rule for a scalar at a boundary (`scalar_bc`), resting bodies
(`add_geometry`: no flux through the body), velocity inlets, outlets and sponge layers. The flux of
`scalar_bc="flux"` and the coefficient of `"robin"` mean the same as for a lattice scalar (the sign
too), so that only `scheme=` changes in a script. A wall with a given flux takes a scalar with
`"fv"` out of the range that it started in, which is right, not an error: above the largest value if it
adds scalar, below the smallest if it takes scalar out, never out on the other side. A wall with
`"robin"` does not, if its `scalar` lies in that range. Where the flow comes back through an outlet
it carries the value of the last cell. On a refined grid
(`Simulation(refine=...)`, `RefinedSolver`) the call is the same. A constant
stays constant to round-off everywhere, also beside a body and across the level
edges. `total_scalar` returns the sum of $\rho C$, which the scheme keeps.

### 2.9 Eddy diffusivity: scalars with the Smagorinsky model

In a large-eddy simulation the grid does not resolve the smallest eddies. The Smagorinsky model
(`smagorinsky=`, [collision guide §5](collision-guide.md#5-smagorinsky-les)) replaces their stress by an eddy viscosity
$\nu_t = (C_s\Delta)^2|\bar S|$ on top of $\nu$. The same eddies mix a scalar, and the usual model for that is an eddy
diffusivity $\nu_t/Pr_t$:

$$
\partial_t C + \nabla\cdot(C\mathbf{u}) = \nabla\cdot\left[\left(D + \frac{\nu_t}{Pr_t}\right)\nabla C\right].
$$

$Pr_t$ is the turbulent Prandtl number of a temperature; for salt or a dye it is called the turbulent Schmidt
number. It is an argument of `add_scalar`, one number for each scalar:

```python
sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=128, ref_velocity=1.0, viscosity=1e-5,
                    periodic=(True, False), smagorinsky=0.16)
sim.add_scalar(1e-5, name="T", turbulent_prandtl=1.0)     # diffuses with 1e-5 + nu_t / 1.0
```

Without the argument a scalar diffuses with $D$ alone, also when the flow has an eddy viscosity.

**Which value?** It is a part of your model, and LattiFlow does not choose one. For comparison: the Smagorinsky model of
[Oceananigans](https://clima.github.io/OceananigansDocumentation/stable/models/turbulence_closures) takes 1 by default.
In the atmosphere it depends on the stratification and on the filter width (Li 2016). Here it is a constant.

**How it is computed.**

- A lattice scalar has the relaxation time $\tau_s = \tfrac12 + (D + \nu_t/Pr_t)/c_s^2$ in each cell and step, with the
  $\nu_t$ that the flow has there in the same step.
- A finite-volume scalar (§2.8) takes the mean of $\nu_t$ over its window of flow steps, and at a face the mean of the two
  cells.
- On a refined grid the filter width $\Delta$ is the cell of each level, as for the flow. With the same shear
  $\nu_t$ is then four times smaller on the next finer level. The flux of the scalar is the same on both sides of a level edge.
- On a GPU a time step takes about 5 % longer with the argument for a lattice scalar, and 10 to 25 % longer for a finite-volume scalar.

**Checks** (`python/tests/test_eddy_diffusivity.py`), each with an exact solution:

1. Uniform shear between moving walls. $|\bar S|$ and so $\nu_t$ are constant, and a wave of the scalar across the
   shear decays with $D + \nu_t/Pr_t$. Relative error of this diffusivity ($\nu_t/Pr_t = 4D$, double precision):

   | | 16 cells | 32 | 64 | order |
   |---|---|---|---|---|
   | `"lattice"`, 2D | $4.1\cdot10^{-3}$ | $9.0\cdot10^{-4}$ | $2.1\cdot10^{-4}$ | 2.00 |
   | `"fv"` and `"weno5"`, 2D | $-4.2\cdot10^{-3}$ | $-9.1\cdot10^{-4}$ | $-2.1\cdot10^{-4}$ | 2.00 |
   | `"lattice"`, 3D | $1.5\cdot10^{-2}$ | $3.8\cdot10^{-3}$ | $9.6\cdot10^{-4}$ | 2.00 |
   | `"fv"` and `"weno5"`, 3D | $-1.3\cdot10^{-2}$ | $-3.2\cdot10^{-3}$ | $-8.0\cdot10^{-4}$ | 2.00 |

   On a grid where every cell is one of level 1, and with the filter width of that level, the order is the same.
2. $D = \nu$ and $Pr_t = 1$. In a parallel flow $u_x(y, z, t)$ the scalar and $u_x$ obey the same equation, so a scalar
   that starts as $u_x$ stays $u_x$, however $\nu_t$ changes in space and time. For a sine wave that decays, with
   $\nu_t$ up to $6\nu$, the lattice scalar in 2D does this to round-off ($3\cdot10^{-13}$ with 64 cells); the root mean square difference of the
   others falls with order 1.9 to 2.0.
3. A steady flux between two walls, which hold the scalar at two values, or of which one gives the flux and the other
   exchanges with its surroundings. Largest error of the profile, relative to the difference between the walls: below $10^{-6}$ on a
   regular grid; through two levels $10^{-5}$ (lattice) and $5\cdot10^{-3}$ (finite volumes, an
   [error of first order](algorithms/weno_scalar.md#refined-grids) at the level edge).
4. Patches of 0 and 1 in decaying vortices, with $\nu_t/Pr_t$ up to 0.4 in lattice units: `"fv"`, and `"weno5"` with `bounds=(0, 1)`,
   stay between 0 and 1 to round-off on both grids, a constant stays constant, and the total changes only by the flux through the walls.

A turbulent flow with the finite-volume scalar is in the example [Langmuir turbulence](examples/langmuir_turbulence.md).
There is no comparison yet with a measured or directly simulated turbulent flux of a scalar.

**Limits.**

- $\nu_t = 0$ where the fluid is at rest or turns like a solid body. $D$ alone must be enough there: with sharp fronts and a
  small $D$ take `"fv"` or `"weno5"` (§2.8), not a small $Pr_t$.
- Near walls the model has too much viscosity, and so too much diffusivity
  ([collision guide §5.4](collision-guide.md#54-limits)).
- The stratification does not enter $\nu_t$, so a stable layer is mixed too strongly where there is shear.
- `nusselt()` raises for such a scalar, because its formulas need a constant diffusivity, and `thermal_dissipation()` counts
  $D|\nabla C|^2$ only. The adjoint and MPI do not take the argument.

---

## 3. Validation of the scalar solver

### 3.1 Code against formula

[`check_formulas.py`](scalar_porous/check_formulas.py) codes streaming,
(S3), (S4), (S6), the three boundary rules, the buoyancy force of §4 and the
porous model of §5 again in NumPy, sets random populations (two scalars with
different $D$), runs one LattiFlow step on the CPU and compares every
population:

| Case | max \|Δf\| | max \|Δh\| | max \|Δu\| of `velocity()` |
|---|---|---|---|
| D2Q5, periodic, body force | 1.7e-16 | 1.1e-16 | |
| D3Q7, periodic | 2.8e-16 | 5.6e-17 | |
| D2Q5, walls (value, zero flux, outflow) | 1.1e-16 | 8.3e-17 | |
| D3Q7, walls | 2.2e-16 | 8.3e-17 | |
| D2Q9, buoyancy | 2.2e-16 | 1.1e-16 | |
| D3Q19, buoyancy | 2.2e-16 | 5.6e-17 | |
| D2Q9, porous (Ergun $F_\varepsilon$) + walls | 2.2e-16 | 8.3e-17 | 6.9e-18 |
| D2Q9, porous Darcy + buoyancy | 1.1e-16 | 1.1e-16 | 6.9e-18 |
| D3Q19, porous ($F_\varepsilon = 0.3$) | 2.2e-16 | 8.3e-17 | 5.6e-17 |

All differences are round-off (largest 2.8·10⁻¹⁶; the script prints `OK`
in 2 s). The check is sensitive: with $c_s^2 = 1/3$ instead of $1/4$ for
D3Q7 the scalar populations differ by up to 3.0·10⁻². With ε = 1 in the
porous velocity (P6) the flow populations differ by up to 2.0·10⁻³, and without the
rule at the surface of a zone (P10) by up to 2.3·10⁻³.

### 3.2 Diffusion of a Gaussian, and the order of accuracy

**Set-up** ([`diffusion_gaussian.py`](scalar_porous/diffusion_gaussian.py)).
Fluid at rest in a periodic $N^d$ box. A Gaussian pulse of width
$\sigma_0 = N/16$ diffuses; the exact solution of $\partial_tC = D\nabla^2C$ is

$$
C = 1 + A\left(\frac{\sigma_0^2}{\sigma^2}\right)^{d/2}
\exp\!\left(-\frac{r^2}{2\sigma^2}\right), \qquad \sigma^2 = \sigma_0^2 + 2Dt ,
$$

(plus its periodic images). Run to $t = \sigma_0^2/D$. **Diffusive scaling:**
$\tau_s$ is fixed, so $D$ is fixed in lattice units and the number of
steps grows like $N^2$ — the standard way to refine an LBM, in which both
$\Delta x$ and $\Delta t \propto \Delta x^2$ shrink. Error = relative L2 norm.

![Gaussian diffusion](scalar_porous/diffusion_gaussian.png)

*Figure 1. (a) Error against N for D2Q5 at five τ_s and D3Q7 at τ_s = 1.
(b) Error against τ_s at N = 64.*

**Results.**

| Lattice, τ_s | N = 16 | 32 | 64 | 128 | order |
|---|---|---|---|---|---|
| D2Q5, 0.55 | 5.93e-2 | 1.53e-2 | 3.84e-3 | 9.62e-4 | 1.98 |
| D2Q5, 0.60 | 5.79e-2 | 1.49e-2 | 3.74e-3 | 9.36e-4 | 1.98 |
| D2Q5, 0.789 | 4.50e-2 | 1.10e-2 | 2.77e-3 | 6.93e-4 | 2.01 |
| D2Q5, 1.0 | 1.45e-2 | 3.51e-3 | 8.70e-4 | 2.17e-4 | 2.02 |
| D2Q5, 1.5 | 1.55e-1 | 4.30e-2 | 1.02e-2 | 2.51e-3 | 1.99 |
| D3Q7, 1.0 | 1.74e-2 | 4.15e-3 | 1.03e-3 | | 2.04 |

The scheme is second-order in space under diffusive scaling, for every
τ_s and both lattices. The error constant depends strongly on τ_s
(Fig. 1b): it falls from 3.9·10⁻³ at τ_s = 0.52 to 8.7·10⁻⁴ at τ_s = 1
and rises to 2.9·10⁻² at τ_s = 2 (N = 64).

*Why τ_s = 1 is best for D2Q5.* At τ_s = 1 the collision sets $h_i = h_i^{eq}$,
so one step is $C^{n+1}(\mathbf x) = w_0C^n(\mathbf x) + w_1\sum_{\text{nb}}C^n$:
the explicit (forward-time, centred-space) finite-difference scheme with
$r = D\Delta t/\Delta x^2 = c_s^2/2 = 1/6$. Its Taylor expansion,
with $\partial_{tt}C = D^2\nabla^4C$, gives the leading error

$$
\frac{D\Delta x^2}{12}\left(\partial_x^4 + \partial_y^4\right)C
- \frac{D^2\Delta t}{2}\left(\partial_x^4 + 2\partial_x^2\partial_y^2 + \partial_y^4\right)C ,
$$

whose pure fourth derivatives cancel at $r = 1/6$ (the classical result for
this scheme in 1D). Only the mixed term is left, so the error is smaller but
still second order. For D3Q7 at τ_s = 1, $r = 1/8$ and nothing cancels; its
error is 1.2 times the D2Q5 one at N = 64. In practice: below τ_s = 1 the
error changes by less than a factor 4.5; above 1 it grows fast (12 times at
τ_s = 1.5, 33 times at τ_s = 2). Prefer τ_s ≤ 1 and refine the grid rather
than raise τ_s. (How the error depends on the relaxation rates in general,
also for TRT, is analysed by Ginzburg 2005; from memory, unverified.)

### 3.3 Advection–diffusion in a uniform flow

**Set-up** ([`advection_diffusion.py`](scalar_porous/advection_diffusion.py)).
Periodic 256 × 256 box, uniform flow (U, 0), D2Q5 with $\tau_s = 0.8$
($D = 0.1$), Gaussian of width 6 carried for 1000 steps. We measure the
effective diffusivities along and across the flow from the growth of the
variances between steps 500 and 1000, and compare the field with two exact
solutions: an isotropic Gaussian with $D$, and the anisotropic one with
$D_\parallel$ from (S7).

![Advection-diffusion](scalar_porous/advection_diffusion.png)

*Figure 2. (a) The pulse after 1000 steps at U = 0.1. (b) Measured
diffusivity along (D_x) and across (D_y) the flow, against (S7).
(c) Error against the isotropic and the anisotropic exact solution.*

**Results.**

| U | cell Péclet U/D | D_x measured | (S7): (τ_s−½)(c_s²−U²) | D_y measured | error vs isotropic | error vs (S7) |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.10000 | 0.10000 | 0.10000 | 6.1e-4 | 6.1e-4 |
| 0.02 | 0.2 | 0.09988 | 0.09988 | 0.10000 | 3.9e-4 | 6.1e-4 |
| 0.05 | 0.5 | 0.09925 | 0.09925 | 0.10000 | 2.3e-3 | 6.1e-4 |
| 0.10 | 1.0 | 0.09700 | 0.09700 | 0.10000 | 1.1e-2 | 6.3e-4 |
| 0.15 | 1.5 | 0.09325 | 0.09325 | 0.10000 | 2.5e-2 | 6.5e-4 |
| 0.20 | 2.0 | 0.08800 | 0.08800 | 0.10000 | 4.7e-2 | 6.8e-4 |

The measured diffusivity along the flow follows (S7) to all five printed
digits; across the flow it stays at $D$. Against the anisotropic exact
solution the error stays at the diffusion error of §3.2 (6–7·10⁻⁴); against
the isotropic one it grows like $U^2$ and reaches 5 % at U = 0.2. The
deficit $D\,U^2/c_s^2$ is 12 % of $D$ at U = 0.2, 3 % at U = 0.1. Keep
$U \lesssim 0.1$, or account for it (§7).

### 3.4 Tests in the repository

`tests/test_scalar.cpp` (C++) and `python/tests/test_scalar.py` cover: decay
of a sine mode (pure diffusion), the same mode in a uniform flow, steady
conduction between a hot and a cold wall (linear profile), a channel filled
through an inlet with an outflow outlet, and conservation of $\sum C$ with
insulated walls and a moving fluid. The Python tests of scalars, porous
zones and buoyancy run in a few seconds:

```bash
python -m pytest -q python/tests/test_scalar.py python/tests/test_porous.py python/tests/test_buoyancy.py
```

All 12 pass (2.5 s) on the build used for this guide.

---

## 4. Boussinesq buoyancy

### 4.1 The approximation

In natural convection the density depends on temperature (or salinity), but
the changes are small, $|\Delta\rho/\rho_0| \ll 1$. The Boussinesq
approximation keeps them only where they are multiplied by gravity. With

$$
\rho = \rho_0\left[1 - \sum_s\beta_s(C_s - C_{0,s})\right],
$$

the momentum equation $\rho\,D\mathbf u/Dt = -\nabla p + \mu\nabla^2\mathbf u + \rho\mathbf g$
becomes, after removing the hydrostatic balance $\nabla p_0 = \rho_0\mathbf g$
and replacing ρ by ρ₀ elsewhere,

$$
\rho_0\frac{D\mathbf u}{Dt} = -\nabla p' + \mu\nabla^2\mathbf u
\;\underbrace{-\;\rho_0\,\mathbf g\sum_s\beta_s(C_s - C_{0,s})}_{\mathbf F_b}. \tag{B1}
$$

$\beta > 0$ for temperature (warm fluid is lighter and rises); for salinity
the density *grows* with $S$, so $\beta_S < 0$ in this sign convention.

### 4.2 The force in the code

LattiFlow uses $\rho_0 = 1$ (lattice units), so the force per unit volume is

$$
\mathbf F(\mathbf x) = \mathbf F_{body} - \mathbf g\sum_s \beta_s\left(C_s(\mathbf x) - C_{0,s}\right). \tag{B2}
$$

The code folds the reference values into the uniform part:
$\mathbf F = \mathbf f + \sum_s \mathbf b_s C_s(\mathbf x)$ with
$\mathbf b_s = -\mathbf g\beta_s$ and $\mathbf f = \mathbf F_{body} + \sum_s\mathbf g\beta_sC_{0,s}$
(`KokkosSolver::forcing()` in `solver_forcing.hpp`; `Forcing::at()` in
`forcing.hpp`). Note that the force is $\rho_0\mathbf g\beta\Delta C$ with
the constant $\rho_0 = 1$, not the local LBM density ρ — the Boussinesq form.

(B2) enters the flow exactly like any body force, through Guo forcing
(methods §5; Guo, Zheng & Shi 2002):

$$
\rho\mathbf u = \sum_i\mathbf c_if_i + \tfrac12\mathbf F, \qquad
f_i^* = f_i - \frac{1}{\tau}(f_i - f_i^{eq}) + \left(1 - \frac{1}{2\tau}\right)
w_i\left[3\,\mathbf c_i\cdot\mathbf F + 9(\mathbf c_i\cdot\mathbf u)(\mathbf c_i\cdot\mathbf F) - 3\,\mathbf u\cdot\mathbf F\right].
$$

The half force in **u** and the factor $(1 - 1/2\tau)$ make the forcing
second order in time and remove the spurious terms of a naive source.

**One-step lag.** $C_s(\mathbf x)$ in (B2) is the value the scalar update
stored in the *previous* step (`ScalarSet::c_out`): the flow at step $n$
uses $C^{n}$, and the scalars at step $n$ use $\rho\mathbf u^{n}$. This
explicit coupling is first order in the coupling but the lag is one time
step, tiny compared with the buoyancy time scale $H/U$ (over 300 steps in
any reasonable set-up). After `set_scalar()`, `set_populations()` or
`set_buoyancy()` the stored value is refreshed, so the first step uses the
value you set.

`check_formulas.py` checks (B2) through one full step to round-off
(rows "buoyancy" in §3.1).

### 4.3 Nondimensional numbers and lattice parameters

A layer of height $H$ with a temperature difference $\Delta T$ is described by

$$
Ra = \frac{g\beta\Delta T H^3}{\nu\kappa}, \qquad Pr = \frac{\nu}{\kappa},
$$

($\kappa$ = the scalar diffusivity $D$). In lattice units we choose three
more things: the height $H$ in cells, and a velocity scale small enough for
the low-Mach LBM. The natural scale is the **free-fall velocity**
$U = \sqrt{g\beta\Delta T H}$. Then

$$
\nu = U H\sqrt{\frac{Pr}{Ra}}, \qquad \kappa = \frac{\nu}{Pr}, \qquad
g\beta\Delta T = \frac{U^2}{H}, \qquad
\tau = 3\nu + \tfrac12, \qquad \tau_s = \frac{\kappa}{c_s^2} + \tfrac12 .
$$

(Check: $g\beta\Delta T H^3/(\nu\kappa) = U^2H^2/(U^2H^2/Ra) = Ra$.) Only the
product $g\beta\Delta T$ matters: set $\Delta T = 1$ (wall values 1 and 0),
`expansion=1` and `gravity = (0, -U²/H)`, or $g = 1$ and $\beta = U^2/H$.

**Worked example** ([`units.py`](scalar_porous/units.py)): Ra = 10⁵,
Pr = 0.71, H = 128 cells, U = 0.1.

```
$ python docs/scalar_porous/units.py
Ra = 100000, Pr = 0.71, H = 128 cells, U = 0.1, 2D (D2Q9 + D2Q5)
  nu                                 0.0341067
  tau                                0.60232
  kappa                              0.0480375
  tau_s                              0.644113
  g_beta_dT                          7.8125e-05
  free-fall time H/U (steps)         1280
  diffusion time H^2/kappa (steps)   341067
  Mach number U/c_s                  0.173205
  grid Peclet U/kappa                2.08171
  check Ra                           100000
```

In 3D (`python docs/scalar_porous/units.py 1e5 0.71 128 0.1 3`) everything
is the same except $\tau_s = 0.692$, because D3Q7 has $c_s^2 = 1/4$.

How to choose:

- **U** sets the Mach number $U/c_s$ and the time step. $U = 0.1$
  ($Ma \approx 0.17$) is the usual upper limit; velocities in convection
  stay below U. Halving U halves ν and κ, so τ and τ_s move towards ½, and
  doubles the number of steps.
- **τ and τ_s must stay away from ½.** Both $\tau - ½ = 3UH\sqrt{Pr/Ra}$ and
  $\tau_s - ½$ shrink like $H/\sqrt{Ra}$. At high Ra raise H (which you need
  anyway to resolve the boundary layers) rather than lowering U. τ_s below
  about 0.55 with sharp fronts gives over- and undershoots (§7).
- **H** must resolve the thermal boundary layer, of thickness about
  $H/(2Nu)$: keep at least 3–5 cells in it.
- **Run time:** the flow settles in tens to hundreds of free-fall times
  $H/U$; a conduction state, or anything at low Ra, needs diffusion times
  $H^2/\kappa$ — 270 times longer in the example above.

### 4.4 Validation: convection onset and the heated cavity

**Set-up** ([`rayleigh_benard.py`](scalar_porous/rayleigh_benard.py), the
same cases as `tests/test_convection.cpp`).

(a) **Rayleigh–Bénard onset.** A layer of $H$ cells between no-slip walls at
$T = 1$ (bottom) and $T = 0$ (top), periodic in x over one critical
wavelength $2\pi H/3.117$, Pr = 0.71, ν = 0.1. From the conduction profile
plus a perturbation $10^{-3}\sin(kx)\sin(\pi z)$, the vertical-velocity mode
grows or decays exponentially; its rate $s$ is fitted between 1.25 and 2.5
diffusion times $H^2/\kappa$ (steps 5000–10 000 at H = 24, 20 500–41 000 at
H = 48). The same time in diffusion units at both H keeps the mode small
(linear) at the highest Ra. Linear theory for rigid walls gives $s = 0$ at
$Ra_c = 1707.76$, $k_cH = 3.117$ (Reid & Harris 1958; Chandrasekhar 1961).
We fit a line $s(Ra)$ through four Ra and read off $Ra_c$.

(b) **Differentially heated square cavity**, Pr = 0.71, U = 0.1: left wall
$T = 1$, right wall $T = 0$, top and bottom insulated (zero flux). Mean
Nusselt number $Nu = 1 + H\langle u_xT\rangle/(\kappa\Delta T)$, run until
it changes by less than $2\times10^{-6}$ in 2000 steps, against the
benchmark of de Vahl Davis (1983).

![Rayleigh-Benard onset and heated cavity](scalar_porous/rayleigh_benard.png)

*Figure 3. (a) Growth rate of the critical mode against Ra, for H = 24 and
48. (b) Mean Nusselt number of the heated cavity against de Vahl Davis
(1983). (c) Temperature in the cavity at Ra = 10⁵.*

**Results.**

| Onset | s H²/κ at Ra = 1550 | 1650 | 1750 | 1850 | fitted Ra_c | error vs 1707.76 |
|---|---|---|---|---|---|---|
| H = 24 | −1.110 | −0.417 | +0.257 | +0.911 | 1713.3 | 0.33 % |
| H = 48 | −1.084 | −0.395 | +0.274 | +0.925 | 1710.5 | 0.16 % |

| Cavity | grid | Nu, LattiFlow | Nu, de Vahl Davis | error | steps |
|---|---|---|---|---|---|
| Ra = 10³ | 32² | 1.1170 | 1.118 | 0.09 % | 6 000 |
| Ra = 10⁴ | 64² | 2.2428 | 2.243 | 0.01 % | 22 000 |
| Ra = 10⁵ | 64² | 4.5051 | 4.519 | 0.31 % | 54 000 |

The onset is found within 0.33 % at H = 24 and 0.16 % at H = 48, and the
growth rates at the two resolutions agree to 0.03 κ/H²: the threshold is
resolved. (The C++ test `test_convection` gives 1711.9 for H = 48: it
draws a straight line through two Rayleigh numbers, 1550 and 1850, and the
table fits all four.) The cavity Nusselt numbers agree with the benchmark to 0.3 % or
better on 32² and 64² grids. (A first version of the script ran the same
number of steps at both H; at H = 24, Ra = 1850 the mode then saturated
inside the fit window, the rate came out at +0.18 and Ra_c at 1760. Fitting
over a fixed number of *diffusion times* avoids this. Check that a fitted
growth rate comes from a mode that is still small.)

### 4.5 Double-diffusive convection

With two buoyant scalars (temperature, β > 0, and salinity, β < 0) of
different diffusivities, a layer that is stably stratified overall can still
convect: warm salty water over cold fresh water forms *salt fingers*, because
heat diffuses faster than salt. `tests/test_convection.cpp` checks the onset
against linear theory ($Ra_S - Ra_T = 1707.76$ with both scalars fixed at the
walls, Lewis number 4, density ratio 2, within 2 %), and that the same layer
is stable with equal diffusivities. `examples/salt_fingers.py` shows the
fingers ([figure](user-guide/scalars.md#buoyancy-natural-and-double-diffusive-convection)).

---

## 5. Porous media

### 5.1 The problem: flow through an unresolved matrix

A packed bed, a filter, soil or a foam has pores far smaller than the
region we want to simulate. Two approaches:

- **Pore scale:** resolve the solid as wall cells (e.g. from a micro-CT
  image). Nothing special is needed; it is exact but expensive.
- **REV scale** (representative elementary volume): average over many pores.
  Each cell of a porous *zone* holds fluid plus an invisible solid matrix,
  described by two numbers: the **porosity** ε (fluid volume fraction) and
  the **permeability** $K$ (an area). The unknown is the **superficial**
  (Darcy) velocity $\mathbf u$: the volume flux per total area, i.e. ε times
  the mean velocity in the pores.

The simplest REV law is **Darcy's law**, for slow flow:

$$
\mathbf u = -\frac{K}{\mu}\nabla p \quad\Longleftrightarrow\quad
0 = -\nabla p - \frac{\mu}{K}\mathbf u . \tag{P1}
$$

It has two well-known gaps. It cannot satisfy a no-slip wall or match a clear
fluid at an interface (no viscous term): Brinkman (1949) added
$\mu_e\nabla^2\mathbf u$. And at larger pore Reynolds number the drag grows
faster than linearly: the **Forchheimer** term $\propto |\mathbf u|\mathbf u$,
with Ergun's (1952) correlation for packed beds. Nithiarasu, Seetharamu &
Sundararajan (1997) combined all of them, with the inertial terms, into one
"generalized" equation for the superficial velocity:

$$
\partial_t\mathbf u + (\mathbf u\cdot\nabla)\frac{\mathbf u}{\varepsilon} =
-\frac{1}{\rho}\nabla(\varepsilon p) + \nu_e\nabla^2\mathbf u + \mathbf F, \qquad
\mathbf F = -\frac{\varepsilon\nu}{K}\mathbf u
- \frac{\varepsilon F_\varepsilon}{\sqrt K}|\mathbf u|\mathbf u + \varepsilon\mathbf G. \tag{P2}
$$

Here $\mathbf G$ is the body force (per unit mass), $F_\varepsilon$ the
Forchheimer coefficient. LattiFlow uses $\nu_e = \nu$ (the effective
viscosity equals the fluid viscosity) and, by default, Ergun's form

$$
F_\varepsilon = \frac{1.75}{\sqrt{150\,\varepsilon^3}} . \tag{P3}
$$

With ε = 1 and $K\to\infty$, (P2) is the Navier–Stokes equation: clear fluid
is a special case, so clear and porous cells share one scheme and one kernel.

Three dimensionless numbers describe a porous flow of size $H$:

| Number | Definition | Meaning |
|---|---|---|
| Darcy number | $Da = K/H^2$ | small: Darcy flow in the bulk, thin Brinkman layers at walls |
| permeability Reynolds number | $Re_K = U\sqrt K/\nu$ | Forchheimer drag / Darcy drag $= F_\varepsilon Re_K$ |
| Brinkman layer thickness | $\delta = \sqrt{K/\varepsilon}$ | where wall effects reach into the medium |

### 5.2 The lattice Boltzmann model of Guo & Zhao (2002)

Guo & Zhao built an LBM whose macroscopic equation is (P2). Three changes to
the standard scheme, each easy to motivate.

**(i) The equilibrium.** (P2) has $(\mathbf u\cdot\nabla)(\mathbf u/\varepsilon)$
and the pressure term $\nabla(\varepsilon p)$. The momentum flux of the LBM
is the second moment of $f^{eq}$; to get $\rho\mathbf u\mathbf u/\varepsilon$
the quadratic terms are divided by ε:

$$
f_i^{eq} = w_i\rho\left[1 + 3\,\mathbf c_i\cdot\mathbf u
+ \frac{1}{\varepsilon}\left(\tfrac92(\mathbf c_i\cdot\mathbf u)^2 - \tfrac32 u^2\right)\right]. \tag{P4}
$$

Its moments are ρ, ρ**u** and $\rho c_s^2\mathbf I + \rho\mathbf u\mathbf u/\varepsilon$.
So the isotropic part $\rho c_s^2$ plays the role of $\varepsilon p$:
the pressure in a porous zone is $p = \rho c_s^2/\varepsilon$, and
LattiFlow's `pressure()` (= ρ/3) reports $\varepsilon p$ there.

**(ii) The forcing term.** The drag and body force $\mathbf F$ of (P2)
enter through Guo forcing, with the same $1/\varepsilon$ on the terms that
come from the $\mathbf u\mathbf u$ part of (P4):

$$
F_i = w_i\left[3\,\mathbf c_i\cdot\mathbf F + \frac{1}{\varepsilon}\left(9(\mathbf c_i\cdot\mathbf u)(\mathbf c_i\cdot\mathbf F)
- 3\,\mathbf u\cdot\mathbf F\right)\right], \qquad
f_i^* = f_i - \frac1\tau(f_i - f_i^{eq}) + \left(1 - \frac{1}{2\tau}\right)F_i . \tag{P5}
$$

**(iii) The velocity.** As always with Guo forcing, $\rho\mathbf u = \mathbf j + \mathbf F/2$
with $\mathbf j = \sum_i\mathbf c_if_i$. But now $\mathbf F$ depends on
$\mathbf u$ through the drag. Write the force per volume as in the code,
$\mathbf F = -\rho\varepsilon(\nu/K + F_\varepsilon|\mathbf u|/\sqrt K)\mathbf u + \varepsilon\mathbf F_b$
($\mathbf F_b$ = body force + buoyancy per volume, $= \rho\mathbf G$):

$$
\rho\mathbf u\left(1 + \frac{\varepsilon\nu}{2K} + \frac{\varepsilon F_\varepsilon}{2\sqrt K}|\mathbf u|\right)
= \mathbf j + \frac{\varepsilon}{2}\mathbf F_b .
$$

So **u** is parallel to $\mathbf v = (\mathbf j + \varepsilon\mathbf F_b/2)/\rho$,
and its magnitude solves a quadratic, $|\mathbf u|(2c_0 + c_1|\mathbf u|) = |\mathbf v|$.
Its positive root gives

$$
\mathbf u = \frac{\mathbf v}{c_0 + \sqrt{c_0^2 + c_1|\mathbf v|}}, \qquad
c_0 = \frac12\left(1 + \frac{\varepsilon\nu}{2K}\right), \qquad
c_1 = \frac{\varepsilon F_\varepsilon}{2\sqrt K}, \tag{P6}
$$

and then the total force

$$
\mathbf F = -\rho\,\varepsilon\left(\frac{\nu}{K} + \frac{F_\varepsilon}{\sqrt K}|\mathbf u|\right)\mathbf u + \varepsilon\mathbf F_b , \tag{P7}
$$

which is the $\mathbf F$ used in (P5). The velocity is explicit — no
iteration — and exact for the discrete equations.

**Which ν?** The drag uses the molecular viscosity
$\nu = (1/\omega - ½)/3$ of the cell (`flow_cell()`); with the Smagorinsky
model the eddy viscosity does not enter the drag.

**Code:** `porous_flow()` (P6, P7) in `forcing.hpp`; the porous branch of
`flow_cell()` in `flow_cell.hpp`; `feq()` with `inv_eps` (P4) in
`equilibrium.hpp`; `guo_force()` with `inv_eps` (P5) in `forcing.hpp`. The
collision models (BGK, TRT, MRT) all receive `inv_eps`. The zone data
($\varepsilon$, $1/K$, $F_\varepsilon/\sqrt K$) are stored per id by
`make_porous_entry()` (`boundary_table.hpp`), which also applies (P3) when
`forchheimer` is not given (or negative in C++).

### 5.3 The velocity that LattiFlow reports

LattiFlow stores post-collision populations $f^*$ between steps. The
collision adds the full force to the momentum, $\mathbf j^* = \mathbf j + \mathbf F$,
so $\rho\mathbf u = \mathbf j^* - \mathbf F/2$. In a porous zone,
with $\mathbf w = (\mathbf j^* - \varepsilon\mathbf F_b/2)/\rho$,

$$
\mathbf u\left(1 - a - b|\mathbf u|\right) = \mathbf w, \qquad
a = \frac{\varepsilon\nu}{2K}, \quad b = \frac{\varepsilon F_\varepsilon}{2\sqrt K}, \tag{P8}
$$

again a quadratic for $|\mathbf u|$, solved for the root that vanishes with
$\mathbf w$ (`velocity_post()` in `forcing.hpp`, used by `velocity()` through
`fields.hpp`). `check_formulas.py` checks `velocity()` against (P8) to
round-off. The velocity in a porous zone is always the **superficial**
velocity; divide by ε for the mean pore velocity.

### 5.4 Exact solutions

With a body force $G$ along x, ρ = 1 and steady flow, (P2) reduces to an
ODE across the channel, $\nu u'' - \frac{\varepsilon\nu}{K}u - \frac{\varepsilon F_\varepsilon}{\sqrt K}u^2 + \varepsilon G = 0$ ($u \ge 0$):

- **Uniform medium (no walls), Darcy** ($F_\varepsilon = 0$): ε cancels,
  $u_D = GK/\nu$ — Darcy's law (P1) with $-\nabla p$ replaced by $G$.
- **Uniform medium, Forchheimer:** $\frac{F_\varepsilon}{\sqrt K}u^2 + \frac{\nu}{K}u = G$, so
  $u = \dfrac{-\nu/K + \sqrt{(\nu/K)^2 + 4GF_\varepsilon/\sqrt K}}{2F_\varepsilon/\sqrt K}$.
  The ratio $u/u_D$ depends only on $F_\varepsilon Re_K$.
- **Brinkman channel** (medium between no-slip walls at $y = 0$ and $H$,
  $F_\varepsilon = 0$): $u'' - r^2u = -\varepsilon G/\nu$ with $r = \sqrt{\varepsilon/K}$.
  The particular solution is $u_D$, the homogeneous ones $\cosh$, $\sinh$;
  symmetry and $u(0) = u(H) = 0$ give

$$
u(y) = \frac{GK}{\nu}\left[1 - \frac{\cosh\left(r(y - H/2)\right)}{\cosh(rH/2)}\right], \qquad
\frac{\langle u\rangle}{u_D} = 1 - \frac{\tanh R}{R}, \quad R = \frac{rH}{2} = \frac12\sqrt{\frac{\varepsilon}{Da}} . \tag{P9}
$$

  As $Da\to0$, $\langle u\rangle \to u_D$: Darcy's law holds in the bulk and
  the walls matter only in layers of thickness $1/r$.

### 5.5 Partial and full porosity, and the limits of the model

- **Clear fluid** is ε = 1, $K = \infty$ (no zone). A zone with ε = 1 and
  finite $K$ is a "partially porous" Brinkman medium: no change of the
  inertial terms, only a linear drag (a sparse array of fibres, a canopy).
- **A nearly solid zone** is small $K$: $u_D = GK/\nu \to 0$. It is not a
  wall: there is no exact no-slip surface, the velocity decays into the zone
  over $\sqrt{K/\varepsilon}$, and continuity of $\mathbf u$ and of the
  stress hold across the interface (`tests/test_porous.cpp`, item 3). For a
  real solid, use wall cells (`add_boundary`/`add_geometry`). Note that
  $c_0 \ge 1/2$ in (P6) for any $K > 0$, so the scheme stays well defined as
  $K\to0$ — the drag is treated implicitly.
- **Each cell is fully in one zone** (ids 128–255; up to 128 zones with
  different ε, K, F_ε). There are no fractional cells: a zone boundary is a
  staircase, and ε jumps at the cell face. Graded media need several zones.
- **At the surface of a zone the pressure $p$ is continuous**, not
  $\varepsilon p$. The force $p\,\nabla\varepsilon$ of the pressure on the solid part
  acts on the links through the surface (P10), so the pressure
  drop of a bed across a channel follows Darcy's and Ergun's law. `pressure()`
  gives $\varepsilon p$ inside a zone.
- LattiFlow does **not** implement the "partial bounce-back" or gray-lattice
  family (e.g. Walsh, Burwinkle & Saar 2009), in which a solid fraction per
  cell reflects part of the populations; nor the Brinkman model of Spaid &
  Phelan (1997). The Guo–Zhao model is the REV model in LattiFlow.
- **Effective viscosity:** $\nu_e = \nu$. If your medium needs
  $\nu_e \ne \nu$, it cannot be set per zone.
- **Refined grids:** $K$ is given in level-0 units and scaled per level; a
  zone must lie inside one level ([Porous media in brief](user-guide/porous-media.md)).

**The rule at the surface of a zone.** The momentum flux of a cell holds $\varepsilon p$. Without more,
$\varepsilon p$ would be the same on both sides of the surface, and $p$ would jump. After streaming, each link through
the surface gets the missing force. A prime marks the cell $\mathbf x - \mathbf c_i$, from which the link comes:

$$
f_i \leftarrow f_i + E_i\,\frac{\varepsilon - \varepsilon'}{\varepsilon + \varepsilon'} , \tag{P10}
$$

$$
E_i = f_i^{*\prime} + f^*_{\bar i} - 2w_i - w_i\,(Q_i + Q_i') + w_i V_i . \tag{P11}
$$

$E_i$ is the pressure in the two populations of the link; in a fluid at rest it is $3w_i\,p\,(\varepsilon + \varepsilon')$.
Its last terms take out what is not pressure:

- $Q_i = \left[\tfrac92(\mathbf c_i\cdot\mathbf j)^2 - \tfrac32 j^2\right]/(\rho\varepsilon)$ is the momentum flux.
- $V_i = 18\,\nu\,\mathbf c_i\cdot(\mathbf j - \mathbf j') + \tfrac{27}{8}\,h_i\,\mathbf c_i\cdot(\mathbf F - \mathbf F')$
  is the viscous stress. Its second part, with $h_i = |\mathbf c_i|^2 - 1 - (d-1)/3$ in $d$ dimensions, is a
  correction, because the force jumps at the surface.

$\mathbf j = \rho\mathbf u$ and $\mathbf F$ of both cells come from their $f^*$ by (P8), with $a + b|\mathbf w|$, at
most ½, in place of $a + b|\mathbf u|$. The opposite link gets the same amount with the other sign, so mass is conserved.

In a flow straight through a flat surface, (P10) and the momentum balance give the jump of Bernoulli's equation with the
pore velocity $u/\varepsilon$: the pressure falls by $\tfrac12\rho u^2(1/\varepsilon^2 - 1)$ where the fluid enters the
pores, and rises by as much where it leaves them. Measured at a slab with the porosities 0.7, 0.4 and 0.25: 0.99 to 1.02
of this.

**Code:** `porous_side()` (ρ, **j** and **F** of a cell), `porous_link()` (P11) and `porous_surface()` (P10) in
`flow_cell.hpp`. `porous_jump()` of the solvers calls them before the step ([time step](algorithms/time_step.md)).

### 5.6 Choosing K, ε and F_ε in lattice units

$K$ is an area: in lattice units, cells². For a physical medium with
permeability $K_{phys}$ and a grid spacing $\Delta x$: $K = K_{phys}/\Delta x^2$,
i.e. $Da = K_{phys}/H_{phys}^2$ is kept. The Brinkman layer
$\sqrt{K/\varepsilon}$ is then $H\sqrt{Da/\varepsilon}$ cells; below about
one cell it is not resolved, which matters only next to walls and
interfaces (§5.8, §7). ε does not change the Darcy velocity of a uniform
medium; it changes the inertial terms, the Brinkman layer and $F_\varepsilon$
(through Ergun). Pass `forchheimer=0` for pure Darcy–Brinkman, a number for
your own $F_\varepsilon$, or nothing for Ergun's (P3).

### 5.7 Scalars and buoyancy in porous zones

- **Buoyancy** acts as $\varepsilon\mathbf F_b$ in a zone (P7), as (P2)
  requires. So does `body_force`.
- **Scalars** are advected with the superficial velocity
  ($\mathbf j = \rho\mathbf u$) and diffuse with the same $D$ as in clear
  fluid. The scalar equation has **no porosity or heat-capacity factor**: it
  is $\partial_tC + \nabla\cdot(C\mathbf u) = D\nabla^2C$ everywhere. For
  heat in a porous medium the usual model is
  $\sigma\partial_tT + \mathbf u\cdot\nabla T = \nabla\cdot(\kappa_e\nabla T)$
  with a heat-capacity ratio σ and an effective conductivity $\kappa_e$ (as
  in the thermal model of Guo & Zhao 2005); for a solute, $\varepsilon\partial_tC + \dots$.
  LattiFlow's choice corresponds to σ = 1 (or ε = 1 for a solute) and one
  diffusivity for clear and porous cells. Steady states with $\kappa_e = \kappa$
  are right; transients in the medium run at the wrong speed if σ ≠ 1.

### 5.8 Validation

**Set-up** ([`porous_channel.py`](scalar_porous/porous_channel.py)):

(a) **Brinkman channel.** H = 32 fluid cells between half-way bounce-back
walls, filled with a medium of ε = 0.6, $F_\varepsilon = 0$, body force
$G = 10^{-5}$, τ = 0.8, TRT (Λ = 3/16), Da = 10⁻¹, 10⁻², 10⁻³, against (P9).

(b) **Darcy limit.** The same channel from Da = 1 down to 10⁻⁵
($\sqrt K$ = 32 to 0.1 cells), BGK and TRT: $\langle u\rangle/u_D$ against
(P9).

(c) **Forchheimer drag.** A uniform periodic medium (ε = 0.5, K = 10, Ergun
$F_\varepsilon$ = 0.404, BGK) at nine forces up to $Re_K \approx 3$: $u$
against the quadratic root of §5.4.

![Porous media](scalar_porous/porous_channel.png)

*Figure 4. (a) Brinkman channel profiles (symbols: LattiFlow, lines: P9).
(b) Mean velocity / Darcy velocity against Da. (c) Departure from Darcy's
law in a uniform medium.*

**Results.**

(a) Brinkman profiles (TRT), maximum error / $u_{max}$: 1.5·10⁻⁴ at
Da = 10⁻¹, 4.7·10⁻⁴ at 10⁻², 3.9·10⁻³ at 10⁻³. The error grows as the
Brinkman layer $\sqrt{K/\varepsilon}$ thins: 13, 4.1 and 1.3 cells.

(b) Darcy limit, $\langle u\rangle/(GK/\nu)$:

| Da | exact (P9) | BGK | error | TRT | error |
|---|---|---|---|---|---|
| 1 | 0.04717 | 0.04716 | 2.2e-4 | 0.04720 | 5.2e-4 |
| 10⁻¹ | 0.31329 | 0.31332 | 9.3e-5 | 0.31350 | 6.9e-4 |
| 10⁻² | 0.74202 | 0.74247 | 6.0e-4 | 0.74296 | 1.3e-3 |
| 10⁻³ | 0.91835 | 0.91975 | 1.5e-3 | 0.92119 | 3.1e-3 |
| 10⁻⁴ | 0.97418 | 0.97779 | 3.7e-3 | 0.98038 | 6.4e-3 |
| 10⁻⁵ | 0.99184 | 0.99616 | 4.4e-3 | 0.99717 | 5.4e-3 |

(errors relative; the CSV has the half-decades too.) Over five decades of Da
the mean velocity moves from the Poiseuille-like regime to Darcy's law
$u = GK/\nu$, and LattiFlow follows (P9) within 0.7 %. The error grows as
Da falls, while the Brinkman layer ($\sqrt{K/\varepsilon}$ = 0.13 cells at
Da = 10⁻⁵) shrinks far below the grid; the code over-predicts
$\langle u\rangle$, most likely because the half-way wall cannot represent
a layer thinner than a cell (not isolated further). At small Da the result is
Darcy's law, so this costs little in the mean; the near-wall profile is not
resolved.

(c) Forchheimer drag: at all nine forces the uniform-medium velocity equals
the root of $F_\varepsilon u^2/\sqrt K + \nu u/K = G$ to 2·10⁻⁹ or better
(relative), from 0.13 % below Darcy at $Re_K = 0.003$ to 49 % below Darcy
at $Re_K = 2.4$. A uniform medium has no gradients, so this checks (P6)–(P7)
and the Ergun $F_\varepsilon$ (P3) exactly.

**Tests in the repository** (`tests/test_porous.cpp`,
`python/tests/test_porous.py`): uniform Darcy and Forchheimer flow on every
lattice, precision and device; Brinkman channel; a porous layer under clear
fluid against the exact coupled solution; a porous block on the refined
solver against the regular solver. Numbers: [Porous media in brief](user-guide/porous-media.md).

---

### 5.9 A porous shape that moves

`add_geometry(shape, porosity=..., permeability=...)` with `velocity`,
`angular_velocity` or `spring` gives a porous shape that moves over the grid
like an immersed body
([user guide](user-guide/porous-media.md#a-porous-shape-that-moves)). The shape
marks no cells: each step finds the part $\phi$ of every cell that the shape
covers, so the medium does not jump from cell to cell. With the velocity of the
body $\mathbf{u}_b = \mathbf{V} + \boldsymbol{\Omega}\times(\mathbf{x} - \mathbf{c})$
and the relative velocity $\mathbf{w} = \mathbf{u} - \mathbf{u}_b$ a covered
cell gets four things:

- **The drag** on the relative velocity,
  $\mathbf{D} = -\phi\,\rho\,\varepsilon\left(\nu/K + F_\varepsilon|\mathbf{w}|/\sqrt{K}\right)\mathbf{w}$,
  solved with the half-step velocity in closed form as for a zone at rest (§5.2).
- **The matrix that accelerates.** Of every other force
  $\mathbf{F}_\mathrm{other}$ of the cell only the part $\varepsilon$ acts on the
  fluid in the pores, as in a zone at rest, and the part $1 - \varepsilon$ of the
  cell moves with the body:
  $\mathbf{C} = \phi\,(1 - \varepsilon)\,(\rho\,\mathbf{a}_b - \mathbf{F}_\mathrm{other})$
  with $\mathbf{a}_b = d\mathbf{V}/dt + \boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf{r})$.
- **The momentum flux of the pores.** A zone at rest has
  $\rho\,\mathbf{u}\mathbf{u}/\varepsilon$ in its equilibrium. The moving shape
  has the same in its own frame: after the collision the populations of a
  covered cell get
  $\omega\,w_i\,\rho\,\phi\,(1/\varepsilon - 1)\left[4.5\,(\mathbf{c}_i\cdot\mathbf{w})^2 - 1.5\,\mathbf{w}^2\right]$.
  Mass and momentum of the cell do not change.
- **The pressure on the solid.** The solid takes the part $1 - \varepsilon$ of the
  pressure gradient, and $\varepsilon\,\nabla p$ stays for the fluid in the pores:
  $\mathbf{P} = \phi\,(1 - \varepsilon)\,\nabla p$ with $p = \rho/3$, from the
  densities of the neighbours.

**The force on a porous shape.** `boundary_force(id)` and `Simulation.force(id)`
return the force of the fluid on the solid matrix. It is the sum of two parts:

- the drag, over the cells
  $\rho\,\varepsilon\left(\nu/K + F_\varepsilon|\mathbf{w}|/\sqrt{K}\right)\mathbf{w}$,
  times the covered part of the cell for a moving shape;
- the pressure on the solid part: $-\mathbf{P}$ in the cells of a moving shape, the
  force on the links through the surface for a zone at rest
  ([methods §9](methods.md#9-porous-media-brinkmanforchheimer)).

This is the momentum that the medium took from the fluid in the last step (balance in
`test_porous_shapes.py`: 2 × 10⁻¹⁰). It holds the reaction to the inertia of the fluid in the
pores, so a body on springs gets the mass of the matrix alone (`mass=`). With
$K \to 0$ the motion tends to that of an immersed body with the mass of matrix
plus fluid inside: 2.5 to 4.8 % in the displacement for Darcy numbers up to
10⁻⁴.

Measured on a cylinder of 32 cells in a periodic box of 512 × 256 cells, if the row does not say otherwise (tests:
`python/tests/test_porous_motion.py`, `test_porous_motion_refined.py`):

| Check | Result |
|---|---|
| a shape with velocity 0 against the same shape marked on the cells: drag at Re 100, $\varepsilon = 1$ | +0.35 % (Darcy number 10⁻²), +0.78 % (10⁻³), +1.6 % (10⁻⁴) |
| the same at $\varepsilon = 0.7$ | −0.8 % (Darcy number 10⁻²), +0.4 % (10⁻³), +1.6 % (10⁻⁴) |
| the same at $\varepsilon = 0.4$ | −8.3 % (Darcy number 10⁻²), −0.8 % (10⁻³), +1.3 % (10⁻⁴) |
| the same at Re 20, Darcy number 10⁻² | +0.3 % ($\varepsilon = 1$), +0.05 % (0.7), −1.1 % (0.4) |
| a shape that moves through fluid at rest against the shape at rest in a stream | within 0.2 %; 2.1 % at $\varepsilon = 0.4$, Re 100, Darcy number 10⁻² |
| noise of the force while the shape crosses cells (r.m.s. about a running mean, over the mean; measured with a prototype of the method), Darcy numbers 10⁻², 10⁻³, 10⁻⁴ | 1.3 × 10⁻⁴, 7.0 × 10⁻⁴, 1.4 × 10⁻³; with whole cells marked instead 3.3 × 10⁻³, 1.0 × 10⁻², 2.6 × 10⁻² |
| cylinder that oscillates, KC = 5, Re 100, $\varepsilon = 1$, 16 against 32 cells per diameter: amplitude of the force | 0.1 % at a Darcy number of 10⁻², 6.5 % at 10⁻⁴ |
| in 3D on level 1 of a refined grid, a sphere of 16 cells of that level, $\varepsilon = 0.6$: with velocity 0 against the same sphere at rest; moving through fluid at rest against the stream | 1.5 %; 0.04 % |
| pressure jump at the faces of a slab over the exact one of §5.5, mean of both faces | zone at rest: 0.99 to 1.02; shape with velocity 0: 0.98 at $\varepsilon = 0.7$, 0.91 at 0.4, 0.80 to 0.85 at 0.25 |
| a disc that moves through fluid at rest against the zone at rest in a stream: box of 6 × 4 diameters, 16 and 32 cells per diameter, $\varepsilon = 0.4$, Darcy number 0.08, with BGK, TRT, MRT and HRR | −3.2 to −1.8 % (Re below 0.2), −3.0 to +0.4 % (Re 3 and 6), −1.5 to +4.0 % (Re 13), −3.2 to +12 % (Re 26) |
| the same at $\varepsilon = 0.25$, Darcy number 0.2, with TRT | −4.7 and −2.8 % (Re below 0.2), +7 % (Re 3), +10 % (Re 6), +16 % (Re 13), +25 % (Re 26) |
| the same at Re 13 with 16, 32 and 64 cells per diameter, with TRT | +3.3, +1.7, +2.2 % at $\varepsilon = 0.4$; +16, +10, +13 % at 0.25 |

**The edge in faster flow.** A zone at rest has a sharp edge and the exact pressure jump of §5.5. The edge of a
shape that moves is one cell wide on every grid. At low porosity the jump there is too small, and a finer grid
does not help ([known issue 64](known-issues.md)). It shows in the force when much fluid flows through the pores.
The force can be too low (Re 100, $\varepsilon = 0.4$) or too high ($\varepsilon = 0.25$), and the error grows
with the Reynolds number.

**Limits.** A moving porous shape cannot be used together with checkpoints,
sponge layers, finite-volume scalars, two fluids or the adjoint; each gives an
error. It must not reach the cells of a porous zone at rest. With LES the pore
term uses the rate of the molecular viscosity. In 3D the covered part of a cell
comes from 2 × 2 × 2 samples. On a refined grid the edge of the shape is one cell
of its level wide. A porosity below about 0.3 can make the model unstable at
ordinary speeds, zones at rest included ([known issue 43](known-issues.md)).

## 6. Usage: Python and C++

Every snippet is a file in [`docs/scalar_porous/`](scalar_porous/) and was
run for this guide; the output is shown.

### 6.1 Python

**Passive scalars** — [`example_scalar.py`](scalar_porous/example_scalar.py),
a dye from the inlet and heat from a warm wall in one channel:

```python
sim = lf.Solver((nx, H + 2), tau=0.8)                           # D2Q9 flow; scalars use D2Q5
dye = sim.add_scalar(diffusivity=0.01)                          # scalar 0
heat = sim.add_scalar(diffusivity=0.05)                         # scalar 1
inlet = sim.add_boundary("velocity", velocity=(U, 0), scalar=[1.0, 0.0])   # dye 1, cold
outlet = sim.add_boundary("pressure_extrapolated")              # both scalars flow out
warm = sim.add_boundary("wall", scalar=[None, 1.0])             # dye: insulated, heat: held at 1
wall = sim.add_boundary("wall")                                 # insulated for both
...
c, T = sim.scalar(dye), sim.scalar(heat)
```

```
Peclet numbers U H / D: dye 200, heat 40
dye after 2400 steps, mean over the channel at x = 60, 120, 180: 0.867 0.557 0.008
temperature at the outlet, lower / upper half: 0.636 / 0.197
```

The dye front sits where the mean flow has carried it ($Ut$ = 120 cells),
spread by the shear (faster in the centre, slower at the walls). Heat
diffuses from the warm lower wall and is carried out: the lower half leaves
warmer. The run takes 3.5 s on the CPU.

**Buoyancy** — [`example_buoyancy.py`](scalar_porous/example_buoyancy.py),
Rayleigh–Bénard at Ra = 10⁴ with the parameters of §4.3:

```python
p = lattice_parameters(Ra, Pr, H, U=0.1)                        # from units.py
sim = lf.Solver((2 * H, H + 2), tau=p["tau"])
hot = sim.add_boundary("wall", scalar=1.0)                      # bottom wall, T = 1
cold = sim.add_boundary("wall", scalar=0.0)                     # top wall, T = 0
...
T = sim.add_scalar(p["kappa"], expansion=1.0, reference=0.5)    # dT = 1, so beta = 1
sim.gravity = (0.0, -p["g_beta_dT"])                             # g beta dT = U^2 / H
sim.set_scalar(conduction_profile + small_perturbation, T)
sim.run(int(60 * H / 0.1))                                      # 60 free-fall times
nu = sim.nusselt(T, axis=1)                                     # dict: wall, volume, rayleigh, ...
```

```
tau = 0.5809, tau_s = 0.6139, g beta dT = 3.125e-04
Ra = 10000, Pr = 0.71: Nu (wall) = 2.654, Nu (volume) = 2.648
```

Two estimates of Nu (the conductive flux at the walls, and
$1 + \langle u_yT\rangle H/(\kappa\Delta T)$ over the volume) agree to
0.2 %, in 1.3 s. This is a usage example, not a benchmark: the box width
2H fixes the roll size, and Nu depends on it. The validated Nusselt numbers
are those of §4.4.

**Porous zone** — [`example_porous.py`](scalar_porous/example_porous.py), a
porous block in a channel with a dye:

```python
sim = lf.Solver((nx, H + 2), tau=0.8, collision="trt")          # TRT: walls exact for any tau
block = sim.add_porous(porosity=0.4, permeability=2.0)          # K in cells^2; Ergun F_eps
ids[80:120, 1:-1] = block                                        # cells stay fluid
sim.geometry = ids
sim.body_force = (G, 0.0)                                        # acts as eps G inside the block
```

```
flow rate per unit depth: clear fluid 6.7285e-03, in the block 6.7301e-03
centre-line u: clear 2.521e-04, block 1.895e-04
dye total 1600.000 (start 1600: periodic in x, conserved)
```

The flow rate through the block equals the one in clear fluid (to 2·10⁻⁴,
the run is not fully steady): mass is conserved through the zone. By hand,
with the parabola in the clear part, the Darcy–Brinkman profile in the block and a
continuous pressure, the flow rate is 6.746e-03. Inside,
the drag flattens the profile, so the centre-line velocity drops by a
quarter. The dye total is conserved to the printed digits.

**API summary** (Python; C++ names in brackets):

| Call | Meaning |
|---|---|
| `add_scalar(D, expansion=0, reference=0, scheme="lattice")` [`add_scalar(D)`, `set_buoyancy(s, β, C0)`] | new scalar, returns its index |
| `set_scalar(c, s)` [`set_scalar_uniform`, `set_scalar`] | set C (a number or an array) at equilibrium with the flow |
| `scalar(s)`, `total_scalar(s)` | C per cell; ΣC over fluid cells |
| `set_scalar_diffusivity(s, D)` | change D between runs |
| `add_boundary(kind, scalar=..., scalar_bc=...)` [`Boundary::scalar_bc[s]`, `scalar_value[s]`] | scalar condition per boundary and scalar: `"auto"`, `"value"`, `"zero_flux"`, `"outflow"`, `"flux"`, `"robin"` ([boundary guide](boundaries/boundary-guide.md)) |
| `gravity = (gx, gy[, gz])` [`set_gravity`] | gravity vector for buoyancy |
| `set_buoyancy(s, β, C0)` | make scalar s buoyant (β = 0: passive again) |
| `nusselt(s, axis)`, `sherwood(...)`, `buoyancy_flux()` | diagnostics (methods §19) |
| `add_porous(ε, K, forchheimer=None)` [`add_porous(PorousZone{ε, K, F_ε})`] | new porous zone id (128–255) |
| `add_geometry(shape, porosity=ε, permeability=K, forchheimer=None)` (Python) | fill a shape (polygon, STL) with a new porous zone, returns its id; [rules](user-guide/porous-media.md) |
| `update_porous(id, ε, K, forchheimer)` | change a zone between runs |
| `populations(s)`, `set_populations(h, s)` | raw scalar populations |

Errors: `add_scalar(D ≤ 0)`, a fifth scalar, porosity outside (0, 1] and
$K \le 0$ raise an exception; using a scalar before `add_scalar()` raises
`RuntimeError`.

### 6.2 C++

[`scalar_porous_example.cpp`](scalar_porous/scalar_porous_example.cpp)
runs the same convection case and a Brinkman channel:

```cpp
lattiflow::Boundary hot{lattiflow::BoundaryType::Wall};
hot.scalar_bc[0] = lattiflow::ScalarBC::Value;           // scalar 0 held at 1
hot.scalar_value[0] = 1.0;
const int T = sim->add_scalar(kappa);
sim->set_buoyancy(T, 1.0, 0.5);                          // beta = 1, reference 0.5
sim->set_gravity(0.0, -U * U / H);                       // g beta dT = U^2 / H
...
cfg.collision = lattiflow::Collision::TRT;
const CellId bed = sim->add_porous({eps, K, 0.0});      // porosity, permeability, F_eps
std::vector<CellId> ids(sim->num_cells(), bed);          // every cell porous ...
for (int x = 0; x < cfg.nx; ++x) ids[x * ny] = ids[x * ny + ny - 1] = wall;  // ... but the walls
```

Build and run against the build made by `scripts/build.sh` (your own code
needs only the header and the `lattiflow::lattiflow` CMake target):

```bash
bash docs/scalar_porous/build_cpp.sh build/release
./build/release/scalar_porous_example
```

Output:

```
Rayleigh-Benard Ra = 10000, Pr = 0.71: Nu (wall) = 2.654, Nu (volume) = 2.648
Brinkman channel Da = 0.01, eps = 0.6: max |u - exact| / (G K / nu) = 4.50e-04
```

---

## 7. Pitfalls and debugging

**Stability and accuracy of the scalar**

- **τ_s close to ½.** $D = c_s^2(\tau_s - ½)$; small D on a coarse grid
  means τ_s → ½ and a large grid Péclet number $Pe_\Delta = U\Delta x/D$.
  With sharp fronts the linear-equilibrium scheme then over- and
  undershoots ([notes](user-guide/scalars.md): −0.02…1.03 for a dye at Péclet 120 in the cylinder
  example). Fixes: refine (raise D in lattice units), smooth the initial
  front, or take a finite-volume scalar, `scheme="fv"`, whose limiter keeps the
  bounds (§2.8). The lattice scheme itself has no TRT and no limiter.
- **The diffusivity along the flow is too small by $U^2/c_s^2$** (§2.3, §3.3).
  At U = 0.1 that is 3 % (D2Q5) or 4 % (D3Q7). Keep U small where diffusion
  along the flow matters (dispersion, Taylor–Aris studies).
- **D3Q7 is not D2Q5 in 3D**: $c_s^2 = 1/4$, so the same D gives a
  different τ_s (§2.1). Do not compute τ_s by hand with 1/3 in 3D.
- **Grid-scale (checkerboard) noise decays slowly near τ_s = ½ and at
  large τ_s.** [`checkerboard.py`](scalar_porous/checkerboard.py) starts
  from $C = 1 + 0.01(-1)^{x+y(+z)}$ at rest. The continuum equation would
  remove this pattern in about one step ($Dk^2 \approx 1$ for $k = \pi$ in
  every direction). The lattice does not: the pattern changes sign every step
  and its amplitude decays by a factor per step (mean over steps 10–100) of

  | τ_s | 0.51 | 0.55 | 0.6 | 0.8 | 1.0 | 1.5 | 2.0 | 3.0 |
  |---|---|---|---|---|---|---|---|---|
  | D2Q5 | 0.979 | 0.904 | 0.817 | ≤ 0.766 | gone by step 100 | ≤ 0.737 | 0.795 | 0.873 |
  | D3Q7 | 0.980 | 0.907 | 0.820 | gone | gone | 0.768 | 0.843 | 0.904 |

  At τ_s = 0.51 an odd–even pattern still has 7–12 % of its amplitude after
  100 steps. ("≤": round-off reached before step 100; "gone": exactly zero.)
  Grid-scale noise in the initial field or in imposed data excites this
  mode; keep τ_s away from ½ (≥ 0.55) and smooth the initial field.
- **Large τ_s costs accuracy.** τ_s > 1 is stable, but the diffusion error
  constant grows fast (12 times at τ_s = 1.5 and 33 times at τ_s = 2,
  §3.2). Raise the resolution instead of τ_s.

**Boundary conditions**

- **A wall given `scalar=` is a fixed-value wall** in Python
  (`scalar_bc="auto"`); without `scalar=` it is insulated. In C++ the default
  is zero flux; set `scalar_bc[s] = ScalarBC::Value` explicitly.
- **Inlets default to C = 0.** Give `scalar=` on every inlet that carries
  something.
- **Outflow is first order.** Expect a thin distorted layer at the outlet;
  put the outlet far from where you measure.
- **Periodic directions** carry the scalar around: a dye leaving at x = nx
  re-enters at x = 0.

**Buoyancy**

- **Wrong direction?** Check the sign of β (salt: β < 0) and of **g**
  (`gravity = (0, -g)` points down in y).
- **Choose the reference = the mean value.** A reference far from the mean
  adds a large uniform force. In a closed box it is balanced by a density
  gradient $\nabla\rho = 3\mathbf F$, i.e. compressibility error; in a
  direction that is periodic *along gravity* the whole fluid accelerates.
- **Nothing happens?** Below onset (Ra < 1708 for rigid walls) the
  conduction state is stable: a perturbation decays. Above onset growth
  starts from round-off unless you add a perturbation: add one (§6.1).
- **NaN or wild velocities:** the free-fall velocity is too large. Check
  $U = \sqrt{g\beta\Delta TH} \le 0.1$ with `units.py`.
- **The lag:** the force uses C of the previous step. After changing a
  scalar by hand (`set_scalar`, `set_populations`) the stored C is
  refreshed; nothing else to do.

**Porous zones**

- **Velocity is superficial.** `velocity()` in a zone is the Darcy flux;
  continuity holds for it across interfaces (in `example_porous.py` the flow
  rate is the same in the clear fluid and in the block).
- **Pressure is εp in a zone** (`pressure()` = ρ/3 = εp, §5.2).
- **BGK wall error in thin Brinkman layers.** Next to a bounce-back wall the
  BGK wall position moves with τ, and in a Brinkman layer thinner than a few
  cells this changes the result ([Porous media in brief](user-guide/porous-media.md): 17 % at τ = 1.2 with
  $\sqrt{\varepsilon/K}\approx 0.9$ per cell). Use `collision="trt"`
  (Λ = 3/16), resolve the layer, or keep τ small. At τ = 0.8 the effect is
  small: in §5.8 (b) BGK and TRT both stay within 0.7 % of (P9), BGK
  slightly closer.
- **Ids:** porous zones are 128–255, boundaries 1–127. Marking a cell with a
  porous id keeps it a fluid cell; marking it with a boundary id makes it a
  wall.
- **ε does not change Darcy's law.** In a uniform medium $u = GK/\nu$ for
  every ε (ε cancels); ε matters for the inertial terms, the Brinkman layers
  and Ergun's $F_\varepsilon$.
- **Forchheimer by default.** `add_porous(eps, K)` includes Ergun's drag;
  pass `forchheimer=0` to compare with Darcy or Brinkman solutions.

**Debugging recipe**

1. Run `python docs/scalar_porous/check_formulas.py`: if it fails, your build
   does not do what this guide says.
2. Scalar: start from a uniform C in your flow — it must stay uniform to
   round-off (mass-flux advection, §2.4). If not, a boundary condition is
   wrong (an inlet value, a wall held at another value).
3. Closed box with insulated walls: `total_scalar()` must be constant.
4. Hot and cold walls without flow: the profile must be linear.
5. Buoyancy: below onset, the velocity must decay; compare `nusselt()` forms
   (wall, volume, dissipation) — in a steady state they agree.
6. Porous: a uniform periodic zone with a body force must give
   $u = GK/\nu$ (`forchheimer=0`) after a few $K/(\varepsilon\nu)$ steps.

---

## 8. Where the code differs from the literature

These are differences between what LattiFlow does and the usual textbook or
paper forms. None is a bug; they are choices to be aware of.

1. **Advection with ρu, not u** (§2.4). Most papers use **u** in the scalar
   equilibrium. The difference is $O(Ma^2)$; ρ**u** keeps a uniform scalar
   exactly uniform.
2. **No correction of the $\mathbf j\mathbf j$ diffusion error** (§2.3, S7):
   the diffusivity along the flow is $D(1 - U^2/c_s^2)$. Corrections exist
   (e.g. Chopard et al. 2009); LattiFlow uses the plain linear equilibrium.
3. **Buoyancy with $\rho_0 = 1$**, not the local LBM density, in
   $\mathbf F = -\rho_0\mathbf g\beta(C - C_0)$ (§4.2): the Boussinesq form.
4. **One-step lag** between scalars and buoyancy (§4.2).
5. **Porous scalar transport without σ or ε** (§5.7), unlike the thermal
   porous model of Guo & Zhao (2005).
6. **Effective viscosity $\nu_e = \nu$** in (P2) (§5.5).
7. **Drag with the molecular ν** even with the Smagorinsky model (§5.2).
8. **Pressure at the surface of a porous zone** (§5.5). (P2) has the pressure force $\nabla(\varepsilon p)$. The rule
   (P10) adds $p\,\nabla\varepsilon$ there, the pressure on the solid part.

---

## 9. References

Bibliographic data of every entry with a DOI were checked against
Crossref / OpenAlex (DOI lookup) for this guide. "Content" notes say what
was checked in the paper itself; entries marked "(from memory, unverified)"
were not checked at all.

1. Ahlers, G., Grossmann, S. & Lohse, D. (2009). Heat transfer and large
   scale dynamics in turbulent Rayleigh–Bénard convection. *Rev. Mod. Phys.*
   **81**, 503–537. doi:10.1103/RevModPhys.81.503 — the Nusselt definitions
   of `nusselt()`.
2. Brinkman, H. C. (1949). A calculation of the viscous force exerted by a
   flowing fluid on a dense swarm of particles. *Appl. Sci. Res.* **A1**,
   27–34. doi:10.1007/BF02120313
3. Chandrasekhar, S. (1961). *Hydrodynamic and Hydromagnetic Stability.*
   Oxford: Clarendon Press — $Ra_c = 1707.76$, $k_c = 3.117$ for rigid walls
   (from memory, unverified; the same values are in `tests/test_convection.cpp`).
4. Chopard, B., Falcone, J. L. & Latt, J. (2009). The lattice Boltzmann
   advection-diffusion model revisited. *Eur. Phys. J. Special Topics* **171**,
   245–249. doi:10.1140/epjst/e2009-01035-5 — content: that it discusses
   the $\mathbf u\mathbf u$ error term and its correction is from memory,
   unverified; the error (S7) itself is derived and measured here.
5. de Vahl Davis, G. (1983). Natural convection of air in a square cavity: a
   bench mark numerical solution. *Int. J. Numer. Methods Fluids* **3**,
   249–264. doi:10.1002/fld.1650030305 — content: Nu = 1.118, 2.243, 4.519
   for Ra = 10³, 10⁴, 10⁵ (from memory, unverified against the paper; the
   same values are used in `tests/test_convection.cpp`).
6. Ergun, S. (1952). Fluid flow through packed columns. *Chem. Eng. Prog.*
   **48**, 89–94 (from memory, unverified; no DOI).
7. Ginzburg, I. (2005). Equilibrium-type and link-type lattice Boltzmann
   models for generic advection and anisotropic-dispersion equation.
   *Adv. Water Resour.* **28**, 1171–1195. doi:10.1016/j.advwatres.2005.03.004
   — content: that it analyses how the truncation error of advection–diffusion
   LBM depends on the relaxation rates (§3.2) is from memory, unverified.
   The τ_s = 1 result of §3.2 is derived here and does not rely on it.
8. Guo, Z. & Zhao, T. S. (2002). Lattice Boltzmann model for incompressible
   flows through porous media. *Phys. Rev. E* **66**, 036304.
   doi:10.1103/PhysRevE.66.036304 — content: (P2)–(P7) are taken from the
   code and re-derived here; their agreement with the paper's equations was
   not re-checked against the full text for this guide.
9. Guo, Z. & Zhao, T. S. (2005). A lattice Boltzmann model for convection
   heat transfer in porous media. *Numer. Heat Transfer B* **47**, 157–177.
   doi:10.1080/10407790590883405 — content: the heat-capacity ratio σ of
   §5.7 from memory, unverified.
10. Guo, Z., Zheng, C. & Shi, B. (2002). Discrete lattice effects on the
    forcing term in the lattice Boltzmann method. *Phys. Rev. E* **65**,
    046308. doi:10.1103/PhysRevE.65.046308
11. Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. &
    Viggen, E. M. (2017). *The Lattice Boltzmann Method: Principles and
    Practice.* Springer. doi:10.1007/978-3-319-44649-3 — Chapman–Enskog
    analysis and advection–diffusion LBM (ch. 8, from memory, unverified).
12. Li, D. (2016). Revisiting the subgrid-scale Prandtl number for large-eddy
    simulation. *J. Fluid Mech.* doi:10.1017/jfm.2016.472 — content, from the
    abstract: the number depends on the stability of the stratification and on
    the filter scale.
13. Nithiarasu, P., Seetharamu, K. N. & Sundararajan, T. (1997). Natural
    convective heat transfer in a fluid saturated variable porosity medium.
    *Int. J. Heat Mass Transfer* **40**, 3955–3967.
    doi:10.1016/S0017-9310(97)00008-2 — the generalized equation (P2).
14. Reid, W. H. & Harris, D. L. (1958). Some further results on the Bénard
    problem. *Phys. Fluids* **1**, 102–110. doi:10.1063/1.1705871
15. Shan, X. (1997). Simulation of Rayleigh–Bénard convection using a
    lattice Boltzmann method. *Phys. Rev. E* **55**, 2780–2788.
    doi:10.1103/PhysRevE.55.2780 — an early LBM onset test of the kind in §4.4.
16. Spaid, M. A. A. & Phelan, F. R. (1997). Lattice Boltzmann methods for
    modeling microscale flow in fibrous porous media. *Phys. Fluids* **9**,
    2468–2474. doi:10.1063/1.869392
17. Walsh, S. D. C., Burwinkle, H. & Saar, M. O. (2009). A new
    partial-bounceback lattice-Boltzmann method for fluid flow through
    heterogeneous media. *Comput. Geosci.* **35**, 1186–1193.
    doi:10.1016/j.cageo.2008.05.004
