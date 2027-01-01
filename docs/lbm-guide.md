# The lattice Boltzmann method: fundamentals

This guide explains the lattice Boltzmann method (LBM) from the ground up, the
way LattiFlow implements it. It starts from the kinetic theory of gases,
builds the scheme step by step, and derives every formula the solver uses:
the velocity sets, the equilibrium, the time step, the viscosity
$\nu = c_s^2(\tau - \tfrac12)$, the Guo force, the units. Each formula names
the file and function where the code computes it, and a script checks that
the code and the formula agree to round-off. Every number and figure comes
from a script in [`docs/lbm/`](lbm/) that you can rerun.

Shorter versions of this material: [methods §1–§5](methods.md#1-the-lattice-boltzmann-method)
and the pages of [docs/algorithms/](algorithms/README.md). The collision
operators beyond BGK (TRT, MRT, LES, HRR) have their own guide,
[collision-guide.md](collision-guide.md).

**Contents**

1. [From kinetic theory to the lattice Boltzmann equation](#1-from-kinetic-theory-to-the-lattice-boltzmann-equation)
2. [Velocity sets: D2Q9, D3Q19, D3Q27](#2-velocity-sets-d2q9-d3q19-d3q27)
3. [The equilibrium and the moments](#3-the-equilibrium-and-the-moments)
4. [One time step as the code does it](#4-one-time-step-as-the-code-does-it)
5. [Chapman–Enskog: where the Navier–Stokes equations come from](#5-chapmanenskog-where-the-navierstokes-equations-come-from)
6. [Units: lattice and physical](#6-units-lattice-and-physical)
7. [Forces: the Guo scheme](#7-forces-the-guo-scheme)
8. [Precision and memory](#8-precision-and-memory)
9. [Validation](#9-validation)
10. [Usage: Python and C++](#10-usage-python-and-c)
11. [Pitfalls and debugging](#11-pitfalls-and-debugging)
12. [References](#12-references)

**Running the scripts.** Build LattiFlow first ([Installation](getting-started/installation.md)), then
run from the repository root inside the conda environment:

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
export PYTHONPATH=$PWD/build/release/python    # the Python module of your build
cd docs/lbm
python check_lattice.py      # velocity sets: weights, isotropy, the code's tables  (§2)
python check_formulas.py     # equilibrium, moments, forcing, time step = this guide (§3, §4, §7)
python taylor_green.py       # viscosity and convergence, Figure 1                   (§9.1)
python poiseuille.py         # Guo forcing + bounce-back, Figure 2                   (§9.2)
python sound_speed.py        # sound speed, Figure 3                                 (§9.3)
python memory_precision.py   # memory formula, single vs double                      (§8)
python units.py              # the worked unit conversion (no LattiFlow needed)      (§6)
```

`build/release` is the directory that `bash scripts/build.sh` creates. If you
built elsewhere, point `PYTHONPATH` there. The scripts import the small NumPy
reference implementation [`lbm_numpy.py`](lbm/lbm_numpy.py) from their own
folder, so run them from `docs/lbm` (or put that folder on `PYTHONPATH`).
Each takes a few seconds on a GPU (`poiseuille.py`, the longest, about 30 s); a CPU is slower.
`memory_precision.py` also runs in single precision and needs a build with
`-DLATTIFLOW_SINGLE_PRECISION=ON` (see [Installation](getting-started/installation.md)).

**Units.** Unless stated otherwise everything is in lattice units: cell size
$\Delta x = 1$, time step $\Delta t = 1$, reference density 1. §6 converts to
physical units.

---

## 1. From kinetic theory to the lattice Boltzmann equation

### 1.1 The problem

We want to solve the Navier–Stokes equations of a viscous fluid,

$$
\partial_t \rho + \nabla\cdot(\rho\mathbf u) = 0, \qquad
\partial_t(\rho\mathbf u) + \nabla\cdot(\rho\mathbf u\mathbf u)
= -\nabla p + \nabla\cdot\big[\rho\nu(\nabla\mathbf u + \nabla\mathbf u^T)\big] + \mathbf F,
$$

on a regular grid, fast, on a GPU. A finite-difference or finite-volume
solver discretises these equations directly and must solve a Poisson
equation for the pressure at every step, a global problem. The LBM takes a
detour through the kinetic theory of gases. The result is a scheme in which
every step is local (one cell talks only to its neighbours), the only
non-linearity is local, and the pressure comes for free from the density.
That is what makes it fast on GPUs.

```{image} pictures/molecules_to_nine.png
:alt: Three panels. Left, molecules in a small box, each with an arrow for its own velocity. Middle, the same molecules in the plane of velocities, a round cloud around the velocity u of the fluid. Right, the same plane with nine circles at the nine velocities of the lattice, each with its number, from 0.011 to 0.403
:width: 100%
:target: _images/molecules_to_nine.png
```

*The detour in two dimensions: the molecules of one spot, how many of them have which velocity (§1.2), and the
nine velocities that the lattice keeps (§1.3). The numbers are the equilibrium populations for a density of 1.
Click the picture to enlarge it.*

### 1.2 The Boltzmann equation

Kinetic theory describes a gas by the distribution function
$f(\mathbf x, \boldsymbol\xi, t)$: the mass density of molecules at
position $\mathbf x$ moving with velocity $\boldsymbol\xi$. The fluid
quantities are its velocity moments:

$$
\rho = \int f\, d\boldsymbol\xi, \qquad
\rho\mathbf u = \int \boldsymbol\xi f\, d\boldsymbol\xi .
$$

Molecules move in straight lines and collide. The Boltzmann equation says
exactly this, $\partial_t f + \boldsymbol\xi\cdot\nabla f = \Omega(f)$. The
true collision integral is complicated. Bhatnagar, Gross & Krook (1954)
replaced it by a relaxation towards the local equilibrium, the Maxwellian
$f^M$:

$$
\partial_t f + \boldsymbol\xi\cdot\nabla f = -\frac{1}{\tau_c}\left(f - f^{M}\right),
\qquad
f^{M} = \frac{\rho}{(2\pi\theta)^{D/2}} \exp\!\left(-\frac{|\boldsymbol\xi - \mathbf u|^2}{2\theta}\right).
$$

$\tau_c$ is the relaxation (collision) time and $\theta = k_B T/m$ the
temperature in velocity units. $f^M$ has the same density and velocity as
$f$, so the collision conserves mass and momentum. That is all the
Navier–Stokes equations need. LattiFlow is isothermal: θ is a constant, and
§1.3 shows that it becomes the square of the sound speed, $\theta = c_s^2$.

### 1.3 Keep only a few velocities

Navier–Stokes needs only the moments of $f$ up to order two (density,
momentum, momentum flux), and their evolution involves moments up to order
three. Such moments of a Maxwellian are integrals of a polynomial times a
Gaussian. Gauss–Hermite quadrature computes those integrals *exactly* with
a few nodes:

$$
\int \frac{e^{-|\boldsymbol\xi|^2/2c_s^2}}{(2\pi c_s^2)^{D/2}}\, p(\boldsymbol\xi)\, d\boldsymbol\xi
= \sum_{i=0}^{Q-1} w_i\, p(\mathbf c_i)
\qquad \text{for every polynomial } p \text{ of degree} \le 5 .
$$

The nodes $\mathbf c_i$ are the **discrete velocities** and the $w_i$ the
**weights**. With $c_s^2 = 1/3$ the nodes land on integer vectors: one time
step moves a particle exactly to a neighbouring cell. This is the lattice
(He & Luo 1997; Shan, Yuan & Chen 2006). §2 lists the sets and checks the
quadrature property.

Replace $f(\boldsymbol\xi)$ by $Q$ numbers, the **populations**
$f_i(\mathbf x, t)$, one per discrete velocity. The moments become sums:

$$
\rho = \sum_i f_i, \qquad \rho\mathbf u = \sum_i \mathbf c_i f_i .
$$

The Boltzmann–BGK equation becomes $Q$ advection equations coupled only by
the local collision, the discrete-velocity Boltzmann equation:

$$
\partial_t f_i + \mathbf c_i\cdot\nabla f_i = -\frac{1}{\tau_c}\left(f_i - f_i^{eq}\right) + S_i ,
\qquad i = 0, \dots, Q-1 .
\tag{1.1}
$$

$f_i^{eq}$ is the Maxwellian, expanded to the order the quadrature handles
(§3), and $S_i$ a force term (§7).

### 1.4 Discretise space and time together

Equation (1.1) is linear advection with velocity $\mathbf c_i$. Integrate
it along its characteristic from $(\mathbf x, t)$ to
$(\mathbf x + \mathbf c_i, t + 1)$. Advection is then *exact*: the
population simply moves one link. Only the right-hand side
$R_i = -(f_i - f_i^{eq})/\tau_c + S_i$ needs a quadrature in time. The
trapezoidal rule is second order:

$$
f_i(\mathbf x + \mathbf c_i, t + 1) - f_i(\mathbf x, t)
= \tfrac12 R_i(\mathbf x + \mathbf c_i, t + 1) + \tfrac12 R_i(\mathbf x, t) .
$$

This is implicit: $R_i$ at the new point depends on the unknown $f_i$
there. The trick (He, Shan & Doolen 1998) is a change of variable,

$$
\bar f_i = f_i - \tfrac12 R_i .
$$

Substituting gives an explicit update:
$\bar f_i(\mathbf x + \mathbf c_i, t + 1) = \bar f_i(\mathbf x, t) + R_i(\mathbf x, t)$.
We still need $R_i$ in terms of $\bar f_i$. From the definition,
$\bar f_i = f_i + (f_i - f_i^{eq})/(2\tau_c) - S_i/2$, so

$$
f_i - f_i^{eq} = \frac{\tau_c}{\tau_c + \frac12}\Big(\bar f_i - f_i^{eq} + \tfrac12 S_i\Big),
\qquad
R_i = -\frac{1}{\tau}\Big(\bar f_i - f_i^{eq}\Big) + \Big(1 - \frac{1}{2\tau}\Big) S_i,
\qquad \tau = \tau_c + \tfrac12 .
$$

Drop the bars. The result is the **lattice Boltzmann equation** with the BGK
collision, exactly what LattiFlow computes:

$$
\boxed{\;
f_i(\mathbf x + \mathbf c_i, t + 1) = f_i(\mathbf x, t)
- \frac{1}{\tau}\big(f_i - f_i^{eq}\big)(\mathbf x, t)
+ \Big(1 - \frac{1}{2\tau}\Big) S_i(\mathbf x, t) \;}
\tag{1.2}
$$

Three facts fall out of this derivation, and the rest of the guide uses all
three:

1. **The ½ in the viscosity.** The continuous equation (1.1) has viscosity
   $\nu = c_s^2 \tau_c$ (§5). The lattice relaxation time is
   $\tau = \tau_c + \tfrac12$, so $\nu = c_s^2(\tau - \tfrac12)$. The ½ is the
   price of the explicit, second-order time step. §5 finds it again from
   the Chapman–Enskog expansion, and §9.1 measures it.
2. **The moments of the new variables.** Collisions conserve mass and
   momentum ($\sum_i R_i = 0$ without force, $\sum_i \mathbf c_i R_i = \mathbf F$),
   so $\sum_i \bar f_i = \rho$ but $\sum_i \mathbf c_i \bar f_i = \rho\mathbf u - \mathbf F/2$.
   The physical velocity is therefore $\rho\mathbf u = \sum_i \mathbf c_i f_i + \mathbf F/2$:
   the half-force correction of Guo forcing (§7).
3. **The force prefactor** $(1 - 1/(2\tau))$ in (1.2) is Guo's $(1 - \omega/2)$, with $\omega = 1/\tau$.

The variable change does not alter the equilibrium: $f_i^{eq}$ is computed
from $\rho$ and $\mathbf u$, which are known from $\bar f_i$ and
$\mathbf F$. The populations that LattiFlow stores and returns
(`populations()`) are these $\bar f_i$, the "textbook" populations of
Krüger et al. (2017).

---

## 2. Velocity sets: D2Q9, D3Q19, D3Q27

```{image} pictures/velocity_sets.png
:alt: The five velocity sets drawn as arrows from a cell to its neighbours, with their weights
:width: 100%
:target: _images/velocity_sets.png
```

*The sets of LattiFlow. An arrow is one velocity: in one time step its population moves to that neighbour.
Click the picture to enlarge it.*

### 2.1 What a velocity set must satisfy

A set "D*d*Q*q*" has $q$ velocities in $d$ dimensions. For the Navier–Stokes
equations, the weighted sums of products of velocity components (the
lattice moments of the weights) must equal those of the Gaussian up to
order five:

$$
\sum_i w_i = 1, \qquad
\sum_i w_i c_{i\alpha} c_{i\beta} = c_s^2\,\delta_{\alpha\beta},
$$

$$
\sum_i w_i c_{i\alpha} c_{i\beta} c_{i\gamma} c_{i\delta}
= c_s^4\,(\delta_{\alpha\beta}\delta_{\gamma\delta} + \delta_{\alpha\gamma}\delta_{\beta\delta} + \delta_{\alpha\delta}\delta_{\beta\gamma}),
$$

$$
\sum_i w_i c_{i\alpha} = \sum_i w_i c_{i\alpha} c_{i\beta} c_{i\gamma} =
\sum_i w_i c_{i\alpha} c_{i\beta} c_{i\gamma} c_{i\delta} c_{i\epsilon} = 0 .
\tag{2.1}
$$

Why each one matters:

- **Orders 0 and 1** make the equilibrium carry the right density and no
  spurious momentum.
- **Order 2** fixes the pressure, $p = c_s^2\rho$: the second moment of
  $f^{eq}$ is $\rho c_s^2 \mathbf I + \rho\mathbf u\mathbf u$ (§3).
- **Order 4** makes the viscous stress isotropic. In §5 the stress comes
  from the third moment of $f^{eq}$, which contains $\sum_i w_i c^4$ terms.
  A set that fails it, such as a square lattice with axis velocities only,
  gives a viscosity that depends on the flow direction.
- **Odd orders** vanish by symmetry: for every $\mathbf c_i$ the set
  contains $-\mathbf c_i$ with the same weight.

Order 6 is not needed for the second-order equilibrium. No standard set
satisfies it, and that is fine (see the table in §2.4).

### 2.2 Deriving the weights

The conditions (2.1) determine the weights. For **D3Q19** (rest, 6 face
neighbours at distance 1 with weight $w_1$, 12 edge neighbours at distance
$\sqrt2$ with weight $w_2$), count which velocities have a non-zero
$x$-component:

| Condition | Contributions | Equation |
|---|---|---|
| $\sum w c_x^2 = c_s^2$ | 2 faces, 8 edges | $2w_1 + 8w_2 = c_s^2$ |
| $\sum w c_x^4 = 3c_s^4$ | the same 10 velocities ($c_x^4 = c_x^2$) | $2w_1 + 8w_2 = 3c_s^4$ |
| $\sum w c_x^2 c_y^2 = c_s^4$ | 4 edges in the $xy$ plane | $4 w_2 = c_s^4$ |
| $\sum w = 1$ | all | $w_0 + 6w_1 + 12 w_2 = 1$ |

The first two rows give $c_s^2 = 3c_s^4$, so $c_s^2 = 1/3$. This is not a
choice: it is forced by integer velocities. Then $w_2 = 1/36$,
$w_1 = 1/18$, $w_0 = 1/3$. The same counting for **D2Q9** gives
$4w_2 = 1/9$, $2w_1 + 4w_2 = 1/3$: $w_2 = 1/36$, $w_1 = 1/9$, $w_0 = 4/9$.

D2Q9 and **D3Q27** are tensor products of the one-dimensional set D1Q3
(velocities $-1, 0, 1$, weights $1/6, 2/3, 1/6$): every weight is a product
of 1D weights, for example $w = (2/3)^3 = 8/27$ for the rest velocity of
D3Q27 and $(1/6)^3 = 1/216$ for a corner.

| Set | Velocities | Weights (rest, faces, edges, corners) | $c_s^2$ | Use in LattiFlow |
|---|---|---|---|---|
| D2Q9 | rest, 4 axis, 4 diagonal | 4/9, 1/9, 1/36 | 1/3 | 2D flow |
| D3Q19 | rest, 6 faces, 12 edges | 1/3, 1/18, 1/36 | 1/3 | 3D flow (default) |
| D3Q27 | rest, 6 faces, 12 edges, 8 corners | 8/27, 2/27, 1/54, 1/216 | 1/3 | 3D flow, better isotropy |

(The scalar sets D2Q5 and D3Q7 are for advection–diffusion; see methods §7.)

### 2.3 LattiFlow's tables

`include/lattiflow/detail/cell/stencils.hpp` defines one `struct` per set with
`static constexpr` functions `w(i)`, `cx(i)`, `cy(i)`, `cz(i)` and `opp(i)`
(the index of $-\mathbf c_i$, used by bounce-back). The 3D sets share one
order, rest, faces, edges, corners, so D3Q7 and D3Q19 are prefixes of D3Q27.
The D2Q9 order is

| i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| $\mathbf c_i$ | (0,0) | (1,0) | (0,1) | (-1,0) | (0,-1) | (1,1) | (-1,1) | (-1,-1) | (1,-1) |
| $w_i$ | 4/9 | 1/9 | 1/9 | 1/9 | 1/9 | 1/36 | 1/36 | 1/36 | 1/36 |

A `static_assert` in `stencils.hpp` checks at compile time that the weights
sum to 1, the first moments vanish, the second moments are $c_s^2\delta$ and
`opp` is right. The tables are compile-time constants: on the GPU the
compiler folds them into the unrolled loops, so they cost no memory reads.

### 2.4 Check: the moment identities

[`check_lattice.py`](lbm/check_lattice.py) evaluates (2.1) component by
component, and order 6 for comparison. It then reads LattiFlow's own tables
back through the Python module: after `set_uniform(1, 0)` every population
equals $w_i$ (because $f_i^{eq}(1, \mathbf 0) = w_i$), and the equilibria at
$\mathbf u = \pm\varepsilon\mathbf e_\alpha$ differ by exactly
$6 w_i \varepsilon c_{i\alpha}$. Output:

```
Moment identities  max |sum_i w_i c...c - isotropic tensor|
set       order 0    order 1    order 2    order 3    order 4    order 5    order 6
D2Q9      0.0e+00    0.0e+00    5.6e-17    0.0e+00    5.6e-17    0.0e+00    2.2e-01
        order 6 fails for: xxxxxx, yyyyyy
D3Q19     0.0e+00    0.0e+00    1.1e-16    0.0e+00    1.1e-16    0.0e+00    2.2e-01
        order 6 fails for: xxxxxx, xxyyzz, yyyyyy, zzzzzz
D3Q27     1.1e-16    0.0e+00    1.7e-16    0.0e+00    1.7e-16    0.0e+00    2.2e-01
        order 6 fails for: xxxxxx, yyyyyy, zzzzzz

LattiFlow's tables (read back through the Python module, CPU)
D2Q9   Q =  9   max |w_code - w| = 0.0e+00   max |c_code - c| = 0.0e+00
D3Q19  Q = 19   max |w_code - w| = 0.0e+00   max |c_code - c| = 0.0e+00
D3Q27  Q = 27   max |w_code - w| = 0.0e+00   max |c_code - c| = 0.0e+00
code tables = guide tables, same order
```

All three sets satisfy (2.1) to round-off; LattiFlow's tables are the
guide's, in the same order. At order six all three fail: $c_x^6 = c_x^2$ on
any lattice with speeds 0 and ±1, so $\sum w c_x^6 = 1/3 \ne 15 c_s^6 = 5/9$.
D3Q19 fails one more family than D3Q27: it has no corners, so
$\sum_i w_i c_x^2 c_y^2 c_z^2 = 0$ instead of $c_s^6 = 1/27$.

### 2.5 Why D3Q19 is the default

Both 3D sets satisfy everything the Navier–Stokes limit of §5 needs. D3Q19
stores 19 instead of 27 populations: 30 % less memory and 30 % less memory
traffic per cell update. The kernel is memory-bound (§8.1), so D3Q19 is
about 1.4 times faster for the same grid (measured: 1269 vs 897 MLUPS at
128³ in single precision). That is why the Python `Solver` uses
D3Q19 for 3D shapes unless you pass `lattice="D3Q27"`. (The C++ `Config`
does the same: `Lattice::Auto` is D2Q9 for `nz = 1` and D3Q19 otherwise; set
`cfg.lattice` for D3Q27.)

D3Q27 has more of the higher-order moments right (the $c_x^2c_y^2c_z^2$
family above). That matters for under-resolved turbulence and for some
high-Reynolds-number flows: White & Chong (2011) found that D3Q19 (and
D3Q15) break rotational invariance in a pipe flow where D3Q27 does not, and
Kang & Hassan (2013) compared the sets for wall-bounded turbulence. Use
D3Q27 when the flow is turbulent and marginally resolved, or when a result
must not depend on the orientation of the grid; otherwise D3Q19.

---

## 3. The equilibrium and the moments

```{image} pictures/cell_moments.png
:alt: Four steps at one cell: nine numbers, one for each direction; their two sums, density and velocity; the equilibrium for this density and velocity; and the collision, which moves every number towards its equilibrium
:width: 100%
:target: _images/cell_moments.png
```

*An example in 2D (D2Q9) without a force: ρ = 1, u = (0.1, 0). The area of a disc is its number.
In 3D a cell has 19 or 27 numbers. Click the picture to enlarge it.*

### 3.1 The equilibrium as a truncated Hermite series

The Maxwellian can be written as the Gaussian weight times a series of
Hermite polynomials in $\boldsymbol\xi$, whose coefficients are the moments
of $f^M$ (Shan, Yuan & Chen 2006). With $\theta = c_s^2$ and the first
Hermite polynomials $\mathcal H^{(0)} = 1$, $\mathcal H^{(1)} = \boldsymbol\xi$,
$\mathcal H^{(2)} = \boldsymbol\xi\boldsymbol\xi - c_s^2\mathbf I$:

$$
f^{M}(\boldsymbol\xi) = \omega(\boldsymbol\xi)\left[\rho
+ \frac{\rho\mathbf u\cdot\mathcal H^{(1)}}{c_s^2}
+ \frac{\rho\mathbf u\mathbf u : \mathcal H^{(2)}}{2 c_s^4} + \dots\right],
\qquad \omega = \frac{e^{-|\boldsymbol\xi|^2/2c_s^2}}{(2\pi c_s^2)^{D/2}} .
$$

Keep the terms up to second order (the ones the quadrature of §1.3 can
represent exactly) and evaluate at the lattice velocities with the weights
in place of ω. With $\mathbf u\mathbf u : (\mathbf c\mathbf c - c_s^2\mathbf I)
= (\mathbf c\cdot\mathbf u)^2 - c_s^2 |\mathbf u|^2$:

$$
\boxed{\;
f_i^{eq} = w_i\,\rho\left[1 + \frac{\mathbf c_i\cdot\mathbf u}{c_s^2}
+ \frac{(\mathbf c_i\cdot\mathbf u)^2}{2c_s^4} - \frac{|\mathbf u|^2}{2c_s^2}\right]
= w_i\,\rho\left[1 + 3\,\mathbf c_i\cdot\mathbf u
+ \tfrac92(\mathbf c_i\cdot\mathbf u)^2 - \tfrac32|\mathbf u|^2\right] \;}
\tag{3.1}
$$

The same formula comes from a Taylor expansion of the Maxwellian in
$\mathbf u$ to second order, which is the usual textbook route (Qian,
d'Humières & Lallemand 1992). The Hermite view tells you what is lost: every
moment of order three and higher.

**Code:** `feq(i, rho, ux, uy, uz, inv_eps)` in
`include/lattiflow/detail/cell/equilibrium.hpp`. Every constant is cast to the
storage type `Real` (§8). The extra argument `inv_eps` divides the two
quadratic terms by the porosity in a porous zone (methods §9); it is 1
everywhere else.

### 3.2 The moments of the equilibrium

Using (2.1), the moments of (3.1) are, *exactly*:

$$
\sum_i f_i^{eq} = \rho, \qquad
\sum_i \mathbf c_i f_i^{eq} = \rho\mathbf u, \qquad
\sum_i \mathbf c_i \mathbf c_i f_i^{eq} = \rho c_s^2\mathbf I + \rho\mathbf u\mathbf u .
\tag{3.2}
$$

The second moment is the momentum flux of the Euler equations with
pressure $p = c_s^2\rho$. The third moment is

$$
\sum_i c_{i\alpha} c_{i\beta} c_{i\gamma} f_i^{eq}
= \rho c_s^2\,(u_\alpha\delta_{\beta\gamma} + u_\beta\delta_{\alpha\gamma} + u_\gamma\delta_{\alpha\beta})
\quad \text{(lattice)},
$$

while the Maxwellian has an extra $+\rho u_\alpha u_\beta u_\gamma$. This
missing cubic term is the source of the $O(\mathrm{Ma}^3)$ error in the
viscous stress (§5.4).

### 3.3 Moments of the populations

LattiFlow computes, per cell (`density_momentum()` and `velocity()` in
`include/lattiflow/detail/cell/moments.hpp`):

$$
\rho = \sum_i f_i, \qquad \mathbf j = \sum_i \mathbf c_i f_i, \qquad
\mathbf u = \frac{\mathbf j + \mathbf F/2}{\rho} .
\tag{3.3}
$$

The half force is fact 2 of §1.4; without a force $\mathbf u = \mathbf j/\rho$.
In a porous cell `porous_flow()` in `forcing.hpp` replaces `velocity()`
(methods §9).

### 3.4 Check

[`check_formulas.py`](lbm/check_formulas.py) sets random fields
$\rho(\mathbf x)$, $\mathbf u(\mathbf x)$ with `set_fields()`, reads the
populations back and compares them with (3.1) computed in NumPy
([`lbm_numpy.py`](lbm/lbm_numpy.py)). It then checks (3.2) and prints how far
the third moment is from the Maxwellian's, relative to $\rho|\mathbf u|^3$:

```
D2Q9  grid (7, 5)
   1. populations() - feq(rho, u)                         2.8e-17  ok
   1. density() - rho                                     2.2e-16  ok
   1. velocity() - u                                      2.8e-17  ok
   2. sum f^eq - rho                                      2.2e-16  ok
   2. sum c f^eq - rho u                                  6.9e-17  ok
   2. sum c c f^eq - (rho cs^2 I + rho u u)               1.1e-16  ok
   2. third moment: max |sum ccc f^eq - Maxwellian| / max(rho |u|^3) = 0.96  (O(u^3), not round-off)
   3. sum F_i                                             3.0e-20  ok
   3. sum c F_i - F                                       2.7e-20  ok
   3. sum c c F_i - (u F + F u)                           2.7e-20  ok
   4. populations after  1 step(s) - NumPy                2.8e-16  ok
   4. populations after 20 step(s) - NumPy                3.3e-16  ok
   5. velocity() - (sum c f* - F/2)/rho                   3.5e-18  ok
   6. uniform force: velocity() after set_uniform - u0    6.9e-18  ok
   6. uniform force: u - (u0 + n F)                       7.3e-17  ok
D3Q19  grid (5, 4, 3)
   ... the same 15 lines, all ok, largest 4.4e-16; third-moment ratio 0.41
D3Q27  grid (5, 4, 3)
   ... the same 15 lines, all ok, largest 4.4e-16; third-moment ratio 0.82
all checks match to round-off
```

The equilibrium, the outputs `density()` and `velocity()`, and the moments
(3.2) agree to round-off. The third moment is off by a number of order
$\rho|\mathbf u|^3$, as the Hermite truncation predicts.

---

## 4. One time step as the code does it

```{image} pictures/time_step.png
:alt: One cell gathers its populations from its neighbours, computes density and velocity, collides, and writes the result to the second buffer
:width: 100%
:target: _images/time_step.png
```

*What this section explains, at one cell. In the sketch on the left the lower row are boundary cells.
Click the picture to enlarge it.*

### 4.1 Collide and stream

Read (1.2) as two operations. **Collide** at every cell (local):

$$
f_i^*(\mathbf x, t) = f_i(\mathbf x, t) - \omega\left(f_i - f_i^{eq}\right) + \Big(1 - \frac{\omega}{2}\Big) F_i,
\qquad \omega = \frac{1}{\tau},
\tag{4.1}
$$

and **stream** along every link (no arithmetic, only data movement):

$$
f_i(\mathbf x + \mathbf c_i, t + 1) = f_i^*(\mathbf x, t) .
\tag{4.2}
$$

$F_i$ is the Guo force term of §7 (zero without a force). The collision is
where all the physics is; streaming is pure memory traffic.

### 4.2 Pull streaming fused with the collision

There are two ways to write streaming. **Push**: each cell sends its
post-collision $f_i^*$ to the neighbour $\mathbf x + \mathbf c_i$.
**Pull**: each cell fetches what arrives from $\mathbf x - \mathbf c_i$:

$$
f_i(\mathbf x, t + 1) = f_i^*(\mathbf x - \mathbf c_i, t) .
$$

LattiFlow pulls, and does the collision in the same kernel right after.
For one cell, in this order (`flow_cell()` in
`include/lattiflow/detail/cell/flow_cell.hpp`):

1. **stream** (`stream()` in `streaming.hpp`): read $f_i^*$ of the previous
   step from the upstream neighbour $\mathbf x - \mathbf c_i$, for all $i$;
2. **boundaries** (`apply_boundaries()` in `boundary.hpp`): if that
   neighbour is a boundary cell, build $f_i$ from a boundary rule instead
   (for a wall, half-way bounce-back: $f_i(\mathbf x) = f^*_{\bar\imath}(\mathbf x)$,
   with $\bar\imath$ = `opp(i)`);
3. **moments** (`density_momentum()`, `velocity()` in `moments.hpp`): ρ and
   **u**, (3.3);
4. **collide** (`collide()` in `collision.hpp`): (4.1), written to the
   other buffer.

The kernel `StreamCollide` runs `flow_cell()` on every cell; the time loop
then swaps the two buffers `f_` and `f_next_` (`KokkosSolver::run_steps()`
in `solver_impl.hpp`). Each population is read once and written once per
step, the minimum for a two-buffer scheme.

Why pull and not push: the writes are the expensive part on a GPU. With pull
each thread writes only to its own cell, contiguously in memory, and the
scattered accesses are reads, which the GPU's read-only cache handles well
(`f_in` is declared `RandomAccess` for this). With push the scattered
accesses would be writes. Fusing streaming and collision halves the memory
traffic compared with two separate kernels.

Why two buffers: cell $\mathbf x$ reads $f^*$ from its neighbours while they
write their new $f^*$. With one buffer, a cell could read a value its
neighbour has already overwritten. In-place schemes exist (AA pattern,
Esoteric Twist) but are more complex; LattiFlow keeps the textbook form and
pays with twice the memory (§8).

### 4.3 What is stored, and what "time step n" means

The buffer holds the **post-collision** populations $f^*$ of the last step:
the values the next step pulls. Consequences:

- `populations()` returns $f^*$, not the pre-collision $f$.
- `set_fields(rho, u)` and `set_uniform()` set $f^* = f^{eq}(\rho, \mathbf u)$
  in both buffers (`fill_from_fields()`, `fill_uniform()` in `fields.hpp`),
  evaluated in double and rounded once to the storage type.
- `velocity()` and `density()` are computed from the stored $f^*$
  (`cell_moments()` in `fields.hpp`). The collision conserves mass and
  changes the momentum by exactly $\mathbf F$ (§7.3):
  $\sum_i\mathbf c_i f_i^* = \mathbf j + \mathbf F$. So
  $\rho\mathbf u = \sum_i \mathbf c_i f_i^* - \mathbf F/2$, the velocity that
  the last collision used.
- After `run(n)`, the fields are those of time $t = n$. Without a force the
  initial state is exactly the state at $t = 0$.

**Check** (`check_formulas.py`, parts 4 and 5): a random periodic field with
a body force goes through 1 and 20 LattiFlow steps and through `stream()` +
`collide()` of `lbm_numpy.py` (pull streaming written with `np.roll`, then
(4.1)); the populations agree to round-off. `velocity()` equals
$(\sum_i\mathbf c_i f_i^* - \mathbf F/2)/\rho$ to round-off.

### 4.4 Three versions of the kernel

| Variant | When | Extra work |
|---|---|---|
| `General = false` | fully periodic, no force | none (fastest) |
| `General = true` | boundary cells, porous zones, a force, or IBM bodies | reads cell ids, boundary rules, force |
| `Scalars = true` | scalars present | also updates every scalar at the same cell |

The choice is made per `run()` call. A force switches to the general kernel
even on a periodic grid. With `collision="bgk"` (the default) the kernel
calls `collide()` directly (tag `BgkOnly`); TRT, MRT and LES go through
`CollisionModel`, HRR has its own kernel (collision guide).

### 4.5 Memory layout

Populations are a Kokkos `View` `f(x, y, z, i)` of type `Real`. The layout
follows the backend: `LayoutLeft` on GPUs (x fastest: neighbouring threads
read neighbouring addresses, "structure of arrays") and `LayoutRight` on CPUs
(i fastest: one cell's $Q$ populations are contiguous for one thread). You
never see this: `populations()` always returns a C-ordered array of shape
`(*shape, Q)`.

---

## 5. Chapman–Enskog: where the Navier–Stokes equations come from

The Chapman–Enskog expansion finds the macroscopic equations that the
lattice Boltzmann equation solves when the flow varies slowly compared with
one cell and one time step. This is a light version for BGK without force;
Krüger et al. (2017, ch. 4) give the full derivation, with the force.

### 5.1 Taylor expansion of the time step

Write the LBE (1.2) with $\Delta t = 1$ as
$f_i(\mathbf x + \mathbf c_i, t + 1) - f_i(\mathbf x, t) = -\omega(f_i - f_i^{eq})$
and expand the left side in a Taylor series:

$$
\left(D_i + \tfrac12 D_i^2 + \dots\right) f_i = -\frac{1}{\tau}\left(f_i - f_i^{eq}\right),
\qquad D_i = \partial_t + \mathbf c_i\cdot\nabla .
$$

### 5.2 Multi-scale expansion

Gradients are small: introduce a small parameter ε (the Knudsen number:
cell size over flow length scale) and expand

$$
f_i = f_i^{(0)} + \varepsilon f_i^{(1)} + \varepsilon^2 f_i^{(2)} + \dots, \qquad
\nabla = \varepsilon\nabla_1, \qquad
\partial_t = \varepsilon\partial_{t_1} + \varepsilon^2\partial_{t_2} .
$$

$t_1$ is the fast (acoustic) time scale and $t_2$ the slow (viscous) one.
The conserved moments are carried by $f^{(0)}$ only:
$\sum_i f_i^{(k)} = 0$ and $\sum_i \mathbf c_i f_i^{(k)} = \mathbf 0$ for
$k \ge 1$. Collect powers of ε, with $D_{i1} = \partial_{t_1} + \mathbf c_i\cdot\nabla_1$:

$$
\begin{aligned}
\varepsilon^0:&\quad f_i^{(0)} = f_i^{eq}, \\
\varepsilon^1:&\quad D_{i1} f_i^{eq} = -\frac{1}{\tau} f_i^{(1)}, \\
\varepsilon^2:&\quad \partial_{t_2} f_i^{eq} + D_{i1} f_i^{(1)} + \tfrac12 D_{i1}^2 f_i^{eq} = -\frac{1}{\tau} f_i^{(2)} .
\end{aligned}
$$

Use the ε¹ equation to replace $D_{i1} f^{eq}$ in the last term,
$\tfrac12 D_{i1}^2 f_i^{eq} = -\frac{1}{2\tau} D_{i1} f_i^{(1)}$:

$$
\varepsilon^2:\quad \partial_{t_2} f_i^{eq} + \Big(1 - \frac{1}{2\tau}\Big) D_{i1} f_i^{(1)} = -\frac{1}{\tau} f_i^{(2)} .
$$

**This is where the ½ comes from.** The factor $(1 - 1/(2\tau))$ is the
second-order term $\tfrac12 D_i^2$ of the Taylor series, the numerical
diffusion of the discrete time step, partly cancelling the physical
diffusion of the collision. §1.4 found the same ½ from the trapezoidal rule.

### 5.3 Moments of each order

Take the zeroth and first moments of the ε¹ equation, with (3.2):

$$
\partial_{t_1}\rho + \nabla_1\cdot(\rho\mathbf u) = 0, \qquad
\partial_{t_1}(\rho\mathbf u) + \nabla_1\cdot\left(\rho c_s^2\mathbf I + \rho\mathbf u\mathbf u\right) = 0 .
$$

These are the **Euler equations** with the pressure $p = c_s^2\rho$: an
isothermal ideal gas whose sound speed is $c_s = 1/\sqrt3$ (§9.3 measures it).

The same moments of the ε² equation give $\partial_{t_2}\rho = 0$ and

$$
\partial_{t_2}(\rho\mathbf u) + \nabla_1\cdot\Big[\Big(1 - \frac{1}{2\tau}\Big)\boldsymbol\Pi^{(1)}\Big] = 0,
\qquad \boldsymbol\Pi^{(1)} = \sum_i \mathbf c_i\mathbf c_i f_i^{(1)} .
$$

$\boldsymbol\Pi^{(1)}$ is the non-equilibrium momentum flux. From the ε¹
equation, $f_i^{(1)} = -\tau D_{i1} f_i^{eq}$, so

$$
\boldsymbol\Pi^{(1)} = -\tau\Big[\partial_{t_1}\boldsymbol\Pi^{(0)} + \nabla_1\cdot\mathbf Q^{(0)}\Big],
\qquad
\boldsymbol\Pi^{(0)} = \rho c_s^2\mathbf I + \rho\mathbf u\mathbf u, \quad
Q^{(0)}_{\alpha\beta\gamma} = \rho c_s^2(u_\alpha\delta_{\beta\gamma} + u_\beta\delta_{\alpha\gamma} + u_\gamma\delta_{\alpha\beta}) .
$$

Evaluate the bracket with the Euler equations for $\partial_{t_1}$:

- $\partial_{t_1}(\rho c_s^2\mathbf I) = -c_s^2\,\nabla\cdot(\rho\mathbf u)\,\mathbf I$,
  which cancels the $\delta_{\alpha\beta}$ part of $\nabla\cdot\mathbf Q^{(0)}$;
- $\partial_{t_1}(\rho u_\alpha u_\beta) = -c_s^2(u_\alpha\partial_\beta\rho + u_\beta\partial_\alpha\rho) + O(u^3)$;
- the rest of $\nabla\cdot\mathbf Q^{(0)}$ is $c_s^2[\partial_\beta(\rho u_\alpha) + \partial_\alpha(\rho u_\beta)]$.

The $\nabla\rho$ terms cancel and

$$
\boldsymbol\Pi^{(1)} = -\tau\rho c_s^2\left(\nabla\mathbf u + \nabla\mathbf u^T\right) + O(u^3) .
$$

### 5.4 The result

Add the ε¹ and ε² equations ($\partial_t = \varepsilon\partial_{t_1} + \varepsilon^2\partial_{t_2}$):

$$
\partial_t\rho + \nabla\cdot(\rho\mathbf u) = 0, \qquad
\partial_t(\rho\mathbf u) + \nabla\cdot(\rho\mathbf u\mathbf u) = -\nabla p
+ \nabla\cdot\left[\rho\nu\left(\nabla\mathbf u + \nabla\mathbf u^T\right)\right],
$$

$$
\boxed{\; p = c_s^2\rho, \qquad \nu = c_s^2\,\tau\Big(1 - \frac{1}{2\tau}\Big) = c_s^2\Big(\tau - \frac12\Big) = \frac{\tau - 1/2}{3} \;}
$$

`Solver.viscosity` returns this ν (`viscosity()` in `solver_impl.hpp`). What
the derivation also tells you:

- **τ > ½** is required: τ = ½ is zero viscosity, below it negative. The
  solver rejects τ ≤ ½.
- **Pressure.** There is no Poisson equation: $p = c_s^2\rho$ is an equation
  of state. The fluid is slightly compressible. A pressure difference
  $\Delta p$ shows up as a density difference $\Delta\rho = 3\Delta p$, of
  order $\rho\,\mathrm{Ma}^2$ for dynamic pressures.
- **Compressibility error, $O(\mathrm{Ma}^2)$.** The scheme solves the
  *compressible* isothermal equations. They approach the incompressible ones
  when the Mach number $\mathrm{Ma} = |\mathbf u|/c_s$ is small; the
  relative density variations, and the error against incompressible flow,
  are $O(\mathrm{Ma}^2)$.
- **Cubic error, $O(\mathrm{Ma}^3)$.** The missing $\rho uuu$ in the third
  moment (§3.2) adds a term $\nabla\cdot\nabla\cdot(\rho\mathbf u\mathbf u\mathbf u)$
  to the stress, which breaks Galilean invariance at finite Ma. It is
  negligible for $|\mathbf u| \lesssim 0.1$.
- **Bulk viscosity.** The stress has no $-\tfrac{2}{D}(\nabla\cdot\mathbf u)\mathbf I$
  part, so BGK has a bulk viscosity $\nu_b = 2\nu/D$ (Dellar 2001). It only
  damps sound waves and does not matter for nearly incompressible flow.
- **Isotropy.** The step $\nabla\cdot\mathbf Q^{(0)}$ used the fourth-order
  identity of (2.1); a set without it gives an anisotropic stress.

§9.1 measures ν from the decay of a Taylor–Green vortex for τ from 0.51 to
3: it matches $c_s^2(\tau - \tfrac12)$, not $c_s^2\tau$.

---

## 6. Units: lattice and physical

### 6.1 Three scales

LattiFlow works in lattice units: $\Delta x = \Delta t = 1$ and reference
density 1. To simulate a physical problem, choose three conversion factors:
the cell size $\Delta x$ (m), the time step $\Delta t$ (s) and the density
$\rho_0$ (kg/m³). Every other quantity follows from its dimensions:

| Quantity | Physical = lattice × | Example (§6.3) |
|---|---|---|
| length | $\Delta x$ | 1.5625·10⁻⁴ m |
| time | $\Delta t$ | 7.8125·10⁻⁴ s |
| velocity | $\Delta x/\Delta t$ | 0.2 m/s |
| kinematic viscosity | $\Delta x^2/\Delta t$ | 3.125·10⁻⁵ m²/s |
| force per volume | $\rho_0\Delta x/\Delta t^2$ | 2.56·10⁵ N/m³ |
| pressure difference | $\rho_0\Delta x^2/\Delta t^2$, with $p - p_0 = c_s^2(\rho - 1)$ | 40 Pa per lattice unit of $p$ |

### 6.2 Choosing Δx, Δt and τ

Dimensionless numbers must match: the Reynolds number
$\mathrm{Re} = UL/\nu$ is the same in both unit systems. The lattice adds two
limits of its own:

- **Mach number.** The lattice velocity $u_{lat} = U\Delta t/\Delta x$ must
  stay small compared with $c_s = 0.577$, because the compressibility error is
  $O(\mathrm{Ma}^2)$ (§5.4). Keep $u_{lat} \lesssim 0.1$ (Ma ≲ 0.17); 0.05
  or less for accurate results. The real fluid may be water at Ma = 10⁻⁵:
  the lattice Mach number is a numerical parameter, not the physical one.
- **Relaxation time.** $\tau = \tfrac12 + 3\nu_{lat}$ with
  $\nu_{lat} = \nu\Delta t/\Delta x^2$. BGK becomes unstable when τ gets
  close to ½ and the flow is under-resolved (the margin depends on the
  velocity and the grid; collision guide §7). Large τ (≳ 2) is stable but
  moves bounce-back walls (§9.2). A comfortable range is 0.51–1.5.

The recipe: pick the resolution (how many cells across the smallest feature
you must resolve) → $\Delta x$; pick $u_{lat}$ → $\Delta t = u_{lat}\Delta x/U$;
compute $\nu_{lat} = u_{lat}N/\mathrm{Re}$ and τ; if τ is too close to ½,
refine the grid or raise $u_{lat}$; if it is too large, lower $u_{lat}$.

### 6.3 Worked example

Water ($\nu = 10^{-6}$ m²/s, $\rho_0 = 1000$ kg/m³) in a 2D channel of height
$h$ = 1 cm, with centre-line velocity $U$ = 1 cm/s: Re = $Uh/\nu$ = 100. The
pressure gradient that drives it is $-dp/dx = 8\rho_0\nu U/h^2$ = 0.8 Pa/m.
[`units.py`](lbm/units.py) prints:

```
Step by step, H = 64 cells, u_lat = 0.05:
  dx     = h / H                 = 1.5625e-04 m
  dt     = u_lat dx / u_phys     = 7.8125e-04 s
  nu_lat = nu dt / dx^2          = 0.03200
  tau    = 1/2 + 3 nu_lat        = 0.59600
  Ma     = u_lat / cs            = 0.0866
  G_lat  = (dp/dx / rho) dt^2/dx = 3.1250e-06   (check: 8 nu_lat u_lat / H^2 = 3.1250e-06)
  steps  = t / dt                = 12800
  pressure: p_phys - p0 = rho cs^2 (rho_lat - 1) dx^2 / dt^2,  1 unit of rho_lat = 13.33 Pa
```

So: `Solver((nx, 66), tau=0.596)`, walls in the rows `y = 0` and `y = 65`,
`body_force = (3.125e-6, 0)`, and 12 800 steps for 10 s of physical time.
The pressure gradient enters as a body force (§7), the usual way to drive a
periodic channel.

### 6.4 Refining: acoustic or diffusive scaling

When you refine the grid for the same physical problem, you can keep the
Mach number or keep τ:

```
scaling       H   u_lat     Ma      tau     dt (s)    steps  cells*steps
acoustic     32  0.0500  0.087  0.54800  1.563e-03     6400     6.55e+06
diffusive    32  0.1000  0.173  0.59600  3.125e-03     3200     3.28e+06
acoustic     64  0.0500  0.087  0.59600  7.813e-04    12800     5.24e+07
diffusive    64  0.0500  0.087  0.59600  7.813e-04    12800     5.24e+07
acoustic    128  0.0500  0.087  0.69200  3.906e-04    25600     4.19e+08
diffusive   128  0.0250  0.043  0.59600  1.953e-04    51200     8.39e+08
acoustic    256  0.0500  0.087  0.88400  1.953e-04    51200     3.36e+09
diffusive   256  0.0125  0.022  0.59600  4.883e-05   204800     1.34e+10
```

- **Acoustic scaling** ($\Delta t \propto \Delta x$, Ma fixed): cheapest, but
  the $O(\mathrm{Ma}^2)$ compressibility error does not shrink, and τ − ½
  grows with $H$, so the error stops falling at some resolution (Figure 1b).
- **Diffusive scaling** ($\Delta t \propto \Delta x^2$, τ fixed): Ma falls
  like $1/H$, the compressibility error like $1/H^2$, and the scheme
  converges at second order (Figure 1b). The cost grows like $H^{D+2}$.

Practical rule: for a production run, fix Ma ≈ 0.05–0.1 (acoustic); for a
convergence study, use diffusive scaling, or check that the Ma error is
below the discretisation error.

---

## 7. Forces: the Guo scheme

### 7.1 The force term

A body force density $\mathbf F$ (gravity, a pressure gradient, buoyancy,
porous drag, the IBM force) acts on the populations through a term $S_i$ in
(1.1). In the continuous Boltzmann equation the force term is
$-\mathbf F\cdot\nabla_{\boldsymbol\xi} f/\rho$; its Hermite expansion, truncated at
second order like the equilibrium and evaluated on the lattice, is

$$
S_i = w_i\left[\frac{\mathbf c_i\cdot\mathbf F}{c_s^2}
+ \frac{(\mathbf c_i\cdot\mathbf u)(\mathbf c_i\cdot\mathbf F) - c_s^2\,\mathbf u\cdot\mathbf F}{c_s^4}\right]
= w_i\left[3\,\mathbf c_i\cdot\mathbf F + 9(\mathbf c_i\cdot\mathbf u)(\mathbf c_i\cdot\mathbf F) - 3\,\mathbf u\cdot\mathbf F\right],
\tag{7.1}
$$

with the moments, by (2.1),

$$
\sum_i S_i = 0, \qquad \sum_i \mathbf c_i S_i = \mathbf F, \qquad
\sum_i \mathbf c_i\mathbf c_i S_i = \mathbf u\mathbf F + \mathbf F\mathbf u .
\tag{7.2}
$$

No mass is created, momentum gains $\mathbf F$ per unit time, and the
momentum flux gains $\mathbf u\mathbf F + \mathbf F\mathbf u$, which is
exactly the rate of change of $\rho\mathbf u\mathbf u$ caused by the force.

### 7.2 Why the half step is needed

A naive scheme adds $S_i$ to the collision and computes $\mathbf u = \mathbf j/\rho$.
That is a first-order (Euler) time integration of the force. Two things go
wrong (Guo, Zheng & Shi 2002):

1. **The velocity lags by half a step.** During one step the force adds
   $\mathbf F$ to the momentum. The collision happens in the middle of that
   change, so the velocity it should see is the average, $\mathbf j + \mathbf F/2$.
2. **Spurious terms in the stress.** The Chapman–Enskog expansion with a
   force has an ε² term $(1 - \tfrac{1}{2\tau})\sum_i \mathbf c_i\mathbf c_i S_i$
   from the $\tfrac12 D_i^2$ term of §5.1, plus a contribution of
   $\mathbf F$ to $\boldsymbol\Pi^{(1)}$ through $\partial_{t_1}(\rho\mathbf u\mathbf u)$.
   They cancel only if the force term enters the collision with the factor
   $(1 - \tfrac{1}{2\tau})$ and $\mathbf u$ includes $\mathbf F/2$. Otherwise
   the momentum equation keeps extra terms built from
   $\nabla\cdot(\mathbf u\mathbf F + \mathbf F\mathbf u)$ and from the time
   derivative of $\mathbf F$, which matter when the force or the velocity
   varies in space or time. Guo, Zheng & Shi (2002) list them for the
   earlier forcing schemes.

Guo's scheme fixes both, and §1.4 shows that it is no ad-hoc fix: it is the
trapezoidal rule. With $\bar f_i = f_i - \tfrac12 R_i$, the force appears
as $(1 - \tfrac{1}{2\tau})S_i$ in the update, and the velocity of the new
variables is $\rho\mathbf u = \sum_i\mathbf c_i\bar f_i + \mathbf F/2$. The
result is second order in time and free of the spurious terms.

### 7.3 In the code

- `guo_force(i, ux, uy, uz, fx, fy, fz, inv_eps)` in
  `include/lattiflow/detail/cell/forcing.hpp` returns $F_i = S_i$ of (7.1).
- `collide()` in `collision.hpp` adds $(1 - \omega/2) F_i$.
- `velocity()` in `moments.hpp` adds $\mathbf F/2$, (3.3).
- `Forcing::at()` in `forcing.hpp` assembles $\mathbf F$ at each cell: the
  uniform `body_force`, the Boussinesq buoyancy of the scalars, the force per cell and the
  IBM force. The sponge force depends on $\mathbf u$ and is added separately.

```{image} pictures/force_path.png
:alt: Four boxes, a uniform body force, the buoyancy of each scalar, a force for each cell and immersed bodies, add up to the body force of a cell. A plain cell uses it as it is, a sponge layer and a porous zone add a drag that depends on the velocity. Half of the force goes into the velocity, the other half into the collision
:width: 100%
:target: _images/force_path.png
```

*The same as a picture: what adds up to the force of a cell, and where it enters the step. Click the picture
to enlarge it.*

The momentum balance of one collision, from (7.2) and (3.3):

$$
\sum_i \mathbf c_i f_i^* = \mathbf j - \omega\Big(\mathbf j - \mathbf j - \frac{\mathbf F}{2}\Big)
+ \Big(1 - \frac{\omega}{2}\Big)\mathbf F = \mathbf j + \mathbf F,
$$

independent of τ: each step adds exactly $\mathbf F$.

### 7.4 Checks

`check_formulas.py` checks the moments (7.2) of LattiFlow's $F_i$ formula
(part 3), the time step with a force against NumPy (part 4), and a uniform
force in a periodic box (part 6). In that box the velocity must grow
linearly. Starting from `set_uniform(1, u0)`, which stores
$f^* = f^{eq}(\mathbf u_0 + \mathbf F/2\rho)$ so that `velocity()` reads
$\mathbf u_0$ at once, the step-$n$ collision sees
$\mathbf j = \rho\mathbf u_0 + (n - \tfrac12)\mathbf F$, so `velocity()` after
$n$ steps is exactly

$$
\mathbf u(n) = \mathbf u_0 + n\,\frac{\mathbf F}{\rho},
$$

which LattiFlow reproduces to round-off. (Before December 2026 `set_uniform`
stored $f^{eq}(\mathbf u_0)$, which reads as $\mathbf u_0 - \mathbf F/2\rho$:
the run was then shifted by half a step, $\mathbf u(n) = \mathbf u_0 +
(n - \tfrac12)\mathbf F/\rho$.)

The Poiseuille channel of §9.2 checks the force in a steady flow with walls.

---

## 8. Precision and memory

### 8.1 Memory

LattiFlow keeps two copies of the populations (§4.2) and one byte per cell
for the cell type (`memory_bytes()` in `solver_impl.hpp`):

$$
\text{bytes} = 2 \times \text{cells} \times Q \times b + \text{cells},
\qquad b = 8 \text{ (double)}, \; 4 \text{ (single)},
$$

plus the scalars and the phase field if present. A grid that does not fit
is rejected with a clear error before allocation. The macroscopic fields
are not stored: `density()` and `velocity()` compute them on demand.
[`memory_precision.py`](lbm/memory_precision.py) part 1:

```
1. Memory (bytes): Solver.memory_bytes vs 2 * cells * Q * bytes + cells
   D2Q9   double memory_bytes =   296960  formula =   296960  ok   4096^2 needs  2.27 GiB
   D2Q9   single memory_bytes =   149504  formula =   149504  ok   4096^2 needs  1.14 GiB
   D3Q19  double memory_bytes =   156160  formula =   156160  ok   256^3 needs  4.77 GiB
   D3Q19  single memory_bytes =    78336  formula =    78336  ok   256^3 needs  2.39 GiB
   D3Q27  double memory_bytes =   221696  formula =   221696  ok   256^3 needs  6.77 GiB
   D3Q27  single memory_bytes =   111104  formula =   111104  ok   256^3 needs  3.39 GiB
```

Per cell update the kernel reads $Q$ and writes $Q$ values, $2Qb$ bytes
(304 B for D3Q19 in double), plus the cell id on the general path, and does
a few hundred floating-point operations. On most hardware it is
**memory-bound**: the speed in MLUPS (million lattice updates per second) is
at most the memory bandwidth divided by $2Qb$. The periodic-kernel
measurements in [`performance.csv`](performance.csv) (NVIDIA RTX 2000 Ada)
show both regimes:

| Case | MLUPS | Population traffic | Limited by |
|---|---|---|---|
| D2Q9 1024², single | 2789 | 2789·10⁶ × 72 B = 201 GB/s | memory |
| D2Q9 1024², double | 786 | 786·10⁶ × 144 B = 113 GB/s | FP64 arithmetic (this card has few FP64 units) |
| D3Q19 128³, single / double | 1269 / 389 | 193 / 118 GB/s | memory / FP64 |
| D3Q27 128³, single / double | 897 / 288 | 194 / 124 GB/s | memory / FP64 |

When memory-bound, the speed ratio is the traffic ratio: D3Q19 / D3Q27 =
1269 / 897 = 1.41 ≈ 27/19 in single precision. On GPUs with full FP64 rates
(data-centre cards) double precision should be memory-bound too, at half the
single-precision speed; we have not measured one.

### 8.2 Precision

`precision="double"` (default) or `"single"` sets the type `Real` of the
stored populations and of all kernel arithmetic (a build from source has single precision
only with `-DLATTIFLOW_SINGLE_PRECISION=ON`). LattiFlow stores the
textbook populations $f_i$, which are close to $w_i$ (0.005–0.44). The flow
lives in the small difference $f_i - w_i \approx w_i(\delta\rho + 3\,\mathbf c_i\cdot\mathbf u)$,
of order $10^{-2}$–$10^{-6}$ at low Mach number. A float keeps about 7
significant digits of $f_i$, so only 2–5 digits of the part that matters.

How the code limits the damage:

- every constant in the kernels is cast to `Real` (`Real(4.5)`, `Real(S::w(i))`),
  so single precision never falls back to slow FP64 units on the GPU;
- the initial populations are computed in double and rounded once
  (`fill_from_fields()`);
- outputs (`density()`, `velocity()`) and the total mass are summed in double
  from the stored values (`cell_moments()`, `sum_populations()` in `fields.hpp`).

Part 2 of `memory_precision.py` runs the Taylor–Green vortex of §9.1
(N = 64, τ = 0.8) at four velocities:

```
2. Taylor-Green, N = 64, tau = 0.8: relative L2 error of u after one e-folding time
          U     double     single
      1e-02   1.29e-03   1.29e-03
      1e-03   1.32e-03   1.42e-03
      1e-04   1.32e-03   2.56e-03
      1e-05   1.32e-03   6.49e-02
```

In double the error is the discretisation error, 1.3·10⁻³ at every U. In
single it is the same at U = 10⁻², 7 % larger at 10⁻³, twice as large at
10⁻⁴ and fifty times larger (6.5 %) at 10⁻⁵: rounding $f_i \approx w_i$ to
about 10⁻⁸ relative leaves fewer and fewer digits for a velocity signal of
size $w_i U$.

Use double for research; single for fast previews at $u \gtrsim 0.01$. Storing
$f_i - w_i$ instead ("shifted" populations) would fix single precision, at
the price of formulas that differ from the textbook; LattiFlow chose
readable formulas (methods §3, which also lists measured mass drifts).

---

## 9. Validation

### 9.1 Taylor–Green vortex: the viscosity, and second-order convergence

The 2D Taylor–Green vortex (Taylor & Green 1937) on a periodic $N \times N$
grid with $k = 2\pi/N$,

$$
u_x = -U\cos kx\,\sin ky\;e^{-2\nu k^2 t}, \qquad
u_y = U\sin kx\,\cos ky\;e^{-2\nu k^2 t}, \qquad
p = p_0 - \frac{\rho_0 U^2}{4}(\cos 2kx + \cos 2ky)\,e^{-4\nu k^2 t},
$$

is an exact solution of the incompressible Navier–Stokes equations. The
amplitude decays at the rate $2\nu k^2$, so the decay measures ν directly.
[`taylor_green.py`](lbm/taylor_green.py) initialises
$\rho = 1 + (p - p_0)/c_s^2$ and $\mathbf u$ with `set_fields()`, samples the
amplitude 20 times over one e-folding time $1/(2\nu k^2)$ and fits
$\log A(t)$ with a straight line.

**(a) The viscosity.** N = 64, U = 0.01:

```
Part A: measured viscosity, N = 64, U = 0.01
lattice   tau   steps    nu_meas  cs2(tau-1/2)   rel.err  cs2 tau
D2Q9     0.51   15563   0.003333      0.003333  -2.9e-05   0.1700
D2Q9     0.55    3113   0.016666      0.016667  -2.1e-05   0.1833
D2Q9     0.60    1556   0.033333      0.033333   3.1e-06   0.2000
D2Q9     0.70     778   0.066673      0.066667   1.0e-04   0.2333
D2Q9     0.80     519   0.100026      0.100000   2.6e-04   0.2667
D2Q9     1.00     311   0.166796      0.166667   7.7e-04   0.3333
D2Q9     1.50     156   0.334398      0.333333   3.2e-03   0.5000
D2Q9     2.00     104   0.503567      0.500000   7.1e-03   0.6667
D2Q9     3.00      62   0.846458      0.833333   1.6e-02   1.0000
D3Q19    0.80     519   0.100026      0.100000   2.6e-04   0.2667
D3Q27    0.80     519   0.100026      0.100000   2.6e-04   0.2667
```

The measured viscosity follows $c_s^2(\tau - \tfrac12)$, not $c_s^2\tau$:
the ½ of §1.4 and §5 is real. The three lattices give the same number
(the flow is 2D, so the extra 3D velocities carry nothing). The small
remaining difference is a higher-order (in $k$) correction to the decay
rate: it is below 10⁻⁴ for τ ≤ 0.7, grows roughly like $\nu^2$ for large
τ (1.6 % at τ = 3), and falls like $1/N^2$ (part b). We did not derive its
coefficient.

**(b) Convergence.** The relative $L_2$ error of $\mathbf u$ after one
e-folding time, against the exact solution, for N = 16 to 256:

```
Part B: relative L2 error of u after one e-folding time
scaling      N     tau        U      Ma   steps     error  order
diffusive   16  0.8000  0.04000  0.0693      32  2.08e-02       
diffusive   32  0.8000  0.02000  0.0346     130  5.17e-03   2.01
diffusive   64  0.8000  0.01000  0.0173     519  1.29e-03   2.00
diffusive  128  0.8000  0.00500  0.0087    2075  3.22e-04   2.00
diffusive  256  0.8000  0.00250  0.0043    8300  8.08e-05   1.99
acoustic    16  0.7400  0.10000  0.1732      41  2.00e-02       
acoustic    32  0.9800  0.10000  0.1732      81  1.69e-03   3.56
acoustic    64  1.4600  0.10000  0.1732     162  4.97e-03  -1.55
acoustic   128  2.4200  0.10000  0.1732     324  6.14e-03  -0.31
acoustic   256  4.3400  0.10000  0.1732     648  6.44e-03  -0.07
```

With diffusive scaling (τ fixed, $U \propto 1/N$) the error falls by 4 for
each doubling of N: order 2.00, from 2·10⁻² at N = 16 to 8·10⁻⁵ at N = 256.
With acoustic scaling (U = 0.1 and Re = 20 fixed, so τ grows with N) it
falls once, then rises and levels off near 6·10⁻³: refining at fixed Ma and
Re keeps Ma and $\nu k / c_s$ fixed, so the $O(\mathrm{Ma}^2)$
compressibility error and the τ-dependent error of part (a) do not shrink.
The dip at N = 32 is a cancellation between error terms of opposite sign,
not a better scheme.

![Taylor-Green](lbm/taylor_green.png)

*Figure 1. (a) Viscosity measured from the decay rate (symbols) against
$c_s^2(\tau - \tfrac12)$ (solid) and $c_s^2\tau$ (dashed). (b) Relative $L_2$
error of the velocity after one e-folding time; diffusive scaling (circles)
converges at second order, acoustic scaling at fixed Ma and Re (squares)
levels off.*

### 9.2 Poiseuille flow with Guo forcing and bounce-back walls

A channel of $H$ fluid cells between two rows of wall cells, periodic in
$x$, driven by a body force $G$. With half-way bounce-back the walls sit
half-way between the last fluid cell and the wall cell, at $y = \tfrac12$
and $y = H + \tfrac12$ in cell coordinates. The exact profile is

$$
u(y) = \frac{G}{2\nu}\Big(y - \tfrac12\Big)\Big(H + \tfrac12 - y\Big), \qquad
u_{max} = \frac{GH^2}{8\nu} .
$$

The parabola is a quadratic polynomial, and the LBM with a second-order
equilibrium and Guo forcing reproduces quadratic profiles exactly in the
bulk. The only error is at the walls: for BGK, half-way bounce-back puts the
wall exactly half-way only for one τ. The steady lattice solution is the
exact parabola plus a uniform slip (He et al. 1997; Ginzburg, Verhaeghe &
d'Humières 2008),

$$
\frac{u_s}{u_{max}} = \frac{16\Lambda - 3}{3H^2}, \qquad \Lambda = \Big(\tau - \tfrac12\Big)^2 .
$$

So the answer to "exact or second order?" is: **exact to round-off at
τ = ½ + √3/4 ≈ 0.933 (Λ = 3/16), second order in $1/H$ for every other τ**,
with an error that grows like τ² for large τ. TRT with Λ = 3/16 makes the
channel exact for every τ (collision guide §2.4, §3).
[`poiseuille.py`](lbm/poiseuille.py) (D2Q9, grid 2 × (H + 2), u_max = 0.01,
started from the exact profile and run for 4 H²/ν steps, then H²/ν more):

```
    tau    H    steps      error    formula  last change
 0.6000    8     7681  1.479e-02  1.479e-02      1.1e-13
 0.6000   16    30721  3.698e-03  3.698e-03      2.4e-14
 0.6000   32   122881  9.245e-04  9.245e-04      9.6e-13
 0.6000   64   491521  2.311e-04  2.311e-04      4.5e-12
 0.8000    8     2560  8.125e-03  8.125e-03      2.3e-14
 0.8000   16    10240  2.031e-03  2.031e-03      1.4e-15
 0.8000   32    40960  5.078e-04  5.078e-04      7.6e-13
 0.8000   64   163840  1.270e-04  1.270e-04      3.5e-12
 0.9330    8     1774  5.534e-14  2.313e-18      0.0e+00
 0.9330   16     7095  4.823e-14  5.782e-19      1.4e-15
 0.9330   32    28378  5.641e-13  1.446e-19      1.9e-15
 0.9330   64   113512  4.112e-12  3.614e-20      1.5e-12
 1.0000    8     1536  5.208e-03  5.208e-03      0.0e+00
 1.0000   16     6144  1.302e-03  1.302e-03      0.0e+00
 1.0000   32    24576  3.255e-04  3.255e-04      1.8e-14
 1.0000   64    98304  8.138e-05  8.138e-05      1.1e-12
 1.5000    8      768  6.771e-02  6.771e-02      0.0e+00
 1.5000   16     3072  1.693e-02  1.693e-02      0.0e+00
 1.5000   32    12288  4.232e-03  4.232e-03      5.0e-14
 1.5000   64    49152  1.058e-03  1.058e-03      3.1e-13
```

"error" is $\max|u - u_{exact}|/u_{max}$ after the run; "formula" is
$(16\Lambda - 3)/(3H^2)$; "last change" is the largest change of $u/u_{max}$
over the last $H^2/\nu$ steps (the run is converged). The measured error
equals the formula to all printed digits, falls by exactly 4 per doubling
of H, and is at round-off (10⁻¹⁴–10⁻¹², growing with the number of steps)
at τ = ½ + √3/4. Note that τ = 1, often taken as the "safe" choice, is not
the exact one.

![Poiseuille](lbm/poiseuille.png)

*Figure 2. Poiseuille channel, BGK with Guo forcing and half-way
bounce-back. Symbols: LattiFlow; lines: the slip formula. At
τ = ½ + √3/4 the error is at round-off (plotted at its value, or at 10⁻¹⁶
if smaller).*

### 9.3 Speed of sound

A small Gaussian density bump in a fluid at rest splits into two pulses
that travel at $\pm c_s$. [`sound_speed.py`](lbm/sound_speed.py) places a
bump of amplitude 10⁻³ and width 4 cells on a periodic line of 600 cells
(τ = 0.6), tracks the centroid of the right-going pulse from t = 60 to
t = 240 and fits a straight line:

```
exact cs = 1/sqrt(3) = 0.577350
D2Q9   measured c = 0.577439   c / cs - 1 = +1.5e-04
D3Q19  measured c = 0.577439   c / cs - 1 = +1.5e-04
D3Q27  measured c = 0.577439   c / cs - 1 = +1.5e-04
```

The pulse moves at $c_s = 1/\sqrt3$ to 1.5·10⁻⁴, the same on all three
lattices: along $x$ they have the same moments up to the order the sound
wave sees. The residual comes from the pulse's finite width (the lattice
sound speed has a small $k$-dependence) and from the centroid fit. The pulse
height falls as it spreads and is damped by the bulk viscosity.

![Sound](lbm/sound_speed.png)

*Figure 3. D2Q9 density pulse at t = 0, 60, 140, 240; dotted lines are
$x_0 \pm c_s t$.*

---

## 10. Usage: Python and C++

### 10.1 Python

```python
import numpy as np
import lattiflow as lf

# 2D, D2Q9 (the default for 2D shapes), tau sets the viscosity
sim = lf.Solver((64, 64), tau=0.8)                 # device="auto", precision="double"
print(sim.lattice, sim.device, sim.viscosity)      # D2Q9 gpu 0.1 (= (tau - 1/2)/3)

# initial state: equilibrium of given fields (stored as post-collision f*)
N, U, k = 64, 0.01, 2 * np.pi / 64
X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
u = np.stack([-U * np.cos(k * X) * np.sin(k * Y), U * np.sin(k * X) * np.cos(k * Y)])
rho = 1 - 0.75 * U**2 * (np.cos(2 * k * X) + np.cos(2 * k * Y))
sim.set_fields(rho, u)                               # rho: shape, u: (dim, *shape)

sim.run(1000)                                        # 1000 time steps
u = sim.velocity()                                   # (2, 64, 64), includes F/2
rho = sim.density()                                  # (64, 64)
p = sim.pressure()                                   # rho / 3 (single phase)
f = sim.populations()                                # (64, 64, 9), post-collision f*

# 3D: D3Q19 by default, or choose the set
sim3 = lf.Solver((128, 64, 64), lattice="D3Q27", tau=0.6)
sim3.body_force = (1e-6, 0.0, 0.0)                   # Guo forcing
print(sim3.memory_bytes / 2**30, "GiB")
```

For complete, short programs see [`taylor_green.py`](lbm/taylor_green.py)
(a periodic flow) and [`poiseuille.py`](lbm/poiseuille.py) (walls and a body
force, the channel of §9.2).

### 10.2 C++

[`lbm_example.cpp`](lbm/lbm_example.cpp) measures the viscosity from the
Taylor–Green decay, from C++:

```cpp
lattiflow::ScopeGuard kokkos(argc, argv);   // start Kokkos first (stops at exit)
lattiflow::Config cfg;            // nz = 1: lattice D2Q9; double precision by default
cfg.nx = N;
cfg.ny = N;
cfg.tau = tau;
auto sim = lattiflow::make_solver(cfg);
sim->set_fields(rho, u);          // std::vector<double>, C order; u is (dim, nx, ny)
sim->run(t_end);
const std::vector<double> v = sim->velocity();   // (dim, nx, ny), C order
```

Build and run it against the build of `scripts/build.sh` (your own program
needs only the header `lattiflow/lattiflow.hpp` and the `lattiflow::lattiflow`
CMake target):

```bash
bash docs/lbm/build_cpp.sh build/release
./build/release/lbm_example
```

Output:

```
tau = 0.6  steps =  1556  nu measured = 0.033385  cs^2 (tau - 1/2) = 0.033333  cs^2 tau = 0.2000
tau = 0.8  steps =   519  nu measured = 0.100129  cs^2 (tau - 1/2) = 0.100000  cs^2 tau = 0.2667
tau = 1.0  steps =   311  nu measured = 0.166795  cs^2 (tau - 1/2) = 0.166667  cs^2 tau = 0.3333
```

---

## 11. Pitfalls and debugging

- **τ − ½, not τ.** The viscosity is $(\tau - \tfrac12)/3$. Forgetting the ½
  gives a viscosity off by $\tfrac{1}{6}$, a large error at small τ (Figure
  1a, dashed line). Use `sim.viscosity` rather than your own formula.
- **The lattice velocity is too large.** Results drift from the reference
  as $\mathrm{Ma}^2$; above $|\mathbf u| \approx 0.3$ BGK usually blows up.
  Check `np.abs(sim.velocity()).max()` during the run; keep it ≲ 0.1.
- **τ close to ½ blows up.** BGK with τ = 0.51 runs a smooth vortex fine
  (§9.1) but not an under-resolved shear layer. Refine, lower $u_{lat}$, or
  add LES (collision guide §5).
- **Results change with τ at a fixed grid, near walls.** That is the
  τ-dependent wall position of bounce-back (§9.2). Use TRT with Λ = 3/16.
- **Velocity with a force.** All velocities LattiFlow reports include
  $\mathbf F/2$ (§7). If you compute ρ**u** yourself from `populations()`,
  subtract $\mathbf F/2$ from $\sum_i\mathbf c_i f_i^*$ (the stored
  populations are post-collision, §4.3), or you are off by $\mathbf F/2$.
- **Initial state with a force.** `set_uniform` and `set_fields(rho, u)` store
  $f^{eq}(\rho,\mathbf u + \mathbf F/2\rho)$ in fluid cells (walls, porous
  zones and Brinkman-field cells: $f^{eq}(\rho,\mathbf u)$), so `velocity()`
  right after them returns $\mathbf u$ in fluid cells (§7.4). Set the force
  before them; a force set afterwards is not included.
- **Which force the outputs use.** `velocity()`, `density()`, probes and the
  derived fields subtract $\mathbf F/2$ with the force that belongs to the
  stored populations: that of the last step, or after `set_uniform`,
  `set_fields` or `set_populations` the force set at that call. Changing
  `body_force` between `run()` calls does not change what `velocity()`
  reports until the next step.
- **Initial state without the non-equilibrium part.** `set_fields` starts
  from $f = f^{eq}$, so the initial stress is zero instead of
  $\rho\nu(\nabla\mathbf u + \nabla\mathbf u^T)$. The flow adjusts within a
  few steps, with a small initial transient (Mei et al. 2006 discuss
  consistent initial conditions). Fit decay rates after the first sample,
  as `taylor_green.py` does.
- **Pressure is density.** `pressure()` returns $\rho/3$, the full
  thermodynamic pressure in lattice units. Physical pressure differences are
  $c_s^2(\rho - \rho_{ref})$ times $\rho_0\Delta x^2/\Delta t^2$ (§6.1).
- **Single precision at low Ma.** Errors grow as $U$ falls (§8.2). If a
  single-precision run looks noisy or loses mass, rerun in double.
- **Which lattice?** `Solver((nx, ny, nz))` is D3Q19. D3Q27 costs 1.4× the
  memory and time; use it for marginally resolved turbulence (§2.5).
- **Is the solver right?** Run `check_formulas.py`: every line must say `ok`.
  Then a Taylor–Green decay (§9.1, a 0.03 % check of ν in seconds) and a
  Poiseuille channel at τ = ½ + √3/4 (exact to round-off) test the bulk
  scheme, the force and the walls.
- **CPU vs GPU.** Both run the same kernel source; results agree to
  round-off in double precision (a 500-step Taylor–Green run with a force
  gave bit-identical velocities on our machine). Use `device="cpu"` to rule out a GPU issue.
- **C++: "call lattiflow::initialize() first".** Create a
  `lattiflow::ScopeGuard` at the top of `main` (§10.2) before any solver.
- **Hardware errors.** Random NaNs or crashes in code that worked before can
  be hardware (on the development machine, CPU parity errors); rerun once
  before debugging the code.

---

## 12. References

Bibliographic data were checked against Crossref / OpenAlex (DOI lookups)
unless marked "(from memory, unverified)". "Content" notes say what was
checked in the paper itself.

1. Bhatnagar, P. L., Gross, E. P. & Krook, M. (1954). A model for collision
   processes in gases. I. Small amplitude processes in charged and neutral
   one-component systems. *Phys. Rev.* **94**(3), 511–525.
   doi:10.1103/PhysRev.94.511
2. Chapman, S. & Cowling, T. G. (1970). *The Mathematical Theory of
   Non-Uniform Gases*, 3rd edn. Cambridge University Press. (from memory,
   unverified)
3. Chen, S. & Doolen, G. D. (1998). Lattice Boltzmann method for fluid flows.
   *Annu. Rev. Fluid Mech.* **30**, 329–364. doi:10.1146/annurev.fluid.30.1.329
4. Dellar, P. J. (2001). Bulk and shear viscosities in lattice Boltzmann
   equations. *Phys. Rev. E* **64**, 031203. doi:10.1103/PhysRevE.64.031203
   — content: the BGK bulk viscosity 2ν/D of §5.4 is from memory, not
   checked in the paper.
5. Ginzburg, I., Verhaeghe, F. & d'Humières, D. (2008). Two-relaxation-time
   lattice Boltzmann scheme: about parametrization, velocity, pressure and
   mixed boundary conditions. *Commun. Comput. Phys.* **3**(2), 427–478.
   doi:10.4208/cicp.2008.v3.p427
6. Guo, Z., Zheng, C. & Shi, B. (2002). Discrete lattice effects on the
   forcing term in the lattice Boltzmann method. *Phys. Rev. E* **65**,
   046308. doi:10.1103/PhysRevE.65.046308 — content: the form of $F_i$ and
   the half-force velocity match the code; the list of spurious terms in §7.2
   is a summary, not checked line by line.
7. He, X. & Luo, L.-S. (1997). Theory of the lattice Boltzmann method: from
   the Boltzmann equation to the lattice Boltzmann equation. *Phys. Rev. E*
   **56**, 6811–6817. doi:10.1103/PhysRevE.56.6811
8. He, X., Shan, X. & Doolen, G. D. (1998). Discrete Boltzmann equation model
   for nonideal gases. *Phys. Rev. E* **57**, R13–R16.
   doi:10.1103/PhysRevE.57.R13 — content: the variable change of §1.4 is
   attributed to this paper from memory; the algebra of §1.4 is derived here
   and confirmed by the checks.
9. He, X., Zou, Q., Luo, L.-S. & Dembo, M. (1997). Analytic solutions of
   simple flows and analysis of nonslip boundary conditions for the lattice
   Boltzmann BGK model. *J. Stat. Phys.* **87**(1–2), 115–136.
   doi:10.1007/BF02181482 — content: the slip formula of §9.2 was checked
   numerically, not in the paper.
10. Holdych, D. J., Noble, D. R., Georgiadis, J. G. & Buckius, R. O. (2004).
    Truncation error analysis of lattice Boltzmann methods. *J. Comput.
    Phys.* **193**, 595–619. doi:10.1016/j.jcp.2003.08.012
11. Kang, S. K. & Hassan, Y. A. (2013). The effect of lattice models within
    the lattice Boltzmann method in the simulation of wall-bounded turbulent
    flows. *J. Comput. Phys.* **232**, 100–117. doi:10.1016/j.jcp.2012.07.023
    — content: not read; cited for the comparison of D3Q19 and D3Q27.
12. Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. &
    Viggen, E. M. (2017). *The Lattice Boltzmann Method: Principles and
    Practice*. Springer. doi:10.1007/978-3-319-44649-3 — the textbook this
    guide follows for notation; chapter numbers are from memory.
13. Ladd, A. J. C. (1994). Numerical simulations of particulate suspensions
    via a discretized Boltzmann equation. Part 1. Theoretical foundation.
    *J. Fluid Mech.* **271**, 285–309. doi:10.1017/S0022112094001771 — the
    moving-wall bounce-back used by LattiFlow.
14. McNamara, G. R. & Zanetti, G. (1988). Use of the Boltzmann equation to
    simulate lattice-gas automata. *Phys. Rev. Lett.* **61**, 2332–2335.
    doi:10.1103/PhysRevLett.61.2332 — the first lattice Boltzmann model.
15. Mei, R., Luo, L.-S., Lallemand, P. & d'Humières, D. (2006). Consistent
    initial conditions for lattice Boltzmann simulations. *Comput. Fluids*
    **35**, 855–862. doi:10.1016/j.compfluid.2005.08.008 — content: not read;
    cited for the topic.
16. Qian, Y. H., d'Humières, D. & Lallemand, P. (1992). Lattice BGK models
    for Navier–Stokes equation. *Europhys. Lett.* **17**(6), 479–484.
    doi:10.1209/0295-5075/17/6/001
17. Shan, X., Yuan, X.-F. & Chen, H. (2006). Kinetic theory representation of
    hydrodynamics: a way beyond the Navier–Stokes equation. *J. Fluid Mech.*
    **550**, 413–441. doi:10.1017/S0022112005008153 — content: the Hermite
    and Gauss–Hermite view of §1.3 and §3.1 is summarised from memory.
18. Taylor, G. I. & Green, A. E. (1937). Mechanism of the production of small
    eddies from large ones. *Proc. R. Soc. Lond. A* **158**, 499–521.
    doi:10.1098/rspa.1937.0036
19. White, A. T. & Chong, C. K. (2011). Rotational invariance in the
    three-dimensional lattice Boltzmann method is dependent on the choice of
    lattice. *J. Comput. Phys.* **230**, 6367–6378.
    doi:10.1016/j.jcp.2011.04.031 — content: the finding is quoted from the
    title and abstract only (from memory, unverified beyond the title).

---

**Files in [`docs/lbm/`](lbm/)**

| File | What it does |
|---|---|
| `lbm_numpy.py` | Independent NumPy implementation of the guide's formulas (used by the checks) |
| `check_lattice.py` | Moment identities of the velocity sets; LattiFlow's tables (§2.4) |
| `check_formulas.py` | Equilibrium, moments, Guo term, time step, outputs vs LattiFlow (§3.4, §4.3, §7.4) |
| `taylor_green.py`, `taylor_green_nu.csv`, `taylor_green_conv.csv`, `taylor_green.png` | Figure 1 (§9.1) |
| `poiseuille.py`, `poiseuille.csv`, `poiseuille.png` | Figure 2 (§9.2) |
| `sound_speed.py`, `sound_speed.csv`, `sound_speed_profiles.csv`, `sound_speed.png` | Figure 3 (§9.3) |
| `memory_precision.py` | Memory formula; single vs double (§8) |
| `units.py` | Worked unit conversion (§6) |
| `lbm_example.cpp`, `build_cpp.sh` | C++ usage (§10.2) |
