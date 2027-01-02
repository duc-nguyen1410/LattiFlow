# Collision models and turbulence

This guide explains the five collision choices of LattiFlow — **BGK**, **TRT**,
**MRT**, **HRR** and the **Smagorinsky LES** model, which works with the first three — and
how to pick one. Every formula, matrix row and rate below is taken from the
code (`collision.hpp` and `hrr.hpp` in `include/lattiflow/detail/`), and a script checks that the
code and the formulas agree to round-off. Every number comes from a run you
can repeat with the scripts in [`docs/collision/`](collision/).

Short versions of this material: [methods §4.1](methods.md#41-trt-mrt-hrr-and-the-smagorinsky-les-model)
and [algorithms/collision.md](algorithms/collision.md).

**Contents**

1. [Overview: which collision should I use?](#1-overview-which-collision-should-i-use)
2. [BGK](#2-bgk)
3. [TRT](#3-trt)
4. [MRT](#4-mrt)
5. [Smagorinsky LES](#5-smagorinsky-les)
6. [HRR: hybrid recursive regularized BGK](#6-hrr-hybrid-recursive-regularized-bgk)
7. [Stability and accuracy](#7-stability-and-accuracy)
8. [Validation](#8-validation)
9. [Usage: Python and C++](#9-usage-python-and-c)
10. [Debugging and pitfalls](#10-debugging-and-pitfalls)
11. [References](#11-references)

**Running the scripts.** Build LattiFlow first ([Installation](getting-started/installation.md)), then run
from the repository root inside the conda environment:

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
export PYTHONPATH=$PWD/build/release/python    # the Python module of your build
python docs/collision/check_operator.py        # code = formulas of this guide
```

`build/release` is the directory that `bash scripts/build.sh` creates. If you
built elsewhere, point `PYTHONPATH` there.

**Units.** Everything is in lattice units: $\Delta x = \Delta t = 1$, sound
speed $c_s = 1/\sqrt3$, so $c_s^2 = 1/3$.

---

## 1. Overview: which collision should I use?

All operators take the same input: the populations $f_i$ after streaming,
the density $\rho$, the velocity $\mathbf u$ and the force $\mathbf F$. They
differ only in how fast each part of $f_i - f_i^{eq}$ relaxes. In all of
them the relaxation time τ sets the shear viscosity,

$$
\nu = c_s^2\left(\tau - \tfrac12\right) = \frac{\tau - 1/2}{3}.
$$

```{image} pictures/collision_models.png
:alt: Five rows: the kind of flow, the collision model to use for it with its call, and what the model relaxes at which rate
:width: 100%
:target: _images/collision_models.png
```

*The two tables below at a glance: which model for which flow, and what it relaxes at which rate.
Click the picture to enlarge it.*

| Operator | Parameters | Rates | Lattices |
|---|---|---|---|
| BGK | τ | one rate $1/\tau$ for everything | D2Q9, D3Q19, D3Q27 |
| TRT | τ, Λ (`trt_lambda`) | $\omega_+ = 1/\tau$ (even part), $\omega_-$ from Λ (odd part) | D2Q9, D3Q19, D3Q27 |
| MRT | τ, Λ | one rate per moment; shear $1/\tau$, odd moments $\omega_-$ from Λ, others fixed | D2Q9, D3Q19 |
| + LES | $C_s$ (`smagorinsky`) | τ becomes local: $\tau \ge \tau_0$ from the local strain | with BGK, TRT, MRT |
| HRR | τ, σ (`hrr_sigma`) | one rate $1/\tau$ on a rebuilt (regularized) non-equilibrium part | D2Q9, D3Q19, D3Q27 |

### Decision table

| Your problem | Use | Why (section) |
|---|---|---|
| Smooth flow, periodic or few walls, you want speed | **BGK** (default) | Fastest; bit-identical to LattiFlow without these options (§2, §1 speed table). |
| Walls with bounce-back (channels, bodies, staircase geometry), or results must not depend on τ | **TRT, Λ = 3/16** | The bounce-back wall sits exactly half-way for every τ ≥ 0.6 (§3.2); with BGK it moves with τ (§2.4, §3.2, Fig. 1). |
| Large τ (τ > 1): creeping flow, porous media, Darcy/Brinkman zones | **TRT, Λ = 3/16** | BGK's wall error grows like τ² (8 % of $u_{max}$ at τ = 2.5, H = 16); TRT's is zero (§8). |
| Viscosity sweeps at a fixed grid (Re set through τ) | **TRT, Λ = 3/16** | The discretisation error does not change with τ, so the sweep is clean. With a force that differs from place to place (buoyancy) this needs `forcing="first_order"` (§2.3). |
| τ close to ½ (high Re on a coarse grid) | **BGK + LES** or **TRT + LES** | BGK + LES was stable at every τ we tried; plain TRT and MRT were *not* more stable than BGK in our tests (§7.1). |
| Turbulence (under-resolved, LES) | **TRT + LES** with walls, **BGK + LES** without | Both stable at Re 19 200 on 32³–64³ (§8.2). TRT keeps walls exact. |
| τ close to ½ without a subgrid model, periodic or few walls | **HRR, σ = 0.995** | Stable at every τ tried, Re 19 200 on 32³–64³ (§6.6, §8.2); 3–5× slower than BGK in double (§1). Wall error as BGK's order of size, not TRT's (§6.6). |
| You must reproduce published MRT results | **MRT** | Only for D2Q9 / D3Q19. Note that LattiFlow's odd-moment rates differ from those papers (§4.3). |
| D3Q27 | BGK or TRT (± LES) | No MRT basis for D3Q27 (§4.6). |
| Scalars (temperature, concentration) | — | Scalars always use their own BGK collision; these options act on the flow only. |

### Speed

Measured with [`speed.py`](collision/speed.py): fully periodic shear wave, no
force (the fastest kernel path), 300 timed steps after 50 warm-up steps. GPU:
NVIDIA RTX 2000 Ada Generation (16 GB; weak in double precision).

**These numbers are not clean.** Other jobs were using the same GPU at 100 %
during every run. For comparison, the plain BGK kernel on a quiet GPU
([`performance.csv`](performance.csv)) gives 786 / 2789 MLUPS (D2Q9 1024²,
double / single) and 389 / 1269 MLUPS (D3Q19 128³), 2–4 times more than below.
Read the table for the *ratios* between operators, and rerun `speed.py` on a
quiet GPU for absolute numbers. It measures both precisions and needs a build with
`-DLATTIFLOW_SINGLE_PRECISION=ON` (see [Installation](getting-started/installation.md)).

MLUPS, from [`speed.csv`](collision/speed.csv) (best of 3 consecutive runs per
operator):

| Lattice, precision | BGK | TRT | MRT | BGK + LES | TRT + LES | MRT + LES | HRR |
|---|---|---|---|---|---|---|---|
| D2Q9 1024², double | 297 | 144 | 198 | 149 | 103 | 125 | 86 |
| D2Q9 1024², single | 1084 | 1105 | 1101 | 1101 | 1110 | 1292 | 1079 |
| D3Q19 128³, double | 175 | 70 | 52 | 76 | 51 | 42 | 35 |
| D3Q19 128³, single | 424 | 431 | 433 | 2373 | 432 | 432 | 1708 |

(The run of the table, operators interleaved. An earlier run without HRR,
operators one after the other, gave for D2Q9 double 318 / 100 / 70 / 98 / 43
/ 51, single 554–566 for all; D3Q19 double 77 / 37 / 32 / 66 / 33 / 23,
single 383 / 295 / 307 / 559 / 332 / 291. A third D2Q9 run gave 273 / 92 /
86 / 123 / 60 / 50 in double and 660–670 for all in single.) What the runs
agree on:

- In **double** precision on this GPU, TRT, MRT and LES cost a factor of
  about 1.5–4 against BGK. The extra floating-point work dominates, because
  this card has few FP64 units. On GPUs with full FP64 (A100 and similar)
  we expect a much smaller gap, but we have not measured it.
- In **single** precision on D2Q9 all operators run at the same speed: the
  kernel is limited by memory traffic, not arithmetic.
- The D3Q19 single-precision row is too noisy to rank the operators (BGK + LES
  and HRR "faster" than BGK is load from other jobs, not a real effect).
- HRR is the slowest operator in double precision: 29 % of BGK on D2Q9 and
  20 % on D3Q19 (one run), from about twice the arithmetic of BGK plus the
  neighbour loads of §6.4. In single precision on D2Q9 it runs at the speed
  of the others (memory-bound).

The CPU was not measured for this guide.

---

## 2. BGK

### 2.1 Collision and equilibrium

The Bhatnagar–Gross–Krook (BGK) operator (Bhatnagar, Gross & Krook 1954; in
the lattice form of Qian, d'Humières & Lallemand 1992) relaxes every
population at the same rate $\omega = 1/\tau$:

$$
f_i^* = f_i - \omega\left(f_i - f_i^{eq}\right) + \left(1 - \frac{\omega}{2}\right)F_i .
$$

The equilibrium is the second-order expansion of the Maxwellian
(`feq()` in `equilibrium.hpp`):

$$
f_i^{eq} = w_i\,\rho\left[1 + 3\,\mathbf c_i\cdot\mathbf u
          + \frac{9}{2}(\mathbf c_i\cdot\mathbf u)^2 - \frac32\,|\mathbf u|^2\right],
$$

with the lattice weights $w_i$ (D2Q9: 4/9, 1/9, 1/36; D3Q19: 1/3, 1/18,
1/36). In a porous zone the two quadratic terms are divided by the porosity ε
(methods §9).

### 2.2 Viscosity

The Chapman–Enskog expansion of the BGK scheme gives the Navier–Stokes
equations with

$$
\nu = c_s^2\left(\tau - \tfrac12\right) = \frac{\tau - 1/2}{3}.
$$

The $-\tfrac12$ is the numerical diffusion of the explicit time step. τ must
be larger than ½; τ = ½ means zero viscosity. `Solver.viscosity` returns this
ν (without any LES eddy viscosity).

| τ | ν | Comment |
|---|---|---|
| 0.5 | 0 | limit, unstable |
| 0.51 | 0.0033 | high Re on a coarse grid; needs LES in 3D turbulence (§7) |
| 0.6 | 0.033 | a good default |
| 0.933 | 0.144 | BGK's "magic" τ: bounce-back walls exactly half-way (§2.4) |
| 1 | 1/6 | $f$ reaches $f^{eq}$ in one step |
| 2.5 | 0.667 | creeping flow; BGK walls are 8 % off at H = 16 |

### 2.3 Guo forcing

A force density $\mathbf F$ (body force, buoyancy, porous drag, IBM) enters
in two places (Guo, Zheng & Shi 2002; `guo_force()` in `forcing.hpp`):

$$
\mathbf u = \frac{1}{\rho}\Big(\sum_i \mathbf c_i f_i + \frac{\mathbf F}{2}\Big),
\qquad
F_i = w_i\left[3\,\mathbf c_i\cdot\mathbf F + 9(\mathbf c_i\cdot\mathbf u)(\mathbf c_i\cdot\mathbf F)
      - 3\,\mathbf u\cdot\mathbf F\right].
$$

The prefactor $(1 - \omega/2)$ in the collision removes the discrete-lattice
error of the force. The momentum after collision is exactly
$\sum_i \mathbf c_i f_i^* = \sum_i \mathbf c_i f_i + \mathbf F$. All velocities
that LattiFlow returns include the half force.

The last two terms of $F_i$ leave a false stress in a steady or slowly changing
flow, which grows with $(\tau - \frac12)^2$ on a given grid. `forcing="first_order"`
drops them. It helps with TRT and MRT, whose steady flow then hardly changes with
τ; the errors of BGK and HRR at a large τ are larger than this one
([methods §5.1](methods.md#51-steady-flow-and-the-time-step-forcingfirst_order)).

### 2.4 Why the bounce-back wall moves with τ

Half-way bounce-back is meant to put the wall half-way between the last
fluid cell and the first wall cell. For BGK this is only true for one value
of τ. Take a channel of $H$ fluid cells, driven by a body force $G$, with
bounce-back walls. The exact solution is the parabola

$$
u_{exact}(y) = \frac{G}{2\nu}\,y\,(H - y), \qquad u_{max} = \frac{G H^2}{8\nu},
$$

with $y$ measured from the half-way wall. The steady lattice solution is
*also* a parabola, but shifted by a constant slip velocity (He et al. 1997
analysed this for BGK; Ginzburg and co-workers wrote it in terms of Λ, e.g.
Ginzburg, Verhaeghe & d'Humières 2008):

$$
u(y) = u_{exact}(y) + u_s, \qquad u_s = \frac{G\,(16\Lambda - 3)}{24\,\nu},
\qquad \Lambda_{BGK} = \left(\tau - \tfrac12\right)^2 .
$$

Λ is the "magic" parameter of §3; for BGK it is $(\tau - ½)^2$. Relative to
the centre-line velocity the error is

$$
\frac{u_s}{u_{max}} = \frac{16\Lambda - 3}{3H^2}.
$$

The same profile is the exact parabola of a channel of width
$H_{eff}$ with $H_{eff}^2 = H^2 + (16\Lambda - 3)/3$: the wall sits inside
the fluid for $\Lambda < 3/16$ and inside the solid for $\Lambda > 3/16$. For
BGK the slip vanishes only at

$$
\left(\tau - \tfrac12\right)^2 = \frac{3}{16}
\quad\Longleftrightarrow\quad
\tau = \frac12 + \frac{\sqrt3}{4} \approx 0.933 .
$$

The error grows like τ² for large τ. We checked the formula against
LattiFlow: [`poiseuille.py`](collision/poiseuille.py) gives, for BGK with
H = 16, 3.698·10⁻³ at τ = 0.6, 1.302·10⁻³ at τ = 1 and 7.943·10⁻² at
τ = 2.5, equal to $|16\Lambda - 3|/(3H^2)$ to all four printed digits
(Fig. 1). (We took the explicit slip formula from a recent paper that
restates the TRT result, Yu et al. 2023, Eq. (60), and confirmed it
numerically here; we did not read He et al. 1997 or the Ginzburg papers in
full.)

This matters wherever bounce-back walls are used: channels, staircase
bodies, porous media, and in any study that changes τ at a fixed grid. The
error is second order in $1/H$, so it falls with resolution, but at a
τ-dependent rate. TRT removes it (§3).

---

## 3. TRT

```{image} pictures/trt_pair.png
:alt: Left: two opposite populations 0.30 and 0.18 as their mean 0.24 and half their difference 0.06, each with its own rate. Right: the place where a channel of 16 cells feels its wall; with BGK it moves into the wall as the relaxation time grows, with TRT it stays half-way
:width: 100%
:target: _images/trt_pair.png
```

*Left: a pair of opposite populations is the sum of its mean and half its difference. TRT relaxes the two at
different rates. Right: the place of the wall from the formula of section 2.4. With BGK it moves with τ, with TRT and
Λ = 3/16 it stays half-way between the two cells (shown from τ = 0.6, see section 3.2). Click the picture to enlarge it.*

### 3.1 Even and odd parts

TRT (two relaxation times; Ginzburg, Verhaeghe & d'Humières 2008) splits each
population into a part that is even and a part that is odd under reversing
the velocity. With $\bar\imath$ the direction opposite to $i$
($\mathbf c_{\bar\imath} = -\mathbf c_i$, `S::opp(i)`):

$$
g_i^{+} = \frac{g_i + g_{\bar\imath}}{2}, \qquad g_i^{-} = \frac{g_i - g_{\bar\imath}}{2},
\qquad g_i = g_i^+ + g_i^- ,
$$

for $g = f$, $f^{eq}$ and $F$. The even part carries density and stress
(even moments); the odd part carries momentum and the heat-flux–like
third-order moments (odd moments). TRT relaxes them at two rates:

$$
f_i^* = f_i - \omega_+\left(f_i^+ - f_i^{eq+}\right) - \omega_-\left(f_i^- - f_i^{eq-}\right)
      + \left(1 - \frac{\omega_+}{2}\right)F_i^+ + \left(1 - \frac{\omega_-}{2}\right)F_i^- .
$$

- $\omega_+ = 1/\tau$ sets the viscosity, $\nu = (1/\omega_+ - ½)/3$, as in BGK.
- $\omega_-$ is free. It does not change ν, but it changes the errors at
  walls and the stability.
- With $\omega_- = \omega_+$ TRT is BGK (LattiFlow's `test_collision` checks
  this to 10⁻¹⁵).

This is exactly the loop in `CollisionModel::collide()`: `fp`, `fm`, `ep`,
`em`, `Fp`, `Fm` are $f^\pm$, $f^{eq\pm}$, $F^\pm$.

### 3.2 The magic parameter Λ

LattiFlow does not ask for $\omega_-$. It asks for

$$
\Lambda = \left(\frac{1}{\omega_+} - \frac12\right)\left(\frac{1}{\omega_-} - \frac12\right)
        = \left(\tau_+ - \tfrac12\right)\left(\tau_- - \tfrac12\right),
$$

and computes $\omega_-$ from it (`omega_minus()`):

$$
\frac{1}{\omega_-} = \frac{\Lambda}{1/\omega_+ - 1/2} + \frac12 .
$$

**Bound near τ = ½.** With a fixed Λ, $\tau_-$ grows without limit as τ → ½ (16 at
τ = 0.512), and flows with shear can end in NaN. The solvers therefore use
$\min(\Lambda,\, s(\tfrac1{10} + 20 s))$ with $s = \tau - ½$ (`bounded_lambda()`; not for
two-phase flow on a uniform grid). The default 3/16 is unchanged for τ ≥ 0.6. Below, Λ is smaller, so the
steady solutions depend on τ again and the walls are not exactly half-way, as with BGK;
use a finer grid if you need both a small viscosity and exact walls. The tables
of sections 7 and 8 were measured without the bound.

Why Λ: the steady solutions of TRT depend on τ only through ν and Λ
(d'Humières & Ginzburg 2009). Keep Λ fixed and change τ: the steady velocity
field, scaled by ν, does not change, and neither does the position of a
bounce-back wall. With BGK, $\Lambda = (\tau - ½)^2$ changes with τ, and so
does the wall.

Special values:

| Λ | Property | Applies to | Source | Status |
|---|---|---|---|---|
| 3/16 | Half-way bounce-back is exact for Poiseuille flow (walls exactly half-way), for every τ | Navier–Stokes, straight walls | Ginzburg, Verhaeghe & d'Humières 2008; d'Humières & Ginzburg 2009 | Formula checked (§2.4, Fig. 1); **LattiFlow default** |
| 1/4 | Optimal stability: widest stable range | Advection–diffusion (TRT AD schemes) | Ginzburg, d'Humières & Kuzmin 2010; Kuzmin, Ginzburg & Mohamad 2011 | Verified for advection–diffusion only. For Navier–Stokes it is a common choice, not a proof; our tests (§7.1) did not find it more stable than 3/16. |
| 1/12 | Removes the third-order (advection) truncation error | Advection–diffusion | Ginzburg 2012 | **Value not verified** in the full text (the abstract says such a value exists; 1/12 is from a secondary source) |
| 1/6 | Removes the fourth-order error of pure diffusion | Advection–diffusion | Ginzburg 2012 | **Value not verified** in the full text (same as above) |

Note: 1/12 and 1/6 are results for an advection–diffusion equation solved
with TRT. LattiFlow's scalars use BGK, so these two values matter for the
flow only as stability/accuracy settings to try, not as proven optima. With
τ = 1, Λ = 1/4 gives $\omega_- = \omega_+ = 1$: plain BGK.

### 3.3 The forcing split

The Guo term is split the same way: $F_i^+$ gets $(1 - \omega_+/2)$ and
$F_i^-$ gets $(1 - \omega_-/2)$. Momentum comes only from the odd part. With
$\sum_i \mathbf c_i f_i^{eq-} = \rho\mathbf u = \mathbf j + \mathbf F/2$ and
$\sum_i \mathbf c_i F_i^- = \mathbf F$:

$$
\sum_i \mathbf c_i f_i^* = \mathbf j - \omega_-\Big(\mathbf j - \mathbf j - \frac{\mathbf F}{2}\Big)
  + \Big(1 - \frac{\omega_-}{2}\Big)\mathbf F = \mathbf j + \mathbf F,
$$

for any $\omega_-$. So the velocity output (with the half force) is the same
as for BGK.

### 3.4 Worked example

A channel of H = 16 cells at τ = 1.5 (ν = 1/3), Λ = 3/16:

1. $\omega_+ = 1/1.5 = 0.6667$.
2. $\tau_- = ½ + Λ/(\tau_+ - ½) = 0.5 + 0.1875/1.0 = 0.6875$, so
   $\omega_- = 1/0.6875 = 1.4545$.
3. Check: $(1.5 - 0.5)(0.6875 - 0.5) = 0.1875 = 3/16$.
4. Predicted wall error $(16Λ - 3)/(3H^2) = 0$.
   BGK at the same τ: $Λ = 1$, error $13/768 = 1.69\cdot10^{-2}$.
5. Run it: [`example_trt.py`](collision/example_trt.py) prints
   `max error / u_max = 2.0e-11`; the C++ example prints `1.69e-02` for BGK
   and `2.00e-11` for TRT.

At τ = 0.6 the same Λ gives $\tau_- = 0.5 + 0.1875/0.1 = 2.375$
($\omega_- = 0.421$): close to τ = ½ the odd part relaxes slowly. Keep this
in mind for stability (§7).

---

## 4. MRT

MRT (multiple relaxation times) maps the $Q$ populations to $Q$ moments
$m = M f$ and relaxes each moment at its own rate. LattiFlow uses the
orthogonal bases of Lallemand & Luo (2000) for D2Q9 and d'Humières et al.
(2002) for D3Q19.

```{image} pictures/mrt_moments.png
:alt: Nine small squares, one for each moment of D2Q9, with the weight of each of the nine directions. They form four groups: density and momentum, shear stress, energy flux, energy. A table below gives the rate of each group: BGK uses 1/tau for all, TRT takes the rate of the energy flux from Lambda, and MRT also has fixed rates of 1.64 and 1.54 for the energy.
:width: 100%
:target: _images/mrt_moments.png
```

*Above: the nine moments of D2Q9. Each square shows the nine directions of a cell, the population at rest in the middle, and the
number with which a population counts in this moment. Below: the rate of each group in the three models. MRT differs from TRT only
in the last column (§4.4). Click the picture to enlarge it.*

### 4.1 The matrices

Row $k$ of $M$ is a polynomial $m_k(\mathbf c_i)$ (`MrtBasis<S>::m(k, i)`)
evaluated on LattiFlow's velocity order (`stencils.hpp`). The rows are
orthogonal: $\sum_i m_k(\mathbf c_i)\,m_l(\mathbf c_i) = n_k\,\delta_{kl}$,
with the squared norms $n_k$ = `n2(k)` (a `static_assert` in the code and
[`mrt_matrix.py`](collision/mrt_matrix.py) both check this).

**D2Q9** (Lallemand & Luo 2000), $c^2 = c_x^2 + c_y^2$:

| k | Moment | $m_k(\mathbf c)$ | $n_k$ |
|---|---|---|---|
| 0 | ρ (density) | 1 | 9 |
| 1 | e (energy) | $-4 + 3c^2$ | 36 |
| 2 | ε (energy squared) | $4 - \tfrac{21}{2}c^2 + \tfrac92 c^4$ | 36 |
| 3 | $j_x$ (momentum) | $c_x$ | 6 |
| 4 | $q_x$ (energy flux) | $(-5 + 3c^2)\,c_x$ | 12 |
| 5 | $j_y$ | $c_y$ | 6 |
| 6 | $q_y$ | $(-5 + 3c^2)\,c_y$ | 12 |
| 7 | $p_{xx}$ (normal stress) | $c_x^2 - c_y^2$ | 4 |
| 8 | $p_{xy}$ (shear stress) | $c_x c_y$ | 4 |

Evaluated on the velocities (columns $i$ in LattiFlow's order):

| k: moment | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| $\mathbf c_i$ | (0,0) | (1,0) | (0,1) | (-1,0) | (0,-1) | (1,1) | (-1,1) | (-1,-1) | (1,-1) |
| 0: ρ | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 1: e | -4 | -1 | -1 | -1 | -1 | 2 | 2 | 2 | 2 |
| 2: ε | 4 | -2 | -2 | -2 | -2 | 1 | 1 | 1 | 1 |
| 3: $j_x$ | 0 | 1 | 0 | -1 | 0 | 1 | -1 | -1 | 1 |
| 4: $q_x$ | 0 | -2 | 0 | 2 | 0 | 1 | -1 | -1 | 1 |
| 5: $j_y$ | 0 | 0 | 1 | 0 | -1 | 1 | 1 | -1 | -1 |
| 6: $q_y$ | 0 | 0 | -2 | 0 | 2 | 1 | 1 | -1 | -1 |
| 7: $p_{xx}$ | 0 | 1 | -1 | 1 | -1 | 0 | 0 | 0 | 0 |
| 8: $p_{xy}$ | 0 | 0 | 0 | 0 | 0 | 1 | -1 | 1 | -1 |

**D3Q19** (d'Humières et al. 2002), $c^2 = c_x^2 + c_y^2 + c_z^2$. The
"ghost" moments π and m have no macroscopic meaning:

| k | Moment | $m_k(\mathbf c)$ | $n_k$ |
|---|---|---|---|
| 0 | ρ | 1 | 19 |
| 1 | e | $19c^2 - 30$ | 2394 |
| 2 | ε | $\tfrac12(21c^4 - 53c^2 + 24)$ | 252 |
| 3, 5, 7 | $j_x, j_y, j_z$ | $c_x$, $c_y$, $c_z$ | 10 |
| 4, 6, 8 | $q_x, q_y, q_z$ | $(5c^2 - 9)\,c_x$, … $c_y$, … $c_z$ | 40 |
| 9 | $3p_{xx}$ | $3c_x^2 - c^2$ | 36 |
| 10 | $3\pi_{xx}$ | $(3c^2 - 5)(3c_x^2 - c^2)$ | 72 |
| 11 | $p_{ww}$ | $c_y^2 - c_z^2$ | 12 |
| 12 | $\pi_{ww}$ | $(3c^2 - 5)(c_y^2 - c_z^2)$ | 24 |
| 13, 14, 15 | $p_{xy}, p_{yz}, p_{xz}$ | $c_xc_y$, $c_yc_z$, $c_xc_z$ | 4 |
| 16 | $m_x$ | $(c_y^2 - c_z^2)\,c_x$ | 8 |
| 17 | $m_y$ | $(c_z^2 - c_x^2)\,c_y$ | 8 |
| 18 | $m_z$ | $(c_x^2 - c_y^2)\,c_z$ | 8 |

Evaluated on the velocities:

| k: moment | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| $\mathbf c_i$ | (0,0,0) | (1,0,0) | (-1,0,0) | (0,1,0) | (0,-1,0) | (0,0,1) | (0,0,-1) | (1,1,0) | (-1,1,0) | (1,-1,0) | (-1,-1,0) | (1,0,1) | (-1,0,1) | (1,0,-1) | (-1,0,-1) | (0,1,1) | (0,-1,1) | (0,1,-1) | (0,-1,-1) |
| 0: ρ | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 1: e | -30 | -11 | -11 | -11 | -11 | -11 | -11 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 |
| 2: ε | 12 | -4 | -4 | -4 | -4 | -4 | -4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 3: $j_x$ | 0 | 1 | -1 | 0 | 0 | 0 | 0 | 1 | -1 | 1 | -1 | 1 | -1 | 1 | -1 | 0 | 0 | 0 | 0 |
| 4: $q_x$ | 0 | -4 | 4 | 0 | 0 | 0 | 0 | 1 | -1 | 1 | -1 | 1 | -1 | 1 | -1 | 0 | 0 | 0 | 0 |
| 5: $j_y$ | 0 | 0 | 0 | 1 | -1 | 0 | 0 | 1 | 1 | -1 | -1 | 0 | 0 | 0 | 0 | 1 | -1 | 1 | -1 |
| 6: $q_y$ | 0 | 0 | 0 | -4 | 4 | 0 | 0 | 1 | 1 | -1 | -1 | 0 | 0 | 0 | 0 | 1 | -1 | 1 | -1 |
| 7: $j_z$ | 0 | 0 | 0 | 0 | 0 | 1 | -1 | 0 | 0 | 0 | 0 | 1 | 1 | -1 | -1 | 1 | 1 | -1 | -1 |
| 8: $q_z$ | 0 | 0 | 0 | 0 | 0 | -4 | 4 | 0 | 0 | 0 | 0 | 1 | 1 | -1 | -1 | 1 | 1 | -1 | -1 |
| 9: $3p_{xx}$ | 0 | 2 | 2 | -1 | -1 | -1 | -1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | -2 | -2 | -2 | -2 |
| 10: $3\pi_{xx}$ | 0 | -4 | -4 | 2 | 2 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | -2 | -2 | -2 | -2 |
| 11: $p_{ww}$ | 0 | 0 | 0 | 1 | 1 | -1 | -1 | 1 | 1 | 1 | 1 | -1 | -1 | -1 | -1 | 0 | 0 | 0 | 0 |
| 12: $\pi_{ww}$ | 0 | 0 | 0 | -2 | -2 | 2 | 2 | 1 | 1 | 1 | 1 | -1 | -1 | -1 | -1 | 0 | 0 | 0 | 0 |
| 13: $p_{xy}$ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | -1 | -1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 14: $p_{yz}$ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | -1 | -1 | 1 |
| 15: $p_{xz}$ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | -1 | -1 | 1 | 0 | 0 | 0 | 0 |
| 16: $m_x$ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | -1 | 1 | -1 | -1 | 1 | -1 | 1 | 0 | 0 | 0 | 0 |
| 17: $m_y$ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | -1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | -1 | 1 | -1 |
| 18: $m_z$ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | -1 | -1 | -1 | -1 | 1 | 1 |

Rebuild both tables with `python docs/collision/mrt_matrix.py` (plain
Python, no LattiFlow needed).

### 4.2 Equilibrium moments

LattiFlow has no separate moment equilibria: $m^{eq} = M f^{eq}$ with the
$f^{eq}$ of §2.1. Worked out exactly (`mrt_matrix.py`), with
$\mathbf j = \rho\mathbf u$ and $j^2 = |\mathbf j|^2$:

| | D2Q9 | D3Q19 |
|---|---|---|
| ρ, **j** | ρ, **j** | ρ, **j** |
| e | $-2\rho + 3j^2/\rho$ | $-11\rho + 19j^2/\rho$ |
| ε | $\rho - 3j^2/\rho$ | $3\rho - \tfrac{11}{2}j^2/\rho$ |
| **q** | $-\mathbf j$ | $-\tfrac23\mathbf j$ |
| normal stresses | $p_{xx} = (j_x^2 - j_y^2)/\rho$ | $3p_{xx} = (2j_x^2 - j_y^2 - j_z^2)/\rho$, $p_{ww} = (j_y^2 - j_z^2)/\rho$ |
| shear stresses | $p_{xy} = j_xj_y/\rho$ | $p_{xy} = j_xj_y/\rho$, $p_{yz}$, $p_{xz}$ likewise |
| ghosts | — | $3\pi_{xx} = -\tfrac12\,3p_{xx}^{eq}$, $\pi_{ww} = -\tfrac12\,p_{ww}^{eq}$, $\mathbf m = 0$ |

These have the form of the equilibria of Lallemand & Luo (2000) and
d'Humières et al. (2002), with their free parameters set so that the moments
are exactly those of the standard $f^{eq}$. (The values above are computed
from the code, not copied from the papers.)

### 4.3 Relaxation rates

The MRT collision is

$$
f^* = f - M^{-1}\left[S\,M\,(f - f^{eq}) - \left(I - \tfrac{S}{2}\right) M F\right],
\qquad S = \mathrm{diag}(s_0, \dots, s_{Q-1}).
$$

Each row of `MrtBasis` has a class (`kind(k)`) that sets its rate:

| Class | Moments | LattiFlow rate | Lallemand & Luo 2000 (D2Q9) | d'Humières et al. 2002 (D3Q19) |
|---|---|---|---|---|
| 0 conserved | ρ, **j** | any (drops out, §4.4) | — | — |
| 1 shear stress | D2Q9: $p_{xx}, p_{xy}$; D3Q19: $3p_{xx}, p_{ww}, p_{xy}, p_{yz}, p_{xz}$ | $1/\tau$ (local with LES) | $1/\tau$ | $1/\tau$ |
| 2 odd, not conserved | **q**; D3Q19 also **m** | $\omega_-$ from Λ, as TRT | $s_q = 1.9$ | $s_q = 1.2$, $s_m = 1.98$ |
| 3 other even | e, ε; D3Q19 also $3\pi_{xx}, \pi_{ww}$ | fixed: D2Q9 $s_e = 1.64$, $s_\varepsilon = 1.54$; D3Q19 $s_e = 1.19$, $s_\varepsilon = s_\pi = 1.4$ | $s_e = 1.64$, $s_\varepsilon = 1.54$ | $s_e = 1.19$, $s_\varepsilon = s_\pi = 1.4$ |

The published values were checked through secondary sources that quote
those papers' tables (not the papers themselves).

**Why the odd rates come from Λ.** The papers fix $s_q$ (and $s_m$). Then
$\Lambda = (1/s_\nu - ½)(1/s_q - ½)$ changes with τ, and so does the
bounce-back wall position — the same flaw as BGK. LattiFlow takes $s_q$ (and
$s_m$) from Λ instead, so its MRT keeps TRT's τ-independent walls. Fig. 1
shows it: MRT is exact (≤ 6·10⁻¹⁰) for τ ≥ 0.6. Close to τ = ½ a small
error appears (2.5·10⁻⁸ at τ = 0.55, 4.4·10⁻⁶ at τ = 0.51; it does not change
with run length). Our hypothesis: the fixed-rate energy moments couple to the
odd moments near walls and break the exact TRT solution when $\omega_-$
becomes small.

The cost of this choice: near τ = ½, $\omega_-$ becomes small (§3.4), so
the odd ghost moments are barely damped. In our stability tests (§7.1) this
MRT was not more stable than BGK, and in the 2D shear layer it was much
less stable. The papers' fixed odd rates (1.9, 1.2, 1.98) are not available
as an option. (Hypothesis for the cause; not tested with the papers' rates.)

### 4.4 MRT computed as TRT plus a correction

The code never builds $M^{-1}SM$. Because the basis is orthogonal,
$M^{-1} = M^T N^{-1}$ with $N = \mathrm{diag}(n_k)$, and the collision is a
sum of projections on the rows:

$$
f^* = f - \sum_k \frac{\mathbf m_k}{n_k}\Big[s_k\,(d_k) - \Big(1 - \frac{s_k}{2}\Big) F_k\Big],
\qquad d_k = \mathbf m_k\cdot(f - f^{eq}),\quad F_k = \mathbf m_k\cdot F .
$$

Every row is either even ($m_k(-\mathbf c) = m_k(\mathbf c)$) or odd. The sum
of the projections on the even rows is the even-part operator,
$\sum_{k\ \mathrm{even}} \mathbf m_k\mathbf m_k^T/n_k\; g = g^+$, and the odd
rows give $g^-$. So **TRT is MRT with $s_k = \omega_+$ on every even row and
$s_k = \omega_-$ on every odd row.**

LattiFlow's MRT has exactly these rates, except on the class-3 rows (fixed
$s_k$) and the conserved rows. The conserved rows do not matter:

- ρ row: $d_0 = 0$ (collision conserves mass) and $F_0 = \sum_i F_i = 0$.
- **j** rows: $d = \mathbf j - (\mathbf j + \mathbf F/2) = -\mathbf F/2$ and
  the change is $-s(-\mathbf F/2) + (1 - s/2)\mathbf F = \mathbf F$ for any $s$.

So the difference MRT − TRT comes only from the class-3 rows. On such a row
TRT gives $-\omega_+ d_k + (1 - \omega_+/2)F_k$ and MRT gives
$-s_k d_k + (1 - s_k/2)F_k$. The difference is

$$
-(s_k - \omega_+)\,d_k - \frac{s_k - \omega_+}{2}F_k = -(s_k - \omega_+)\Big(d_k + \frac{F_k}{2}\Big),
$$

and therefore

$$
f_i^{*,MRT} = f_i^{*,TRT} - \sum_{k\in\text{class 3}} m_k(\mathbf c_i)\,a_k,
\qquad a_k = \frac{(s_k - \omega_+)}{n_k}\,\mathbf m_k\cdot\Big(f - f^{eq} + \frac{F}{2}\Big).
$$

This is the code: `a[k] = (rate(k) - wp) * d / n2(k)` with
`d = sum_i m(k, i) (f_i - eq_i + F_i / 2)`, then `out -= m(k, i) * a[k]`.
It costs 2 (D2Q9) or 4 (D3Q19) moment sums instead of a $Q\times Q$ matrix
product. [`check_operator.py`](collision/check_operator.py) compares it with
the full matrix form above: they agree to 1.1·10⁻¹⁶.

### 4.5 Velocity and outputs

All three operators give $\sum_i \mathbf c_i f_i^* = \mathbf j + \mathbf F$,
so the velocity, the force on bodies and all outputs are computed the same
way for each.

### 4.6 Why D3Q27 has no MRT here

MRT needs an orthogonal moment basis with relaxation classes and tested
rates for each lattice. LattiFlow has them for D2Q9 and D3Q19 only
(`MrtBasis<D3Q27>::defined = false`). Asking for MRT on D3Q27 raises an
error when the solver is created (C++ `std::invalid_argument`, Python
`ValueError`). For D3Q27 use TRT (tested: exact Poiseuille, exact
Taylor–Green decay), with LES if needed. A D3Q27 basis could be added the
same way; it is not planned for now. For stability without a subgrid model,
HRR (§6) supports D3Q27.

---

## 5. Smagorinsky LES

```{image} pictures/les_cell.png
:alt: Left: cells with a large vortex that the grid computes and a small one inside a cell that it cannot hold. Right: the chain stress, strain rate, eddy viscosity, relaxation time of the cell
:width: 100%
:target: _images/les_cell.png
```

*A grid computes the eddies that are larger than a cell. The model adds the viscosity of the smaller ones: more where
the cell is sheared faster. Click the picture to enlarge it.*

### 5.1 The model

The Smagorinsky (1963) model adds an eddy viscosity

$$
\nu_t = (C_s\Delta)^2\,|\bar S|, \qquad |\bar S| = \sqrt{2\,\bar S_{\alpha\beta}\bar S_{\alpha\beta}},
$$

where $\bar S_{\alpha\beta} = (\partial_\alpha u_\beta + \partial_\beta u_\alpha)/2$
is the resolved strain rate, $C_s$ the Smagorinsky constant and Δ the filter
width. In LattiFlow **Δ = 1 lattice cell**. The total viscosity becomes
$\nu_0 + \nu_t$; it enters through a local relaxation time τ per cell and
per step.

### 5.2 Closed-form local τ

In LBM the strain rate is available without finite differences, from the
non-equilibrium part of the populations (Hou et al. 1996). Step by step, as
in `smagorinsky_omega()`:

**Step 1: the non-equilibrium stress.**

$$
\Pi_{\alpha\beta} = \sum_i c_{i\alpha}c_{i\beta}\left(f_i - f_i^{eq} + \frac{F_i}{2}\right).
$$

The $F_i/2$ is the force correction: with Guo forcing the second moment of
$f - f^{eq}$ contains half the force term's second moment, which is not
strain. Adding $F_i/2$ removes it. (The LES estimate of τ at the interfaces of
refined grids leaves this term out; see §5.5.)

Its norm, with the symmetric off-diagonal terms counted twice:

$$
\lVert\Pi\rVert = \sqrt{\Pi_{xx}^2 + \Pi_{yy}^2 + \Pi_{zz}^2 + 2\left(\Pi_{xy}^2 + \Pi_{xz}^2 + \Pi_{yz}^2\right)} .
$$

**Step 2: stress and strain.** To first order (Chapman–Enskog)
$\Pi = -2\rho c_s^2\tau\,\bar S$, with the *total* τ of this cell. So

$$
|\bar S| = \sqrt2\,\lVert\bar S\rVert = \frac{\sqrt2\,\lVert\Pi\rVert}{2\rho c_s^2\tau}.
$$

**Step 3: viscosity balance.** The total viscosity is $c_s^2(\tau - ½)$, the
molecular one $c_s^2(\tau_0 - ½)$, $\tau_0$ = `Config::tau`. Their difference
is the eddy viscosity, with Δ = 1:

$$
c_s^2\,(\tau - \tau_0) = C_s^2\,|\bar S| = C_s^2\,\frac{\sqrt2\,\lVert\Pi\rVert}{2\rho c_s^2\tau}.
$$

**Step 4: the quadratic.** Multiply by $\tau/c_s^2$ and use $c_s^4 = 1/9$:

$$
\tau^2 - \tau_0\,\tau - \frac{9\sqrt2}{2}\,\frac{C_s^2\lVert\Pi\rVert}{\rho} = 0 .
$$

**Step 5: the positive root.**

$$
\boxed{\;\tau = \frac12\left(\tau_0 + \sqrt{\tau_0^2 + 18\sqrt2\;\frac{C_s^2\,\lVert\Pi\rVert}{\rho}}\right)\;}
$$

This is line for line the code: `tau = 0.5 * (tau0 + sqrt(tau0*tau0 + 18*1.41421356... * cs2 * pi / rho))`,
with `cs2` $= C_s^2$ and `pi` $= \lVert\Pi\rVert$. Since Π already
depends on the total τ, solving the quadratic makes τ and the strain
consistent in one step, with no iteration. Always $\tau \ge \tau_0$: the
model only adds viscosity.

**Step 6: use it.** The local rate $\omega_+ = 1/\tau$ replaces $1/\tau_0$:

- BGK: everywhere.
- TRT: in the even part; $\omega_-$ follows from Λ *with the local τ*, so Λ
  stays fixed cell by cell.
- MRT: on the shear rows; odd rows from Λ (local τ); the class-3 rows keep
  their fixed rates, and the correction uses $s_k - \omega_+^{local}$.

The porous drag (methods §9) and `Solver.viscosity` keep the molecular
$\nu_0$.

### 5.3 Choosing $C_s$

$C_s\Delta$ is a mixing length: with Δ = 1, $C_s = 0.17$ means a length of
0.17 cells. Typical values:

| $C_s$ | Use |
|---|---|
| ≈ 0.17 | Lilly's (1967) estimate for isotropic turbulence with the filter in the inertial range (Pope 2000, §13.4) |
| ≈ 0.1 | Shear flows and flows near walls, where 0.17 is too dissipative (commonly attributed to Deardorff 1970; attribution not checked) |
| 0.1–0.2 | The usual range; LattiFlow's tests use 0.17 |

The size of the effect: the eddy viscosity is $\nu_t = C_s^2|\bar S|$. Where
$|\bar S| = 0.01$ (strong shear at the grid scale), $C_s = 0.17$ gives
$\nu_t = 2.9\cdot10^{-4}$, about 1.7 times the molecular viscosity at
τ = 0.5005. Where the flow is smooth, $|\bar S|$ is small and $\nu_t \approx 0$.

$C_s$ is defined per lattice cell. If you refine the grid, Δ shrinks with the
cell and $\nu_t$ in physical units falls like $\Delta x^2$: the model fades
out as the grid resolves the flow.

### 5.4 Limits

- **No wall damping.** LattiFlow has no van Driest (1956) damping:
  $\nu_t$ does not go to zero at a wall. Near walls the mean shear makes
  $|\bar S|$ large, so the model is too dissipative there (the near-wall
  turbulence is damped and the wall shear stress is wrong). Use a small
  $C_s$ (≈ 0.1) or resolve the wall layer.
- **Laminar regions.** Any shear gives $\nu_t > 0$, also in laminar flow.
  Example: the channel of `collision_example.cpp` at τ = 1.5 has a wall
  error of 1.1·10⁻⁶ with TRT + LES instead of 2·10⁻¹¹ (tiny here because the
  shear is weak). In a laminar boundary layer or before transition the model
  adds viscosity that should not be there.
- **τ₀ close to ½.** LES raises τ only where the strain is large. Where the
  flow is smooth, τ stays at τ₀; that is fine for stability since the
  instabilities start at the grid scale, where the strain is large. In our
  tests BGK + LES was stable down to τ₀ − ½ = 10⁻⁶ (§7.1). It is not a fix for a
  wrong set-up (too high a velocity, §7.2).
- **The model is crude.** No dynamic procedure, no backscatter. Results
  depend on $C_s$; check the sensitivity (e.g. 0.1 vs 0.17, Fig. 2).

### 5.5 Refined grids

The refined solver (`RefinedSolver`) runs every operator of this guide:

- **TRT, MRT and LES** (`level_coupling.hpp`; methods §14.5, "Other
  collisions"): every level runs
  the same `CollisionModel` with its own $\tau_L$; TRT/MRT keep Λ the same on
  every level (since 0.3.0 with an upper bound at $\tau_L < 0.6$, methods §14.5); the LES filter width is each level's own cell (as in Touil,
  Ricot & Lévêque 2014), so the eddy viscosity in physical units is 4×
  smaller per level. At level interfaces the even and odd non-equilibrium
  parts are rescaled separately, with the local τ when LES is on. The
  LES estimate of τ at an interface leaves out the force term of Π.
- **HRR** works on refined grids since 0.3.0 (§6.6).
- Validation reported by the refined-solver work ([Grid refinement](user-guide/grid-refinement.md);
  `tests/test_refined.cpp`; not re-run for this guide): identical to the
  regular solver without refinement; Poiseuille through a refined band with
  TRT has an error of 8–11·10⁻⁵ of $u_{max}$ at τ = 0.8, 1.5 and 2.5, where
  BGK's grows from 2.4·10⁻⁴ to 1.0·10⁻².

[`example_refined.py`](collision/example_refined.py) runs TRT on a refined
channel.

### 5.6 Scalars

$\nu_t$ acts on the flow. A scalar keeps its diffusivity $D$ unless it is added with
`turbulent_prandtl=Pr_t`. It then diffuses with $D + \nu_t/Pr_t$, with the $\nu_t$ of the flow in the same
cell and step, on regular and refined grids: [scalar guide §2.9](scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model).

---

## 6. HRR: hybrid recursive regularized BGK

```{image} pictures/hrr_rebuild.png
:alt: Four small bar charts of nine numbers each. What is outside the equilibrium after streaming equals the stress, which is kept, plus the rest, which is crossed out. The last chart is rebuilt from the stress alone and looks like it. Below, the stress is sigma times the value from the populations plus one minus sigma times the value from the velocities of the neighbours
:width: 100%
:target: _images/hrr_rebuild.png
```

*The idea for a 2D cell, with one bar per direction. What lies outside the equilibrium is three numbers of stress and
three numbers that carry no flow. HRR drops those three in every step and rebuilds the populations from the stress.
Click the picture to enlarge it.*

HRR (Jacob, Malaspinas & Sagaut 2018) is a BGK collision whose
non-equilibrium part is **thrown away and rebuilt** before it relaxes. What
is rebuilt is only what the Navier–Stokes equations need, the
non-equilibrium stress, plus the third-order terms that follow from it; the
rest of $f_i - f_i^{eq}$, which carries no hydrodynamics and is what makes
BGK blow up at τ ≈ ½, is removed every step. A blend parameter σ
(`hrr_sigma`) mixes the stress read from the populations with a
finite-difference estimate from the velocity field; the second part adds a
little numerical dissipation where the velocity is not smooth.

```python
sim = lf.Solver((N, N, N), tau=tau, collision="hrr", hrr_sigma=0.995)
```

The formulas below are those of `include/lattiflow/detail/cell/hrr.hpp`;
[`check_hrr.py`](collision/check_hrr.py) compares one time step of the code
with an independent NumPy implementation of them (§6.6).

### 6.1 Hermite expansion of the populations

Write the populations as a Hermite series in the velocities $\mathbf c_i$
(Grad's expansion, truncated to the lattice):

$$
f_i = w_i \sum_n \frac{1}{n!\,c_s^{2n}}\, \mathbf a^{(n)} : \mathbf H^{(n)}_i ,
$$

with the Hermite polynomials

$$
H^{(0)}_i = 1,\quad H^{(1)}_{i,\alpha} = c_{i\alpha},\quad
H^{(2)}_{i,\alpha\beta} = c_{i\alpha}c_{i\beta} - c_s^2\delta_{\alpha\beta},
$$
$$
H^{(3)}_{i,\alpha\beta\gamma} = c_{i\alpha}c_{i\beta}c_{i\gamma}
 - c_s^2\left(c_{i\alpha}\delta_{\beta\gamma} + c_{i\beta}\delta_{\alpha\gamma} + c_{i\gamma}\delta_{\alpha\beta}\right),
$$

and the coefficients $\mathbf a^{(n)} = \sum_i \mathbf H^{(n)}_i f_i$. The
polynomials are orthogonal with the weights $w_i$, so each coefficient can be
set on its own. For the equilibrium, $a^{(0)} = \rho$,
$a^{(1)} = \rho\mathbf u$, $a^{(2)} = \rho\mathbf{uu}$,
$a^{(3)} = \rho\mathbf{uuu}$; the first three give the second-order
equilibrium of §2.1.

### 6.2 Regularization and the recursion

The Chapman–Enskog expansion says that, to first order, the
non-equilibrium part of the populations is set by the strain rate alone:

$$
f_i^{neq} \approx f_i^{(1)} = w_i\left[\frac{1}{2c_s^4}\,\mathbf a^{(1)}_1 : \mathbf H^{(2)}_i
 + \frac{1}{6c_s^6}\,\mathbf a^{(3)}_1 : \mathbf H^{(3)}_i\right],
\qquad
a^{(2)}_{1,\alpha\beta} = -\rho c_s^2\tau\,(\partial_\alpha u_\beta + \partial_\beta u_\alpha).
$$

(We write $\mathbf a_1 = \mathbf a^{(2)}_1$ below, "a1" in the code.)
**Regularization** (Latt & Chopard 2006) replaces $f_i - f_i^{eq}$ by its
second-order part, with $\mathbf a_1$ taken from the populations,

$$
\Pi_{\alpha\beta} = \sum_i c_{i\alpha}c_{i\beta}\left(f_i - f_i^{eq} + \tfrac12 F_i\right)
$$

(the $F_i/2$ removes the force from the stress, as for LES, §5).
**Recursive regularization** (Malaspinas 2015; Coreixas et al. 2017) also
keeps the third-order coefficient, which Chapman–Enskog ties to the second
order. Dropping the density-gradient terms (as in those papers),

$$
a^{(3)}_{1,\alpha\beta\gamma} = u_\alpha a_{1,\beta\gamma} + u_\beta a_{1,\alpha\gamma} + u_\gamma a_{1,\alpha\beta},
$$

and the equilibrium gets its third-order coefficient $\rho u_\alpha u_\beta u_\gamma$.
Without these terms the scheme is not Galilean invariant at third order;
with them, the error of the momentum equation is smaller at finite Mach
number (Coreixas et al. 2017), though still $O(u^3)$ for the terms the
lattice cannot hold (§6.3).

### 6.3 The third-order terms each lattice can hold

A lattice with velocities in $\{-1, 0, 1\}$ cannot represent all ten
components of $\mathbf H^{(3)}$. On every lattice here $H_{xxx}$ is zero
($c^3 - 3c_s^2 c = c(c^2 - 1) = 0$). What remains, and what LattiFlow keeps
(`HrrBasis<S>`):

| Lattice | Polynomials $P_k$ kept | Norm $N_k = \sum_i w_i P_k^2$ |
|---|---|---|
| D2Q9 | $H_{xxy}$, $H_{xyy}$ (all its third-order terms) | $2c_s^6$ each |
| D3Q19 | $H_{xxy}+H_{yzz}$, $H_{xzz}+H_{xyy}$, $H_{yyz}+H_{xxz}$ | $2c_s^6$ |
| | $H_{xxy}-H_{yzz}$, $H_{xzz}-H_{xyy}$, $H_{yyz}-H_{xxz}$ | $6c_s^6$ |
| D3Q27 | $H_{xxy}, H_{xxz}, H_{xyy}, H_{yyz}, H_{xzz}, H_{yzz}$ | $2c_s^6$ |
| | $H_{xyz}$ | $c_s^6$ |

On D3Q19, $H_{xxy}$ and $H_{yzz}$ are not orthogonal to each other (both
see the same edge velocities), but their sum and difference are; this is
the choice of Coreixas et al. (2017). D3Q19 has no corner velocities, so
$H_{xyz}$ is zero on it and is dropped. A `static_assert` in `hrr.hpp`
checks, for each lattice, that the $P_k$ are orthogonal to each other and to
$1$, $c_\alpha$ and $c_\alpha c_\beta$ with these norms. The third-order terms
therefore change neither mass, nor momentum, nor stress.

For a symmetric third-order tensor $T$, $[T]_k$ is the matching combination
of its components, for example $[T]_k = T_{xxy} + T_{yzz}$ for
$P_k = H_{xxy} + H_{yzz}$. The full contraction
$\mathbf T:\mathbf H^{(3)}_i/(6c_s^6)$ is then replaced by
$\sum_k P_k(\mathbf c_i)\,[T]_k / N_k$. (For D2Q9 and D3Q27 the two are
identical: $H_{xxy}$ appears three times in the contraction,
$3/(6c_s^6) = 1/N_k$.)

### 6.4 The finite-difference strain and the σ blend

$\Pi$ from the populations contains, besides the viscous stress, numerical
noise of the non-hydrodynamic modes. HRR blends it with the stress computed
from a finite-difference strain rate:

$$
\boxed{a_{1,\alpha\beta} = \sigma\,\Pi_{\alpha\beta}
 - (1 - \sigma)\,\rho c_s^2\tau\left(\partial_\beta u_\alpha + \partial_\alpha u_\beta\right)}
$$

τ (not τ − ½) is right here: it is the Chapman–Enskog value of the
non-equilibrium stress *before* collision; the factor $1 - \omega$ of the
collision then gives the viscosity $c_s^2(\tau - ½)$, as for BGK. With
σ = 1 the scheme is the (projected) recursive regularized BGK; with σ = 0
the stress comes only from the strain rate.

**Where the velocities come from.** LattiFlow runs one fused pull kernel
per step: a cell streams and collides at once, so the neighbours' new
velocities do not exist yet. The kernel reads the neighbours' populations
anyway (they stream into the cell); it takes their velocity at the previous
time step from their post-collision populations $f^*_i(t)$:

$$
\mathbf u(t) = \frac{\sum_i \mathbf c_i f^*_i - \mathbf F/2}{\sum_i f^*_i}
$$

(the collision added $\mathbf F$ to the momentum, §2.3). So the strain lags
the cell by one time step, an $O(\Delta t)$ error that enters with weight
$1 - \sigma$ only. In exchange no velocity field is stored: the populations
remain the whole state, `run(a)` then `run(b)` equals `run(a + b)` bit for
bit, and `set_populations()` and the ECS tools work unchanged. The cost is
$Q$ extra loads per face neighbour ($2dQ$ per cell: 36 for D2Q9, 114 for
D3Q19, 162 for D3Q27), most of them cache hits because the same values are
streamed by the neighbouring cells.

Differences (`velocity_gradient()`), along each axis $b$:

| Neighbours | $\partial_b u_\alpha$ |
|---|---|
| both fluid | $(u_{+1} - u_{-1})/2$ |
| one side fluid, and the next cell on that side | $\pm(-3u_0 + 4u_{\pm1} - u_{\pm2})/2$ |
| one side fluid, the next cell not | $\pm(u_{\pm1} - u_0)$ (first order) |
| neither (a one-cell gap) | 0 |

"Fluid" means not a boundary cell (walls, inlets, outlets, bodies); porous
cells count as fluid, as in the post-processing derivatives. The force at a neighbour is its force of the current step
(`Forcing::at()`: body force, buoyancy, IBM); porous drag is not included.

### 6.5 The collision

Putting it together, with $\omega = 1/\tau$ (`HrrCell::collide()`):

$$
f_i^* = \underbrace{f_i^{eq} + w_i\sum_k \frac{P_k(\mathbf c_i)\,[\rho\mathbf{uuu}]_k}{N_k}}_{\text{third-order equilibrium}}
 + (1 - \omega)\,w_i\left[\frac{\mathbf H^{(2)}_i : \mathbf a_1}{2c_s^4}
 + \sum_k \frac{P_k(\mathbf c_i)\,[\mathbf a^{(3)}_1]_k}{N_k}\right]
 + \frac12 F_i ,
$$

$f_i^{eq}$ and $F_i$ are those of BGK (§2.1, §2.3), and $\rho$, $\mathbf u$
are computed as for BGK.

**Why ½ F and not $(1 - \omega/2)F$.** BGK can be rewritten exactly as

$$
f_i^* = f_i^{eq} + (1 - \omega)\left(f_i - f_i^{eq} + \tfrac12 F_i\right) + \tfrac12 F_i .
$$

The bracket has zero mass and zero momentum (§2.3: $\sum_i \mathbf c_i f_i^{eq}
= \sum_i \mathbf c_i f_i + \mathbf F/2$), and its stress is Π. HRR replaces
exactly this bracket by $f_i^{(1)}$, so the force term stays ½. Keeping BGK's
$(1 - \omega/2)F_i$ next to a regularized bracket would add
$(3 - \omega)\mathbf F/2$ of momentum per step instead of $\mathbf F$: our
first implementation did this, and a force-driven channel then converged to
a profile 33 % off at τ = 0.6 (exact only at τ = 1), on every grid. The
Poiseuille test of §6.6 catches it. In the code $\frac{1}{2c_s^4} = 4.5$ and
$1/N_k = 27/\text{norm}_k$. Mass and momentum are those of BGK exactly; the
stress relaxes as in BGK when σ = 1 and the populations are smooth.

### 6.6 Checks and results

All numbers below were measured on the code of this guide; the scripts are
in [`docs/collision/`](collision/) and the tests in `tests/` and
`python/tests/`.

**Code against formula** ([`check_hrr.py`](collision/check_hrr.py)). One
step of the solver (CPU, double) on a small periodic grid (6 × 5 for D2Q9,
5 × 4 × 4 in 3D) with random populations near a sheared equilibrium and a
body force, against an independent NumPy implementation of §6.1–§6.5 (the
explicit third-order forms of Coreixas et al. 2017, central differences of
the post-collision velocities).
Max $|f^*_{LattiFlow} - f^*_{formula}|$:

| Lattice | σ = 0.995 | σ = 0.5 | σ = 0 |
|---|---|---|---|
| D2Q9 | 5.6·10⁻¹⁷ | 5.6·10⁻¹⁷ | 1.1·10⁻¹⁶ |
| D3Q19 | 1.1·10⁻¹⁶ | 1.1·10⁻¹⁶ | 1.7·10⁻¹⁶ |
| D3Q27 | 6.9·10⁻¹⁷ | 1.1·10⁻¹⁶ | 1.7·10⁻¹⁶ |

```bash
python docs/collision/check_hrr.py      # a few seconds
```

**Poiseuille channel** (D2Q9, H = 16, body force, half-way bounce-back,
steady state; max $|u - u_{exact}|/u_{max}$; from
[`poiseuille.csv`](collision/poiseuille.csv), Fig. 1):

| τ | 0.51 | 0.6 | 0.8 | 0.9 | 1 | 1.5 | 2.5 | 3 |
|---|---|---|---|---|---|---|---|---|
| HRR, σ = 0.995 | 3.80·10⁻³ | 2.86·10⁻³ | 7.81·10⁻⁴ | 2.60·10⁻⁴ | 1.30·10⁻³ | 6.51·10⁻³ | 1.69·10⁻² | 2.21·10⁻² |
| BGK | | 3.70·10⁻³ | | | 1.30·10⁻³ | 1.69·10⁻² | 7.94·10⁻² | 0.127 |

Every HRR value equals, to the 4 digits printed, the formula of §2.4 with

$$
\Lambda_{HRR} = \frac{\tau - ½}{2}, \qquad \text{error} = \frac{|16\Lambda_{HRR} - 3|}{3H^2}.
$$

The reason: a regularized collision rebuilds the odd (third-order)
non-equilibrium moments from the stress, so the odd populations relax at
rate 1, $\tau_- = 1$, and $\Lambda = (\tau - ½)(\tau_- - ½) = (\tau - ½)/2$.
The error is second order in H (test: observed order 2.000 between H = 16
and 32 at τ = 0.6 and τ = 1), zero at τ = 7/8, and grows only linearly with
τ (BGK's grows like τ²). The errors were identical for σ = 1, 0.995, 0.98
and 0.9 (the strain of a Poiseuille flow is linear, so the FD estimate is
exact in the interior). σ = 0 diverged at τ = 2.5.

**Tests** (`tests/test_collision.cpp`, `python/tests/test_collision.py`):

| Test | Result |
|---|---|
| Poiseuille order, τ = 0.8, H = 8 / 16 / 32 (D2Q9), 8 / 16 (D3Q19, D3Q27) | 3.125·10⁻³ / 7.81·10⁻⁴ / 1.95·10⁻⁴ (D2Q9), the same at H = 8 / 16 in 3D: order 2.000, and the H = 16 error equals the formula (7.8125·10⁻⁴) |
| Taylor–Green convergence, L2 error at N = 16 / 32 / 64 | HRR: 1.71·10⁻² / 4.30·10⁻³ / 1.07·10⁻³ on D2Q9, D3Q19 and D3Q27, order 2.01 (BGK, D2Q9: 1.86·10⁻² / 4.68·10⁻³ / 1.16·10⁻³, order 2.01) |
| Taylor–Green decay, 64², U = 0.01, τ = 0.8, 500 steps (D2Q9, D3Q19, D3Q27) | amplitude error 1.09·10⁻³ on all three lattices, CPU and GPU (TRT, MRT: 9.74·10⁻⁴) |
| 3D Taylor–Green, D3Q19 32³, Re 19 200, E/E₀ every 500 steps | stable, monotone decay: 0.519, 0.274, 0.195, 0.112, 0.072, 0.053 (BGK: NaN from the first check) |
| Rejections: LES, σ ∉ [0, 1] (C++ and Python); σ = 0 and 1 accepted | as in §6.8. Not tested: the phase-field and MPI rejections (code paths only) |
| Python: properties, errors, Poiseuille order, mass and shear-wave decay, `run(a)` + `run(b)` = `run(a + b)` | pass (the full Python suite: 162 passed, 2 skipped) |
| Other operators bit-identical to the code before HRR (BGK, TRT, MRT, LES on D2Q9 / D3Q19 / D3Q27, CPU and GPU, 38 arrays) | 38 / 38 bit-identical |

**Stability** ([`stability.py`](collision/stability.py), §7.1): HRR was
stable at the lowest τ tried, τ − ½ = 10⁻⁶, in all three cases (tgv3d
U = 0.05 and 0.1, shear2d), for σ = 1, 0.995, 0.98 and 0. BGK needs
0.0019–0.0038 there, TRT and MRT 0.0020–0.030.

**Under-resolved turbulence** (Fig. 2, 64³, Re 19 200): HRR without any
model was stable to $t^* = 20$ and ended at E/E₀ = 0.177, against 0.180 for
BGK + LES ($C_s$ = 0.17) and 0.129 for TRT + LES; BGK, TRT and MRT without a
model blew up at $t^*$ = 7.0, 5.0 and 2.75. On 32³
([`example_hrr.py`](collision/example_hrr.py)), E/E₀ every 500 steps:
0.519, 0.274, 0.197, 0.114, 0.074. As for LES, these show stability on a
far too coarse grid, not accuracy: no reference solution is compared.

**Speed** (§1 table): in double precision on the test GPU HRR ran at
29 % of BGK (D2Q9) and 20 % (D3Q19), slower than TRT and MRT; in single
precision the measurements are too noisy to rank.

**Refined grids** (since 0.3.0, `tests/test_refined_hrr.cpp`, D2Q9, CPU,
τ = 0.8, level 1 in part of the domain). Without refinement the fields equal
the regular solver's, also with walls, a body force and a buoyant scalar.

| Case, N = 32 / 64 | HRR error | BGK error |
|---|---|---|
| Taylor–Green, one quarter refined (L2) | 4.33·10⁻³ / 1.01·10⁻³, order 2.10 | 4.93·10⁻³ / 1.16·10⁻³ |
| Poiseuille, lower half refined (max) | 2.44·10⁻⁴ / 5.92·10⁻⁵, order 2.04 | – / 1.35·10⁻⁴ |
| Poiseuille, box on the lower wall (max) | 3.43·10⁻⁴ / 7.69·10⁻⁵, order 2.16 | – / 1.35·10⁻⁴ |

A double shear layer at Re = 10⁵ (128 level-0 cells, U = 0.1,
τ − ½ = 3.8·10⁻⁴) through level edges stays stable: the energy falls to 0.983
of its first value at t = 2L/U, where BGK has ended in NaN. An earlier version
had 12 times the error of the uniform grid with an interface along a channel;
it passed BGK's third-order part between the levels, which HRR does not have
(methods §14.5).

### 6.7 Choosing σ

[`hrr_sigma.py`](collision/hrr_sigma.py) runs two cases for
σ = 1, 0.995, 0.98, 0.9, 0.5 and 0 ([`hrr_sigma.csv`](collision/hrr_sigma.csv)):
the 3D Taylor–Green vortex of §8.2 on 32³ at Re 19 200 (under-resolved), and
a resolved 2D Taylor–Green vortex (D2Q9, τ = 0.8, U = 0.64/N, to a quarter
of the viscous time) at N = 16, 32, 64.

| σ | TGV 32³ E/E₀, $t^*$ = 5 | 10 | 20 | 2D L2 error N = 16 | 32 | 64 | order |
|---|---|---|---|---|---|---|---|
| 1 | 0.914 | 0.517 | 0.267 | 1.705·10⁻² | 4.291·10⁻³ | 1.066·10⁻³ | 2.01 |
| 0.995 | 0.911 | 0.508 | 0.270 | 1.707·10⁻² | 4.297·10⁻³ | 1.068·10⁻³ | 2.01 |
| 0.98 | 0.900 | 0.485 | 0.264 | 1.715·10⁻² | 4.318·10⁻³ | 1.073·10⁻³ | 2.01 |
| 0.9 | 0.854 | 0.410 | 0.180 | 1.758·10⁻² | 4.427·10⁻³ | 1.101·10⁻³ | 2.01 |
| 0.5 | 0.724 | 0.307 | 0.079 | 1.994·10⁻² | 5.035·10⁻³ | 1.255·10⁻³ | 2.00 |
| 0 | 0.596 | 0.238 | 0.062 | 2.349·10⁻² | 5.967·10⁻³ | 1.493·10⁻³ | 2.00 |

What this shows:

- **σ sets the numerical dissipation.** Lower σ removes energy faster
  (E/E₀ at $t^*$ = 5 falls from 0.91 to 0.60), and raises the error of a
  resolved flow (+0.1 % at σ = 0.995, +40 % at σ = 0 against σ = 1). The
  order stays 2 for every σ.
- **Every σ was stable** in these runs and in §7.1, including σ = 1. So in
  LattiFlow's tests the stability comes from the regularization (removing
  the non-hydrodynamic modes), not from the finite-difference part.
- **Default: σ = 0.995** (kept). It costs 0.1 % accuracy against σ = 1 and
  is the value used by Jacob et al. (2018) and in the range of later work
  (0.98–0.995); the small FD part is a safeguard for cases our tests do
  not cover (sharper gradients, higher Mach number, long runs). Jacob et
  al. (2018) introduced the hybrid to add dissipation where pure recursive
  regularization (σ = 1) is not robust enough; we have not reproduced such
  a case.
- Use **0.98–0.995** in general; σ = 1 for the least dissipation on smooth
  flows; σ ≤ 0.9 only if you want extra dissipation and accept the loss of
  accuracy (it acts like an implicit subgrid model, not a calibrated one).

### 6.8 Pitfalls and limits

- **Not with LES.** `smagorinsky > 0` with HRR is rejected
  (`ValueError` / `std::invalid_argument`); HRR's own dissipation plays that
  role. Not with the phase field (`std::logic_error`), not in the MPI solver
  with more than one rank (the strain needs two cells across a slab
  boundary, the solver exchanges one).
- **σ outside [0, 1]** is rejected.
- **One-step lag** of the strain (§6.4): the finite-difference part is the
  strain of the previous step. Harmless for σ near 1; for σ well below 1 in
  fast transients it adds an $O(\Delta t)$ error.
- **Walls.** Next to a wall the strain is one-sided, first order where the
  fluid is one cell thick. With σ close to 1 this barely matters; the wall
  error of half-way bounce-back is then close to BGK's (it moves with τ,
  §2.4, see §6.6), not TRT's.
- **Porous zones**: run, but the third-order equilibrium is not divided by
  the porosity, and the neighbours' drag is left out of their velocity.
  Not validated.
- **Initial state.** The first step takes the strain from the populations
  you set (`set_fields()` sets $f = f^{eq}$, so the velocities are those you
  gave).
- **Speed.** About 2× the arithmetic of BGK plus the neighbour loads (§1
  speed table).

---

## 7. Stability and accuracy

### 7.1 How close to τ = ½?

[`stability.py`](collision/stability.py) finds the smallest stable
$\tau - ½$ by bisection, for two periodic flows at fixed velocity U:

- **tgv3d**: 3D Taylor–Green vortex, D3Q19 32³, run to $t^* = tUk = 20$ (1019
  steps at U = 0.1). It becomes turbulent and its small scales are not
  resolved: the hard case.
- **shear2d**: double shear layer (Minion & Brown 1997), D2Q9 128², shear
  layers of thickness 1/80 of the box, run to t = 1 box/U (1280 steps).

"Stable" = finite velocities and a mean kinetic energy never more than 1 %
above the initial value, at 20 checks per run. The bisection assumes that
stability is monotone in τ (spot checks at τ − ½ = 0.01, 0.02, 0.05 agreed,
except where noted). The result holds for these run lengths only.

Smallest stable τ − ½ (from [`stability.csv`](collision/stability.csv);
the bisection resolves about 2 % in τ − ½):

| Operator | tgv3d, U = 0.05 | tgv3d, U = 0.1 | shear2d, U = 0.1 |
|---|---|---|---|
| BGK | 0.0019 | 0.0038 | 0.0020 |
| TRT, Λ = 1/4 | 0.0040 | 0.0081 | 0.0039 |
| TRT, Λ = 3/16 | 0.0039 | 0.0079 | 0.0034 |
| TRT, Λ = 1/12 | 0.0035 | 0.0070 | 0.0020 |
| MRT, Λ = 3/16 | 0.0037 | 0.0074 | 0.027 |
| MRT, Λ = 1/4 | 0.0038 | 0.0077 | 0.030 |
| BGK + LES, $C_s$ = 0.17 | ≤ 10⁻⁶ | ≤ 10⁻⁶ | ≤ 10⁻⁶ |
| HRR, σ = 1, 0.995, 0.98 and 0 | ≤ 10⁻⁶ | ≤ 10⁻⁶ | ≤ 10⁻⁶ |

Extra runs (not in the CSV): TRT with Λ = 0.01 needed 0.0045 (tgv3d,
U = 0.1) and 0.0074 (shear2d); Λ = 0.001 needed 0.0038 and 0.0030.

```bash
python docs/collision/stability.py            # all cases, a few minutes on a GPU
python docs/collision/stability.py tgv3d      # one case
```

What this shows:

- **LES is what makes τ ≈ ½ work.** BGK + LES ($C_s = 0.17$) was stable at
  the lowest τ tried, τ − ½ = 10⁻⁶, in all three cases.
- **Without LES, BGK was the most stable.** TRT and MRT needed about twice
  the τ − ½ of BGK in the Taylor–Green vortex; in the shear layer MRT needed
  13× (0.027 vs 0.002), and MRT was still unstable at τ − ½ = 0.02 while
  stable at 0.05. This goes against the common advice that TRT (Λ = 1/4) and
  MRT are "more stable". The likely reason (hypothesis): with Λ fixed,
  $\tau_- - ½ = \Lambda/(\tau - ½)$ grows without bound as τ → ½, so the odd
  non-equilibrium modes (and in MRT the energy-flux and ghost moments) are
  almost not damped. BGK damps them at $\omega \approx 2$. Smaller Λ helped
  a little in some cases (Λ = 1/12, Λ = 0.001), not in all (Λ = 0.01 in the
  shear layer: 0.0074).
- **Λ = 1/4 vs 3/16**: no measurable difference in stability here.
- The required τ − ½ roughly doubles from U = 0.05 to U = 0.1 for every
  operator (Taylor–Green): the limit is on the grid Reynolds number $U/\nu$,
  not on τ alone.

- **HRR** was also stable at τ − ½ = 10⁻⁶ in all three cases, for every σ
  tried (§6.6, §6.7), without a subgrid model.

So: choose TRT/MRT for accuracy at walls, and LES (with any of them) or HRR
for stability near τ = ½.

### 7.2 The velocity limit (Mach number)

The equilibrium of §2.1 is a second-order expansion in $\mathbf u$. Its
errors grow with the Mach number $Ma = |\mathbf u|/c_s = \sqrt3\,|\mathbf u|$:

- The momentum equation has an error term of order $u^3$ (the missing
  third-order equilibrium terms), which is $O(Ma^2)$ relative to the
  viscous stress. Compressibility errors are also $O(Ma^2)$.
- Keep $|\mathbf u| \lesssim 0.1$ (Ma ≲ 0.17) for accurate results; up to
  about 0.15–0.2 can run, with larger errors. None of the operators here
  changes this: TRT, MRT and LES change how fast the non-equilibrium relaxes,
  not the equilibrium.
- The stability limit tightens with U at fixed τ (§7.1): doubling U doubled
  the smallest stable τ − ½.

To lower the Mach number at a fixed Reynolds number, lower U and lower ν
(τ closer to ½) together, or refine the grid.

---

## 8. Validation

### 8.1 Tests in the repository

`tests/test_collision.cpp` (`./build/release/test_collision`) and
`python/tests/test_collision.py` (`pytest python/tests/test_collision.py`).
Numbers from the `build/trt` build of 12 December 2026 (all checks
passed; the Python tests: 7 passed):

(The HRR tests were added later; their numbers, from the build of this
guide's §6, are in §6.6. In that build the same file passes every check above
with the numbers below unchanged.)

**Poiseuille channel** (H = 16, body force, half-way bounce-back; max
$|u - u_{exact}|/u_{max}$):

| Lattice, operator | τ = 0.6 | τ = 1 | τ = 1.5 | τ = 2.5 |
|---|---|---|---|---|
| D2Q9 BGK | 3.70·10⁻³ | 1.30·10⁻³ | 1.69·10⁻² | 7.94·10⁻² |
| D2Q9 TRT (Λ = 3/16) | 9.4·10⁻¹² | 2.5·10⁻¹¹ | 2.0·10⁻¹¹ | 1.9·10⁻¹¹ |
| D2Q9 MRT | 5.0·10⁻¹⁰ | 6.1·10⁻¹¹ | 5.2·10⁻¹¹ | 1.0·10⁻¹⁰ |
| D3Q19 TRT | 1.2·10⁻¹¹ | 2.4·10⁻¹¹ | 1.4·10⁻¹¹ | 2.3·10⁻¹¹ |
| D3Q19 MRT | 4.0·10⁻⁹ | 2.5·10⁻¹¹ | 4.2·10⁻¹¹ | 7.3·10⁻¹¹ |
| D3Q27 TRT | 2.3·10⁻¹¹ | 1.4·10⁻¹¹ | 4.5·10⁻¹¹ | 5.9·10⁻¹² |

**Other checks:**

| Test | Result |
|---|---|
| Taylor–Green decay (64², U = 0.01, τ = 0.8, 500 steps): TRT and MRT on D2Q9 / D3Q19, TRT on D3Q27 | amplitude error 9.74·10⁻⁴ in every case; CPU and GPU identical (max difference 0) |
| TRT with Λ = (τ − ½)² vs BGK | max difference 3.4·10⁻¹⁶ |
| LES with $C_s$ = 0 vs default BGK | populations bit-identical |
| 3D Taylor–Green, D3Q19 32³, Re = 19 200 (τ = 0.5005), E/E₀ after 500, 1000, … 3000 steps | BGK: NaN from the first check. BGK + LES (0.17): 0.386, 0.168, 0.124, 0.079, 0.048, 0.032. TRT + LES (0.17): 0.366, 0.119, 0.063, 0.042, 0.031, 0.024 |
| MRT on D3Q27 | rejected (`std::invalid_argument`) |
| Python: defaults and properties, errors, Poiseuille TRT/MRT < 10⁻⁸ at τ = 0.7, 2 (D2Q9) and 1.5 (D3Q19), BGK error grows with τ, LES off = BGK, LES adds viscosity | 7 passed |

(The `build/trt` build predates refined-grid collisions, so its
`test_collision` also checks that `RefinedSolver` rejects TRT; the current
source checks that it rejects MRT on D3Q27 instead.)

Code against formula ([`check_operator.py`](collision/check_operator.py)):
one collision step of LattiFlow and an independent NumPy implementation of
the formulas in §2–§5 (MRT as the full matrix product), random populations,
body force, τ = 0.7:

| Lattice | BGK | BGK + LES | TRT | TRT + LES | MRT | MRT + LES |
|---|---|---|---|---|---|---|
| D2Q9 | 2.2·10⁻¹⁶ | 1.7·10⁻¹⁶ | 1.7·10⁻¹⁶ | 1.7·10⁻¹⁶ | 1.1·10⁻¹⁶ | 1.1·10⁻¹⁶ |
| D3Q19 | 5.6·10⁻¹⁷ | 5.6·10⁻¹⁷ | 5.6·10⁻¹⁷ | 5.6·10⁻¹⁷ | 1.1·10⁻¹⁶ | 1.1·10⁻¹⁶ |

(max $|f^*_{LattiFlow} - f^*_{formula}|$; the LES term itself changes $f^*$ by
2–6·10⁻⁶ here, so it is tested.)

### 8.2 Figures

**Figure 1 — Poiseuille wall error against τ.** D2Q9 channel, H = 16,
half-way bounce-back, body force, steady state. Dashed lines: the formula
$|16\Lambda - 3|/(3H^2)$ of §2.4 (for HRR with $\Lambda = (\tau - ½)/2$, §6.6).

![Poiseuille error vs tau](collision/poiseuille.png)

```bash
python docs/collision/poiseuille.py          # runs (about a minute on one CPU core), writes the CSV and PNG
python docs/collision/poiseuille.py --plot   # redraw from poiseuille.csv
```

- BGK follows the formula to 4 digits: 3.7·10⁻³ at τ = 0.6, zero at
  τ = 0.933, 7.9·10⁻² at τ = 2.5, 0.127 at τ = 3.
- TRT with Λ = 3/16: ≤ 6·10⁻¹¹ for every τ (round-off of the slow
  convergence; $u \sim 10^{-4}$).
- TRT with Λ = 1/4: 1.302·10⁻³ for every τ, $= 1/768$ as predicted: the wall
  error is fixed by Λ, not by τ.
- MRT (Λ = 3/16): ≤ 6·10⁻¹⁰ for τ ≥ 0.6; 2.5·10⁻⁸ at 0.55 and 4.4·10⁻⁶ at
  0.51 (§4.3).
- HRR (σ = 0.995) follows its formula to 4 digits: 3.8·10⁻³ at τ = 0.51,
  zero at τ = 0.875, 2.2·10⁻² at τ = 3 (§6.6).

**Figure 2 — 3D Taylor–Green vortex at Re = 19 200.** D3Q19, 64³, U = 0.1,
Re = UN/ν = 19 200 (τ = 0.501), to $t^* = tUk = 20$. The grid is far too
coarse for this Re (a DNS needs 512³ or more): energy piles up at the grid
scale.

![Taylor-Green kinetic energy](collision/taylor_green_les.png)

```bash
python docs/collision/taylor_green_les.py          # seven runs of 2037 steps on 64^3; minutes on a GPU
python docs/collision/taylor_green_les.py --plot   # redraw from taylor_green_les.csv
```

A shorter script for the same case, with `Simulation` and an animation, is
[examples/taylor_green_turbulence.py](../examples/taylor_green_turbulence.py).
It uses the bound on Λ of §3.2: there MRT runs to the end with 48³ cells, unlike below.

E is the mean kinetic energy, sampled 80 times per run; × marks the last
sample before a blow-up.

| Run | Result |
|---|---|
| BGK | energy grows from $t^* \approx 6$ (1.84 E₀ at $t^*$ = 6.7), then NaN |
| TRT, Λ = 3/16 (no LES) | blows up at $t^* \approx 5$ |
| MRT, Λ = 3/16 (no LES) | blows up at $t^* \approx 2.7$ |
| BGK + LES, $C_s$ = 0.17 | stable, E/E₀ = 0.180 at $t^*$ = 20 |
| TRT + LES, $C_s$ = 0.17 | stable, E/E₀ = 0.129 |
| TRT + LES, $C_s$ = 0.1 | stable, E/E₀ = 0.125 |
| HRR, σ = 0.995 (no LES) | stable, E/E₀ = 0.177 |

Without a model BGK, TRT and MRT blow up, TRT and MRT earlier than BGK
(as in §7.1). With LES all runs are stable and decay smoothly, and so is HRR
without a model. These are
stability results on a far too coarse grid, not accurate LES: the decay
curves are not compared with a reference solution here, and they depend on
$C_s$ and on the operator (TRT + LES dissipates faster than BGK + LES up to
$t^* \approx 12$).

---

## 9. Usage: Python and C++

Every snippet below is a file in [`docs/collision/`](collision/) and was run
for this guide (Python with `build/trt`; output shown).

### 9.1 Python

**BGK** (default) — [`example_bgk.py`](collision/example_bgk.py):

```python
import lattiflow as lf

sim = lf.Solver((128, 128), tau=0.6)                   # collision="bgk" is the default
lid = sim.add_boundary("wall", velocity=(0.1, 0.0))
wall = sim.add_boundary("wall")
ids = sim.geometry
ids[0, :] = ids[-1, :] = ids[:, 0] = wall              # left, right, bottom walls
ids[1:-1, -1] = lid                                    # moving lid at the top
sim.geometry = ids
sim.run(20000)
```

**TRT** — [`example_trt.py`](collision/example_trt.py), a channel whose walls
are exact for any τ:

```python
H, G, tau = 16, 1e-6, 1.5
sim = lf.Solver((4, H + 2), tau=tau, collision="trt", trt_lambda=3 / 16)
wall = sim.add_boundary("wall")
ids = sim.geometry
ids[:, 0] = ids[:, -1] = wall
sim.geometry = ids
sim.body_force = (G, 0.0)
sim.run(int(6 * H * H / sim.viscosity))
# -> max error / u_max = 2.0e-11   (BGK: 1.7e-2)
```

**MRT** — [`example_mrt.py`](collision/example_mrt.py) (D2Q9 or D3Q19 only):

```python
sim = lf.Solver((32, 32, 32), tau=0.51, collision="mrt")          # trt_lambda sets the odd moments
sim.set_fields(rho, u)                                            # a 3D Taylor-Green vortex
sim.run(1000)
```

**LES** — [`example_les.py`](collision/example_les.py), works with any
`collision`:

```python
tau = 0.5 + 3 * U * N / Re                                        # 0.5005 for Re = 19 200, N = 32
sim = lf.Solver((N, N, N), tau=tau, collision="trt", smagorinsky=0.17)
# E / E0 after 500, 1000, ... steps: 0.365 0.120 0.063 0.042 0.031
```

**HRR** — [`example_hrr.py`](collision/example_hrr.py), the same vortex
without a subgrid model (§6):

```python
sim = lf.Solver((N, N, N), tau=tau, collision="hrr", hrr_sigma=0.995)
# E / E0 after 500, 1000, ... steps: 0.5189 0.2742 0.1967 0.1142 0.0735
```

**Refined grid** — [`example_refined.py`](collision/example_refined.py) (§5.5):

```python
sim = lf.RefinedSolver((32, 32), tau=0.8, collision="trt", trt_lambda=3 / 16)
```

Properties: `sim.collision` ("bgk" / "trt" / "mrt" / "hrr"),
`sim.trt_lambda`, `sim.smagorinsky`, `sim.hrr_sigma`, `sim.viscosity`
(molecular ν only). Errors: an unknown name, MRT on D3Q27,
`trt_lambda <= 0`, `smagorinsky < 0`, `hrr_sigma` outside [0, 1] or HRR
with `smagorinsky > 0` raise `ValueError`.

Run all of them:

```bash
for f in bgk trt mrt les hrr refined; do python docs/collision/example_$f.py; done
```

### 9.2 C++

[`collision_example.cpp`](collision/collision_example.cpp) runs the channel
with all five choices:

```cpp
lattiflow::Config cfg;
cfg.lattice = lattiflow::Lattice::D2Q9;
cfg.nx = 2; cfg.ny = 18; cfg.tau = 1.5;

cfg.collision = lattiflow::Collision::BGK;      // 1. BGK (default)
cfg.collision = lattiflow::Collision::TRT;      // 2. TRT
cfg.trt_lambda = 3.0 / 16.0;
cfg.collision = lattiflow::Collision::MRT;      // 3. MRT (D2Q9, D3Q19)
cfg.collision = lattiflow::Collision::TRT;      // 4. TRT + LES
cfg.smagorinsky = 0.15;
cfg.collision = lattiflow::Collision::HRR;      // 5. HRR (no LES)
cfg.smagorinsky = 0.0; cfg.hrr_sigma = 0.995;
auto sim = lattiflow::make_solver(cfg);
```

`lattiflow::parse_collision("trt")` turns a string ("bgk"/"srt", "trt",
"mrt", "hrr") into the enum; `lattiflow::to_string(cfg.collision)` goes back. Build
and run (against the build made by `scripts/build.sh`; your own code needs
only the header and the `lattiflow::lattiflow` CMake target):

```bash
bash docs/collision/build_cpp.sh build/release
./build/release/collision_example
```

Output:

```
BGK        : error 1.69e-02
TRT 3/16   : error 2.00e-11
MRT        : error 5.18e-11
TRT + LES  : error 1.08e-06 (the eddy viscosity changes the profile)
HRR        : error 6.51e-03
```

(HRR: the formula of §6.6 with τ = 1.5, H = 16.)

---

## 10. Debugging and pitfalls

- **Is my set-up right?** Run TRT with $\Lambda = (\tau - ½)^2$: it must
  equal BGK to round-off. Run a Poiseuille channel with TRT, Λ = 3/16: it
  must be exact for every τ.
- **The default is untouched.** With `collision="bgk"` and `smagorinsky=0`
  LattiFlow runs the plain BGK kernel (tag `BgkOnly`): results are
  bit-identical to older versions. Any other choice compiles a second kernel
  (`CollisionModel`); the first `run()` may take longer.
- **Results change with τ at a fixed grid.** With BGK and bounce-back walls
  the wall moves with τ (§2.4). Switch to TRT, Λ = 3/16.
- **TRT is not a cure for blow-up.** If BGK blows up near τ = ½, expect the same of
  TRT or MRT without LES (§7.1, measured without the bound on Λ of §3.2). Add LES, lower U, or refine.
- **MRT in 2D shear layers near τ = ½** was the least stable choice in our
  tests (§7.1). Prefer TRT or BGK + LES.
- **Λ is not ω₋.** `trt_lambda` is the product
  $(\tau_+ - ½)(\tau_- - ½)$. Small τ − ½ would make $\tau_-$ large:
  τ = 0.51 with Λ = 3/16 gives $\tau_- = 19.25$; with the bound (§3.2) it is 0.8.
- **Λ = 1/4 at τ = 1 is BGK** ($\tau_- = \tau_+ = 1$).
- **The LES viscosity is not reported.** `viscosity` is the molecular ν.
  To see ν_t, compute Π from `populations()` and the equilibrium, as in
  `check_operator.py`.
- **LES changes laminar results.** Turn it off ($C_s = 0$) for laminar
  validation cases.
- **CPU vs GPU.** TRT and MRT give identical results on CPU and GPU in the
  Taylor–Green test of `test_collision` (difference 0). LES was not compared
  between CPU and GPU for this guide.
- **D3Q27 + MRT** raises an error; use TRT.
- **Speed in double precision on GeForce / workstation GPUs.** TRT, MRT and
  LES do more arithmetic per cell; on GPUs with weak FP64 they can be 2–4×
  slower than BGK in double (§1). In single precision the cost is small.
  Single precision loses accuracy at very low Mach number ([notes on scalars](user-guide/scalars.md)).
- **NaN after a few hundred steps**: τ too close to ½ for the velocity and
  grid (§7), or $|\mathbf u| > 0.15$ somewhere (§7.2). Check `velocity()`
  before the blow-up.

---

## 11. References

Bibliographic data were checked against Crossref / OpenAlex (DOI lookups).
"Content" notes say what was checked in the paper itself.

1. Bhatnagar, P. L., Gross, E. P. & Krook, M. (1954). A model for collision
   processes in gases. I. Small amplitude processes in charged and neutral
   one-component systems. *Phys. Rev.* **94**(3), 511–525.
   doi:10.1103/PhysRev.94.511
2. Brachet, M. E., Meiron, D. I., Orszag, S. A., Nickel, B. G., Morf, R. H. &
   Frisch, U. (1983). Small-scale structure of the Taylor–Green vortex. *J.
   Fluid Mech.* **130**, 411–452. doi:10.1017/S0022112083001159
3. Coreixas, C., Wissocq, G., Puigt, G., Boussuge, J.-F. & Sagaut, P. (2017).
   Recursive regularization step for high-order lattice Boltzmann methods.
   *Phys. Rev. E* **96**, 033306. doi:10.1103/PhysRevE.96.033306 — title,
   authors and DOI checked; content: the D3Q19 third-order basis of §6.3
   follows it, checked against the code by `check_hrr.py`, not against the
   paper's full text.
4. Deardorff, J. W. (1970). A numerical study of three-dimensional turbulent
   channel flow at large Reynolds numbers. *J. Fluid Mech.* **41**(2),
   453–480. doi:10.1017/S0022112070000691 — content: the $C_s \approx 0.1$
   attribution was not checked.
5. d'Humières, D. & Ginzburg, I. (2009). Viscosity independent numerical
   errors for lattice Boltzmann models: from recurrence equations to "magic"
   collision numbers. *Comput. Math. Appl.* **58**(5), 823–840.
   doi:10.1016/j.camwa.2009.02.008
6. d'Humières, D., Ginzburg, I., Krafczyk, M., Lallemand, P. & Luo, L.-S.
   (2002). Multiple-relaxation-time lattice Boltzmann models in three
   dimensions. *Phil. Trans. R. Soc. Lond. A* **360**(1792), 437–451.
   doi:10.1098/rsta.2001.0955 — content: the rates of §4.3 were checked
   through a secondary source quoting the paper.
7. Ginzburg, I. (2012). Truncation errors, exact and heuristic stability
   analysis of two-relaxation-times lattice Boltzmann schemes for anisotropic
   advection-diffusion equation. *Commun. Comput. Phys.* **11**(5), 1439–1502.
   doi:10.4208/cicp.211210.280611a — content: the values 1/12 and 1/6 not
   checked in the full text.
8. Ginzburg, I., d'Humières, D. & Kuzmin, A. (2010). Optimal stability of
   advection-diffusion lattice Boltzmann models with two relaxation times for
   positive/negative equilibrium. *J. Stat. Phys.* **139**(6), 1090–1143.
   doi:10.1007/s10955-010-9969-9
9. Ginzburg, I., Verhaeghe, F. & d'Humières, D. (2008). Study of simple
   hydrodynamic solutions with the two-relaxation-times lattice Boltzmann
   scheme. *Commun. Comput. Phys.* **3**(3), 519–581.
   doi:10.4208/cicp.2008.v3.p519
10. Ginzburg, I., Verhaeghe, F. & d'Humières, D. (2008). Two-relaxation-time
    lattice Boltzmann scheme: about parametrization, velocity, pressure and
    mixed boundary conditions. *Commun. Comput. Phys.* **3**(2), 427–478.
    doi:10.4208/cicp.2008.v3.p427
11. Guo, Z., Zheng, C. & Shi, B. (2002). Discrete lattice effects on the
    forcing term in the lattice Boltzmann method. *Phys. Rev. E* **65**,
    046308. doi:10.1103/PhysRevE.65.046308
12. He, X., Zou, Q., Luo, L.-S. & Dembo, M. (1997). Analytic solutions of
    simple flows and analysis of nonslip boundary conditions for the lattice
    Boltzmann BGK model. *J. Stat. Phys.* **87**(1–2), 115–136.
    doi:10.1007/BF02181482 — content: not read in full; the slip formula of
    §2.4 was checked numerically.
13. Hou, S., Sterling, J., Chen, S. & Doolen, G. D. (1996). A lattice
    Boltzmann subgrid model for high Reynolds number flows. In *Pattern
    Formation and Lattice Gas Automata*, Fields Inst. Commun. **6**, 151–166.
    arXiv:comp-gas/9401004 — content: the closed-form local strain from the
    non-equilibrium stress was checked in the preprint.
14. Jacob, J., Malaspinas, O. & Sagaut, P. (2018). A new hybrid recursive
    regularised Bhatnagar–Gross–Krook collision model for lattice Boltzmann
    method-based large eddy simulation. *J. Turbulence* **19**, 1051–1076.
    doi:10.1080/14685248.2018.1540879 — title, authors, year and DOI checked;
    volume and pages unverified; content: the σ range quoted in §6.7 not
    checked in the full text.
15. Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. & Viggen,
    E. M. (2017). *The Lattice Boltzmann Method: Principles and Practice*.
    Springer. doi:10.1007/978-3-319-44649-3 — a textbook covering all of the
    above.
16. Kuzmin, A., Ginzburg, I. & Mohamad, A. A. (2011). The role of the kinetic
    parameter in the stability of two-relaxation-time advection–diffusion
    lattice Boltzmann schemes. *Comput. Math. Appl.* **61**(12), 3417–3442.
    doi:10.1016/j.camwa.2010.07.036
17. Lallemand, P. & Luo, L.-S. (2000). Theory of the lattice Boltzmann method:
    dispersion, dissipation, isotropy, Galilean invariance, and stability.
    *Phys. Rev. E* **61**(6), 6546–6562. doi:10.1103/PhysRevE.61.6546 —
    content: the rates of §4.3 were checked through a secondary source quoting
    the paper.
18. Latt, J. & Chopard, B. (2006). Lattice Boltzmann method with regularized
    pre-collision distribution functions. *Math. Comput. Simul.* **72**,
    165–168. doi:10.1016/j.matcom.2006.05.017 — title, authors, year and DOI
    checked; volume and pages unverified.
19. Lilly, D. K. (1967). The representation of small-scale turbulence in
    numerical simulation experiments. *Proc. IBM Scientific Computing
    Symposium on Environmental Sciences*, 195–210. doi:10.5065/D62R3PMM (NCAR
    copy) — page numbers not checked.
20. Malaspinas, O. (2015). Increasing stability and accuracy of the lattice
    Boltzmann scheme: recursivity and regularization. arXiv:1505.06900 —
    title, author and year checked.
21. Minion, M. L. & Brown, D. L. (1997). Performance of under-resolved
    two-dimensional incompressible flow simulations, II. *J. Comput. Phys.*
    **138**, 734–765. doi:10.1006/jcph.1997.5843 — volume and pages not
    checked.
22. Pope, S. B. (2000). *Turbulent Flows*. Cambridge University Press.
    doi:10.1017/CBO9780511840531
23. Qian, Y. H., d'Humières, D. & Lallemand, P. (1992). Lattice BGK models for
    Navier–Stokes equation. *Europhys. Lett.* **17**(6), 479–484.
    doi:10.1209/0295-5075/17/6/001
24. Smagorinsky, J. (1963). General circulation experiments with the primitive
    equations: I. The basic experiment. *Mon. Weather Rev.* **91**(3), 99–164.
    doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2
25. Touil, H., Ricot, D. & Lévêque, E. (2014). Direct and large-eddy
    simulation of turbulent flows on composite multi-resolution grids by the
    lattice Boltzmann method. *J. Comput. Phys.* **256**, 220–233.
    doi:10.1016/j.jcp.2013.07.037
26. Van Driest, E. R. (1956). On turbulent flow near a wall. *J. Aeronaut.
    Sci.* **23**(11), 1007–1011. doi:10.2514/8.3713
27. Yu, Y., Qin, Z., Chen, S., Shu, S. & Yuan, H.-Z. (2023).
    Two-relaxation-time regularized lattice Boltzmann model for Navier–Stokes
    equations. arXiv:2312.10318 — content: its Eq. (60), the slip formula of
    §2.4, was checked numerically (Fig. 1), not its derivation.

---

**Files in [`docs/collision/`](collision/)**

| File | What it does |
|---|---|
| `check_operator.py` | One LattiFlow collision vs the formulas of this guide (§8.1) |
| `mrt_matrix.py` | Prints the MRT matrices and equilibrium moments (§4); no LattiFlow needed |
| `check_hrr.py` | One HRR step vs the formulas of §6 (§6.6) |
| `hrr_sigma.py`, `hrr_sigma.csv` | What σ changes (§6.7) |
| `poiseuille.py`, `.csv`, `.png` | Figure 1 |
| `taylor_green_les.py`, `.csv`, `.png` | Figure 2 |
| `stability.py`, `stability.csv` | Smallest stable τ (§7.1) |
| `speed.py`, `speed.csv` | MLUPS of each operator (§1) |
| `example_*.py`, `collision_example.cpp`, `build_cpp.sh` | Usage (§9) |
