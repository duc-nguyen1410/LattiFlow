# Post-processing in LattiFlow: a guide

A simulation gives you populations, density and velocity on a grid. What
you usually want is something else: a wall shear stress, a vortex to look
at, a dissipation rate, a Nusselt number, a mean profile, a spectrum. This
guide explains how LattiFlow computes these, and why each formula is the
one it is:

- **velocity gradients** from finite differences and from the populations
  (§2);
- **vortex criteria**: vorticity, Q, λ2, Δ, Liutex, Ω and Ω_R (§3);
- **reductions**: integrals, means, maxima, kinetic energy, enstrophy and
  dissipation, and what they do with wall cells (§4);
- the **Nusselt number** in its four forms (§5);
- **time averages**, Reynolds stresses and covariances (§6);
- **spectra, PDFs and time signals** in `lattiflow.post` (§7);
- **VTK output** of all of these (§8).

Each part starts from the problem and builds the method step by step.
Every formula is the one the code uses: each section names the file and
function. Every number and figure comes from a script in
[`docs/post/`](post/), which checks the code against NumPy or an exact
answer, to round-off or to the stated order.

Short versions of this material: [methods §19](methods.md#19-post-processing),
[algorithms/derivatives.md](algorithms/derivatives.md),
[algorithms/reductions.md](algorithms/reductions.md) and
[algorithms/statistics.md](algorithms/statistics.md).

**Contents**

1. [Overview](#1-overview)
2. [Velocity gradients](#2-velocity-gradients)
3. [Vortex criteria](#3-vortex-criteria)
4. [Reductions, energy and dissipation](#4-reductions-energy-and-dissipation)
5. [The Nusselt number](#5-the-nusselt-number)
6. [Time averages](#6-time-averages)
7. [Spectra, PDFs and time signals](#7-spectra-pdfs-and-time-signals)
8. [VTK output of derived fields](#8-vtk-output-of-derived-fields)
9. [Usage: Python and C++](#9-usage-python-and-c)
10. [Pitfalls and debugging](#10-pitfalls-and-debugging)
11. [Where the code differs from the literature](#11-where-the-code-differs-from-the-literature)
12. [References](#12-references)

**Running the scripts.** Build LattiFlow first ([Installation](getting-started/installation.md)), then
run from the repository root inside the conda environment:

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
export PYTHONPATH=$PWD/build/release/python        # the Python module of your build
export OMP_NUM_THREADS=4
python docs/post/gradients.py                      # stencils, orders, strain rate (Fig. 1)
```

The scripts use the GPU if LattiFlow was built with one (set
`LATTIFLOW_DEVICE=cpu` to force the CPU). Each prints `PASS`/`FAIL` lines
and exits with status 1 if a check fails. `reductions.py` also runs in single
precision and needs a build with single precision (`-DLATTIFLOW_SINGLE_PRECISION=ON`, see
[Installation](getting-started/installation.md)).

| Script | What it does | Time (GPU) |
|---|---|---|
| [`gradients.py`](post/gradients.py) | stencils vs NumPy, orders, wall shear, strain rate from moments (Fig. 1) | 20 s |
| [`vortex_criteria.py`](post/vortex_criteria.py) | the seven criteria vs NumPy, Burgers vortex, Taylor–Green (Fig. 2) | 40 s |
| [`reductions.py`](post/reductions.py) | every reduction vs NumPy, the energy budget (Fig. 3) | 70 s |
| [`nusselt.py`](post/nusselt.py) | the four Nusselt forms, Rayleigh–Bénard vs Clever & Busse (Fig. 4) | 15 s |
| [`averaging.py`](post/averaging.py) | shifted sums, Reynolds stresses, start/stop/reset (Fig. 5) | 10 s |
| [`spectra.py`](post/spectra.py) | prescribed spectrum, Parseval, windows, aliasing, PDFs (Fig. 6) | 10 s |
| [`vtk_extra.py`](post/vtk_extra.py) | reads the .vti back and compares with `derived()` | 5 s |
| [`example_usage.py`](post/example_usage.py), [`post_example.cpp`](post/post_example.cpp) | the usage examples of §9 | seconds |

Each figure script writes a CSV (or .npz) file and a PNG next to itself;
`--plot` redraws the figure without running.

**Units.** With `lf.Simulation` the same calls take metres and seconds and return SI units
([Post-processing in brief](user-guide/post-processing.md)). This guide uses `lf.Solver`, where
everything is in lattice units, $\Delta x = \Delta t = 1$, unless
you pass a grid spacing `dx`. Derivatives then scale with $1/\Delta x$ and
integrals with $\Delta x^d$.

---

## 1. Overview

All post-processing runs on the device that runs the solver (GPU or CPU),
in double precision, even when the populations are single precision. There
are three layers:

| Layer | Where | What |
|---|---|---|
| derived fields | `Solver::derived` / `device_derived` (`derived_post()` in `detail/output/grid_post.hpp`), kernels in `detail/output/derivatives.hpp` | fields on the grid: gradients, vorticity, criteria, dissipation, … |
| reductions | `Solver::reduce` (`reduce_field()` in `detail/output/grid_post.hpp`), kernels in `detail/output/reductions.hpp` | numbers: integrals, means, maxima, plane averages, Nusselt |
| statistics | `python/lattiflow/post.py` | spectra, PDFs, moments, time signals (NumPy or CuPy) |

Every derived field has a name ("vorticity", "q_criterion",
"avg:velocity", …). The same name works in `derived()`, in reductions
(`sim.integrate("dissipation")`), in averaging (`start_averaging(["vorticity"])`)
and in VTK output (`extra=("vorticity",)`). A derived field is computed on
fluid cells only; **solid cells get 0**. Porous cells (ids ≥ 128) count as
fluid.

```{image} pictures/post_map.png
:alt: Six cards. After a run: a new field such as the vorticity, a number such as the mean or the largest value, a profile from wall to wall, a spectrum. During a run, to be asked for before it starts: a mean over time, a signal in time and its frequency
:width: 100%
:target: _images/post_map.png
```

*What a run can tell you, and the call for each. The small plots are sketches of a made-up
flow. Click the picture to enlarge it.*

---

## 2. Velocity gradients

### 2.1 The problem

Almost everything in this guide starts from the velocity gradient
$G_{ij} = \partial u_i / \partial x_j$. The solver knows $u$ at cell centres
only. We need $G$ at every fluid cell, also next to walls, to second order,
without reading values from inside a solid (they are meaningless: the
solver stores 0 there).

### 2.2 Central differences

Expand $f$ around the cell centre $x_0$, with $f_k = f(x_0 + k h)$:

$$f_{\pm1} = f_0 \pm h f' + \tfrac{h^2}{2} f'' \pm \tfrac{h^3}{6} f''' + \tfrac{h^4}{24} f'''' + O(h^5).$$

Subtracting and adding the two expansions gives

$$\frac{f_1 - f_{-1}}{2h} = f' + \frac{h^2}{6} f''' + O(h^4), \qquad
\frac{f_1 - 2 f_0 + f_{-1}}{h^2} = f'' + \frac{h^2}{12} f'''' + O(h^4).$$

Both are second order. For a Fourier mode $e^{ikx}$ the first stencil gives
$i k \,\sin(kh)/(kh)$ instead of $ik$: the relative error is
$1 - \sin(kh)/(kh) \approx (kh)^2/6$. It always **underestimates** the
gradient. We will meet this factor again in §4.4.

### 2.3 Next to a wall: one-sided differences

If one neighbour is solid, we use two or three cells on the other side.
Fitting a parabola through $f_0, f_1, f_2$ and differentiating at $x_0$
(or, equivalently, combining Taylor series to cancel $f''$):

$$\frac{-3 f_0 + 4 f_1 - f_2}{2h} = f' - \frac{h^2}{3} f''' + O(h^3).$$

For the second derivative we need four cells, to cancel both $f'$ and
$f'''$:

$$\frac{2 f_0 - 5 f_1 + 4 f_2 - f_3}{h^2} = f'' + \frac{11}{12} h^2 f'''' + O(h^3).$$

Both are second order, with larger constants than the central stencils
(1/3 against 1/6, and 11/12 against 1/12). (Fornberg 1988 gives the weights of such
stencils for any set of points.) When there are not enough fluid
cells (a gap one or two cells wide), the code falls back to first order,
$(f_1 - f_0)/h$ and $(f_0 - 2f_1 + f_2)/h^2$, and to 0 if a cell has no
fluid neighbour at all along that axis.

The rules, in `d1` and `d2` of
[`detail/output/derivatives.hpp`](../include/lattiflow/detail/output/derivatives.hpp):

1. both neighbours fluid: central;
2. otherwise the **+ side is tried first**, then the − side (the one-sided
   formulas above with $h \to -h$);
3. periodic axes wrap around;
4. an axis with fewer than 3 cells gives 0 (2D grids have $n_z = 1$);
5. non-fluid cells get 0.

```{image} pictures/derivative_stencils.png
:alt: Three rows of cells with the cell of the derivative and the cells it reads: fluid on both sides, a wall on one side, one fluid neighbour only, each with the formula of the first and second derivative and its order
:width: 100%
:target: _images/derivative_stencils.png
```

*The central formulas of §2.2, the one-sided formulas of this section and the fall-back in a gap two
cells wide. Click the picture to enlarge it.*

A note on where the wall is. With bounce-back, the wall sits half way
between the last fluid cell and the first solid cell. The one-sided
stencils above give the derivative **at the cell centre** of the first
fluid cell, half a cell from the wall. Use the wall shear stress (§2.5)
for the value at the wall.

**Check** ([`gradients.py`](post/gradients.py), parts a–c). A NumPy copy of
these rules gives the code's `grad`, `laplacian`, `div` and `curl` to 3e-16
(relative) on random fields with random walls, in 2D and 3D, with
$\Delta x = 0.37$. On analytic fields the measured orders, for
$N = 16 \to 128$, are:

| Case | Orders (successive pairs) |
|---|---|
| periodic, $\partial f$ | 1.967, 1.985, 1.998 |
| periodic, $\partial^2 f$ | 1.979, 1.988, 1.999 |
| channel interior, $\partial f$ | 1.888, 1.944, 1.972 |
| wall cells, $\partial f$ | 1.944, 1.972, 1.986 |
| wall cells, $\partial^2 f$ | 1.929, 1.964, 1.982 |
| two-cell gap, $\partial f$ | 1.053, 1.026, 1.013 (first order, as designed) |

![Figure 1](post/gradients.png)

*Figure 1. (a) Error of the stencils on analytic fields: second order in
the interior and at walls, first order in a two-cell gap. (b) Error of the
strain rate of a decaying Taylor–Green vortex run by the solver, from
finite differences and from the moments, against the exact (spectral)
derivative of the same velocity field: both second order.*

### 2.4 The strain rate from the populations

The populations already contain the strain rate. Chapman–Enskog analysis
(Krüger et al. 2017, §4.1 and §6.3) gives the first-order non-equilibrium
part of the populations, and its second moment is

$$\Pi_{\alpha\beta} = \sum_i c_{i\alpha} c_{i\beta}\left(f_i - f_i^{eq} + \tfrac12 F_i\right)
= -2 \rho c_s^2 \tau S_{\alpha\beta} + O(\mathrm{Ma}^3, \mathrm{Kn}^2),$$

where the $\tfrac12 F_i$ term is the Guo correction for a body force. So

$$S_{\alpha\beta} = -\frac{\Pi_{\alpha\beta}}{2 \rho c_s^2 \tau}.$$

This needs no neighbours and is local: no stencil, no wall rules. It is
`strain_rate_moments` in `derivatives.hpp`, called by
`strain_rate(method="moments")`. Four details matter:

1. **Which populations.** The relation holds for **pre-collision**
   populations. The solver stores post-collision populations, where
   $f - f^{eq}$ is multiplied by $(1 - 1/\tau)$ and vanishes at $\tau = 1$.
   So each cell first pulls the populations it will receive at the next
   step (streaming and boundary rules exactly as the time step does). The
   strain rate from moments is therefore **half a step to a step later**
   than `velocity()`. Part (e) of `gradients.py` rebuilds these
   populations with `np.roll` and gets the code's $S$ to 3.7e-14; the
   velocity of the same populations equals `velocity()` after one more
   step to round-off.
2. **LES.** With Smagorinsky on, $\tau$ is the local value of that cell.
3. **Porous cells** use the porous equilibrium and force.
4. **MRT.** In the MRT of `collision.hpp` only the deviatoric part of
   $\Pi$ relaxes at $1/\tau$; its trace (the energy moment) relaxes at
   $s_e$ (1.64 for D2Q9, 1.19 for D3Q19). The trace part of $S$ is then
   $-\mathrm{tr}\,\Pi/(2\rho c_s^2 D\,\tau_b)$ with $\tau_b = 1/s_e$
   (`mrt_bulk_tau` in `collision.hpp`). BGK and TRT use $\tau$ for both.
   D3Q27 has no MRT basis and runs as TRT.

For steady Poiseuille flow the relation is exact (the profile is
parabolic): part (d) of `gradients.py` gets $S_{xy}$ from moments, from
finite differences and the wall shear stress $\tau_w = g H/2$ to 4e-12
(BGK and TRT) and 5e-10 (MRT). The diagonal $S_{xx}$ from moments is not
0: it is 4.7e-5 of $S_{xy}$ at $g = 10^{-6}$ and halves when $g$ halves, an
$O(\mathrm{Ma})$ lattice term. For the decaying Taylor–Green vortex the
moments are second order, like the finite differences, with a slightly
smaller constant (Fig. 1b):

| $N$ | fd error | moments error |
|---|---|---|
| 16 | 2.55e-2 | 1.94e-2 |
| 32 | 6.42e-3 | 4.87e-3 |
| 64 | 1.61e-3 | 1.23e-3 |
| 128 | 4.02e-4 | 3.05e-4 |

The fd column is exactly $1 - \sin(kh)/(kh)$ of §2.2.

**Which one to use?** Finite differences work on any field (also time
averages, scalars, arrays you pass in) and are what all the criteria use.
Moments cost nothing extra, need no wall rules, and are exact for linear
shear. Use moments for the wall stress of a curved body or inside LES;
use finite differences otherwise.

### 2.5 Wall shear stress and stream function

**Wall shear stress** (`wall_shear` in `derivatives.hpp`). We want
$\partial u_t / \partial n$ **at the wall**, half a cell behind the first
fluid cell. A parabola through the cells at distances $s = \tfrac12,
\tfrac32, \tfrac52$ from the wall, differentiated at $s = 0$ (Lagrange
weights $-2, 3, -1$):

$$\left.\frac{\partial u}{\partial n}\right|_{wall} = \frac{-2 u_0 + 3 u_1 - u_2}{\Delta x},
\qquad \tau_i = \rho \nu \frac{\partial u_i}{\partial n}.$$

It is exact for a quadratic profile, first order $(u_1 - u_0)/\Delta x$
with only two fluid cells, and summed over the faces at a corner. Pressure
outlets are not walls.

On a curved wall this sees the steps of the cells. For a shape of `add_geometry`
use `Simulation.surface_shear_stress(id)`: the stress on each triangle of the
surface (2D: each side), from the velocity at points above it. The part of a vessel
behind an opening holds fluid at rest and has the stress 0: leave it out of a mean by
the `position` of the triangles.

**Stream function** (2D, `stream_function`). With $u = \partial\psi/\partial y$,
$v = -\partial\psi/\partial x$, the code integrates with the trapezoidal
rule along two paths, first $x$ then $y$, and first $y$ then $x$, and
averages them, with $\psi(0,0) = 0$. For a divergence-free field the two
paths agree to second order. Part (c) of `gradients.py`: errors 1.3e-2,
3.2e-3, 8.0e-4, 2.0e-4 for $\psi = \sin x \sin y$, order 2.00.

---

## 3. Vortex criteria

### 3.1 The problem

What is a vortex? Vorticity is not the answer: a laminar boundary layer
has large vorticity and no vortex. Every criterion below splits the
velocity gradient into a rotation and a deformation and asks whether the
rotation wins. They differ in what "wins" means. All are computed from the
finite-difference $G$ of §2, cell by cell, in `grad_quantity`
(`derivatives.hpp`).

Write $G = S + W$, with $S = \tfrac12(G + G^T)$ (strain) and
$W = \tfrac12(G - G^T)$ (spin), $|A|^2 = \sum_{ij} A_{ij}^2$, and
$\omega = \nabla\times u$, so that $|W|^2 = \tfrac12|\omega|^2$.

### 3.2 The definitions

| Name | Formula | Vortex where | Reference |
|---|---|---|---|
| `q_criterion` | $Q = \tfrac12(\lvert W\rvert^2 - \lvert S\rvert^2)$ | $Q > 0$ | Hunt, Wray & Moin 1988 |
| `lambda2` (3D) | middle eigenvalue of $S^2 + W^2$ | $\lambda_2 < 0$ | Jeong & Hussain 1995 |
| `delta_criterion` | discriminant of the eigenvalues of $G$ | $\Delta > 0$ | Chong, Perry & Cantwell 1990 |
| `liutex` | $R = \omega\cdot r - \sqrt{(\omega\cdot r)^2 - 4\lambda_{ci}^2}$, vector $R r$ | $R > 0$ | Liu et al. 2018; Wang et al. 2019 |
| `omega_criterion` | $\Omega = \lvert W\rvert^2 / (\lvert S\rvert^2 + \lvert W\rvert^2 + \varepsilon)$ | $\Omega > 0.52$ | Liu et al. 2016; Dong et al. 2018 |
| `liutex_omega` | $\Omega_R = \beta^2/(\alpha^2 + \beta^2 + \varepsilon)$ | $\Omega_R > 0.52$ | Dong, Gao & Liu 2019 |

**Q** compares rotation and strain rates directly. Hunt et al. also
required a pressure minimum; the code returns $Q$ only.

**λ2.** Take the gradient of the Navier–Stokes equations and its
symmetric part. Jeong & Hussain (1995) drop the unsteady strain and
viscous terms; what is left says the pressure Hessian is
$-\rho(S^2 + W^2)$. A pressure minimum in a plane needs two positive
eigenvalues of the Hessian, so two negative eigenvalues of $S^2 + W^2$: the
middle one, $\lambda_2$, must be negative. The code uses Smith's (1961)
closed form for the eigenvalues of a symmetric 3×3 matrix
(`symmetric_eigenvalues`). In 2D it raises an error: use $Q$.

**Δ.** The eigenvalues of $G$ solve $\lambda^3 + P\lambda^2 + Q\lambda + R = 0$.
A vortex in the sense of Chong et al. is a region where two of them are
complex: the streamlines in the frame moving with the point spiral. The
code shifts to remove $P$ (the divergence), gets the depressed cubic
$t^3 + pt + q = 0$, and returns its discriminant
$D = (q/2)^2 + (p/3)^3$; $D > 0$ means one real eigenvalue $\lambda_r$ and a
pair $\lambda_{cr} \pm i\lambda_{ci}$ (`eigen_structure`, Cardano's formula
written so that no root is formed as a difference of large numbers). In
2D the same formula is used, with $G$ padded by a zero third row and
column: its eigenvalues are those of the $2\times2$ block and 0, so
$D > 0$ exactly where the $2\times2$ block has a complex pair.

**Liutex** (formerly Rortex). Take the real eigenvector $r$ of $G$ (the
local rotation axis: `real_eigenvector` takes the largest cross product of
two rows of $G - \lambda_r I$), oriented so that $\omega\cdot r > 0$. Wang
et al. (2019) show that the rigid-rotation part of $\omega$ along $r$ is

$$R = \omega\cdot r - \sqrt{(\omega\cdot r)^2 - 4\lambda_{ci}^2},$$

0 if there is no complex pair. `liutex` returns the vector $R r$ (3D) or
$R$ signed by $\omega_z$ (2D); `liutex_magnitude` returns $R$.

**Ω and Ω_R** are normalised ratios between 0 and 1, so one threshold
(0.52) works for any flow. $\Omega_R$ uses $\beta = \tfrac12\omega\cdot r$ and
$\alpha = \tfrac12\sqrt{(\omega\cdot r)^2 - 4\lambda_{ci}^2}$. The small
$\varepsilon = 10^{-3}\max(b - a)$, with the maximum over the fluid cells
(`omega_ratio`), keeps the ratio from jumping to 1 in nearly still regions
where $a$ and $b$ are both round-off.

### 3.3 How they relate: exact identities

In **2D** with $\nabla\cdot u = 0$, $G = \begin{pmatrix} a & b \\ c & -a\end{pmatrix}$.
Then $|S|^2 = 2a^2 + \tfrac12(b + c)^2$ and $|W|^2 = \tfrac12(b - c)^2$, so

$$Q = \tfrac12\left(\tfrac12(b-c)^2 - 2a^2 - \tfrac12(b+c)^2\right) = -(a^2 + bc) = \lambda_{ci}^2 .$$

The cubic of the padded $G$ is $\lambda(\lambda^2 + Q)$ ($P$ and the constant term vanish), so $p = Q$, $q = 0$,
so in 2D **Δ = (Q/3)³**, positive exactly where $Q$ is. With $\omega = c - b$ and
$(\omega\cdot r)^2 - 4\lambda_{ci}^2 = (c - b)^2 + 4a^2 + 4bc = 2|S|^2$,

$$R = \mathrm{sign}(\omega)\,\max\left(|\omega| - \sqrt2 |S|,\, 0\right).$$

And $\Omega > \tfrac12 \iff |W|^2 > |S|^2 + \varepsilon$, i.e. $Q > \varepsilon/2$.
In 2D the criteria differ only in scaling and threshold: Q, Δ and R mark the
same cells. Part (d) of `vortex_criteria.py` checks $\Delta = (Q/3)^3$ (6.6e-16)
and the formula for $R$ (1.5e-15) on a discretely divergence-free field.
(Build it from a stream function with the code's own differences: an
analytic divergence-free field is not divergence-free under the central
stencil, and the identities then fail at the size of $\nabla_h\cdot u$.)

In **3D** the criteria differ. Two inclusions hold exactly:

- $Q > 0 \Rightarrow \Delta > 0$ (with $P = 0$, $p = Q$ and $D = (q/2)^2 + (Q/3)^3 > 0$);
- $\{R > 0\} = \{\Delta > 0\}$: Liutex is nonzero exactly where the
  eigenvalues are complex.

λ2 and Q usually agree, but neither contains the other.

### 3.4 Checks and the figure

**Code = formulas** (part a): from the code's own $G$, NumPy versions
(eigenvalues and eigenvectors from `numpy.linalg.eig`) give

| Criterion | Max relative difference |
|---|---|
| `q_criterion` | 1.4e-16 |
| `lambda2` | 1.4e-14 |
| `delta_criterion` | 4.7e-15 |
| `liutex` | 1.1e-14 |
| `omega_criterion` | 2.3e-16 |
| `liutex_omega` | 3.1e-15 |

on a random 3D field with 15% wall cells (63% of the cells have complex
eigenvalues), and 9.6e-16 in 2D.

**Burgers vortex** (part b): the exact Navier–Stokes solution
$u_\theta = \frac{\Gamma}{2\pi r}(1 - e^{-r^2/\delta^2})$, $u_r = -\tfrac12 a r$,
$u_z = a z$, given to the operators on a grid of spacing $h$. The criteria
from the finite-difference gradient against those of the exact gradient,
and Liutex against its exact value $R = 2\min(u_\theta/r, \mathrm{d}u_\theta/\mathrm{d}r)$
in the core:

| $N$ | Q | λ2 | Δ | Liutex |
|---|---|---|---|---|
| 32 | 6.1e-2 | 5.9e-2 | 1.6e-1 | 3.0e-2 |
| 64 | 1.6e-2 | 1.6e-2 | 4.3e-2 | 7.7e-3 |
| 128 | 4.0e-3 | 3.9e-3 | 1.1e-2 | 2.0e-3 |

All converge at second order (1.93–1.98), and $r$ is exactly the $z$ axis.

**Taylor–Green vortex** (part c): $N = 96$, Re = 400, TRT, at
$tU/L = 7$, after the vortex tubes have formed. Fraction of the cells each
criterion marks:

| Q > 0 | λ2 < 0 | Δ > 0 | R > 0 | Ω > 0.52 | Ω_R > 0.52 |
|---|---|---|---|---|---|
| 37.7% | 37.4% | 64.8% | 64.8% | 29.7% | 48.2% |

$Q > 0 \Rightarrow \Delta > 0$ holds in every cell and $\{R>0\} = \{\Delta>0\}$
in all cells. Q and λ2 disagree on about 5% of the cells (2.7% have
$Q > 0$, $\lambda_2 \ge 0$; 2.3% the reverse). Δ and R mark far more: any
weak swirl, also inside shear layers. That is why R and Δ are plotted as
magnitudes with a threshold, and why the normalised Ω_R exists.

![Figure 2](post/vortex_criteria.png)

*Figure 2. One slice ($z = N/4$) of the 3D Taylor–Green vortex at
Re = 400, $tU/L = 7$: $|\omega|$, Q, λ2, $\Delta^{1/3}$, Liutex R and Ω.
Black lines: the zero contour (Q, λ2, Δ, R) or 0.52 (Ω).*

---

## 4. Reductions, energy and dissipation

### 4.1 The operations

`Solver::reduce(op, field, options)` (`reduce_field()` in `detail/output/grid_post.hpp`,
kernels `region_sum`, `region_extremum`, `plane_sums` in
`detail/output/reductions.hpp`) turns a field into numbers. With $v$ a component,
$|f|$ the magnitude over all components and $V$ the fluid cells of the
region:

| `op` | Result |
|---|---|
| `integrate` | $\sum_V v\,\Delta x^d$, per component |
| `mean` | $\sum_V v / \lvert V\rvert$, per component |
| `volume` | $\lvert V\rvert \Delta x^d$ |
| `norm1`, `norm2`, `norm_inf` | $\sum\lvert f\rvert \Delta x^d$, $(\sum \lvert f\rvert^2\Delta x^d)^{1/2}$, $\max\lvert f\rvert$ |
| `rms` | $(\sum \lvert f\rvert^2 / \lvert V\rvert)^{1/2}$ |
| `max`, `min` | of $\lvert f\rvert$ (or $v$ for one component), **and the cell** |
| `plane_average` | mean over each plane normal to `axis`; NaN for planes without fluid |
| `surface_integral` | $\sum v\,\Delta x^{d-1}$ over plane `index` normal to `axis` |

Rules that hold for all of them:

1. **Fluid cells only.** Wall, inlet and outlet cells are skipped;
   porous cells count. So the mean of a field over a channel is over the
   fluid, not over the box.
2. **Regions.** A box $lo \le x < hi$ and, optionally, a mask (any field:
   cells where it is nonzero). Python: `region=((x0, y0), (x1, None))` or
   `region=mask_array`.
3. **Double accumulation**, also for a single-precision solver.
4. `surface_integral` sums over a plane of **cell centres**, not over the
   half-way wall faces. `flux_through(axis, index)` is the surface integral
   of $u_{axis}$ (Python). For the flow through an inlet, an outlet or an
   opening in any direction use `flow_rate(id)`: the exact exchange with the
   cells beside it.

**Check** ([`reductions.py`](post/reductions.py), part a): every operation
against NumPy over the fluid cells, with walls, a porous zone, a box, a
mask and $\Delta x = 0.25$: equal to 1.9e-15 or better, NaN for the two wall
planes. Part (b): $2^{20}$ float32 values near 1 summed in a single
precision solver: relative error 0 against the exact sum, where a float32
running sum is off by 1.0e-6.

### 4.2 Kinetic energy, enstrophy, dissipation

| Name | Field | Integral |
|---|---|---|
| `kinetic_energy_density` | $\tfrac12\lvert u\rvert^2$ | `kinetic_energy()` $= \tfrac12\int\lvert u\rvert^2\,dV$ |
| `enstrophy_density` | $\tfrac12\lvert\omega\rvert^2$ | `enstrophy()` $= \tfrac12\int\lvert\omega\rvert^2\,dV$ |
| `dissipation` | $\varepsilon = 2\nu S\!:\!S$ | `integrate("dissipation")` |

The kinetic energy is per unit density: it is not weighted by $\rho$
(in the low-Mach limit the difference is $O(\mathrm{Ma}^2)$).
`reynolds_number(L)` is $U_{rms} L/\nu$ with
$U_{rms} = \langle|u|^2\rangle^{1/2}$ over the fluid.

Why both enstrophy and dissipation? For incompressible flow in a periodic
box, integration by parts gives

$$\int 2 S\!:\!S\,dV = \int |\omega|^2\,dV + 2\int(\nabla\cdot u)^2\,dV
\quad\Rightarrow\quad \int\varepsilon\,dV = 2\nu\cdot\text{enstrophy}.$$

Central differences commute and sum by parts exactly on a periodic grid,
so the same identity holds **discretely**:

$$\sum 2\nu S_h\!:\!S_h = 2\nu\left(\text{enstrophy}_h + \sum(\nabla_h\cdot u)^2\right).$$

Part (c) checks it on a random (compressible) 24³ field: 4.0e-16. For the
Taylor–Green vortex below, $2\nu\cdot$enstrophy $= \int\varepsilon$ within
0.10%; the gap is $\sum(\nabla_h\cdot u)^2$, which is $O(\mathrm{Ma}^2)$.
Near walls the two differ: $\varepsilon$ is the actual loss of energy,
enstrophy is not.

### 4.3 The energy budget: a test of the resolution

For a periodic box, $\mathrm{d}E/\mathrm{d}t = -\int\varepsilon\,dV$. Part
(d) runs a 3D Taylor–Green vortex (Re = 200, $U = 0.04$) and compares
$-\mathrm{d}E/\mathrm{d}t$ (a centred difference of `kinetic_energy()`
over one step) with `integrate("dissipation")`. At $N = 64$ the two differ
by up to 15% as the vortex breaks down (Fig. 3a). Where does the gap come
from? Recompute the dissipation with exact (FFT) derivatives of the same
velocity:

| $N$ | $(-\mathrm{d}E/\mathrm{d}t)/\int\varepsilon$, fd | same, FFT |
|---|---|---|
| 64 | 1.113 | 1.022 |
| 96 | 1.054 | 1.010 |
| 128 | 1.031 | 1.005 |

Most of the gap is the finite-difference gradient: the $\sin(kh)/(kh)$
factor of §2.2, squared, at the small scales. The rest is the
LBM's own error. Both vanish at second order (1.85 and 2.11, Fig. 3b). The
first point ($tU/L = 0.25$, $-\mathrm{d}E/\mathrm{d}t$ twice $\int\varepsilon$)
is the initial layer: the populations start at equilibrium, without their
non-equilibrium part.

**Use it.** A gap of more than a few percent between
$-\mathrm{d}E/\mathrm{d}t$ and $\int\varepsilon$ in a periodic flow tells
you the small scales are under-resolved.

![Figure 3](post/reductions.png)

*Figure 3. (a) Energy budget of the Taylor–Green vortex at Re = 200,
$N = 64$: $-\mathrm{d}E/\mathrm{d}t$ against $\int 2\nu S{:}S\,dV$ and $2\nu$
enstrophy (finite differences). (b) The relative gap at $tU/L = 5$ against
$N$, with finite-difference and exact gradients.*

---

## 5. The Nusselt number

### 5.1 The problem

In a fluid layer heated from below (hot wall $T_{low}$ at the bottom, cold
wall $T_{high}$ at the top, height $H$), the Nusselt number is the heat
flux in units of the conductive flux $\kappa\Delta T/H$, with
$\Delta T = T_{low} - T_{high}$. Conduction alone gives Nu = 1. There are
four ways to measure it, and in a steady (or statistically steady) state
they agree. Checking that they agree is the best test of a convection run.

### 5.2 The four forms and why they agree

The temperature equation is $\partial_t T + u\cdot\nabla T = \kappa\nabla^2 T$,
the momentum equation has the buoyancy force $g\beta(T - T_0)\hat z$. Let
$\langle\cdot\rangle$ be the mean over the fluid, $\langle\cdot\rangle_A$ the
mean over a horizontal plane.

**Wall and volume.** Average the temperature equation over a plane. With
periodic or insulating sides, the vertical heat flux
$J(z) = \langle u_z T\rangle_A - \kappa\,\partial_z\langle T\rangle_A$ obeys
$\partial_t\langle T\rangle_A = -\partial_z J$. In a steady state $J$ is
the same at every height. At the walls $u_z = 0$, so
$J = -\kappa\,\partial_z\langle T\rangle_A$ there: the **wall form**. Average
$J$ over $z$ instead: $\langle\partial_z T\rangle = -\Delta T/H$ exactly,
which gives the **volume form**:

$$\mathrm{Nu}_{wall} = -\frac{H}{\Delta T}\left\langle\frac{\partial T}{\partial z}\right\rangle_{wall},\qquad
\mathrm{Nu}_{vol} = 1 + \frac{H}{\kappa\Delta T}\left(\langle u_z T\rangle - \langle u_z\rangle\langle T\rangle\right).$$

The $\langle u_z\rangle\langle T\rangle$ term is zero for an exactly
incompressible flow; subtracting it makes the result independent of the
reference temperature.

**Thermal dissipation.** Multiply the temperature equation by $T$ and
average. The advection term is a divergence and vanishes; what is left
says that the heat put in at the walls, $\Delta T\cdot\kappa\,\mathrm{Nu}\,\Delta T/H$
per unit area, is dissipated as $\varepsilon_T = \kappa|\nabla T|^2$:

$$\mathrm{Nu}_{\varepsilon_T} = \frac{\langle\varepsilon_T\rangle H^2}{\kappa\Delta T^2}.$$

**Viscous dissipation.** Multiply the momentum equation by $u$ and
average: the work of buoyancy goes into viscous dissipation,
$\langle\varepsilon_u\rangle = g\beta\langle u_z T\rangle$, with
$\varepsilon_u = \nu|\nabla u|^2$. Use the volume form for
$\langle u_z T\rangle$ and $\mathrm{Ra} = g\beta\Delta T H^3/(\nu\kappa)$:

$$\langle\varepsilon_u\rangle = (\mathrm{Nu} - 1)\frac{\mathrm{Ra}\,\nu\kappa^2}{H^4}
\quad\Rightarrow\quad \mathrm{Nu}_{\varepsilon_u} = 1 + \frac{\langle\varepsilon_u\rangle H^4 \mathrm{Pr}^2}{\nu^3\mathrm{Ra}}.$$

These are the exact relations of Shraiman & Siggia (1990), in the form of
Ahlers, Grossmann & Lohse (2009, eqs. 5, 9, 10). They hold for time
averages of a statistically steady state, in the continuum.

### 5.3 In the code

`nusselt(i, axis, delta, height)` (`nusselt_of()` in `detail/output/grid_post.hpp`) works along the last
axis by default and returns all four forms plus `wall_low`, `wall_high`,
`delta`, `height`, `rayleigh`, `prandtl`:

- $H$ is the **number of fluid planes** (the walls are half way);
- $\Delta T$ is the mean wall temperature below minus above, unless given;
- the wall gradient fits a parabola through the wall value (at $s = 0$) and
  the first two cells ($s = \tfrac12, \tfrac32$):
  $\partial_z T|_{wall} = (-8T_w + 9T_0 - T_1)/(3\Delta x)$, or
  $2(T_0 - T_w)/\Delta x$ with one fluid cell; `wall` is the mean of the two
  walls;
- $\varepsilon_u$ and $\varepsilon_T$ use the finite-difference gradients of
  §2; $g\beta = -g_{axis}\cdot$`expansion`;
- `buoyancy_flux()` is $\langle g\beta(T - T_0)u_z\rangle$, which equals
  $\langle\varepsilon_u\rangle$ in a steady state.

### 5.4 Check: Rayleigh–Bénard at Ra = 10⁴

[`nusselt.py`](post/nusselt.py) uses the set-up of the repository's tests:
2D, aspect ratio 2 (one pair of rolls), Pr = 0.71, free-fall velocity
$U = \sqrt{g\beta\Delta T H} = 0.1$, so $\nu = UH\sqrt{\mathrm{Pr/Ra}}$, run
until $\mathrm{Nu}_{vol}$ changes by less than $10^{-9}$ in 2000 steps.

- (a) **Conduction**, Ra = 1000 below onset: all four forms are 1 within
  8e-5.
- (b) **Code = formulas**: the four forms and Ra recomputed in NumPy from
  `scalar()` and `velocity()`: equal to 8.9e-16.
- (c) **Transient and steady state** ($H = 32$, Fig. 4a): while the rolls
  grow the forms differ by up to 1.0 (the identities need a steady state).
  In the steady state they agree within 0.8%, and buoyancy flux / mean
  dissipation = 1.006.
- (d) **Resolution** (Fig. 4b):

| $H$ | wall | volume | $\varepsilon_u$ | $\varepsilon_T$ |
|---|---|---|---|---|
| 16 | 2.6409 | 2.6132 | 2.5482 | 2.6377 |
| 32 | 2.6536 | 2.6484 | 2.6379 | 2.6329 |
| 64 | 2.6552 | 2.6541 | 2.6524 | 2.6479 |

Clever & Busse (1974) give 2.661 for these rolls (value as quoted in the
repository's tests and [reductions.md](algorithms/reductions.md); not
re-read in the paper). At $H = 64$ the volume form is 0.26% below it. The
spread of the forms shrinks with $H$ (0.093, 0.021, 0.007). The
dissipation forms converge slowest: they square an $O(h^2)$ gradient error
and depend on the boundary layers. Halving the free-fall velocity at
$H = 64$ ($U = 0.05$, 0.025) changes $\mathrm{Nu}_{vol}$ by less than 0.0008,
so the Mach number is not the limit here.

**Use it.** At steady state, check that the four forms agree to about
1%. If the dissipation forms are well below the others, the boundary
layers are under-resolved.

![Figure 4](post/nusselt.png)

*Figure 4. Rayleigh–Bénard convection at Ra = 10⁴, Pr = 0.71. (a) The four
forms of Nu during the onset of the rolls, $H = 32$. (b) Steady values
against $1/H$; dotted: Clever & Busse (1974).*

---

## 6. Time averages

### 6.1 The problem: cancellation

The mean and rms of a signal from one pass over the samples:
$\overline{x}= \Sigma x/n$ and $x_{rms}^2 = \Sigma x^2/n - \overline{x}^2$.
If $x = 1 + 10^{-6}\sin t$ (a density fluctuation, say), $\Sigma x^2/n$ and
$\overline x^2$ agree in their first 12 digits, and the difference keeps
only 4 significant digits. The relative error of the variance is about
$\epsilon/A^2$, with $\epsilon = 2.2\times10^{-16}$ and $A$ the relative
fluctuation (Chan, Golub & LeVeque 1983). The standard cure is Welford's
(1962) update, but it needs a division per sample per cell.

### 6.2 Shifted sums

LattiFlow subtracts a shift $K$ (the **first sample** of each cell) before
summing: with $d = x - K$,

$$\Sigma_1 = \sum d,\qquad \Sigma_2 = \sum d^2,\qquad
\overline{x} = K + \frac{\Sigma_1}{n},\qquad
x_{rms}^2 = \frac{\Sigma_2}{n} - \left(\frac{\Sigma_1}{n}\right)^2 .$$

The variance does not depend on $K$, and with $K$ near the mean the
cancellation is gone: $d$ is of the size of the fluctuation. For two
fields, $\Sigma_{2,ab} = \sum d_a d_b$ gives the covariance
$\overline{a'b'} = \Sigma_{2,ab}/n - \Sigma_{1,a}\Sigma_{1,b}/n^2$. Of the
$c(c+1)/2$ products of $c$ components, product $(i, j \ge i)$ is stored at
`pair_index(i, j, c)` $= ic - i(i-1)/2 + (j - i)$ (`detail/output/reductions.hpp`,
`accumulate_samples`; `covariance` in `solver_results.hpp`).

**Check** ([`averaging.py`](post/averaging.py), Fig. 5). (a) In NumPy,
2000 samples of $1 + A(\ldots)$: the one-pass rms has relative error 1e-14
at $A = 10^{-1}$, 1e-6 at $A = 10^{-5}$, 100% at $A = 10^{-8}$; the
shifted sums stay at round-off for every $A$. (b) The solver's
`time_rms("density")` on a standing acoustic wave of amplitude $A$: at
most 2e-14 relative error for $A \ge 10^{-8}$ (6.5e-12 at $10^{-9}$),
where the one-pass formula on the same samples is off by 100%.

![Figure 5](post/averaging.png)

*Figure 5. Relative error of the rms of samples with mean 1 and
fluctuation amplitude A: one-pass sums, shifted sums, and the solver's
`time_rms` on an acoustic wave. Dotted: $\epsilon/A^2$.*

### 6.3 Reynolds stresses and covariances

| Python | C++ | Value |
|---|---|---|
| `time_average(name)` | `time_average(name)` | $\overline{x}$ |
| `time_rms(name)` | `time_rms(name)` | $(\overline{x'^2})^{1/2}$ per component |
| `reynolds_stress()` | `reynolds_stress()` | $\overline{u_i'u_j'}$, shape (d, d, …) |
| `time_covariance(a, b)` | `time_covariance(a, b)` | $\overline{a_i'b_j'}$ |
| names `"avg:<name>"`, `"rms:<name>"` | same | in reductions and VTK |

Part (c) of `averaging.py` averages a decaying 2D random flow with
`every=3` over `run()` calls of 7, 5, 11, 1, 13, 200, 17 and 9 steps, and
compares with NumPy sums over the same 87 samples from a twin solver run
step by step: mean, rms, Reynolds stresses and the velocity–density
covariance all agree to 9e-16, and $\tfrac12\mathrm{tr}\,\overline{u'u'}$
equals $\tfrac12\sum u_{rms}^2$.

### 6.4 Start, stop, reset

- `start_averaging(fields, every=1, products=True)`: a sample is taken
  **after** every `every` steps. The step counter runs across `run()`
  calls: 263 steps in odd chunks give 87 samples with `every=3`.
  `products=False` saves memory but then `time_rms`, `reynolds_stress` and
  covariances raise an error.
- Calling it again **with the same arguments resumes**; with other fields
  or `every` it **starts over** (the sums are cleared).
- `stop_averaging()` pauses; the sums are kept.
- `reset_averaging()` clears the sums, the shift and the sample count.
- `averaging_samples` gives the number of samples.
- Averaging does not change the flow: `run()` with averaging on gives
  bit-identical populations.
- A checkpoint (§8.1) holds the sums, the shift, the sample count and the
  settings: after `load_checkpoint()` the averages continue as if the run
  had not stopped, without a new call to `start_averaging()`.

Part (d) checks the sample counts of this sequence: 50 steps with
`every=5` (10), stop and 20 steps (10), start again with the same
arguments and 25 steps (15), start with new fields (0), 10 steps (2),
reset (0).

---

## 7. Spectra, PDFs and time signals

These live in [`python/lattiflow/post.py`](../python/lattiflow/post.py) and
work on NumPy or CuPy arrays (`sim.energy_spectrum()` etc. call them).

### 7.1 Fourier coefficients and energy spectra

`post.fft(f)` is normalised so the coefficients are means
(`norm="forward"`):

$$\hat f_k = \frac1N\sum_x f_x e^{-ikx},\qquad
\text{Parseval: } \overline{|f|^2} = \sum_k|\hat f_k|^2 .$$

`energy_spectrum(u, dx)` bins $\tfrac12\sum_i|\hat u_{i,k}|^2$ in shells
$m = \mathrm{rint}(|k|/\Delta k)$, $\Delta k = 2\pi/L_{max}$ (the longest
periodic side), and divides by $\Delta k$:

$$E(m\Delta k) = \frac{1}{\Delta k}\sum_{\mathrm{rint}(|k|/\Delta k) = m}\tfrac12|\hat u_k|^2,
\qquad \sum_m E\,\Delta k = \tfrac12\overline{|u|^2}.$$

With `axis=a` it returns the 1D spectrum $E(k_a)$, both signs folded,
other axes summed. Non-periodic axes are **averaged** over, not
transformed: `sim.energy_spectrum()` transforms the axes `post.periodic_axes(sim)`
finds (first and last plane both fluid somewhere).

**Checks** ([`spectra.py`](post/spectra.py), Fig. 6a):

- a 64³ random-phase field built to have exactly the spectrum
  $E(k) \propto k^4 e^{-2(k/k_0)^2}$ in every shell: `energy_spectrum`
  returns it to 4.5e-16;
- Parseval for the shell and the three 1D spectra: 4.4e-16;
- a single mode $a\sin(2\pi m x/L)$ lands in bin $m$ with $E\Delta k = a^2/4$
  exactly;
- `sim.energy_spectrum()` × cells × $\Delta k$ = `sim.kinetic_energy()` to
  4.4e-16 in a periodic box.

**Walls.** In a channel the average over the non-periodic axis runs over
**all cells, walls included** (where $u = 0$). With 2 wall rows in 34,
$\sum E\Delta k$ is $32/34 = 0.941$ of $\tfrac12\overline{|u|^2}$ over the
fluid. Multiply by $n_y/(n_y - 2)$ if you want the fluid mean, or take
spectra plane by plane. `scalar_spectrum` does the same: it subtracts the
mean over the fluid cells and counts the non-fluid cells as zero.

### 7.2 Time signals: windows, leakage, aliasing

`time_spectrum(signal, dt, nperseg)` returns the one-sided power spectral
density $(f, P)$, $f$ in cycles per unit time, with
$\sum P\,\Delta f \approx \mathrm{var}$: Welch's (1967) method from SciPy
(Hann window, half overlap, mean removed; `nperseg` = all samples by
default), or one Hann-windowed periodogram scaled by $\Delta t/\sum w^2$
without SciPy.

Why a window? The FFT assumes the record repeats. A sine with a
non-integer number of periods jumps at the ends, and its power leaks into
every bin, falling off only as $1/\Delta f^2$. The Hann window brings the
ends smoothly to zero (Harris 1978). For a sine half way between two bins,
the leakage 30 bins away is 5.0e-5 of the peak without a window and
1.1e-10 with Hann (Fig. 6b). The price: the window takes energy, so
$\sum P\Delta f$ matches the variance only on average (1.3% for one
segment of white noise, 0.1% with Welch segments of 512, 0.03% for a
sine).

`dominant_frequency(signal, dt)` takes the highest bin and fits a parabola
through the log power of it and its neighbours. Errors: 0.001–0.016 of a
bin. `strouhal(signal, dt, L, U)` is that frequency times $L/U$.

**Aliasing.** Sampling at $f_s = 1/\Delta t$ cannot see above
$f_s/2$: a 7.3 Hz sine sampled at 10 Hz shows up at 2.7 Hz. Record probes
every step or at least several times per period of the fastest motion you
care about.

### 7.3 PDFs and moments

`pdf(values, bins, range, region)` is `histogram(density=True)`:
$\sum p\,w = 1$ over the bins, and samples outside `range` are dropped.
`skewness` and `flatness` use population moments
$\langle(f - \bar f)^p\rangle/\sigma^p$. `sim.pdf(field)` uses only fluid
cells. Checks: $2\times10^6$ Gaussian samples give integral 1 (to 1e-15),
skewness 0.0007 (standard error 0.0017), flatness 2.999 (3, standard
error 0.0035); uniform samples give flatness 1.8001 (1.8).

![Figure 6](post/spectra.png)

*Figure 6. (a) A prescribed shell spectrum, recovered by `energy_spectrum`,
and the 1D spectrum $E_{11}(k_1)$. (b) A sine between two bins without
a window and with the Hann window of `time_spectrum`. (c) PDF of Gaussian
samples.*

### 7.4 Recording scalar time series

`sim.monitor(name=callable, ...)` returns a `post.TimeSeries`:
`.run(steps, every)` runs and records, `ts["name"]` and `ts.time_step` are
arrays, `.save(path)` writes a CSV. `run` makes `steps // every` calls of
`every` steps, each followed by a record, then runs the remainder
`steps % every` without a record (so the solver always advances `steps`).

---

## 8. VTK output of derived fields

`write_vtk(path, fields, precision, spacing, origin, time, extra)` writes a
VTK XML ImageData file (`src/vtk.cpp`). Every name in `extra` is computed
with `derived("value", name)`:

- ":" in a name becomes "_" (`avg:velocity` → `avg_velocity`);
- 2D vectors are padded to 3 components and 2×2 tensors to 3×3 (zeros),
  as ParaView expects; tensor component $(i, j)$ is VTK component $3i + j$;
- `precision="single"` (default) writes Float32, `"double"` Float64;
- the data are raw appended binary: per array a UInt64 byte count, then
  the values with $x$ fastest and the components interleaved.

[`vtk_extra.py`](post/vtk_extra.py) reads the files back with a 40-line
NumPy parser and compares every array with `derived()`: equal bit for bit
for vorticity, Q, strain rate, `avg:velocity`, `rms:velocity`,
`reynolds_stress` and dissipation in 2D, and vorticity, λ2, Liutex and
strain rate in 3D. Use the parser to load LattiFlow output without VTK.

For a time series use `lattiflow.VtkSeries` (a `.pvd` file that lists the
snapshots). `Simulation.write_vtk` and `Simulation.vtk_series` write the same files in
m, s and SI units. On a refined grid the `extra` fields are written for every level.

### 8.1 Checkpoint and restart

A VTK file is for looking at a flow; it cannot restart one (it holds
density and velocity, not the populations). For that there is a second
kind of output:

```python
sim.save_checkpoint("state.chk")       # the full state, one binary file
```

and later, in a solver **built by the same script** (grid, lattice,
boundaries, geometry, bodies, scalars, forces):

```python
sim.load_checkpoint("state.chk")       # in place of set_uniform() / set_fields()
sim.run(1000)                          # goes on from the saved step
```

The restarted run gives the same bits as a run that did not stop: the
populations, the step counter (`time_step`), scalars, the phase field,
immersed bodies with their spring state and `body_history`, the values of
the convective outflow and the running averages of §6 are all in the file.
C++ has the same two functions, and so has `RefinedSolver` (all levels).
With MPI see the [MPI guide §5.5](mpi-guide.md#55-checkpoints-and-restart).

Three things to know:

- The file does not hold the set-up. Its header records lattice, grid
  size, precision, the numbers of scalars and bodies and the refinement
  layout, and a solver that differs refuses the file with an error that
  names the entry (`nx is 64 in the file but 128 in this solver`). What the
  header cannot see (another wall position with the same number of wall
  cells, another relaxation time) is your responsibility.
- The numbers are raw binary in the solver's precision and the machine's
  byte order. A file moves between CPU and GPU, not between single and
  double precision.
- A run with immersed (IBM) bodies on several threads or on a GPU repeats
  only to round-off, with or without a restart, because the markers add
  their forces in parallel.

The file layout and the list of what is saved are in
[algorithms/checkpoint.md](algorithms/checkpoint.md); the tests are
`tests/test_checkpoint.cpp` and `python/tests/test_checkpoint.py`.

---

## 9. Usage: Python and C++

### 9.1 Python

[`example_usage.py`](post/example_usage.py) runs a 2D double shear layer
and uses every part of this guide:

```python
sim = lf.Solver((N, N), tau=3 * nu + 0.5)
...
ts = sim.monitor(energy=sim.kinetic_energy, enstrophy=sim.enstrophy,
                 wmax=lambda: sim.max("vorticity")[0])
ts.run(4000, every=200)                       # time series of numbers

w = sim.vorticity()                           # (N, N) in 2D, (3, ...) in 3D
Q = sim.q_criterion()
S = sim.strain_rate(method="moments")         # (2, 2, N, N)
psi = sim.stream_function()

val, cell = sim.max("vorticity")              # value and where
sim.mean(np.abs(w), region=((0, 0), (None, N // 2)))     # a box
sim.integrate("enstrophy_density", region=Q > 0)         # a mask

sim.start_averaging(["velocity"], every=10)
sim.run(2000)
sim.reynolds_stress()                         # (2, 2, N, N)

k, E = sim.energy_spectrum()                  # sum(E) * k[1] = mean|u|^2 / 2
c, p = sim.pdf("vorticity", bins=60)
sim.write_vtk(out, extra=("vorticity", "q_criterion", "avg:velocity", "reynolds_stress"))
```

Output:

```
E: 77.7471 -> 75.7152; max |omega|: 0.0111
Q > 0 on 8.9% of the cells; max |S_xy| = 3.51e-03
max |omega| = 0.0111 at (192, 192); mean |omega| in the lower half: 8.0971e-04
enstrophy where Q > 0: 1.1948e-01 of 1.5448e-01
200 samples; max <u'u'> = 1.592e-04
Parseval: sum(E) dk = 1.144449e-03, (1/2) mean|u|^2 = 1.144449e-03
vorticity flatness = 14.72; PDF integral = 1.000000
wrote /tmp/lattiflow_post_example.vti
```

Every operator also takes an array instead of a name
(`sim.grad(my_field, dx=h)`, `sim.q_criterion(u_array)`): the solver's
walls still apply. With `device=True` (or a CuPy/PyTorch input) the result
stays on the GPU.

### 9.2 C++

[`post_example.cpp`](post/post_example.cpp) runs a 3D Taylor–Green vortex
and uses the C++ API of `lattiflow.hpp` and `vtk.hpp`:

```cpp
const lattiflow::FieldData S = sim->derived("strain_rate");      // (3, 3, N, N, N)
const lattiflow::FieldData Q = sim->q_criterion();
const double E = sim->kinetic_energy();
const std::vector<double> wmax = sim->reduce("max", "vorticity"); // value, x, y, z
lattiflow::ReduceOptions box;
box.hi = {N / 2, N, N};                                           // lo <= x < hi
sim->reduce("mean", "density", box);
lattiflow::PostOptions moments{1.0, "moments"};                   // dx, method
sim->derived("strain_rate", {}, moments);
sim->start_averaging({"velocity"}, 4);
sim->run(200);
sim->reynolds_stress();
lattiflow::VtkOptions vo;
vo.extra = {"vorticity", "q_criterion", "lambda2", "avg:velocity", "reynolds_stress"};
lattiflow::write_vtk(*sim, "post_example_tg", vo);
```

A `FieldData` holds `values` (C order) and `shape`. `device_derived`
returns a `DeviceArray` view on the device instead of a host copy.
`nusselt()` returns a `Nusselt` struct with the fields of §5.3. Build and
run against the build made by `scripts/build.sh`:

```bash
bash docs/post/build_cpp.sh build/release
./build/release/post_example
```

Output:

```
max S_xx = 5.221048e-03   (U/L sin(k)/k = 5.221048e-03, the central-difference value)
Q > 0 and lambda2 < 0 mark the same cells: 97.38%
kinetic energy = 2.211840e+01   (U^2 N^3 / 8 = 2.211840e+01)
max |omega| = 1.044210e-02 at cell (12, 12, 0)
mean rho over the half box x < N/2 = 1.000000000000
t = 2 L/U: -dE/dt = 4.796596e-03, int eps = 4.548504e-03 (ratio 1.0545; -> 1 as N grows)
int eps with S from moments = 4.743609e-03 (ratio to -dE/dt 1.0112)
50 samples; max <u'u'> = 5.394e-06 (the decay of u over the window)
time_average has 331776 values (3 x N^3 = 331776)
wrote post_example_tg.vti
```

At $N = 48$ the dissipation from moments closes the energy budget much
better (1.1%) than finite differences (5.5%): the moments do not suffer
the $\sin(kh)/(kh)$ loss of §2.2.

---

## 10. Pitfalls and debugging

**Gradients next to walls are one-sided and less accurate.** Second order,
but with a 2–11× larger error constant (§2.3); in a gap of one or two cells
they drop to first order. Do not read physics from the first fluid cell of
a coarse grid.

**Solid cells are 0.** Every derived field is 0 in wall, inlet and outlet
cells. A NumPy mean over the whole array is therefore not the fluid mean;
use `sim.mean` or mask with `sim.geometry == 0` (porous cells, ids ≥ 128,
are fluid too).

**Derivatives at the wall.** `grad` gives values at the first cell centre,
half a cell from the wall. For the wall stress use `wall_shear_stress()`
(or moments).

**The moments are one step later.** `strain_rate(method="moments")` comes
from the populations of the next step. In a fast transient compare it with
`velocity()` after `run(1)`.

**Analytic fields are not discretely divergence-free.** The 2D identities
of §3.3 hold to round-off only if $\nabla_h\cdot u = 0$ for the code's own
stencil. Build test fields from a stream function with `sim.grad`.

**Δ has units of $1/t^6$** in 2D and 3D (in 2D, $(Q/3)^3$ when div u = 0). Compare
signs or $\Delta^{1/3}$, not values. λ2 is 3D only.

**Thresholds.** $Q > 0$, $\lambda_2 < 0$, $\Delta > 0$, $R > 0$ are exact
definitions but mark noise as vortex in quiet regions. For pictures use a
fraction of the maximum, or Ω/Ω_R at 0.52.

**Single precision.** Reductions sum in double, but the fields come from
float32 populations: expect relative noise of 1e-7 in the velocity and
more in its derivatives. Use double precision for budgets like §4.3.

**Averaging windows.** The first sample sets the shift: start averaging
after the transient, not before, and check `averaging_samples`. Changing
the field list or `every` silently restarts the sums. Average over many
periods of the slowest motion.

**Spectra include wall cells.** See §7.1. Also: `scalar_spectrum`
subtracts the mean over the fluid and counts walls as zero.

**Leakage and aliasing.** A non-periodic signal needs a window (the
default); a probe sampled too rarely aliases (§7.2).

**Debugging.**

1. Check one field against NumPy on a small grid: the scripts in
   `docs/post/` each contain a NumPy version of what they test (e.g.
   `np_d1` in `gradients.py`, `np_liutex` in `vortex_criteria.py`).
2. In a periodic flow, check $-\mathrm{d}E/\mathrm{d}t = \int\varepsilon$
   (§4.3); in convection, check the four Nusselt forms (§5.4).
3. For averages, compare with a few samples recorded by hand
   (`averaging.py`, part c).
4. A NaN in `plane_average` is a plane without fluid, not a bug.

---

## 11. Where the code differs from the literature

1. **Ω threshold and ε.** The code follows Dong et al. (2018):
   $\varepsilon = 10^{-3}\max(b - a)$, the maximum over the fluid cells of
   the field passed in. Liu et al. (2016) used a fixed small number. So Ω of
   the same flow on two grids, or of a sub-region, uses a different ε; for
   comparisons, look at the Ω = 0.52 iso-surface of each field, not at Ω
   values of one field in another (§3.2).
2. **Spectra over walls.** Textbook channel spectra are taken per plane
   at fixed $y$, or over the fluid only; `energy_spectrum` and
   `scalar_spectrum` count wall and other non-fluid cells as zero and
   normalise per cell of the whole grid (§7.1).
3. **Kinetic energy** is $\tfrac12\int|u|^2$ (per unit density), not
   $\tfrac12\int\rho|u|^2$; at low Mach number they differ by
   $O(\mathrm{Ma}^2)$. Multiply by the reference density for an energy.
4. **Fallback periodogram.** Without SciPy, `time_spectrum` uses
   `numpy.hanning` (the symmetric window); SciPy's Welch uses the periodic
   Hann window. The two differ by $O(1/n)$.

Fixed: the strain rate from moments with MRT used $1/\tau$ for the trace,
which in the MRT of `collision.hpp` relaxes at $s_e$ (now §2.4, item 4);
in 2D Δ was $\lambda_{ci}^2$ instead of the discriminant (now §3.2).

---

## 12. References

Bibliographic data of every entry with a DOI were checked against
OpenAlex (DOI lookup) for this guide. Content notes say what the guide
uses; entries marked "(from memory, unverified)" were not checked.

1. Ahlers, G., Grossmann, S. & Lohse, D. (2009). Heat transfer and large
   scale dynamics in turbulent Rayleigh–Bénard convection. *Rev. Mod.
   Phys.* **81**, 503–537. doi:10.1103/RevModPhys.81.503 — the four
   Nusselt forms (§5).
2. Chan, T. F., Golub, G. H. & LeVeque, R. J. (1983). Algorithms for
   computing the sample variance: analysis and recommendations. *Am. Stat.*
   **37**, 242–247. doi:10.1080/00031305.1983.10483115 — cancellation in
   one-pass variance, shifted data (§6).
3. Chong, M. S., Perry, A. E. & Cantwell, B. J. (1990). A general
   classification of three-dimensional flow fields. *Phys. Fluids A* **2**,
   765–777. doi:10.1063/1.857730 — the Δ criterion.
4. Clever, R. M. & Busse, F. H. (1974). Transition to time-dependent
   convection. *J. Fluid Mech.* **65**, 625–645.
   doi:10.1017/S0022112074001571 — Nu = 2.661 at Ra = 10⁴, Pr = 0.71 (value
   as quoted in the repository; not re-read in the paper).
5. de Vahl Davis, G. (1983). Natural convection of air in a square cavity:
   a bench mark numerical solution. *Int. J. Numer. Meth. Fluids* **3**,
   249–264. doi:10.1002/fld.1650030305 — the heated-cavity benchmark used in
   [scalar-porous-guide](scalar-porous-guide.md) §4.4.
6. Dong, X., Gao, Y. & Liu, C. (2019). New normalized Rortex/vortex
   identification method. *Phys. Fluids* **31**, 011701.
   doi:10.1063/1.5066016 — Ω_R.
7. Dong, X., Wang, Y., Chen, X., Dong, Y., Zhang, Y. & Liu, C. (2018).
   Determination of epsilon for Omega vortex identification method.
   *J. Hydrodyn.* **30**, 541–548. doi:10.1007/s42241-018-0066-x —
   ε = 0.001 max(b − a) (bibliographic data checked by title; pages from
   memory).
8. Fornberg, B. (1988). Generation of finite difference formulas on
   arbitrarily spaced grids. *Math. Comp.* **51**, 699–706.
   doi:10.1090/S0025-5718-1988-0935077-0 — the one-sided stencils.
9. Harris, F. J. (1978). On the use of windows for harmonic analysis with
   the discrete Fourier transform. *Proc. IEEE* **66**, 51–83.
   doi:10.1109/PROC.1978.10837 — leakage and the Hann window.
10. Hunt, J. C. R., Wray, A. A. & Moin, P. (1988). Eddies, streams, and
    convergence zones in turbulent flows. Center for Turbulence Research,
    Report CTR-S88, 193–208 (title, authors and year checked in OpenAlex;
    no DOI) — the Q criterion.
11. Jeong, J. & Hussain, F. (1995). On the identification of a vortex.
    *J. Fluid Mech.* **285**, 69–94. doi:10.1017/S0022112095000462 — λ2.
12. Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. &
    Viggen, E. M. (2017). *The Lattice Boltzmann Method: Principles and
    Practice.* Springer. doi:10.1007/978-3-319-44649-3 — §4.1, §6.3: the
    stress from non-equilibrium moments.
13. Liu, C., Gao, Y., Tian, S. & Dong, X. (2018). Rortex—A new vortex
    vector definition and vorticity tensor and vector decompositions.
    *Phys. Fluids* **30**, 035103. doi:10.1063/1.5023001 — Liutex (Rortex).
14. Liu, C., Wang, Y., Yang, Y. & Duan, Z. (2016). New omega vortex
    identification method. *Sci. China Phys. Mech. Astron.* **59**, 684711.
    doi:10.1007/s11433-016-0022-6 — Ω.
15. Pope, S. B. (2000). *Turbulent Flows.* Cambridge University Press —
    energy spectra, dissipation, Reynolds stresses.
16. Shraiman, B. I. & Siggia, E. D. (1990). Heat transport in
    high-Rayleigh-number convection. *Phys. Rev. A* **42**, 3650–3653.
    doi:10.1103/PhysRevA.42.3650 — the exact dissipation relations.
17. Smith, O. K. (1961). Eigenvalues of a symmetric 3 × 3 matrix.
    *Commun. ACM* **4**, 168. doi:10.1145/355578.366316 — the closed form
    used for λ2.
18. Wang, Y., Gao, Y. & Liu, C. (2019). Explicit formula for the Liutex
    vector and physical meaning of vorticity based on the Liutex-Shear
    decomposition. *J. Hydrodyn.* **31**, 464–474.
    doi:10.1007/s42241-019-0032-2 — the formula for R.
19. Welch, P. D. (1967). The use of fast Fourier transform for the
    estimation of power spectra: a method based on time averaging over
    short, modified periodograms. *IEEE Trans. Audio Electroacoust.* **15**,
    70–73. doi:10.1109/TAU.1967.1161901 — `time_spectrum`.
20. Welford, B. P. (1962). Note on a method for calculating corrected sums
    of squares and products. *Technometrics* **4**, 419–420.
    doi:10.1080/00401706.1962.10490022 — the one-pass alternative (§6.1).
