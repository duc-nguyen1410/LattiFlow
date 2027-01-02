# Tutorial: two-phase flow with the conservative phase-field method

This guide explains how LattiFlow simulates two immiscible fluids, such as
water and air or oil and water. It starts from the problem, builds the method
step by step and derives every formula the solver uses: the interface
equation, its lattice Boltzmann form, the surface-tension force, the
velocity-based flow model and the choice of parameters. Each formula names
the file and function where the code computes it, and a script checks that
the code and the formula agree to round-off. Every number and figure comes
from a script in [`docs/multiphase/`](multiphase/) that you can rerun.

Read the [LBM guide](lbm-guide.md) first if the lattice Boltzmann method is
new to you: this guide uses its equilibrium, its Chapman–Enskog expansion and
its units. A short summary of the same material is in
[methods §18](methods.md#18-two-phase-flow-conservative-phase-field) and in
[algorithms/phase_field.md](algorithms/phase_field.md) and
[algorithms/phase_step.md](algorithms/phase_step.md).

**Contents**

1. [The problem: two fluids and an interface](#1-the-problem-two-fluids-and-an-interface)
2. [The interface: the conservative Allen–Cahn equation](#2-the-interface-the-conservative-allencahn-equation)
3. [Coupling to the flow](#3-coupling-to-the-flow)
4. [One time step as the code does it](#4-one-time-step-as-the-code-does-it)
5. [Parameters and dimensionless numbers](#5-parameters-and-dimensionless-numbers)
6. [Validation](#6-validation)
7. [Usage: Python and C++](#7-usage-python-and-c)
8. [Pitfalls and debugging](#8-pitfalls-and-debugging)
9. [References](#9-references)

**Running the scripts.** Build LattiFlow first ([Installation](getting-started/installation.md)), then
run from the repository root inside the conda environment:

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate LattiFlow
export PYTHONPATH=$PWD/build/release/python    # the Python module of your build
cd docs/multiphase
python check_formulas.py     # the formulas of §2-§4 against the code, except §2.7
python flat_interface.py     # tanh profile, W and M, Figure 1                (§6.1)
python laplace_law.py        # Laplace law 2D/3D, spurious currents, Figure 2 (§6.2)
python oscillation.py        # oscillating drop vs linear theory, Figure 3    (§6.3)
python plot_bubble.py        # Figure 4, from stored runs; its first lines have the commands   (§6.4)
python ratio_limit.py        # largest density ratio                          (§6.6)
python units.py              # the worked parameter example (no LattiFlow)    (§5)
cd ../..
bash docs/multiphase/build_cpp.sh && ./build/release/multiphase_droplet   # C++ (§7.2)
```

`build/release` is the directory that `bash scripts/build.sh` creates. If you
built elsewhere, point `PYTHONPATH` there. `check_formulas.py` imports the
small NumPy reference implementation [`phase_numpy.py`](multiphase/phase_numpy.py)
(and, through it, [`../lbm/lbm_numpy.py`](lbm/lbm_numpy.py)); run the
scripts from `docs/multiphase`, where they also write their CSV and PNG files. Run times on a laptop GPU (RTX 2000 Ada) are given in each
script; `laplace_law.py` takes about 10 minutes, the others 3 or less. The older scripts of the folder
(`laplace.py`, `poiseuille.py`, `rayleigh_taylor.py`, `bubble1000.py`) belong
to the validation table of methods §18; see the folder's
[README](multiphase/README.md).

**Units.** Everything is in lattice units (cell size 1, time step 1)
unless stated otherwise. §5 converts.

---

## 1. The problem: two fluids and an interface

### 1.1 What has to be computed

Two fluids that do not mix, say a heavy one (H, water) and a light one (L,
air), share a box. Each obeys the incompressible Navier–Stokes equations with
its own density $\rho$ and viscosity $\mu$. Where they meet there is an
interface, and at the interface three things happen:

1. the interface moves with the fluid (it is a material surface);
2. the velocity and the tangential stress are continuous;
3. the normal stress jumps by the surface tension times the curvature,
   $p_{in} - p_{out} = \sigma\kappa$ for fluids at rest (the Laplace law),
   with $\kappa = 1/R$ for a circle and $2/R$ for a sphere of radius $R$.

So a two-phase solver must (a) know where the interface is, (b) give each
point the right density and viscosity, and (c) apply the surface-tension
force at the right place.

### 1.2 Sharp and diffuse interfaces

A **sharp-interface** method treats the interface as a surface of zero
thickness: a front of marker points, a volume-of-fluid fraction or the zero
level of a level-set function. The jumps of 1.1 are imposed on that surface.
This is accurate but needs geometry: reconstructing the surface, its normal
and curvature, cutting cells. On a lattice Boltzmann grid, where everything
else is local arithmetic on neighbouring cells, this is awkward.

A **diffuse-interface** (phase-field) method replaces the surface by a thin
layer of finite width $W$ in which an order parameter $\phi$ changes smoothly
from one fluid to the other. In LattiFlow

$$
\phi = 0 \text{ in the light fluid}, \qquad \phi = 1 \text{ in the heavy fluid},
$$

and the interface is the level $\phi = \tfrac12$. The density, viscosity
and surface-tension force are smooth functions of $\phi$ and its
derivatives, so no surface ever has to be reconstructed: the normal is
$\nabla\phi/|\nabla\phi|$ and the surface tension is a body force that is
non-zero only inside the layer. The price is that the layer must be
resolved: $W$ is 3–5 cells, and an object must be several $W$ across to look
sharp (§5, §6.2).

```{image} pictures/phase_interface.png
:alt: Left, a heavy drop on a grid of cells with a blurred edge. Right, the phase field along a cut through the edge: it rises from 0 in the light fluid to 1 in the heavy fluid, and from 0.12 to 0.88 over the width W of 4 cells
:width: 100%
:target: _images/phase_interface.png
```

*The layer on the grid, and $\phi$ along a cut through it. §2.1 derives the profile, §3 the density, the
viscosity and the surface-tension force. Click the picture to enlarge it.*

### 1.3 Why a conservative phase field

The order parameter needs an equation of motion. Two classic choices are:

- **Cahn–Hilliard**, $\partial_t\phi + \nabla\cdot(\phi\mathbf u) = \nabla\cdot(M\nabla\mu_\phi)$:
  conservative but fourth order in space, and drops shrink by diffusion
  through the outer fluid.
- **Allen–Cahn** (Allen & Cahn 1979), $\partial_t\phi + \mathbf u\cdot\nabla\phi = -M\mu_\phi$:
  second order, but not conservative, and the interface moves with a speed
  proportional to its curvature, so small drops disappear.

The **conservative Allen–Cahn equation** (Sun & Beckermann 2007; Chiu & Lin
2011) keeps the good parts of both: it is second order, it conserves
$\int\phi\,dV$ exactly, and it has no curvature-driven motion. Its lattice
Boltzmann form (Geier, Fakhari & Lee 2015) is a small change of the
standard advection–diffusion scheme. LattiFlow uses it together with the
velocity-based flow model of Fakhari, Mitchell, Leonardi & Bolster (2017),
which stays stable at large density ratios. Begmohammadi et al. (2020)
compare this combination ("model A" there) with other conservative
Allen–Cahn LBMs.

---

## 2. The interface: the conservative Allen–Cahn equation

### 2.1 The profile we want

Start from what the interface should look like. Across a flat interface at
$x = 0$ we want a smooth step of width $W$:

$$
\phi_0(x) = \tfrac12 + \tfrac12\tanh\!\left(\frac{2x}{W}\right).
$$

Since $\tanh(\pm1) = \pm0.76$, $\phi_0$ goes from 0.12 to 0.88 over the
distance $W$; this is what "width $W$" means. Differentiate:

$$
\phi_0' = \frac{1}{W}\,\mathrm{sech}^2\!\left(\frac{2x}{W}\right),\qquad
\phi_0(1 - \phi_0) = \tfrac14\left[1 - \tanh^2\!\left(\frac{2x}{W}\right)\right] = \tfrac14\,\mathrm{sech}^2\!\left(\frac{2x}{W}\right),
$$

so the profile satisfies the first-order equation

$$
\phi_0' = \frac{4\phi_0(1 - \phi_0)}{W}. \tag{2.1}
$$

This is the key identity: on the equilibrium profile, the slope is a
function of $\phi$ alone.

### 2.2 The equation

Diffusion $M\nabla^2\phi$ widens any step; we need a counter term that
sharpens it, exactly in balance on the profile (2.1). Write the diffusive
flux $-M\nabla\phi$ and add the flux $M\,\theta\,\mathbf n$, pointing along
the normal $\mathbf n = \nabla\phi/|\nabla\phi|$ with magnitude
$\theta = 4\phi(1-\phi)/W$. The conservative Allen–Cahn equation is

$$
\partial_t\phi + \nabla\cdot(\phi\mathbf u) = \nabla\cdot\left[M\left(\nabla\phi - \frac{4\phi(1-\phi)}{W}\,\mathbf n\right)\right]. \tag{2.2}
$$

```{image} pictures/interface_balance.png
:alt: Three plots of the phase across the interface, from 0 to 1. With diffusion alone the layer gets wider. With the second flux alone it becomes a sharp step. With both it stays as it was, with the width W
:width: 100%
:target: _images/interface_balance.png
```

*Solutions of (2.2) in one dimension, without a flow: the start (dashed), and the layer after 0.05 and 0.25 of the time
$W^2/M$. Click the picture to enlarge it.*

Three properties follow directly:

1. **The tanh profile is steady.** Across a flat interface
   $\nabla\phi = \phi'\mathbf n$ and, by (2.1), the bracket vanishes: the
   two fluxes cancel point by point, not just on average.
2. **Mass is conserved.** The right side is a divergence, so
   $\frac{d}{dt}\int\phi\,dV = 0$ in a periodic or closed box.
3. **No motion by curvature.** For a curved interface with a tanh profile
   along the normal, $\nabla\phi = |\nabla\phi|\mathbf n$ with
   $|\nabla\phi| = \theta$; the flux is still zero, also for a circle. The
   classic Allen–Cahn equation instead gives the interface a normal speed
   $M\nabla\cdot\mathbf n$ (curvature times mobility). With (2.2) a drop
   keeps its radius.

$M$ (lattice units: cells²/step) sets how fast a disturbed profile returns
to tanh: a profile of width $W$ relaxes on the diffusive time $W^2/M$.
$W$ and $M$ are numerical parameters: in the limit $W \to 0$ the interface
becomes sharp and its motion follows $\mathbf u$ alone. §5 discusses how to
choose them; §6.1 shows the relaxation.

### 2.3 The lattice Boltzmann form

Equation (2.2) is an advection–diffusion equation with an extra flux. The
LBM for advection–diffusion uses one population $h_i$ per velocity with
$\phi = \sum_i h_i$, the equilibrium $h_i^{eq} = \phi\,\Gamma_i(\mathbf u)$
and a BGK relaxation. Here

$$
\Gamma_i(\mathbf u) = w_i\left[1 + 3\,\mathbf c_i\cdot\mathbf u + \tfrac92(\mathbf c_i\cdot\mathbf u)^2 - \tfrac32 u^2\right]
$$

is the flow equilibrium for unit density ([LBM guide §3](lbm-guide.md#3-the-equilibrium-and-the-moments)),
on the same lattice as the flow (D2Q9, D3Q19 or D3Q27). The extra flux
enters as a source $R_i$. LattiFlow's update, in `phase_cell()` of
[`phase_field.hpp`](../include/lattiflow/detail/cell/phase_field.hpp), is

$$
h_i^* = h_i - \omega_\phi\left(h_i - \phi\,\Gamma_i(\mathbf u)\right) + \left(1 - \frac{\omega_\phi}{2}\right)R_i,\qquad
R_i = w_i\,\mathbf c_i\cdot\mathbf n\;\frac{4\phi(1-\phi)}{W}, \tag{2.3}
$$

followed by streaming, $h_i(\mathbf x + \mathbf c_i, t+1) = h_i^*(\mathbf x, t)$.
The mobility is

$$
M = c_s^2\left(\frac{1}{\omega_\phi} - \frac12\right),\qquad c_s^2 = \tfrac13,
\qquad\text{so}\qquad \omega_\phi = \frac{1}{3M + \tfrac12}, \tag{2.4}
$$

set in `phase_params()` of [`solver_phase.hpp`](../include/lattiflow/detail/uniform/solver_phase.hpp)
(`pp.omega_phi = 1 / (3 M + 0.5)`). The velocity $\mathbf u$ is the fluid
velocity of the same cell and time step (§3). Where $|\nabla\phi| < 10^{-12}$
(far from any interface) the normal is undefined and the code sets $R_i = 0$.

### 2.4 Why this recovers (2.2)

The moments of the two ingredients are (checked by `check_formulas.py`,
part 4, for all three lattices):

$$
\sum_i h_i^{eq} = \phi,\quad \sum_i \mathbf c_i h_i^{eq} = \phi\mathbf u,\quad
\sum_i \mathbf c_i\mathbf c_i h_i^{eq} = \phi(c_s^2\mathbf I + \mathbf u\mathbf u);\qquad
\sum_i R_i = 0,\quad \sum_i\mathbf c_i R_i = c_s^2\,\theta\,\mathbf n,
$$

with $\theta = 4\phi(1-\phi)/W$; the last one uses
$\sum_i w_i\mathbf c_i\mathbf c_i = c_s^2\mathbf I$. Now follow the
Chapman–Enskog argument of [LBM guide §5](lbm-guide.md#5-chapmanenskog-where-the-navierstokes-equations-come-from)
with $\tau_\phi = 1/\omega_\phi$. Taylor-expand the update to second order
with $D_i = \partial_t + \mathbf c_i\cdot\nabla$:

$$
D_i h_i + \tfrac12 D_i^2 h_i = -\frac{1}{\tau_\phi}(h_i - h_i^{eq}) + \left(1 - \frac{1}{2\tau_\phi}\right)R_i .
$$

To first order, $h_i - h_i^{eq} = -\tau_\phi D_i h_i^{eq} + (\tau_\phi - \tfrac12)R_i$.
Sum the expanded equation over $i$ (collision and $R_i$ have zero sum), and
use the first-order result in the $\tfrac12 D_i^2$ term:

$$
\partial_t\phi + \nabla\cdot(\phi\mathbf u) + \left(1 - \frac{1}{2\tau_\phi}\right)\nabla\cdot\mathbf J + \frac12\left(1 - \frac{1}{2\tau_\phi}\right)\nabla\cdot\sum_i\mathbf c_i R_i = 0,
\qquad \mathbf J = \sum_i\mathbf c_i(h_i - h_i^{eq}).
$$

The non-equilibrium flux is
$\mathbf J = -\tau_\phi c_s^2\nabla\phi + (\tau_\phi - \tfrac12)c_s^2\theta\mathbf n$
plus terms of order $u$ (from $\partial_t(\phi\mathbf u) + \nabla\cdot(\phi\mathbf u\mathbf u)$,
small at low Mach number). Collect the $\theta$ terms:
$(1 - \tfrac{1}{2\tau_\phi})(\tau_\phi - \tfrac12) + \tfrac12(1 - \tfrac{1}{2\tau_\phi}) = \tau_\phi - \tfrac12$.
The diffusion term has the same factor, $(1 - \tfrac{1}{2\tau_\phi})\tau_\phi = \tau_\phi - \tfrac12$. So

$$
\partial_t\phi + \nabla\cdot(\phi\mathbf u) = \nabla\cdot\left[c_s^2\left(\tau_\phi - \tfrac12\right)\left(\nabla\phi - \theta\,\mathbf n\right)\right],
$$

which is (2.2) with $M$ of (2.4). The factor $(1 - \omega_\phi/2)$ in front of
$R_i$ is what makes the counter flux carry the same coefficient $M$ as the
diffusion; with a plain $R_i$ it would carry $c_s^2\tau_\phi$ instead and
the profile would come out narrower than $W$.

**Another way to write it.** Some papers put the counter term into the
equilibrium instead, $h_i^{eq} = \phi\Gamma_i + (M/c_s^2)\,R_i$, with no
separate source (Fakhari et al. 2017 write it this way; from memory,
unverified). The two forms are identical: relaxing
$-\omega_\phi(h_i - \phi\Gamma_i - aR_i)$ adds $\omega_\phi a R_i$, and
$\omega_\phi a = 1 - \omega_\phi/2$ gives $a = \tau_\phi - \tfrac12 = M/c_s^2$.

### 2.5 Gradients on the lattice

The normal needs $\nabla\phi$, and the chemical potential (§3.2) needs
$\nabla^2\phi$. LattiFlow computes both from the neighbours on the flow
stencil, in `phase_gradients()`:

$$
\nabla\phi \approx \frac{1}{c_s^2}\sum_i w_i\,\mathbf c_i\,\phi(\mathbf x + \mathbf c_i),\qquad
\nabla^2\phi \approx \frac{2}{c_s^2}\sum_i w_i\left[\phi(\mathbf x + \mathbf c_i) - \phi(\mathbf x)\right]. \tag{2.5}
$$

Why these weights: Taylor-expand $\phi(\mathbf x + \mathbf c_i)$ and use the
lattice moments $\sum w_i c_{ia}c_{ib} = c_s^2\delta_{ab}$ and
$\sum w_i c_{ia}c_{ib}c_{ic}c_{id} = c_s^4(\delta_{ab}\delta_{cd} + \delta_{ac}\delta_{bd} + \delta_{ad}\delta_{bc})$
(odd moments vanish). Then

$$
\frac{1}{c_s^2}\sum_i w_i\mathbf c_i\phi(\mathbf x + \mathbf c_i) = \nabla\phi + \frac{c_s^2}{2}\nabla\nabla^2\phi + \dots
= \nabla\phi + \tfrac16\nabla\nabla^2\phi + \dots,
$$

$$
\frac{2}{c_s^2}\sum_i w_i[\phi(\mathbf x + \mathbf c_i) - \phi] = \nabla^2\phi + \frac{c_s^2}{4}\nabla^4\phi + \dots
= \nabla^2\phi + \tfrac1{12}\nabla^4\phi + \dots
$$

Both are second order, and the leading errors are built from $\nabla$ and
$\nabla^2$ only: they do not prefer the lattice directions ("isotropic"
differences). This matters for the normal of a curved interface: an
anisotropic gradient would make a drop slightly square and drive spurious
currents along the diagonals. `check_formulas.py` (part 3) confirms the
leading error terms on D2Q9 and D3Q19 (measured error / predicted term =
1.00 at the coarsest wave) and that the normal of a circle of radius 20 with
$W = 4$ points along the radius to within 0.068 degrees.

The density gradient is $\nabla\rho = (\rho_H - \rho_L)\nabla\phi$ from the
same stencil. In place of a neighbour that is a wall, the sums take the value
behind the wall that belongs to its contact angle.

### 2.6 Walls: the contact angle

```{image} pictures/contact_angle.png
:alt: Three drops of the heavy fluid on a wall. With a contact angle of 60 degrees the drop spreads, with 90 degrees it is half a disc, with 120 degrees it draws together
:width: 100%
:target: _images/contact_angle.png
```

*The same amount of the heavy fluid at rest on three walls. Click the picture to enlarge it.*

At a wall the interface stands at the contact angle $\theta_c$, measured in the heavy fluid. Let
$\mathbf e$ be the normal of the wall that points into the fluid. In the layer $\nabla\phi$ points
into the heavy fluid and has the length $4\phi(1-\phi)/W$ by (2.1), so at the wall

$$
\mathbf e\cdot\nabla\phi = -\frac{4}{W}\cos\theta_c\;\phi(1 - \phi) . \tag{2.6}
$$

Below 90° $\phi$ falls with the distance from the wall: the heavy fluid lies on the wall. This is the condition of
Fakhari & Bolster (2017) and Liang et al. (2019).

Divide (2.6) by $\phi(1-\phi)$. The left side is then the slope of $\ln\bigl(\phi/(1-\phi)\bigr)$, and the right side is
a constant. So this logarithm rises by $4\cos\theta_c/W$ from a fluid cell to the wall cell behind it. With the phase
$\phi$ in the fluid cell, the value behind the wall is

$$
\phi_b = \frac{\phi}{\phi + (1 - \phi)\,e^{-4\cos\theta_c/W}} \tag{2.7}
$$

(`phase_behind_wall()` in [`phase_field.hpp`](../include/lattiflow/detail/cell/phase_field.hpp)). At 90° it is $\phi$
itself, a zero normal derivative. For a flat interface that meets the wall at $\theta_c$ the step is exact, for any
position of the interface. With the slope taken half way between the two cells instead, drops with $W = 4$ ended at
25.7° for 30° and at 152.8° for 150°.

**The diagonals.** A diagonal link into a flat wall ends in a wall cell that has another fluid cell in front of
it. The rule starts from the phase of that cell (`phase_in_wall()`). Then all fluid cells beside the wall see
the same value in a wall cell. With their own phase instead, drops at rest miss the angle by up to 10°.

**Measured** with drops at rest in 2D, as large as half a disc of 24 cells in radius, with $W = 4$. The angle is that
of a circle through $\phi = 1/2$, without the three cells beside the wall:

| Contact angle given | 30° | 45° | 60° | 90° | 120° | 150° |
|---|---|---|---|---|---|---|
| Density ratio 1 | 28.6° | 44.1° | 59.5° | 90.0° | 120.2° | 150.0° |
| Density ratio 1000 | 28.6° | | 59.4° | | 120.5° | 150.8° |

A thin drop comes to rest slowly. For 30° and 45° two runs, one from each side, ended at the same angle. Outside this
range drops do not keep their angle: one of 15° had spread to 10° at the end of its run, and one of 165° left the
wall.

In 3D, with drops as large as half a ball of 14 cells in radius, 30° gives 28.5° and 60° gives 59.5°. A drop of 150°
stands on a small circle there. It has 155°, and 152° when the ball has 20 cells in radius. The tests are in
[`test_contact_angle.py`](../python/tests/test_contact_angle.py), and the example
[a drop on a wall](examples/drop_on_a_wall.md) shows three drops.

### 2.7 The same equation by finite volumes

`add_phase_field(..., scheme="weno5")` moves $\phi$ without the populations $h_i$. Each cell exchanges
$\phi$ with its neighbours directly. With the counter term of (2.2) as a vector,
$\mathbf s = 4\phi(1-\phi)\,\mathbf n/W$, one step is

$$
\phi^{t+1}(\mathbf x) = \phi(\mathbf x) - \sum_{\text{faces}} (\mathbf u\cdot\mathbf e_f)\,\phi_f
 + \sum_i 6 w_i M J_i(\mathbf x) , \tag{2.8}
$$

$$
J_i(\mathbf x) = \phi(\mathbf x + \mathbf c_i) - \phi(\mathbf x)
 - \tfrac12\,\mathbf c_i\cdot\bigl(\mathbf s(\mathbf x) + \mathbf s(\mathbf x + \mathbf c_i)\bigr) ,
$$

with all values on the right from step $t$ and $\mathbf e_f$ the outward normal of a face
(`phase_volume_step()` in [`phase_volumes.hpp`](../include/lattiflow/detail/cell/phase_volumes.hpp)).

- **Transport**, the first sum. The velocity at a face is the mean of its two cells. The phase at the face is the
  fifth-order WENO value of the [sharp scalars](algorithms/weno_scalar.md), minus $\tfrac12\mathbf u\cdot\mathbf s$.
  In an interface at rest with itself $\mathbf s = \nabla\phi$, so this is the value half a step later. The step
  is then of second order in time with one evaluation.
- **Mobility**, the second sum. It is $M\nabla\cdot(\nabla\phi - \mathbf s)$ on the links of the lattice, with
  the weights of (2.5). With fluxes along the axes alone a small bubble at rest becomes a little square.
- **Walls.** No flux goes through a wall. Where the WENO value needs a cell behind a wall, it takes the last cell
  in front of it. The contact angle comes in through $\mathbf s$ and the forces.

What one cell gives, its neighbour gets, so $\sum\phi$ stays to round-off. In single precision it changed by
$2\times10^{-6}$ in 20 000 steps of a drop at rest, against $2\times10^{-4}$ with the populations. Which scheme to
take: [two-phase flow](user-guide/two-phase.md#finite-volumes-for-the-interface).

**The largest mobility.** One step multiplies a pattern that changes its sign from cell to cell by

$$
1 - 6M \sum_i w_i\,\bigl(1 - \cos \mathbf k\cdot\mathbf c_i\bigr) , \tag{2.9}
$$

and it grows when this is below $-1$. The first pattern to grow changes along two axes, like the fields of a chessboard,
$\mathbf k = (\pi, \pi)$. Its sum is $8/9$, so $M < 3/8 = 0.375$ in cells and time steps, in 2D and with D3Q19. With
D3Q27 the pattern that changes along all three axes comes first, with $26/27$: $M < 9/26 = 0.346$. A larger mobility
is an error.

---

## 3. Coupling to the flow

### 3.1 Density and viscosity

Inside the layer the fluid properties are interpolated (`phase_properties()`):

$$
\rho = \rho_L + \bar\phi(\rho_H - \rho_L),\qquad
\mu = \rho\nu = \mu_L + \bar\phi(\mu_H - \mu_L),\qquad
\nu = \mu/\rho,\qquad \bar\phi = \min(\max(\phi, 0), 1). \tag{3.1}
$$

Two choices here deserve a word.

- **Linear dynamic viscosity**, not linear kinematic viscosity. With linear
  $\nu$ the product $\rho\nu$ inside the layer reaches up to about
  $\rho_H\nu_L/4$ when $\nu_L \gg \nu_H$: a viscous shell around a bubble
  that, in the rising-bubble benchmark with $\nu_L = 10\nu_H$, halved the
  rise velocity (methods §18). Linear $\mu$ stays between the two fluids'
  values.
- **Clipping.** $\phi$ overshoots $[0, 1]$ by a little (§6.1); at a density
  ratio of 1000 an undershoot $\phi = -0.002$ would give $\rho \approx -1$.
  The clip applies only to the properties; $\phi$ itself (and its mass) is
  not changed.

```{image} pictures/layer_viscosity.png
:alt: Left: a graph of the dynamic viscosity across the interface. The blue curve rises evenly from the light to the heavy fluid, the red dashed curve has a maximum of 2.8 times the heavy fluid in the layer. Right: a rising bubble without and with a viscous shell.
:width: 100%
:target: _images/layer_viscosity.png
```

*Left: the dynamic viscosity through the interface for the two fluids of test case 2 in §6.4. Blue: linear in $\phi$, as in
(3.1). Red: what a linear kinematic viscosity would give. Right: what this did to the rising bubble. Click the picture to
enlarge it.*

The local relaxation rate of the flow is $\omega = 1/(3\nu + \tfrac12)$, as
in single-phase flow.

### 3.2 Free energy and chemical potential

The surface tension comes from a free energy. Take the Cahn–Hilliard energy
(Cahn & Hilliard 1958; Jacqmin 1999)

$$
\mathcal E[\phi] = \int\left[\beta\,\phi^2(1-\phi)^2 + \frac{\kappa}{2}|\nabla\phi|^2\right]dV .
$$

The double well $\beta\phi^2(1-\phi)^2$ prefers pure fluids ($\phi = 0$ or
1); the gradient term penalises sharp changes. Their competition sets the
width and the energy of the interface. The chemical potential is the
variational derivative,

$$
\mu_\phi = \frac{\delta\mathcal E}{\delta\phi} = 2\beta\phi(1-\phi)(1-2\phi) - \kappa\nabla^2\phi
= 4\beta\phi(\phi - 1)(\phi - \tfrac12) - \kappa\nabla^2\phi, \tag{3.2}
$$

which is `chemical_potential()` in `phase_field.hpp`. A flat interface in
equilibrium has $\mu_\phi = 0$. Multiply $\kappa\phi'' = 2\beta\phi(1-\phi)(1-2\phi)$
by $\phi'$ and integrate once (both sides vanish far away):
$\tfrac{\kappa}{2}\phi'^2 = \beta\phi^2(1-\phi)^2$, so
$\phi' = \sqrt{2\beta/\kappa}\;\phi(1-\phi)$. Compared with (2.1), this is
the same tanh profile with

$$
\frac{4}{W} = \sqrt{\frac{2\beta}{\kappa}},\qquad W = \sqrt{\frac{8\kappa}{\beta}} .
$$

The surface tension is the excess energy per unit area. On the profile the
two parts of the energy density are equal, so

$$
\sigma = \int\kappa\,\phi'^2\,dx = \kappa\int_0^1\phi'\,d\phi = \kappa\sqrt{\frac{2\beta}{\kappa}}\int_0^1\phi(1-\phi)\,d\phi = \frac{\sqrt{2\kappa\beta}}{6}.
$$

Solving the two relations for $\beta$ and $\kappa$:

$$
\beta = \frac{12\sigma}{W},\qquad \kappa = \frac{3\sigma W}{2}, \tag{3.3}
$$

as `PhaseParams::set_interface()` sets them, with $\sigma/a(W)$ in place of
$\sigma$: on the grid an interface of $W$ cells carries only the part $a(W)$ of the
surface tension, 0.928 at $W = 4$ (§6.2). So the user gives $\sigma$ and $W$, and
the code derives the energy coefficients. Note that the same $W$ appears in the
Allen–Cahn counter term and in the free energy: the interface equation
keeps the profile that the free energy wants. `check_formulas.py` part 1
checks (3.3), $\sigma = \kappa\int\phi'^2$ and $\mu_\phi(\tanh) = 0$.

### 3.3 The surface-tension force

The force on the fluid is the "potential form" (Jacqmin 1999)

$$
\mathbf F_s = \mu_\phi\nabla\phi . \tag{3.4}
$$

```{image} pictures/drop_pressure.png
:alt: Left: a heavy drop on the grid with arrows in its interface that all point to the centre. Right: the pressure from the centre outwards; it is constant inside, falls in the interface and is zero outside. Below: the Laplace law and the example of a water drop.
:width: 100%
:target: _images/drop_pressure.png
```

*A heavy drop at rest in 2D, with a radius of 12 cells. Arrows and curve follow from (3.4) and the profile (2.1). The jump of
this curve is 0.9 % above $\sigma/R$, because the layer has a width; the solver gives 1.4 % (§6.2). Click the picture to enlarge
it.*

Why this gives the Laplace law: in a fluid at rest without gravity the
momentum balance is $\nabla p = \mathbf F_s = \mu_\phi\nabla\phi$. Take a
circular (2D) or spherical (3D) heavy drop of radius $R$ with the tanh
profile along the radius $r$. Then
$\nabla^2\phi = \phi'' + \frac{d-1}{r}\phi'$ in $d$ dimensions, and the
flat-interface part of $\mu_\phi$ cancels by §3.2, leaving
$\mu_\phi \approx -\kappa\frac{d-1}{r}\phi'$. Integrate along $r$ from the
centre (inside) to far away (outside):

$$
p_{in} - p_{out} = -\int_0^\infty\mu_\phi\,\phi'\,dr \approx \frac{(d-1)\kappa}{R}\int\phi'^2\,dr = \frac{(d-1)\,\sigma}{R},
$$

that is $\Delta p = \sigma/R$ in 2D and $2\sigma/R$ in 3D, the Laplace law.
The approximation is $1/r \approx 1/R$ inside the layer, an error of order
$(W/R)^2$. The discrete operators (2.5) add one of order $1/W^2$, which the
factor $a(W)$ takes out (§6.2).

Other forms exist: $-\phi\nabla\mu_\phi$ differs from (3.4) by the
gradient $\nabla(\phi\mu_\phi)$, which only changes the pressure, and the
continuum-surface-force form $\sigma\kappa\delta\,\mathbf n$ needs the
curvature. The potential form needs only $\mu_\phi$ and $\nabla\phi$, which
the cell already has, and gives smaller spurious currents than the others
(Jacqmin 1999; from memory, unverified).

### 3.4 The velocity-based flow model

The flow obeys the incompressible equations with variable $\rho$ and $\mu$:

$$
\rho\left(\partial_t\mathbf u + \mathbf u\cdot\nabla\mathbf u\right) = -\nabla p + \nabla\cdot\left[\mu\left(\nabla\mathbf u + \nabla\mathbf u^T\right)\right] + \mathbf F_s + \rho\mathbf g + \mathbf F_b,
\qquad \nabla\cdot\mathbf u = 0. \tag{3.5}
$$

**Why not the standard LBM?** In the standard method the populations carry
the density, $\rho = \sum f_i$. At a density ratio of 1000 the populations
jump by a factor 1000 across a layer of 4 cells; the scheme is weakly
compressible, so these jumps act like large density waves, and it becomes
unstable well before ratio 1000. The **velocity-based** ("pressure-based")
model instead lets the populations carry a normalised pressure and the
velocity, which are $O(1)$ in both fluids. Following Fakhari et al. (2017),
the populations $g_i$ have the moments

$$
p^* = \sum_i g_i = \frac{p}{\rho c_s^2},\qquad
\mathbf u = \sum_i\mathbf c_i g_i + \frac{\mathbf F}{2\rho_m}, \tag{3.6}
$$

and the update (`phase_cell()`, `pressure_eq()`) is

$$
g_i^* = g_i - \omega\left(g_i - g_i^{eq}\right) + \left(1 - \frac{\omega}{2}\right)F_i,\qquad
g_i^{eq} = p^* w_i + \Gamma_i(\mathbf u) - w_i,\qquad
F_i = w_i\frac{\mathbf c_i\cdot\mathbf F}{\rho_m\,c_s^2}. \tag{3.7}
$$

Here $\rho_m = \rho(\phi + \nabla^2\phi/4)$ is the mean density of the cell and its
neighbours (`mean_density()`). It differs from $\rho$ only inside the interface,
by a term of second order in the grid spacing; the end of this section shows why it
is needed. The moments of the equilibrium and the force term are (`check_formulas.py`
part 4)

$$
\sum_i g_i^{eq} = p^*,\quad \sum_i\mathbf c_i g_i^{eq} = \mathbf u,\quad
\sum_i\mathbf c_i\mathbf c_i g_i^{eq} = p^* c_s^2\mathbf I + \mathbf u\mathbf u;\qquad
\sum_i F_i = 0,\quad \sum_i\mathbf c_i F_i = \frac{\mathbf F}{\rho_m},\quad \sum_i\mathbf c_i\mathbf c_i F_i = 0 .
$$

These are the moments of the single-phase equilibrium for unit density with
the pressure $p^* c_s^2$ in place of $\rho c_s^2$. The Chapman–Enskog
expansion of the LBM guide therefore goes through unchanged and gives, per
unit mass,

$$
\partial_t p^* + \nabla\cdot\mathbf u = 0,\qquad
\partial_t\mathbf u + \mathbf u\cdot\nabla\mathbf u = -\nabla(p^* c_s^2) + \nabla\cdot\left[\nu\left(\nabla\mathbf u + \nabla\mathbf u^T\right)\right] + \frac{\mathbf F}{\rho}, \tag{3.8}
$$

with $\nu = c_s^2(1/\omega - \tfrac12)$. The first equation is an artificial
compressibility: $p^*$ changes by $O(\mathrm{Ma}^2)$, so
$\nabla\cdot\mathbf u \approx 0$.

**What force makes (3.8) equal to (3.5)?** Divide (3.5) by $\rho$ and
compare term by term. With $p = p^*\rho c_s^2$,

$$
\frac{\nabla p}{\rho} = \nabla(p^* c_s^2) + \frac{p^* c_s^2\,\nabla\rho}{\rho},\qquad
\frac{1}{\rho}\nabla\cdot\left[\rho\nu\,\mathsf S\right] = \nabla\cdot(\nu\,\mathsf S) + \frac{\nu\,\mathsf S\cdot\nabla\rho}{\rho},
\qquad \mathsf S = \nabla\mathbf u + \nabla\mathbf u^T .
$$

The terms with $\nabla\rho$ are what (3.8) misses. So the force must be

$$
\mathbf F = \underbrace{\mu_\phi\nabla\phi}_{\text{surface tension}}
+ \underbrace{\rho\mathbf g + \mathbf F_b}_{\text{gravity, body force}}
\;\underbrace{-\;p^* c_s^2\,\nabla\rho}_{\text{pressure correction}}
\;+\;\underbrace{\nu\,\mathsf S\cdot\nabla\rho}_{\text{viscous correction}}, \tag{3.9}
$$

which `phase_cell()` in `phase_field.hpp` computes as
`F = mu grad + rho_m g + f - ps drho / 3` plus `viscous_force()`. Both
corrections live only in the interface layer, where $\nabla\rho \ne 0$.

**The viscous correction without finite differences.** $\mathsf S$ could be
computed from the velocities of the neighbours, but the populations already
contain it. The second moment of the non-equilibrium part is, to first
order in the Chapman–Enskog expansion,

$$
\Pi = \sum_i\mathbf c_i\mathbf c_i\left(g_i - g_i^{eq}\right) = -\frac{c_s^2}{\omega}\,\mathsf S
\quad\Longrightarrow\quad
\nu\,\mathsf S\cdot\nabla\rho = -\frac{\nu\,\omega}{c_s^2}\,\Pi\cdot\nabla\rho = -3\nu\omega\,\Pi\cdot\nabla\rho, \tag{3.10}
$$

computed in `viscous_force()` (`k = -3 nu omega`). Fakhari et al. (2017)
call this the "improved locality" of the model: apart from $\phi$, every
quantity of a cell comes from the cell itself. Because $\Pi$ needs
$g_i^{eq}$ and hence $\mathbf u$, and $\mathbf u$ needs $\mathbf F$, the code
breaks the loop in two passes: it forms $\mathbf u$ with all forces except
the viscous one, evaluates $\Pi$ with that $\mathbf u$, then adds
$\mathbf F_\mu$ to $\mathbf F$ and $\mathbf F_\mu/(2\rho_m)$ to $\mathbf u$.

**Why the force is divided by $\rho_m$.** Take a flat interface at rest, normal to $x$,
under a pressure $p$ that is the same everywhere. The only force is the pressure
correction, $F = -p^* c_s^2\,\nabla\rho$. In a steady state at rest the populations
before the collision are $g_i = w_i\,(p^* - \tfrac32 c_i a)$ with $a = F/\rho_m$, those
after it $w_i\,(p^* + \tfrac32 c_i a)$, for every $\omega$, and streaming joins two
neighbouring cells:

$$
p^*(x+1) - p^*(x) = \tfrac32\left[a(x) + a(x+1)\right],\qquad
a(x) = -\frac{p^*(x)}{3}\,\frac{\rho(x+1) - \rho(x-1)}{2\,\rho_m(x)} .
$$

With $\rho_m(x) = [\rho(x-1) + 2\rho(x) + \rho(x+1)]/4$ this is

$$
p^*(x+1)\,\frac{\rho(x+1) + \rho(x+2)}{2\rho_m(x+1)} = p^*(x)\,\frac{\rho(x-1) + \rho(x)}{2\rho_m(x)} .
$$

Multiply these equations over all cells of the interface: the sums of neighbouring
densities cancel in pairs, and $p^*\rho$, that is $p$, is the same on both sides. If the
force is divided by the density $\rho(x)$ of the cell instead, nothing cancels, and a
part of the pressure is lost in the interface: 8 % at a density ratio of 10, 40 % at
100 and 70 % at 1000 for $W = 4$, still 23 % at 1000 for $W = 8$. A finer grid does not help
while $W$ stays the same number of cells. The versions 0.2.0 to 0.3.2 did this. A drop or bubble
at rest hides it if $p$ is close to zero at the interface, but a light fluid that pushes a
heavy one passes on too little momentum. Two tests of `test_multiphase.py` check both: a uniform
pressure stays uniform, and layers that a uniform force drives across their interfaces
move with force over mass.

**The force term.** $F_i$ in (3.7) has only a first moment; it lacks the
second-moment part $\propto \mathbf u\mathbf F + \mathbf F\mathbf u$ that the
Guo term of single-phase LattiFlow has ([LBM guide §7](lbm-guide.md#7-forces-the-guo-scheme)).
The missing part is an error of order $u F$ in the viscous stress. It is
small at the low Mach numbers used here, and it is the form of the
published model (Fakhari et al. 2017, as summarised in methods §18).
**Report:** this differs from the single-phase solver's forcing; whether the
original paper uses this first-order form or a Guo-type term was not
rechecked against the paper for this guide.

**Collision models.** `Config::collision` (BGK, TRT, MRT) applies to $g$
with the local $\omega$ as the shear rate; $h$ always uses BGK.

**Pressure output.** `pressure()` returns $p = p^*\rho c_s^2$ with the
$\rho$ of the cell, `velocity()` returns $\mathbf u$ of (3.6) with the full
force, `density()` returns $\rho(\phi)$ and `phase()` returns $\phi$.

### 3.5 Gravity and buoyancy

Gravity is the force $\rho(\phi)\mathbf g$ (`set_gravity`, or the
`gravity` property in Python). A uniform body force $\mathbf F_b$
(`set_body_force`) is added to it. Writing
$\mathbf F_b = -\rho_{ref}\mathbf g$ turns gravity into the buoyancy force
$(\rho - \rho_{ref})\mathbf g$: with $\rho_{ref} = \rho_H$ a light bubble
feels $-(\rho_H - \rho_L)\mathbf g$ (upward) and the heavy fluid feels
nothing. This is needed when the direction of gravity is periodic (there is
no bottom to carry the weight). Where a wall at the bottom carries the weight it is not needed
(§6.4 has a run with it).

Because the populations carry $p^* = p/(\rho c_s^2)$, a large hydrostatic
pressure inside the light fluid gives a large $p^*$ there, and the pressure
correction $-p^* c_s^2\nabla\rho$ becomes a large term that must cancel
against the discrete $\nabla p$. Across a flat interface it does, thanks to $\rho_m$
(§3.4); at a curved one up to some per cent of the pressure are left. Two rules follow
([methods §18](methods.md#18-two-phase-flow-conservative-phase-field)):
start from the pressure that the two fluids at rest take at once under gravity
and surface tension, and choose its free constant such that it is zero on
average at the interface. `Simulation.set_phase` does both; to `Solver` you
give the pressure, `set_phase(phi, pressure)`. §6.4 shows how much it matters.

Without gravity, a pressure that is zero in the light fluid starts more quietly still. For a heavy
drop of radius $R$ in the light fluid that is `sim.set_phase(phi, pressure=sigma / R * phi)`, for a light
bubble in the heavy fluid `pressure=-sigma / R * phi`, in 3D with `2 * sigma / R`. At a density ratio of 1000
and $R$ = 16 cells the pressure jump of a drop then swings between 0.96 and 1.03 of $\sigma/R$ in the first 2000
steps, instead of 0.86 to 1.29 with the start pressure of `Simulation.set_phase`; both settle to the same value.

---

## 4. One time step as the code does it

A time step of the regular `Solver` with a phase field is `run_phase_steps()`
in `solver_advance.hpp`, which launches two kernels of
[`phase_step.hpp`](../include/lattiflow/detail/uniform/phase_step.hpp) and swaps
buffers ([algorithms/phase_step.md](algorithms/phase_step.md)). The buffers
`f_` / `f_next_` hold $g_i$; `ph_h_` / `ph_h_next_` hold $h_i$, both as
post-collision values.

```{image} pictures/phase_order.png
:alt: Three steps on the same cells above a wall. PhaseSum: the phase of every fluid cell is the sum of its populations h after streaming. wall_phase: the phase behind the wall from the contact angle, only for cells beside a wall. PhaseStreamCollide: the gradients of the phase from the eight neighbours, surface tension, and the collision of g and h
:width: 100%
:target: _images/phase_order.png
```

*The kernels of one step. The one in the middle runs only if there are walls. Click the picture to enlarge it.*

1. **`PhaseSum`.** For every fluid cell, pull $h_i$ from $\mathbf x - \mathbf c_i$
   (or bounce back from a wall) and store $\phi = \sum_i h_i$. This is a
   separate kernel because the gradients (2.5) need $\phi$ of the
   *neighbours* at the same time level.
2. **`PhaseStreamCollide`.** For every fluid cell:
   1. pull $g_i$ and $h_i$; at walls apply half-way bounce-back,
      $g_i = g^*_{\bar i} + 6w_i\mathbf c_i\cdot\mathbf u_w$ and
      $h_i = h^*_{\bar i}$ (no flux of $\phi$ through a wall;
      `phase_boundaries()`);
   2. `phase_cell()`: $\nabla\phi$, $\nabla^2\phi$ (2.5); $\mu_\phi$ (3.2);
      $\rho$, $\nu$, $\omega$ (3.1) and $\rho_m$; $p^*$ and $\sum\mathbf c_i g_i$;
      $\mathbf F$ without the viscous part and a first $\mathbf u$;
      $\mathbf F_\mu$ (3.10) and the corrected $\mathbf u$; the collision of
      $g$ (3.7); the collision of $h$ (2.3);
   3. store $g^*$, $h^*$ and the outputs $p$, $\mathbf u$.
3. Swap the buffers.

Two things change this list. If there are walls, a kernel for the cells beside them, `wall_phase()`, computes the
values behind the walls (2.7) between 1 and 2. With `scheme="weno5"` the kernel
`PhaseMove` does the step (2.8) in place of `PhaseSum`. `PhaseStreamCollide` then has no $h_i$ and
stores $\mathbf s$ of each cell for the next step.

`set_phase(phi, p)` (`fill_phase()`) starts the fluid at rest:
$h_i = w_i\phi$ and $g_i = w_i p^*$ with $p^* = 3p/\rho(\phi)$, in both
buffers.

**Check against an independent implementation.** [`phase_numpy.py`](multiphase/phase_numpy.py)
codes this step from the formulas of this guide in about 100 lines of NumPy
(periodic, stationary walls with a contact angle, BGK). `check_formulas.py` (parts 5–7) runs the
solver and the NumPy step from the same state, an irregular drop (on the grids with walls
it touches the lower wall, which has a contact angle of 60°) with
noise in $\phi$ (so that $\phi$ leaves $[0, 1]$ and the clip is exercised),
random $p$, random non-equilibrium parts in $g$, gravity and a body force,
and compares after 1 and 10 steps:

```
D2Q9  grid (40, 34)  density ratio 1000  walls: 60 and 90 degrees
   5. set_phase(): populations() - w_i p*                       2.2e-19  ok
   6. after  1 steps: populations() - g*                        8.7e-19  ok
   6. after  1 steps: phase() - phi                             2.2e-16  ok
   6. after  1 steps: density() - rho(phi) (rel.)               4.4e-16  ok
   6. after  1 steps: pressure() - p                            8.3e-17  ok
   6. after  1 steps: velocity() - u                            1.3e-18  ok
   6. after 10 steps: populations() - g*                        5.6e-18  ok
   6. after 10 steps: phase() - phi                             8.9e-16  ok
   6. after 10 steps: density() - rho(phi) (rel.)               5.6e-15  ok
   6. after 10 steps: pressure() - p                            1.9e-16  ok
   6. after 10 steps: velocity() - u                            6.9e-18  ok
   6. phase mass: |sum phi(10) / sum phi(1) - 1|                1.0e-15  ok
   7. 2 rho_m u - (mu grad phi + F_mu) (code's phi, u)          3.2e-16  ok
      |F_mu| / |mu grad phi| = 1.1e-01
   ...
all checks passed
```

The populations, $\phi$, $\rho$, $p$ and $\mathbf u$ agree to round-off on
D2Q9 and D3Q27 with walls and on D2Q9 and D3Q19 without, at density ratios 10 to 1000, and
$\sum\phi$ is constant to round-off. Since $\phi$ after the second step is
the sum of the streamed $h^*$ of the first, this also checks the
Allen–Cahn collision (2.3), its normal and source term. Part 7 starts from
rest with $p = 0$: then the first step gives
$\mathbf u = (\mu_\phi\nabla\phi + \mathbf F_\mu)/(2\rho_m)$, and the
velocity the code returns equals the surface-tension force (3.4) computed by
NumPy from the code's own $\phi$, to round-off.

---

## 5. Parameters and dimensionless numbers

### 5.1 What the user chooses

`add_phase_field` takes seven numbers, all in lattice units
($\Delta x = \Delta t = 1$):

| argument | symbol | role |
|---|---|---|
| `rho_light`, `rho_heavy` | $\rho_L$, $\rho_H$ | densities at $\phi = 0$ and $\phi = 1$ |
| `nu_light`, `nu_heavy` | $\nu_L$, $\nu_H$ | kinematic viscosities; $\tau = 3\nu + \tfrac12$ |
| `sigma` | $\sigma$ | surface tension (force per length in 2D, per area in 3D) |
| `width` | $W$ | interface width in cells (default 4) |
| `mobility` | $M$ | interface mobility (default 0.02); $\tau_\phi = 3M + \tfrac12$ |

Add the gravity $\mathbf g$ and the body force $\mathbf F_b$ (§3.5), and the
grid. Two of these numbers are numerical: $W$ and $M$. The rest come from
the physics, through dimensionless groups.

### 5.2 The physical groups

For a bubble or drop of diameter $D$ (heavy fluid $H$ around it or inside
it), gravity $g$, surface tension $\sigma$ and the two fluids give seven
dimensional quantities ($D$, $g$, $\sigma$, $\rho_H$, $\rho_L$,
$\mu_H$, $\mu_L$) in three units (m, s, kg), so four groups fix the
problem (Buckingham). A common choice:

- the density ratio $\rho_H/\rho_L$ and the viscosity ratio $\mu_H/\mu_L$;
- the Eötvös (or Bond) number, gravity against surface tension,
  $$\mathrm{Eo} = \frac{\Delta\rho\, g D^2}{\sigma};$$
- a Reynolds number built on the gravity velocity $U_g = \sqrt{gD}$,
  $$\mathrm{Re}_g = \frac{\rho_H U_g D}{\mu_H} = \frac{\sqrt{gD}\,D}{\nu_H}.$$
  Hysing et al. (2009) call the same group the Archimedes number; others
  use the Ohnesorge number $\mathrm{Oh} = \mu_H/\sqrt{\rho_H\sigma D}$ or
  the Morton number $\mathrm{Mo} = g\mu_H^4\Delta\rho/(\rho_H^2\sigma^3)$,
  which depends on the fluids alone. Any four independent groups do.

Two more groups are numerical and have no physical counterpart:

- the Cahn number $\mathrm{Cn} = W/D$, the interface width over the size
  of the object; the sharp-interface limit is $\mathrm{Cn}\to 0$;
- the interface Péclet number $\mathrm{Pe} = U D/M$, the flow against the
  counter-diffusion of §2.2. Large Pe: the interface is carried faster
  than it can restore its profile. Small Pe: the interface diffuses and
  thin structures dissolve.

A third numerical constraint is the Mach number $\mathrm{Ma} = U/c_s$
with $c_s = 1/\sqrt 3$: the flow model is weakly compressible (§3.4), so
$U \lesssim 0.05$ in lattice units.

### 5.3 From groups to lattice parameters

Choose the resolution $D$ (cells) and the gravity velocity in lattice
units $U_g = \sqrt{g D}$ (sets the Mach number and, with $D$, the number of
steps per unit time $t_{ref} = D/U_g$). Take $\rho_H = 1$ (any value: §3.4
divides every force by $\rho$, so scaling all densities and $\sigma$ by one
factor changes nothing; `check_formulas.py` does not test this, but the
equations show it). Then each group fixes one parameter:

$$
g = \frac{U_g^2}{D},\qquad
\nu_H = \frac{U_g D}{\mathrm{Re}_g},\qquad
\nu_L = \nu_H\,\frac{\mu_L/\mu_H}{\rho_L/\rho_H},\qquad
\sigma = \frac{\Delta\rho\, g D^2}{\mathrm{Eo}},\qquad
\rho_L = \frac{\rho_H}{\rho_H/\rho_L}.
$$

The physical time step and cell size follow from $D$ and $U_g$:
$\Delta x = D_{phys}/D$ and $\Delta t = \Delta x\,U_g/U_{g,phys}$.

Then choose $W$ and $M$: $W = 4$ (§6.1, §6.2), $D \ge 10W$ or so, and $M$
such that $\mathrm{Pe} = U_g D/M$ is of order 10–100.

### 5.4 Worked example: an air bubble in water

A 2 mm air bubble rising in water at 20 °C: water $\rho = 998$ kg/m³,
$\mu = 1.0\times10^{-3}$ Pa s; air $\rho = 1.2$ kg/m³,
$\mu = 1.8\times10^{-5}$ Pa s; $\sigma = 0.072$ N/m; $g = 9.81$ m/s².
`units.py` prints

```text
physical groups
   density ratio 832, viscosity ratio 55.6
   Eo = 0.543, Oh = 2.64e-03, Re_g = sqrt(g D) D / nu_w = 280, sqrt(g D) = 0.140 m/s
   Morton number g mu^4 drho / (rho^2 sigma^3) = 2.63e-11
```

and the lattice parameters for three resolutions and three velocity scales
(excerpt):

```text
   D    sqrt(gD)    g_lat     nu_water  tau_water  nu_air   sigma_lat  Ma_est  t_ref(steps)
    40    0.02    1.00e-05    0.00286    0.5086    0.0428     0.0294   0.035      2000
    80    0.02    5.00e-06    0.00572    0.5172    0.0857     0.0588   0.035      4000
   160    0.02    2.50e-06    0.01145    0.5343    0.1713     0.1177   0.035      8000
   160    0.04    1.00e-05    0.02289    0.5687    0.3427     0.4707   0.069      4000
```

Take the row $D = 80$, $U_g = 0.02$: $g = 0.02^2/80 = 5\times10^{-6}$,
$\nu_w = 0.02\cdot 80/280 = 0.00572$,
$\nu_a = \nu_w(\mu_a/\mu_w)(\rho_w/\rho_a) = 0.00572 \times 0.018 \times 832 = 0.0857$; and
$\sigma = (1 - 1/832)\cdot 5\times10^{-6}\cdot 80^2/0.543 = 0.0588$.
One unit of $t_{ref} = D/U_g$ is 4000 steps; $\Delta x = 25$ µm and
$\Delta t = 25\,\mu\mathrm m \times 0.02/0.140\,\mathrm{m/s} = 3.6$ µs.
With $M = 0.02$, $\mathrm{Pe} = 0.02\cdot 80/0.02 = 80$.

The table shows the main difficulty of real liquids: water is
**much less viscous** than the grid can comfortably carry. $\mathrm{Re}_g = 280$
at $D = 80$ gives $\tau_w = 0.517$, and §6.6 finds that BGK at a density
ratio of 1000 needs $\nu \gtrsim 0.03$ ($\tau \gtrsim 0.59$) for a drop
at rest. The way out, in order of cost:

1. MRT (`collision="mrt"`), which in §6.6 holds a ratio of $10^5$ at
   $\nu = 0.01$;
2. a larger velocity scale (the $U_g = 0.04$ rows; Ma ≈ 0.07 is still
   acceptable);
3. a finer grid: $\nu_w$ grows like $D$ at fixed $U_g$.

$\mathrm{Re}_g$ and $\mathrm{Eo}$ must be kept; the density ratio may often be
lowered (to 100, say) with little change in the rise of a bubble, because
the inertia of the gas hardly matters — but check this for your problem
rather than assume it.

---

## 6. Validation

Each subsection gives the test, the expected result and the derivation
behind it, then the numbers the script prints. All runs are D2Q9 (D3Q19
in §6.2), double precision, BGK unless stated. Times are for a laptop GPU
shared with other jobs.

### 6.1 A flat interface: the tanh profile, W and M

**Test** (`flat_interface.py`). A heavy layer $32 < y < 96$ in a periodic
$4\times128$ box: two flat interfaces, no flow expected.
(a) Start from a sharp step ($\phi = 0$ or 1) and watch the profile
relax, for $M = 0.005, 0.02, 0.1$ at $W = 4$. (b) Start from the exact
tanh and run 20 000 steps for $W = 3, 4, 5, 8$ to see the discrete
equilibrium. (c) The same at density ratio 1000.

**Expected.** §2.1–2.2: the stationary solution of (2.2) with
$\mathbf u = 0$ is $\phi = \tfrac12 + \tfrac12\tanh(2d/W)$. The relaxation
is a diffusion over the width $W$ with coefficient $M$, so the time scale
is $W^2/M$: after $t \approx W^2/M$ the profile should have settled, for
any $M$. The discrete equilibrium is not exactly tanh: the lattice
gradient (§2.5) has an error of relative size $(\pi/W)^2/6$ or so at the
wavenumbers of the profile, so the error should fall roughly like
$W^{-2}$.

**Result.** The fitted width $W_{fit}$ (least squares of the tanh to the
lower interface) and the largest deviation from the exact tanh:

| M | t | $tM/W^2$ | $W_{fit}$ | $\max\vert\phi - \tanh\vert$ |
|---|---|---|---|---|
| 0.005 | 100 | 0.03 | 2.13 | 1.4e-1 |
| 0.005 | 400 | 0.12 | 3.14 | 5.2e-2 |
| 0.005 | 2000 | 0.62 | 3.99 | 3.8e-3 |
| 0.02 | 100 | 0.12 | 3.13 | 5.2e-2 |
| 0.02 | 400 | 0.50 | 3.94 | 5.4e-3 |
| 0.1 | 100 | 0.62 | 3.99 | 3.8e-3 |
| any | 10 000 | ≥ 3 | 4.06 | 5.3e-3 |

The profile depends on $tM/W^2$ alone (rows with the same $tM/W^2$ agree to
three digits), and it has settled by $tM/W^2 \approx 0.5$. Figure 1(a).

Discrete equilibrium after 20 000 steps from the tanh start:

| W | $W_{fit}$ | $\max\vert\phi-\tanh\vert$ | $\vert\mathbf u\vert_{max}$, ratio 1 | $\vert\mathbf u\vert_{max}$, ratio 1000 |
|---|---|---|---|---|
| 3 | 3.07 | 9.4e-3 | 3.5e-7 | 7.9e-10 |
| 4 | 4.06 | 5.3e-3 | 5.7e-8 | 1.3e-10 |
| 5 | 5.04 | 3.9e-3 | 8.3e-9 | 2.1e-11 |
| 8 | 8.03 | 1.5e-3 | 1.8e-11 | 1.3e-12 |

The equilibrium is 1–2 % wider than the requested $W$ and within
$5\times10^{-3}$ of tanh at $W = 4$; the error falls like $W^{-2}$ between
$W = 3$ and 4 and a little slower beyond (Figure 1b). The density ratio
does not change the profile (the same digits at ratio 1 and 1000). A flat
interface has no curvature, so the exact solution has no flow; the
velocity left is the discretisation error of the force balance, and it is
tiny ($10^{-7}$ to $10^{-12}$). $\phi$ stays in $[-2.3\times10^{-12}, 1]$:
no visible overshoot.

![flat interface](multiphase/flat_interface.png)

*Figure 1. (a) A sharp step relaxing to the tanh profile, $W = 4$,
$M = 0.02$. (b) Distance of the discrete equilibrium from tanh against
$W$, at density ratio 1 and 1000 (the two curves lie on top of each
other).*

### 6.2 A drop at rest: the Laplace law and spurious currents

**Test** (`laplace_law.py`). A heavy drop ($\phi = 1$) of radius $R$ at rest
in a periodic box, no gravity, $\sigma = 10^{-3}$, $M = 0.02$,
$\nu = 0.1$ in both fluids. The pressure jump
$\Delta p = \bar p(r < R - 2W) - \bar p(r > R + 2W)$ (the averages
leave out the interface) is compared with the Laplace law
$\Delta p = (d-1)\sigma/R$ (§3.3). Cases: 2D, $128^2$, $W = 4$,
density ratio 1 and 1000, $R = 12$–32, 20 000 steps; 2D, $256^2$, $W = 8$,
ratio 1, $R = 32$–64, 40 000 steps; 3D (D3Q19), $64^3$, $W = 4$, ratio 1
and 1000, $R = 10$, 14, 18, 10 000 steps. $R_{eff}$ is the radius of the
drop's phase volume ($\sum\phi = \pi R_{eff}^2$ or
$\tfrac43\pi R_{eff}^3$).

**Start from the Laplace pressure.** The script passes
$p_0 = (d-1)\sigma\phi/R$ to `set_phase()`. A start from $p = 0$ is far
from equilibrium: the drop launches sound waves, and in a periodic box
they are damped only by viscosity, at a rate of about $\nu k^2$ with
$k = 2\pi/n$, i.e. over $(n/2\pi)^2/\nu \approx 4000$ steps for $n = 128$
and 16 000 steps for $n = 256$. A first version of the script started
from $p = 0$; after 20 000 steps the $W = 8$ jump was still off by up to
17 % and moving. The script prints how much $\Delta p$ changed over the
last quarter of the run; it is at most $2\times10^{-3}$ (relative) in every case
below.

**Expected.** The Laplace law holds for a sharp interface. In a diffuse
interface the curvature varies across the layer, an error of relative size
$(W/R)^2$ (§3.3). The radius itself is defined only to within the layer, so the table
gives the error with $R$ and with $R_{eff}$.

**The surface tension of a discrete interface.** On the grid there would be a second
error, which does not fall as $R$ grows: an interface of $W$ cells does not carry
all of $\sigma$. With sums in place of the integrals of §3.3 the jump is

$$
\Delta p = \frac{(d-1)\,a\,\sigma}{R},\qquad
a(W) = \frac{\kappa}{\sigma}\sum_x\left[\frac{\phi(x+1) - \phi(x-1)}{2}\right]^2,
$$

with (3.3) for $\kappa$, the lattice gradient (2.5), and the sum over the profile that the phase
equation settles to on the grid. That profile follows from (2.3): at rest no $\phi$
crosses a face between two cells, and for every mobility this gives

$$
\phi(x+1) - \phi(x) = \tfrac12\left[S(x) + S(x+1)\right],\qquad S = \frac{4\phi(1-\phi)}{W},
$$

the trapezoidal rule for the equation $\phi' = S$ of the tanh. Its solution is a little
wider than the tanh, as §6.1 finds. Expanded in $1/W$, the lattice gradient takes
$16/(15W^2)$ away from $\sigma$ and the wider profile another $4/(15W^2)$. The code uses

$$
a(W) = 1 - \frac{4}{3W^2} + \frac{3}{W^4},
$$

where the last term is fitted to the sum, and `set_interface()` divides $\sigma$ by it.
`flat_interface.py` prints both:

| $W$ | sum over the settled profile | $1 - 4/(3W^2) + 3/W^4$ |
|---|---|---|
| 3 | 0.8842 | 0.8889 |
| 4 | 0.9282 | 0.9284 |
| 5 | 0.9517 | 0.9515 |
| 8 | 0.9800 | 0.9799 |

The versions up to 0.3.2 did not have this factor. Their pressure jump was 7 % too low at $W = 4$,
whatever the radius, and a capillary wave 3.8 % too slow.

**Result.** Relative error of $\Delta p$ against $(d-1)\sigma/R$ (in brackets:
against $(d-1)\sigma/R_{eff}$), and the largest velocity:

| case | R | error | $\vert\mathbf u\vert_{max}$ |
|---|---|---|---|
| 2D, W 4, ratio 1 | 12 / 16 / 20 / 24 / 32 | +1.2 / +0.6 / +0.4 / +0.3 / +0.2 % (+2.3 / +1.3 / +0.8 / +0.6 / +0.3 %) | 2.1e-6 – 1.8e-6 |
| 2D, W 4, ratio 1000 | 12 / 16 / 20 / 24 / 32 | +1.4 / +0.8 / +0.5 / +0.4 / +0.3 % (+2.5 / +1.5 / +1.0 / +0.7 / +0.4 %) | 8.6e-9 – 5.5e-9 |
| 2D, W 8, ratio 1 | 32 / 48 / 64 | +0.5 / +0.2 / +0.1 % (+1.2 / +0.5 / +0.2 %) | 9.8e-8 – 7.6e-8 |
| 3D, W 4, ratio 1 | 10 / 14 / 18 | +1.8 / +0.9 / +0.5 % (+5.0 / +2.5 / +1.5 %) | 2.0e-6 – 1.6e-6 |
| 3D, W 4, ratio 1000 | 10 / 14 / 18 | +2.2 / +1.2 / +0.8 % (+5.5 / +2.9 / +1.8 %) | 7.9e-9 – 7.2e-9 |

The pressure jump follows $1/R$ (2D) and $2/R$ (3D). What is left is about
$0.1\,(W/R)^2$, in 2D and 3D, with interfaces of 4 and of 8 cells: the error of a diffuse
interface, as expected. The density ratio changes it by no more than 0.5 %. The error is
smaller with $R$, the radius of the line $\phi = \tfrac12$ at the start, than with $R_{eff}$.

**Spurious currents.** The velocity of a drop at rest should be zero; it
is not, because the discrete force $\mu_\phi\nabla\phi$ is not exactly a
gradient (§3.3). The currents are small, $|\mathbf u|_{max} \approx
2\times10^{-6}$ at $W = 4$ and ratio 1, i.e. a capillary number
$\rho\nu|\mathbf u|/\sigma = 2\times10^{-4}$, and they fall by a factor 20 at
$W = 8$. At ratio 1000 they are 220 to 330 times smaller: the drop is 1000 times
heavier and its dynamic viscosity 1000 times larger, and the currents
scale with $\sigma/\mu$ (§6.6 shows the same for $\nu = 0.01$: about 8 times
the currents at $\nu = 0.1$). They are steady (they do not grow), and the
phase field stays in $[-1.6\times10^{-6}, 1]$.

![Laplace law](multiphase/laplace_law.png)

*Figure 2. (a) Pressure jump over the Laplace value against $R/W$, for
2D and 3D, $W = 4$ and 8, density ratio 1 and 1000. (b) The largest
spurious velocity, $\sigma = 10^{-3}$, $\nu = 0.1$.*

### 6.3 An oscillating drop: the capillary frequency

A static drop tests the pressure; a moving interface tests the dynamics. A
drop deformed into an ellipse oscillates under surface tension, and for
small amplitude the motion is known exactly, with viscosity too.

**Theory (2D, inviscid, linear).** Take a circular drop of radius $R$,
density $\rho_{in}$, in a fluid of density $\rho_{out}$, and perturb its
surface to $r = R + a(t)\cos n\theta$ with $a \ll R$. Without viscosity
the flow is irrotational: $\mathbf u = \nabla\varphi$ with
$\nabla^2\varphi = 0$. The solutions that are regular at $r = 0$ (inside)
and decay at infinity (outside), with the angular form of the
perturbation, are
$$
\varphi_{in} = A(t)\, r^n\cos n\theta,\qquad
\varphi_{out} = B(t)\, r^{-n}\cos n\theta .
$$
The interface moves with the radial velocity of either fluid
(kinematic condition at $r = R$):
$$
\dot a = n A R^{n-1} = -n B R^{-n-1}.
$$
The linearised Bernoulli equation gives the pressure,
$p = p_0 - \rho\,\partial_t\varphi$, and the jump across the interface is
$\sigma$ times the curvature. For $r = R + \eta(\theta)$ the curvature is
$\kappa = 1/R - (\eta + \eta_{\theta\theta})/R^2$ to first order; with
$\eta = a\cos n\theta$ that is $1/R + (n^2 - 1)a\cos n\theta/R^2$. The
dynamic condition at $r = R$, first-order part:
$$
-\rho_{in}\dot A R^n + \rho_{out}\dot B R^{-n} = \sigma\frac{(n^2 - 1)\,a}{R^2}.
$$
Replace $A$ and $B$ with $\dot a$ from the kinematic condition,
$\dot A = \ddot a/(nR^{n-1})$ and $\dot B = -\ddot a R^{n+1}/n$:
$$
-\frac{(\rho_{in} + \rho_{out})R}{n}\,\ddot a = \sigma\frac{(n^2 - 1)}{R^2}\,a
\quad\Longrightarrow\quad
\omega_n^2 = \frac{n(n^2 - 1)\,\sigma}{(\rho_{in} + \rho_{out})\,R^3}.
$$
Mode $n = 1$ is a translation ($\omega = 0$); $n = 2$ is the ellipse used
here. This is the 2D (cylinder) counterpart of Lamb's result for a sphere
(Lamb 1932, §275, from memory, unverified; the derivation above does not
depend on it).

**Theory with viscosity.** Viscosity damps the oscillation and lowers its
frequency. The linear problem still has an exact solution (Miller & Scriven 1968 treat the
sphere). Write the velocity with a
stream function $\psi(r, t)\,e^{in\theta}$, $u_r = in\psi/r$ and
$u_\theta = -\partial_r\psi$, and take the Laplace transform in time (variable $s$) of a flow
that starts at rest. The linearised momentum equation leaves in each fluid a part without vorticity and a part
with it, with the modified Bessel functions $I_n$, $K_n$ and $q = \sqrt{s/\nu}$:
$$
\hat\psi_{in} = A r^n + B I_n(qr),\qquad \hat\psi_{out} = C r^{-n} + D K_n(qr).
$$
At $r = R$ both velocities and the tangential stress
$\mu\,(\partial_\theta u_r/r + \partial_r u_\theta - u_\theta/r)$ are the same on the two sides. These
three equations give the four coefficients per unit of $\hat u_r(R)$, and with them the
jump of the normal stress that this motion needs, $[p - 2\mu\,\partial_r u_r] = -Z(s)\,\hat u_r$. The surface
tension supplies $K\hat a$ with $K = (n^2 - 1)\sigma/R^2$, and the interface moves with the
fluid, $s\hat a - a(0) = \hat u_r$. So
$$
\frac{\hat a(s)}{a(0)} = \frac{1}{s + K/Z(s)} .
$$
The function `theory` of the script transforms this back to $a(t)$ with Talbot's method
(Abate & Valkó 2004). Without viscosity
$Z = (\rho_{in} + \rho_{out})Rs/n$, and $a(t) = a(0)\cos\omega_n t$ comes back. With the same
$\nu$ in both fluids the curve depends, in units of $1/\omega_n$, on the two densities and on
$x = \sqrt{\nu/(\omega_n R^2)}$ only, the thickness of the boundary layer at the interface over the radius.

**Test** (`oscillation.py`). $R = 32$ (also 48 and 64), $W = 4$, $M = 0.02$,
$\sigma = 0.04$, $\varepsilon = a(0)/R = 0.05$, mode 2, periodic box
$6R \times 6R$; the drop starts at rest. The deformation
$a(t) = (r_x - r_y)/2$ is read from the $\phi = \tfrac12$ crossing along the
two axes, over 2.6 periods $2\pi/\omega_n$. The period is taken from the zero crossings and the
decay rate $\gamma$ from the extrema, for the run and for the theory in the same way.

**Result.**

| $\rho_{in}/\rho_{out}$ | R | $\nu$ | $x$ | period (steps) | theory | error | $\gamma/\omega_n$ | theory |
|---|---|---|---|---|---|---|---|---|
| 1/1 | 32 | 0.04 | 0.143 | 3749 | 3657 | +2.5 % | 0.125 | 0.120 |
| 1/1 | 32 | 0.02 | 0.101 | 3639 | 3539 | +2.8 % | 0.078 | 0.080 |
| 1/1 | 32 | 0.01 | 0.071 | 3580 | 3460 | +3.5 % | 0.049 | 0.054 |
| 1/1 | 32 | 0.005 | 0.051 | 3547 | 3407 | +4.1 % | 0.029 | 0.037 |
| 1/1 | 48 | 0.01 | 0.065 | 6434 | 6324 | +1.7 % | 0.044 | 0.049 |
| 1/1 | 64 | 0.01 | 0.060 | 9807 | 9704 | +1.1 % | 0.042 | 0.045 |
| 10/1 | 32 | 0.02 | 0.155 | 8187 | 8074 | +1.4 % | 0.089 | 0.096 |
| 100/1 | 32 | 0.02 | 0.269 | 24873 | 24782 | +0.4 % | 0.220 | 0.221 |

The period is a little too long, and the more so the smaller the drop is in cells: by 3.5, 1.7 and
1.1 % at $R = 32$, 48 and 64. A part of it is the neighbouring drops of the periodic box,
which the theory does not have: in a box of $10R$ the 3.5 % become 3.0 %. The error also grows
when $\nu$ falls. At $\nu = 0.005$ the boundary layer, $xR$, is 1.6 cells thick, less than the
interface, and the damping is a fifth too weak. The formula without viscosity would be 6 to
14 % off.

A light bubble (1/1000, $\nu = 0.02$, $R = 32$) has $x = 0.48$ and hardly oscillates. It passes the
circle once, by 6 % of the first deformation (theory 10 %), and creeps back. The run stays within
$0.042\,a(0)$ of the theory, 0.07 cells, with BGK and with MRT.

![oscillating drop](multiphase/oscillation.png)

*Figure 3. (a) Deformation of the drop against time, in units of the
period without viscosity, for several densities and viscosities: runs (markers) and linear
theory (lines). (b) How much longer than without viscosity the period is, against
$x = \sqrt{\nu/(\omega_n R^2)}$, for the runs and the theory.*

### 6.4 A rising bubble: the Hysing et al. benchmark

**Test** ([`examples/rising_bubble.py`](../examples/rising_bubble.py),
`plot_bubble.py`). The 2D benchmark of Hysing et al. (2009): a bubble of
diameter 0.5 starts at rest at $(0.5, 0.5)$ in a $1\times2$ box with no-slip
top and bottom; the sides are periodic here, which equals their free-slip
sides for this symmetric flow. Case 1: $\rho = 1000/100$, $\mu = 10/1$,
$g = 0.98$, $\sigma = 24.5$ (Re 35, Eo 10, with $\rho_H$ in place of $\Delta\rho$ as the
benchmark defines it): the bubble deforms mildly.
Case 2: $\rho = 1000/1$, $\mu = 10/0.1$, $\sigma = 1.96$ (Re 35, Eo 125): it
grows long thin tails. TRT, $W = 4$, $M = 0.02$, $\sqrt{gD} = 0.02$ cells per
step, and the start pressure of `Simulation.set_phase` (§3.5). Measured: the
height $y_c$ of the centre of mass inside the line $\phi = \tfrac12$ and the
mean rise velocity $V_c$ of the cells with $\phi < \tfrac12$. The
[page of the example](examples/rising_bubble.md) has the definitions, the
circularity, the effect of $W$, $M$ and the time step, and the run times.

**Expected.** The finest grids of the three codes of the benchmark (its
authors' report, Tables XII and XVI).

**Result.**

| case | $D$ in cells | $V_{c,max}$ (at $t$) | second peak (at $t$) | $y_c(3)$ |
|---|---|---|---|---|
| 1 | 32 | 0.2394 (0.900) | | 1.0653 |
| 1 | 64 | 0.2397 (0.907) | | 1.0727 |
| 1 | 128 | 0.2402 (0.907) | | 1.0767 |
| 1 | 256 | 0.2405 (0.921) | | 1.0788 |
| 1 | Hysing et al. | 0.2417–0.2421 (0.921–0.931) | | 1.080–1.082 |
| 2 | 32 | 0.2526 (0.771) | 0.2166 (1.643) | 1.0900 |
| 2 | 64 | 0.2515 (0.707) | 0.2203 (1.636) | 1.1026 |
| 2 | 128 | 0.2508 (0.721) | 0.2264 (1.836) | 1.1141 |
| 2 | 256 | 0.2496 (0.743) | 0.2301 (1.979) | 1.1237 |
| 2 | Hysing et al. | 0.2502–0.2524 (0.728–0.733) | 0.2393–0.2440 (1.98–2.07) | 1.125–1.138 |

In case 1 the height at the end gains half as much with every finer grid, and that
leads to the benchmark value; at $D = 256$ it is 0.2 % low. The rise velocity settles about 0.4 % below the benchmark,
in runs with 1, 2.5 and 5 times this mobility alike. A part of that is the artificial
compressibility of (3.8): the bubble grows by 0.55 % while it rises, and from $t = 1$ on the mean velocity in it
is on average 0.35 % lower than the speed of its centre of mass. In case 2 the first peak is right from
$D = 64$ on. Then the tails grow, a few cells thick, and the second peak and
the final height approach the reference from below as the grid gets finer. At
$D = 256$ the height is 0.1 % below the range of the three codes and the second peak
3.8 % below it.

**The start pressure decides.** Case 2 at $D = 64$ with BGK, on the same grid
and with the same time step, from four start pressures:

| Start pressure | $V_{c,max}$ (at $t$) | $y_c(3)$ |
|---|---|---|
| hydrostatic pressure of each column of cells, zero at the bottom | 0.153 (0.62) | 1.117 |
| the same, zero on average at the interface | 0.289 (0.80) | 1.099 |
| the same, with the weight of the heavy fluid taken out by $\mathbf F_b$ (§3.5) | 0.289 (0.81) | 1.107 |
| pressure of the two fluids at rest under gravity and surface tension, zero on average at the interface | 0.251 (0.71) | 1.102 |

Only the last one gives the first peak of the benchmark. The hydrostatic pressure of single
columns is no equilibrium: next to the bubble the columns have different weights. What is left over sets off sound
waves, and in a light bubble in a heavy fluid they carry the first peak away. With the
pressure zero at the bottom the bubble also starts at a high pressure, of which its curved interface
leaves a small part as a false force (§3.5). An older script on `Solver`,
[`docs/multiphase/rising_bubble.py`](multiphase/rising_bubble.py), has the
first of these starts and, as `reduced`, one in which the bubble is weightless.

![rising bubble](multiphase/rising_bubble.png)

*Figure 4. The benchmark of Hysing et al., case 1 (blue) and case 2 (orange),
with $D$ = 64 (dashed) and 256 cells (solid): (a) height of the centre of mass
and (b) rise velocity. Circles and squares: the benchmark values.*

### 6.5 Mass conservation

**Expected.** The phase equation (2.2) is in conservation form, and so is
its lattice form: the collision keeps $\sum_i h_i = \phi$ (the source $R_i$
has zero sum, §2.3) and streaming only moves populations, with bounce-back
at walls. So $\sum\phi$ over the domain is constant up to round-off.

**Result.** Every run of this section reports the relative change of
$\sum\phi$:

| run | steps | $\sum\phi$ change |
|---|---|---|
| `check_formulas.py`, 4 grids incl. walls | 10 | ≤ 1.0e-15 |
| flat interface, $4\times128$, ratio 1000 | 1 / 10 / 100 / 1000 / 10 000 | 0 / −8.9e-16 / −9.5e-15 / −9.9e-14 / −9.9e-13 |
| flat interface, all cases | 20 000 | −2.0e-12 |
| Laplace, 2D / 3D | 20 000 / 10 000 | −2e-12 / −1e-12 |
| oscillating drop, all cases | up to 190 000 | ≤ 2e-11 |

Mass is conserved to round-off. The drift grows linearly, about
$10^{-16}$ per step: a systematic bias of one unit in the last digit per
step, not random round-off (which would grow like $\sqrt{\text{steps}}$);
its source was not traced. It is irrelevant in practice: $10^{-10}$ after
a million steps.

What (2.2) conserves is the total, not the volume of each separate drop
or the exact position of a curved interface. The tanh profile is the
solution for a flat interface; on a curved one the profile adjusts, and the
radius of the drop's phase volume ends a little larger than the radius of
the $\phi = \tfrac12$ circle it started from: $R_{eff} - R = 0.14$, 0.10,
0.08, 0.07, 0.05 for $R = 12$–32 in §6.2 (2D, $W = 4$), falling roughly like
$1/R$. Several drops of different sizes can therefore exchange phase slowly;
this was not tested here.

### 6.6 How large a density ratio runs stably?

The roadmap noted that a density ratio of 1000 had not been demonstrated.
**Test** (`ratio_limit.py`). A drop of radius 20 ($W = 4$,
$\sigma = 10^{-3}$, $M = 0.02$) in a periodic $128^2$ box, the same $\nu$
in both fluids, density ratio 1 to $10^5$. Two runs each: the drop at rest
for 20 000 steps, and the whole box moving diagonally at
$\mathbf U = (0.02, 0.02)$ for one crossing (6400 steps), after which the
drop should be back where it started (a Galilean-invariance test: the
moving drop sees the same physics). Reported: stable or not, the Laplace
error, the largest spurious velocity $|\mathbf u - \mathbf U|$ and the
$L^1$ change of $\phi$ after the crossing.

**Result** (ok = both runs finite, and at the end $|\mathbf u - \mathbf U| < 0.01$
in every cell; "–" = at least one of them not):

| collision, $\nu$ ($\tau$) | 1 | 10 | 100 | 1000 | $10^4$ | $10^5$ |
|---|---|---|---|---|---|---|
| BGK, 0.1 (0.8) | ok | ok | ok | ok | ok | ok |
| BGK, 0.03 (0.59) | ok | ok | ok | ok | ok | – |
| BGK, 0.01 (0.53) | ok | ok | – | – | – | – |
| MRT, 0.01 (0.53) | ok | ok | ok | ok | ok | ok |

Where stable, the results hardly depend on the ratio: at ratio 1000 the
Laplace error is +0.5 % (BGK, $\nu = 0.1$), +0.1 % (BGK, 0.03) and −0.3 % (MRT), the
largest spurious velocity is $6.9\times10^{-9}$, $2.1\times10^{-8}$,
$5.3\times10^{-8}$, and the drop returns after one crossing with an $L^1$
shape change of 0.0032 to 0.0036 at every ratio from 10 up (0.0043 to 0.0058 at ratio 1),
with $|\mathbf u - \mathbf U| \le 1.5\times10^{-7}$ at ratio 1000. The script starts from $p = 0$.
BGK at $\nu = 0.01$ has not damped the sound of that start after 20 000 steps (§6.2), so its
Laplace error is still +7 and −10 % at ratio 1 and 10.

So: **a static or uniformly moving drop at ratio 1000 runs stably**, with
BGK down to $\nu = 0.03$, and with MRT down to at least $\nu = 0.01$, up to
$10^5$. For this flow the limit is set by $\tau$ (the viscosity), not by the
ratio itself: BGK at $\nu = 0.01$ fails already at ratio 100. The same two runs with
other viscosities, at ratio 100 and 1000: BGK still holds at $\nu = 0.02$, TRT and MRT hold
down to 0.003, the smallest value tried. These are
short runs of a simple flow. Two flows with a moving, changing interface were
tried at ratio 1000: the rising bubble of Hysing et al., case 2, follows the
benchmark with TRT and the right start pressure (§6.4); the deformed light
bubble (1/1000) of §6.3 runs with BGK and with MRT.

---

## 7. Usage: Python and C++

### 7.1 Python

```python
import numpy as np
import lattiflow as lf

n = 128
sim = lf.Solver((n, n), precision="double")        # D2Q9; collision="bgk" | "trt" | "mrt"
# rho_light, rho_heavy, nu_light, nu_heavy, sigma, width W, mobility M
sim.add_phase_field(1.0, 1000.0, 0.1, 0.1, sigma=1e-3, width=4, mobility=0.02)

x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
r = np.hypot(x - n / 2, y - n / 2)
sim.set_phase(0.5 - 0.5 * np.tanh(2 * (r - 20) / 4))  # heavy drop (phi = 1 inside), at rest, p = 0
sim.run(20000)

phi, rho = sim.phase(), sim.density()                # phi and rho(phi)
p, u = sim.pressure(), sim.velocity()                # p = p* rho / 3; u has shape (2, n, n)
dp = p[r < 12].mean() - p[r > 28].mean()             # compare with sigma / R
```

In your own units, `Simulation.add_phase_field` and `Simulation.set_phase`
convert the values and compute the start pressure: see
[two-phase flow](user-guide/two-phase.md). With walls and gravity on `Solver`
you give that pressure yourself:

```python
sim = lf.Solver((N, 2 * N + 2))
wall = sim.add_boundary("wall")              # also add_boundary("wall", velocity=...) for a moving wall
ids = np.zeros(sim.shape, np.uint8); ids[:, 0] = ids[:, -1] = wall
sim.geometry = ids                           # geometry first, then the phase field
sim.add_phase_field(rho_l, rho_h, nu_l, nu_h, sigma, 4, 0.02)
sim.gravity = (0, -g)                        # force rho(phi) g
sim.set_phase(phi0, p0)                      # p0: pressure of the fluids at rest, zero at the interface (§3.5)
```

Calling `add_phase_field()` again changes the parameters and keeps the
state. `set_phase()` resets the time-step counter. `populations()` returns
the $g_i$ (the $h_i$ are not exposed); `set_populations()` sets them, which
is how `ratio_limit.py` starts a uniformly moving fluid.

### 7.2 C++

[`droplet.cpp`](multiphase/droplet.cpp) is the static drop at ratio 1000 in
C++. The relevant calls:

```cpp
lattiflow::Config cfg;  cfg.nx = 128;  cfg.ny = 128;   // D2Q9, double, BGK
auto sim = lattiflow::make_solver(cfg);
lattiflow::PhaseField pf;
pf.rho_light = 1.0;  pf.rho_heavy = 1000.0;
pf.nu_light = pf.nu_heavy = 0.1;
pf.sigma = 1e-3;  pf.width = 4;  pf.mobility = 0.02;
sim->add_phase_field(pf);            // after set_geometry() / add_boundary()
sim->set_phase(phi);                 // nx*ny*nz values, C order; optional 2nd argument: p
sim->run(20000);
auto p = sim->pressure(), u = sim->velocity(), ph = sim->phase();
```

Build and run it against your build:

```bash
bash docs/multiphase/build_cpp.sh build/release
./build/release/multiphase_droplet
```

which prints

```
dp = 5.0272e-05  sigma/R = 5.0000e-05  error +0.54 %  max|u| = 6.9e-09  mass drift = -2.0e-12
```

### 7.3 What does not combine with a phase field

`run()` refuses (with a message) scalars, porous zones, pressure boundaries
(both kinds), outflow and zero-gradient boundaries, free-slip and partial-slip
walls, velocity profiles, immersed (IBM) and interpolated bounce-back bodies,
sponge layers, a drag or a rotation, a body force per cell, the Smagorinsky model and
the HRR collision (`phase_check_support()` in `solver_phase.hpp`). `probe()` and
`run_probes()` are not available either, nor are `boundary_force()`, `nusselt()`,
`dissipation`, `wall_shear_stress` and `strain_rate("moments")`, which need one
viscosity and one density. No-slip walls work, at rest or moving, each with its
contact angle (§2.6). A velocity boundary of `Solver` lets in volume but no phase, so
it is no inlet for two fluids; `Simulation` refuses it. Two fluids also work on a refined grid,
with small cells around the interface
([guide](user-guide/grid-refinement.md#two-fluids-small-cells-around-the-interface));
there the list is longer by time averages and checkpoints.

---

## 8. Pitfalls and debugging

**The interface width against the grid.** $W$ is in cells. Below
$W \approx 3$ the tanh profile is not resolved: the discrete equilibrium
departs from tanh (§6.1) and the Laplace error grows (§6.2). Above
$W \approx 5$ the interface is smooth but thick: features must be about
$5W$ or more across, so the grid must grow with $W$. For a new problem,
run with $W = 4$ and then $W = 5$ at a proportionally larger grid.

**Mobility too large or too small.** Too small an $M$ (large Péclet number
$UL/M$) and the counter term cannot keep up with the flow: the profile
is stretched or squeezed, $\phi$ overshoots, small fragments appear.
Too large an $M$ and the interface diffuses: thin films and filaments
dissolve and small drops lose sharpness (their mass is still conserved).
$M = 0.01$–$0.05$ with $W = 4$ is a good start; §6.1 shows the profile
relaxes in a few $W^2/M$ steps.

**Spurious currents.** A static drop never reaches exactly zero velocity:
the discrete force $\mu_\phi\nabla\phi$ is not exactly a gradient. In
§6.2 they are of order $2\times10^{-6}$ at density ratio 1 and $10^{-8}$ at ratio 1000, for $\sigma = 10^{-3}$ and
$\nu = 0.1$; they scale with $\sigma/\mu$. If a drop drifts or its
pressure jump wanders, check them first (`np.abs(sim.velocity()).max()`
of a run without gravity), and compare with the velocities you want to
resolve.

**High density ratio.** The velocity-based model is what allows large
ratios. The limit found in §6.6 is set by the viscosity: at ratio 1000,
BGK needs $\nu \approx 0.02$ for a drop at rest or in uniform motion, and more when the
interface moves fast (a Rayleigh–Taylor spike at ratio 999 and $\nu = 0.02$, which reached 0.07 cells per
step, blew up);
TRT and MRT (`collision="trt"`, `"mrt"`), which damp the non-hydrodynamic
modes that BGK leaves, both held such a drop at ratio 1000 down to
$\nu = 0.003$, the smallest value tried, and MRT holds ratio $10^5$ at
$\nu = 0.01$. At large ratios also start from the pressure of the fluids at
rest (§3.5, §6.4).

**Small drops.** The diffuse interface makes the Laplace jump about $0.1\,(W/R)^2$ too high: 1.2 %
for a drop of radius 12 cells at $W = 4$, 0.2 % for 32 cells (§6.2). An oscillation feels
it more: with equal densities its period is 2.5 to 4 % too long at $R = 32$ (§6.3). If this matters, give the drop more cells
at the same $W$.

**Static tests need a pressure start.** A drop started from $p = 0$ sends
sound waves through a periodic box, which only viscosity damps, over about
$(n/2\pi)^2/\nu$ steps. Pass the expected pressure to `set_phase()`, and
check that the measured quantity has stopped changing (§6.2).

**τ near ½.** $\tau = 3\nu + \tfrac12$. With $\nu = 0.001$ ($\tau = 0.503$)
BGK is close to its stability edge, and the interface forces add
high-wavenumber forcing. Raise the resolution or the velocity scale
(§5) rather than lower $\nu$; use TRT or MRT if you must go low. The same
holds for the interface: $\tau_\phi = 3M + \tfrac12$ close to ½ means
$M \to 0$, see above.

**Velocity scale.** The flow model is weakly compressible: keep
$|\mathbf u| \lesssim 0.05$–$0.1$. For gravity-driven flows estimate the
velocity with $\sqrt{gD}$ (or $\sqrt{\mathrm{At}\,gL}$ for
Rayleigh–Taylor) before the run.

**Starting from p = 0 with gravity.** The column sloshes in sound waves
that the fluids hardly damp; the rising-bubble velocity then oscillates by
±30 % (methods §18). Give the pressure of the fluids at rest to `set_phase()`
(§3.5), or use `Simulation`, which computes it.

**Debugging checklist.**

1. Run `check_formulas.py`: if it fails after a change, the change broke
   the formulas, not the physics.
2. Track $\sum\phi$ (`sim.phase().sum()`): it must stay constant to
   round-off with periodic sides and walls. A drift means a boundary that
   lets $\phi$ through (or a bug).
3. Track $\min\phi$ and $\max\phi$: overshoots beyond a few $10^{-3}$ mean
   $M$ is too small or the velocity is too large for the resolution.
4. Track $\max|\mathbf u|$ and $p$ inside and outside a drop: a static
   drop must settle to the Laplace jump (§6.2).
5. Blow-up: NaN in `phase()`. Check $\tau$, the Mach number and the
   start pressure, then try TRT or MRT.

---

## 9. References

Checked with a reference-lookup tool (Crossref/OpenAlex; title, authors,
year and DOI agree) unless marked otherwise.

- Abate, J. & Valkó, P. P. (2004). Multi-precision Laplace transform
  inversion. *Int. J. Numer. Meth. Engng.* doi:10.1002/nme.995
- Allen, S. M. & Cahn, J. W. (1979). A microscopic theory for antiphase
  boundary motion and its application to antiphase domain coarsening.
  *Acta Metall.* 27, 1085–1095. doi:10.1016/0001-6160(79)90196-2
- Begmohammadi, A., Haghani-Hassan-Abadi, R., Fakhari, A. & Bolster, D.
  (2020). Study of phase-field lattice Boltzmann models based on the
  conservative Allen–Cahn equation. *Phys. Rev. E* 102, 023305.
  doi:10.1103/PhysRevE.102.023305
- Cahn, J. W. & Hilliard, J. E. (1958). Free energy of a nonuniform
  system. I. Interfacial free energy. *J. Chem. Phys.* 28, 258–267.
  doi:10.1063/1.1744102
- Chiu, P.-H. & Lin, Y.-T. (2011). A conservative phase field method for
  solving incompressible two-phase flows. *J. Comput. Phys.* 230, 185–204.
  doi:10.1016/j.jcp.2010.09.021
- Fakhari, A. & Bolster, D. (2017). Diffuse interface modeling of three-phase
  contact line dynamics on curved boundaries: A lattice Boltzmann model for
  large density and viscosity ratios. *J. Comput. Phys.* 334, 620–638.
  doi:10.1016/j.jcp.2017.01.025
- Fakhari, A., Mitchell, T., Leonardi, C. & Bolster, D. (2017). Improved
  locality of the phase-field lattice-Boltzmann model for immiscible
  fluids at high density ratios. *Phys. Rev. E* 96, 053301.
  doi:10.1103/PhysRevE.96.053301
- Geier, M., Fakhari, A. & Lee, T. (2015). Conservative phase-field lattice
  Boltzmann model for interface tracking equation. *Phys. Rev. E* 91,
  063309. doi:10.1103/PhysRevE.91.063309
- Hysing, S., Turek, S., Kuzmin, D., Parolini, N., Burman, E., Ganesan, S.
  & Tobiska, L. (2009). Quantitative benchmark computations of
  two-dimensional bubble dynamics. *Int. J. Numer. Meth. Fluids* 60,
  1259–1288. doi:10.1002/fld.1934. (The benchmark values used in §6.4 were
  read in the authors' report of the same title, MOX-Report No. 23/2008,
  Politecnico di Milano, Tables XII and XVI.)
- Jacqmin, D. (1999). Calculation of two-phase Navier–Stokes flows using
  phase-field modeling. *J. Comput. Phys.* 155, 96–127.
  doi:10.1006/jcph.1999.6332
- Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G. &
  Viggen, E. M. (2017). *The Lattice Boltzmann Method: Principles and
  Practice.* Springer. doi:10.1007/978-3-319-44649-3
- Lamb, H. (1932). *Hydrodynamics*, 6th ed., Cambridge University Press,
  §275 (oscillations of a drop). (From memory, unverified; §6.3 derives the
  2D result it is used for.)
- Liang, H., Liu, H., Chai, Z. & Shi, B. (2019). Lattice Boltzmann method for
  contact-line motion of binary fluids with high density ratio. *Phys. Rev. E*
  99, 063306. doi:10.1103/PhysRevE.99.063306
- Liang, H., Xu, J., Chen, J., Wang, H., Chai, Z. & Shi, B. (2018).
  Phase-field-based lattice Boltzmann modeling of large-density-ratio
  two-phase flows. *Phys. Rev. E* 97, 033309.
  doi:10.1103/PhysRevE.97.033309
- Miller, C. A. & Scriven, L. E. (1968). The oscillations of a fluid
  droplet immersed in another fluid. *J. Fluid Mech.*
  doi:10.1017/S0022112068000832
- Mitchell, T., Leonardi, C. & Fakhari, A. (2018). Development of a
  three-dimensional phase-field lattice Boltzmann method for the study of
  immiscible fluids at high density ratios. *Int. J. Multiphase Flow* 107,
  1–15. doi:10.1016/j.ijmultiphaseflow.2018.05.004
- Sun, Y. & Beckermann, C. (2007). Sharp interface tracking using the
  phase-field equation. *J. Comput. Phys.* 220, 626–653.
  doi:10.1016/j.jcp.2006.05.025
