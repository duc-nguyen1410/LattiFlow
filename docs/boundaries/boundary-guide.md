# Boundary catalogue: slip walls, inlet profiles, outlets and scalar fluxes

This guide covers the boundary types added to LattiFlow after the basic
walls, inlets and outlets:

| Python kind | C++ | What it imposes |
|---|---|---|
| `"free_slip"` (also `"symmetry"`, `"stress_free"`) | `BoundaryType::FreeSlip` | $u_n = 0$, $\partial u_t/\partial n = 0$ (symmetry plane, shear-free surface) |
| `"partial_slip"`, `slip_length=` | `BoundaryType::PartialSlip`, `slip_length` | Navier slip $u_t = l_s\,\partial u_t/\partial n$ |
| `"velocity"` with an array or a function | `set_boundary_profile()` | a velocity inlet with a different velocity in every cell (e.g. a parabola) |
| `"velocity"`, `amplitude=` (number or `f(t)`) | `Boundary::amplitude` + `update_boundary()` | an inlet whose velocity varies in time |
| `"zero_gradient"` | `BoundaryType::ZeroGradient` | Neumann outlet, $\partial f/\partial n = 0$, for outflows without a streamwise pressure gradient (§5) |
| `"pressure_extrapolated"`, `density=` | `BoundaryType::PressureExtrapolated` | the usual pressure outlet (or inlet): also stable for τ close to ½, where `"pressure"` oscillates; not for the adjoint and `set_brinkman`, which need `"pressure"`; the density holds at the centre of the boundary cell |
| `"pressure"` on an inflow face | `BoundaryType::Pressure` | a pressure inlet (nothing new: see §5) |
| `scalar_bc="flux"`, `scalar=q` | `ScalarBC::Flux` | a fixed scalar flux $q$ into the fluid |
| `scalar_bc="robin"`, `scalar=C_inf`, `scalar_transfer=h` | `ScalarBC::Robin`, `scalar_transfer` | convective (Robin) wall, flux $h\,(C_\infty - C_w)$ |

All of them work on the `Solver` (CPU and GPU, every lattice, both
precisions, MPI) and on the `RefinedSolver` (every level, with level
interfaces crossing the boundary). A wall also takes the angle at which the interface of two fluids meets it,
`contact_angle=` ([two-phase flow](../user-guide/two-phase.md#the-contact-angle-at-a-wall)). For each boundary of the table the guide states the
condition, derives the formula the code uses, and points to the check that
verifies it. Everything is reproduced by one script:

```bash
python docs/boundaries/boundary_check.py      # about 2 min on a CPU; writes boundary_check.png
```

Its output is saved in [boundary_check.txt](boundary_check.txt). The code is
in `include/lattiflow/detail/cell/boundary.hpp` (flow) and `detail/cell/scalar.hpp`
(scalars); short references: [algorithms/boundary.md](../algorithms/boundary.md),
[algorithms/boundary_table.md](../algorithms/boundary_table.md); physics
summary: [methods §6](../methods.md#6-boundary-conditions).

**Contents**

1. [Where boundary populations come from](#1-where-boundary-populations-come-from)
2. [Free slip (specular reflection)](#2-free-slip-specular-reflection)
3. [Partial slip (Navier slip length)](#3-partial-slip-navier-slip-length)
4. [Velocity inlets with a profile and a time-varying amplitude](#4-velocity-inlets-with-a-profile-and-a-time-varying-amplitude)
5. [Zero-gradient outlet and pressure inlet](#5-zero-gradient-outlet-and-pressure-inlet)
6. [Scalar walls: fixed flux and Robin](#6-scalar-walls-fixed-flux-and-robin)
7. [Checks and results](#7-checks-and-results)
8. [Using it from Python and C++](#8-using-it-from-python-and-c)
9. [Limits](#9-limits)
10. [References](#10-references)

## 1. Where boundary populations come from

LattiFlow streams by *pulling*: a fluid cell $\mathbf{x}$ takes
$f_i(\mathbf{x}, t+1) = f^*_i(\mathbf{x} - \mathbf{c}_i, t)$ from its
neighbour, where $f^*$ is the post-collision value. When
$\mathbf{x} - \mathbf{c}_i$ is a boundary cell (ids 1–127) that population
does not exist and the boundary rebuilds it. The wall sits half-way between
the fluid cell and the boundary cell. Plain bounce-back returns the
population that left in the opposite direction,

$$
f_i(\mathbf{x}) = f^*_{\bar i}(\mathbf{x}) + 6\,w_i\,\rho_w\,\mathbf{c}_i\cdot\mathbf{u}_w ,
\tag{1}
$$

which imposes $\mathbf{u} = \mathbf{u}_w$ at the wall. Every new flow
condition below is a different answer to the same question: *which value
should come back along link $i$?*

```{image} ../pictures/wall_rules.png
:alt: Three walls side by side: bounce-back with no slip, specular reflection with free slip, and their mix with a slip length; each with the velocity profile at the wall
:width: 100%
:target: ../_images/wall_rules.png
```

*The first three answers: plain bounce-back (this section), specular reflection (§2) and their mix (§3),
each with the velocity along the wall that it gives. Click the picture to enlarge it.*

## 2. Free slip (specular reflection)

**Condition.** On a symmetry plane (or a flat shear-free surface) the normal
velocity vanishes and the tangential velocity has no normal gradient:
$u_n = 0$, $\partial u_t/\partial n = 0$.

**Derivation.** Mirror the fluid across the wall. The mirrored flow has the
same tangential velocity and the opposite normal velocity, so on the wall
itself $u_n = 0$ and $u_t$ is even in $n$, i.e. $\partial u_t/\partial n = 0$.
On the lattice, the missing population $f_i(\mathbf{x})$ with
$\mathbf{c}_i$ pointing out of the wall is exactly what the mirror image of
the fluid would send: the population $f^*_j$ whose velocity
$\mathbf{c}_j$ is $\mathbf{c}_i$ with its normal component reversed, taken
from the mirror image of $\mathbf{x} - \mathbf{c}_i$, which is the fluid
cell $\mathbf{x} - \mathbf{t}$ with $\mathbf{t}$ the tangential part of
$\mathbf{c}_i$:

$$
f_i(\mathbf{x}) = f^*_j(\mathbf{x} - \mathbf{t}),\qquad
\mathbf{c}_j = \mathbf{c}_i - 2(\mathbf{c}_i\cdot\mathbf{n})\mathbf{n},\qquad
\mathbf{t} = \mathbf{c}_i - (\mathbf{c}_i\cdot\mathbf{n})\mathbf{n}.
\tag{2}
$$

For a wall on top of a D2Q9 channel and the link $\mathbf{c}_i = (1, -1)$
coming down from the wall: $\mathbf{c}_j = (1, 1)$, taken from the cell one to
the left ($\mathbf{t} = (1, 0)$). For links normal to the wall
$\mathbf{t} = 0$ and (2) is bounce-back.

**How the code finds the normal.** Boundary cells carry no normal. For each
component $a$ of $\mathbf{c}_i$ (`normal_components` and `slip_link` in
`boundary.hpp`), the code looks at the cell $\mathbf{x} - c_{ia}\mathbf{e}_a$:
if it is a slip boundary (free or partial), the wall faces that axis and the
component is mirrored. So a flat wall along
any axis, a wall in a 3D duct and the corner of two walls are all handled
without user input:

- *flat wall*: only the normal component is mirrored, as in (2);
- *concave corner* (two walls meeting, fluid inside): both components point
  into a wall and both are mirrored, so $\mathbf{c}_j = -\mathbf{c}_i$,
  $\mathbf{t} = 0$: bounce-back, the only consistent choice for a link that
  goes into the corner;
- *convex corner* (the link only crosses the corner cell, no wall face
  behind either component): nothing to mirror, the code falls back to
  bounce-back;
- *slip wall meeting another boundary* (a no-slip wall, an inlet, an
  outlet): only the slip wall's component is mirrored. If the source cell
  $\mathbf{x} - \mathbf{t}$ is then a zero-gradient outlet, it stands for
  its fluid neighbour $\mathbf{x}$ and $f^*_j(\mathbf{x})$ is used; any
  other boundary there gives bounce-back, as at a wall at rest. Beside an
  inlet or an outlet this is wrong, so these must have the corner cells that
  they share with a free-slip wall (§9).

The first version of the code mirrored a component whenever the axis
neighbour was *any* boundary. At the corner where a free-slip wall meets an
outlet this turned the outgoing diagonal links into bounce-back, and a
free-slip channel with a zero-gradient outlet filled up with mass (density
3.95 after 12 000 steps). Restricting the test to slip boundaries fixed it.

Mass is conserved exactly: every population that leaves the fluid towards
the wall comes back once, as another population of the same value.

On the half-channel check (§7.1) the scheme is *exactly* equivalent to
the full channel, mirror image included, so the half channel reproduces the
full one to round-off at every step, not just at steady state.

## 3. Partial slip (Navier slip length)

**Condition.** Navier slip: the tangential wall velocity is proportional to
the shear rate,

$$
u_t = l_s\,\frac{\partial u_t}{\partial n},
\tag{3}
$$

with slip length $l_s$ ($l_s = 0$: no slip; $l_s \to \infty$: free slip).

**Scheme.** Succi (2002) mixes bounce-back and specular reflection on each
wall link with a bounce-back fraction $r$:

$$
f_i(\mathbf{x}) = r\, f^{bb}_i + (1 - r)\, f^{spec}_i ,
\tag{4}
$$

with $f^{bb}_i$ from (1) and $f^{spec}_i$ from (2).

**Relation between $r$ and $l_s$.** We derive it for the channel the checks
use: D2Q9, BGK, steady unidirectional flow $u(y)$ driven by a force,
wall below the first fluid row. In the bulk, the exact steady solution of
the lattice equation for a parabolic profile gives for the two diagonal
populations that cross the wall (link $(1,1)$ leaving the wall, $(1,-1)$
arriving at it, $p = f_{(1,1)} - f_{(-1,1)}$, $m = f_{(1,-1)} - f_{(-1,-1)}$)

$$
p = \tfrac16\,u - \tfrac16\,\tau\,u' + \beta,\qquad
m = \tfrac16\,u + \tfrac16\,\tau\,u' + \beta,
$$

where $u'$ is the shear rate at the cell and $\beta$ collects the
curvature and force terms. The wall condition (4) at the first fluid row,
written for these differences (the horizontal component is mirrored by the
specular part and reversed by bounce-back), is

$$
p = (1 - 2r)\,m^* .
$$

Expanding $u$ and $u'$ about the wall position (half a cell below the first
row) and keeping the terms linear in $u$ and $u'$ gives

$$
u_w = \frac{1 - r}{r}\,\Bigl(\tau - \tfrac12\Bigr)\,u'_w \;-\; C,
\qquad C = \frac{u''}{24}\Bigl(16\,\Lambda - 3\Bigr),\quad
\Lambda = \Bigl(\tau - \tfrac12\Bigr)^2 .
\tag{5}
$$

$C$ is the same numerical slip that plain bounce-back has for BGK: it
vanishes for $\Lambda = 3/16$ (which TRT with `trt_lambda = 3/16`, the
default, achieves for every viscosity), and for BGK it is a second-order
error. Comparing with (3), $l_s = \frac{1-r}{r}(\tau - \tfrac12) =
\frac{1-r}{r}\,3\nu$, or

$$
\boxed{\; r = \frac{3\nu}{3\nu + l_s} \;}
\tag{6}
$$

This is what the code uses (`slip_link`: `r = nu3 / (nu3 + slip / lev)`,
`nu3` $= \tau - \tfrac12 = 3\nu$). For TRT the derivation goes through with
$\tau$ replaced by the even relaxation time $\tau^+$, which sets the viscosity,
so (6) is unchanged. Sbragaglia & Succi (2005) derive the slip of this
kind of mixed bounce-back/specular boundary analytically for Poiseuille flow;
(5) is our own derivation for the scheme as implemented, and the check in
§7.2 confirms it: with TRT the measured slip length matches the requested one
to better than 0.1 % for $l_s$ from 1 to 16 cells.

**Refined grids.** `slip_length` is given in level-0 cells. On level $L$,
cells are $2^{-L}$ times smaller, so the slip length in that level's units is
$l_s\,2^{L}$ and $\nu$ is that level's viscosity (from its $\tau$); the code
evaluates (6) per level with both, so every level imposes the same physical
slip length.

## 4. Velocity inlets with a profile and a time-varying amplitude

**Profile.** A velocity inlet is bounce-back (1) with the inlet velocity as
$\mathbf{u}_w$. With a profile, $\mathbf{u}_w$ is read per boundary cell from
a stored field instead of the boundary's single vector:

$$
f_i(\mathbf{x}) = f^*_{\bar i}(\mathbf{x}) + 6\,w_i\,\rho_w\,a\,\mathbf{c}_i\cdot\mathbf{u}_w(\mathbf{x} - \mathbf{c}_i).
\tag{7}
$$

The velocity is the one stored at the *boundary cell* the link comes from,
so a profile is defined on the boundary cells (the column `x = 0` of an
inlet, for instance). $\rho_w$ is the boundary's `density` as for a uniform
inlet, $a$ the amplitude. Uniform `Solver`: the field is a dense
$(n_x, n_y, n_z, 3)$ array allocated when the first profile is set (no
memory otherwise). `RefinedSolver`: one array per level over the padded
blocks, filled by evaluating the user's function at the cell centres of
every level, halo cells included, so the profile is consistent across level
interfaces.

**Amplitude.** `Boundary::amplitude` multiplies the inlet's velocity or
profile. It is folded into the boundary table, so changing it costs one
small table upload: call `update_boundary()` between steps. In Python,
`amplitude` may be a function `a(t)` of the time step; `run()` then advances
one step at a time and updates the boundary before each step. An inlet
profile stays when the boundary is updated.

## 5. Zero-gradient outlet and pressure inlet

**Zero gradient.** The outlet cell is treated as a ghost that copies its
fluid neighbour along the outlet normal. For link $i$ arriving from the
outlet cell $\mathbf{x} - \mathbf{c}_i$, that neighbour is
$\mathbf{x} - \mathbf{t}$, with $\mathbf{t}$ the part of $\mathbf{c}_i$
parallel to the outlet (components whose axis neighbour is a zero-gradient
cell removed):

$$
f_i(\mathbf{x}) = f^*_i(\mathbf{x} - \mathbf{t}),
\tag{8}
$$

so for the normal link $f_i(\mathbf{x}) = f^*_i(\mathbf{x})$ and a diagonal
link takes the value of the neighbouring row, as the classic
"$f_N = f_{N-1}$" outlet does. (A first version used $f^*_i(\mathbf{x})$ for
every link, which is wrong for diagonals in a sheared profile.) This is
$\partial f_i/\partial n = 0$ to first order. Nothing is imposed: velocity,
density and the scalar (whose automatic boundary at a zero-gradient outlet
is `outflow`) leave with zero normal gradient.

**What it suits, and where it fails.** Copying every population imposes
$\partial\rho/\partial n = 0$ as well as $\partial\mathbf{u}/\partial n = 0$:
no pressure gradient across the outlet, and no pressure level. That is
right for an outflow that has no streamwise pressure gradient: plug flow
between free-slip or symmetry walls, an open far-field face, a jet or wake
in a wide domain. There the outlet passes the inflow exactly; in a
free-slip channel behind a uniform inlet the mass flux is the same at every
section to $10^{-14}$ and the density is steady (§7.5a). The density level
is whatever the start-up left; nothing holds it.

A developed flow between **no-slip walls** is different. It needs a
streamwise pressure gradient to balance the wall friction, the outlet
removes that gradient, so the flow slows down in front of the outlet and
mass piles up. Behind a velocity inlet, which fixes the inflow, the domain
then fills at a constant rate and the density grows without bound. In a
64 × 16 channel ($\tau = 0.8$, parabolic inlet, $U_{max} = 0.04$) the
outflow stays 21 % below the inflow and the mean density rises by about
0.09 every 1000 steps, while the outlet profile still has the right shape
to 1 % (§7.5b), so a short run can hide the problem; watch `mass()`. (8)
is the classic "$f_N = f_{N-1}$" rule written for a ghost cell, so this is a
property of the condition, not a defect of the code. **For channels, pipes and ducts
with walls use `"pressure"` (fixed density, zero-gradient velocity) or
`"outflow"` (convective, for unsteady wakes).**

```{image} ../pictures/open_outlets.png
:alt: Four rows, one per kind of open outlet: a sketch of the last fluid cell and the outlet cell, the name of the kind, what it holds at the edge and what it suits
:width: 100%
:target: ../_images/open_outlets.png
```

*The zero-gradient outlet beside the three other open outlets. Click the picture to enlarge it.*

**Pressure inlet.** The pressure boundary (anti-bounce-back,
[algorithms/boundary.md](../algorithms/boundary.md)) imposes a density on
the wall and lets the velocity adjust, whichever way the flow goes. So
`add_boundary("pressure", density=1.003)` on the inflow face and
`density=1.0` on the outflow face drive a pressure-driven channel; no new
code. The check in §7.6 verifies it.

## 6. Scalar walls: fixed flux and Robin

The scalar populations $h_i$ (D2Q5 / D3Q7) carry the scalar $C = \sum_i h_i$.
At a wall link the scalar flux into the fluid is the difference between
what comes back and what left:

$$
q = h_i(\mathbf{x}) - h^*_{\bar i}(\mathbf{x}).
$$

Bounce-back $h_i = h^*_{\bar i}$ is the zero-flux wall; anti-bounce-back
$h_i = -h^*_{\bar i} + 2 w_i C_w$ holds the wall value $C_w$. Reading the
second as a definition of the wall value,

$$
C_w = \frac{h_i + h^*_{\bar i}}{2\,w_i}.
\tag{9}
$$

**Fixed flux.** Set the flux directly:

$$
h_i(\mathbf{x}) = h^*_{\bar i}(\mathbf{x}) + q .
\tag{10}
$$

On a wall aligned with the grid exactly one scalar link crosses each wall
face, so $q$ is the flux per unit area and time (into the fluid when
positive).

**Robin.** Impose $q = h\,(C_\infty - C_w)$ with $C_w$ from (9) and solve the
linear equation for $h_i$:

$$
h_i(\mathbf{x}) = \frac{(2w_i - h)\,h^*_{\bar i}(\mathbf{x}) + 2\,w_i\,h\,C_\infty}{2 w_i + h}.
\tag{11}
$$

$h \to 0$ gives the zero-flux wall, $h \to \infty$ the value wall at
$C_\infty$. $q$ and $h$ have the units of a velocity (flux per unit area per
unit concentration), and both are the same number on every refined level
because one level-$L$ step and cell shrink together.

Finite-volume scalars (`add_scalar(..., scheme="fv")` or `"weno5"`) have no
populations; the two rules mean the same there, with the same $q$, $h$ and
signs. How the flux enters a cell:
[algorithms/weno_scalar.md](../algorithms/weno_scalar.md#walls-bodies-inlets-and-outlets).

Exact steady 1D solutions for the checks (fluid between a wall at
$y_0 = 1/2$ with flux/Robin and a value wall $C_1$ at $y_1 = H + 1/2$,
diffusivity $D$):

$$
\text{flux: } C(y) = C_1 + \frac{q}{D}(y_1 - y),\qquad
\text{Robin: } C_w = \frac{h\,C_\infty + (D/H)\,C_1}{h + D/H},\ \ q = h\,(C_\infty - C_w).
$$

## 7. Checks and results

The numbers below are from `boundary_check.py` (D2Q9, double precision,
CPU; [boundary_check.txt](boundary_check.txt)). The C++ suites run the same
checks on D2Q9 and D3Q19 (D3Q27 for free slip), single and double precision,
CPU and GPU (`tests/test_boundaries.cpp`), on the refined solver with level
interfaces crossing the walls and the inlet (`tests/test_refined.cpp`), and
under MPI against one device (`tests/test_mpi.cpp`); the Python suite is
`python/tests/test_boundary_types.py`.

![Checks](boundary_check.png)

*(a) Partial-slip channel (TRT): LBM symbols on the exact Navier-slip
profiles for four slip lengths. (b) Mass flux next to a parabolic inlet whose
amplitude varies as $1 + 0.5\sin(2\pi t/2000)$, divided by the profile's
flux, against $a(t)$. (c) Mean density in a 64 × 16 channel behind a
velocity inlet with a zero-gradient outlet: steady with free-slip walls,
rising without bound with no-slip walls (§5). (d) Steady scalar profiles
with a fixed-flux and two Robin walls at the bottom.*

All channels are D2Q9 at $\tau = 0.8$ ($\nu = 0.1$), walls half-way between
cells, $H$ fluid rows.

**7.1 Free slip** ($H = 16$, force-driven). A half channel with a free-slip
top equals the full channel of height $2H$ to round-off:
$\max|u_{half} - u_{full}|/U = 3.0\times10^{-14}$. Both differ from the
exact parabola by $5.1\times10^{-4}\,U$, the numerical slip of BGK
bounce-back at the no-slip wall, not an error of the slip wall.

**7.2 Partial slip** ($H = 32$, $l_s$ = 0, 1, 4, 16, started from the exact
profile, 20 000 steps). With TRT ($\Lambda = 3/16$) the profile matches the
exact Navier-slip Poiseuille profile to $4.7\times10^{-12}$,
$3.3\times10^{-11}$, $2.0\times10^{-9}$ and $5.7\times10^{-7}$ of the
centre velocity (what is left of the start-up transient), and the slip
length measured from the profile, $u_w/(\partial u/\partial n)$, is the
requested one to three decimals. With BGK the error is $5.1$, $4.5$, $3.4$
and $1.7\times10^{-4}$ and the measured slip length is short by 0.004 for
every $l_s$: the extra term $C$ of (5).

**7.3 Parabolic inlet profile** (64 × 16, $U_{max} = 0.04$, pressure
outlet, 20 000 steps). The mass flux $\sum_y \rho u_x$ is the same at every
section to $1.6\times10^{-13}$ and $3.8\times10^{-3}$ below the profile's
$\sum_y u_{in}(y)$ (the two corner links, §9); mid-channel the profile shape
$u/\bar u$ matches the parabola to $2.4\times10^{-3}$.

**7.4 Time-varying amplitude** ($a(t) = 1 + 0.5\sin(2\pi t/2000)$,
48 × 16, pressure outlet, second period). The mass flux next to the inlet
divided by $a(t)$ is constant to $1.2\times10^{-3}$ (peak to peak over
max) and $3.9\times10^{-3}$ below the profile's flux, as in 7.3. Further
downstream the flux lags $a(t)$ by the sound transit time, as it should in
a weakly compressible fluid.

**7.5 Zero-gradient outlet** (64 × 16). (a) Uniform inlet $U = 0.04$,
free-slip walls, which have the corner cells in this check (§9): the mass
flux is the same at every section to
$8.9\times10^{-15}$, equals $U(H - 1/3)$ to $4\times10^{-16}$, and the mean
density changes by $6\times10^{-13}$ over the last 10 000 of 20 000 steps.
(b) Parabolic inlet, no-slip walls: the outflow stays at 0.787 of the
inflow, the domain gains $0.217\,Q_{in}$ of mass per step and its mean
density rises from 1.07 (step 500) to 2.88 (step 20 000), while the outlet
profile shape is within $9.7\times10^{-3}$ of the parabola. This is the
limit described in §5.

**7.6 Pressure inlet** (64 × 16, densities 1.003 and 1.0, 30 000 steps).
The mass flux is the same at every section to $1.2\times10^{-12}$; the
mid-channel profile matches Hagen–Poiseuille with the measured pressure
gradient to $2.0\times10^{-3}$ of $u_{max}$.

**7.7 Scalar walls** ($H = 32$, $D = 0.1$, value $C_1 = 1$ on top,
$10H^2/D$ steps). Fixed flux $q = 2\times10^{-3}$: the profile is the exact
linear one to $5.5\times10^{-11}$ of $qH/D$. Robin, $C_\infty = 3$:
$5.2\times10^{-13}$ ($h = 0.01$) and $2.7\times10^{-13}$ ($h = 1$). Both
conditions are exact for a linear profile; what is left is the decay of the
start-up transient.

**C++ suites.** `tests/test_boundaries.cpp` gives the same numbers on CPU
and GPU. Free slip, half channel vs full channel: $3.0$, $2.3$ and
$2.4\times10^{-14}$ on D2Q9, D3Q19 and D3Q27 in double precision, $1.8$ to
$3.6\times10^{-4}$ in single. Partial slip, the parabolic inlet and the
zero-gradient outlet give the same numbers on D3Q19 as on D2Q9 (free-slip
channel with a zero-gradient outlet: flux constant to $2.1\times10^{-14}$).
Scalar walls after $10H^2/D$ steps: in double precision $5.5\times10^{-11}$
(fixed flux) and at most $5.2\times10^{-13}$ (Robin) on both lattices; in
single precision $6.0\times10^{-4}$ (D2Q9) and $1.1\times10^{-3}$ (D3Q19)
for the fixed flux, at most $2.3\times10^{-4}$ for Robin, the same as after
$6H^2/D$ steps: rounding of the small per-step increments over the
diffusion time, not a transient. `tests/test_refined.cpp`, interfaces crossing the boundaries: partial
slip $l_s = 4$ with a level-1 band across both walls or the lower half
refined, $1.5$ and $1.7\times10^{-4}$ of $u_{max}$ (uniform grid
$1.8\times10^{-4}$); wall + free-slip half channel $9.8$ and
$9.5\times10^{-4}$ (uniform $1.0\times10^{-3}$); parabolic inlet with the
lower half of the inlet refined, flux constant to $5.6\times10^{-14}$ and
shape $1.7\times10^{-3}$; a zero-gradient outlet on level 1 behind a
free-slip channel, flux constant through both levels to
$1.2\times10^{-10}$ and density steady; fixed-flux scalar wall along an
interface, $3.1\times10^{-7}$. `tests/test_mpi.cpp` (1, 2 and 4 ranks on
the CPU, 2 on the GPU): a D2Q9 channel with the parabolic inlet at amplitude
0.8 and the zero-gradient outlet on the first and last slabs, a
partial-slip wall with a fixed scalar flux and a free-slip wall with a Robin
condition, gives density, velocity, populations, scalar and probes
bit-identical to the one-device run (the test allows $10^{-12}$ on the GPU;
the measured difference is 0 there too), and the same total mass to
round-off (at most $1.1\times10^{-15}$; the test requires $< 10^{-13}$).

## 8. Using it from Python and C++

Python:

```python
import numpy as np
import lattiflow as lf

s = lf.Solver((200, 34), tau=0.8)
top = s.add_boundary("free_slip")                        # or "stress_free", "symmetry"
bottom = s.add_boundary("partial_slip", slip_length=4.0)
U, H = 0.04, 32
inlet = s.add_boundary(
    "velocity",
    velocity=lambda x, y: (U * (1 - ((H + 1 - y) / H) ** 2), 0 * y),   # cell centres
    amplitude=lambda t: 1 + 0.5 * np.sin(2 * np.pi * t / 2000))
outlet = s.add_boundary("pressure")      # a channel with a wall: not "zero_gradient" (§5)
ids = np.zeros(s.shape, np.uint8)
ids[:, -1] = top                         # the corner cells: free slip first,
ids[0], ids[-1] = inlet, outlet          # then the inlet and the outlet,
ids[:, 0] = bottom                       # then the wall (§9)
s.geometry = ids
s.run(4000)                     # steps one at a time while amplitude is a function

# scalar walls
hot = s.add_boundary("wall", scalar=1e-3, scalar_bc="flux")               # q into the fluid
cool = s.add_boundary("wall", scalar=0.0, scalar_bc="robin", scalar_transfer=0.05)
```

The inlet profile may also be an array of shape `(dim, *shape)`; only its
values at the inlet's cells are used. `RefinedSolver.add_boundary` takes the
same arguments, with a profile given as a function of the cell centres in
level-0 units (it is evaluated on every level) and `slip_length` in level-0
cells.

C++:

```cpp
lattiflow::Boundary slip{lattiflow::BoundaryType::PartialSlip};
slip.slip_length = 4.0;
auto bottom = sim->add_boundary(slip);
auto top    = sim->add_boundary({lattiflow::BoundaryType::FreeSlip});
lattiflow::Boundary in{lattiflow::BoundaryType::Velocity};
auto inlet  = sim->add_boundary(in);
auto outlet = sim->add_boundary({lattiflow::BoundaryType::Pressure});  // walls: not ZeroGradient (§5)
sim->set_geometry(ids);
sim->set_boundary_profile(inlet, u);      // u: dim * nx * ny * nz, like velocity()
for (int t = 0; t < steps; ++t) {         // time-varying amplitude
  in.amplitude = 1 + 0.5 * std::sin(2 * M_PI * t / 2000.0);
  sim->update_boundary(inlet, in);        // the profile stays
  sim->run(1);
}

lattiflow::Boundary hot{lattiflow::BoundaryType::Wall};
hot.scalar_bc[0] = lattiflow::ScalarBC::Robin;
hot.scalar_value[0] = 1.0;                // C_inf
hot.scalar_transfer[0] = 0.05;            // h
```

`RefinedSolver::set_boundary_profile(id, fn)` takes a function
`fn(n, x, y, z, u)` that writes `u[3k + a]` at the `n` cell centres (level-0
units); call it before or after `build()`.

## 9. Limits

- **Adjoint.** `Solver.adjoint`, `tangent_step` and `adjoint_step` reject
  free/partial slip, zero-gradient boundaries and inlet profiles with an
  error naming the boundary; only the walls, uniform inlets and pressure
  outlets have an adjoint. With scalars (the scalar adjoint) fixed-flux and
  Robin scalar walls are rejected the same way; value, zero-flux and
  outflow scalar boundaries have an adjoint.
- **Slip walls are flat walls.** Free and partial slip find the wall normal
  from the neighbouring boundary cells, which is exact for walls aligned with
  the grid. On a staircase approximation of a curved or inclined wall the
  normal is the local staircase normal, so the slip condition holds only
  approximately; curved slip walls (and slip on `add_geometry()` bodies, which
  use interpolated bounce-back or IBM) are not supported.
- **Forces on slip walls and outlets.** `boundary_force()` (momentum exchange) works for
  walls, velocity and pressure boundaries. At free and partial slip walls, zero-gradient and
  outflow boundaries and at `"pressure_extrapolated"` it raises an error.
- **Partial slip and BGK.** With BGK the wall has the extra numerical slip $C$
  of (5), as plain bounce-back does; use TRT (`trt_lambda = 3/16`) for an
  exact slip length.
- **Zero-gradient outlet.** Only for outflows without a streamwise pressure
  gradient: behind a channel with no-slip walls the domain fills without
  bound (§5). First order, holds no density level, reflects more than
  `"outflow"`; reversed flow entering through it is not controlled. Under
  MPI it works on any rank (it reads only neighbours of the fluid cell, as
  streaming does); the convective `"outflow"` is still not available with
  MPI.
- **Corners of inlets and outlets.** Where a wall meets a velocity inlet and
  has the corner cell, the diagonal link from this cell bounces back without
  the inlet velocity, so a uniform inlet brings in $U(H - 1/3)$ per layer in
  2D and in the D3Q19 / D3Q27 slabs checked here, not $UH$. The same happens
  beside a free-slip wall that has the corner cell, at an inlet and at every
  outlet but the zero-gradient one (§2), and there it is an error: a uniform
  stream in an empty free-slip channel does not stay uniform. In a channel of
  64 × 32 cells the velocity at the corners of the outlet is wrong by 0.3 to
  0.5 $U$, and by 1.0 to 1.4 % in the middle of the channel. With the corner
  cells (3D: the cells of the edges) given to the inlet and the outlet the
  stream stays uniform to $2\times10^{-13}$, and in a developing flow half a
  channel with a free-slip middle gives the velocity of the whole channel to
  $2\times10^{-14}$ (with the outlets `"pressure"` and `"outflow"`;
  `python/tests/test_units_corners.py`). `Simulation` paints them so. If you
  paint `geometry` yourself, for `Solver` or `RefinedSolver`, set the
  free-slip walls first, then the inlets and outlets over their corner cells,
  then the no-slip and partial-slip walls, as in §8. A free-slip wall with a
  wind stress is the exception: it comes last
  ([wind and waves](../source-sponge-guide.md#8-wind-and-waves-on-a-flat-surface)).
- **Scalar flux.** $q$ is per link: on a wall aligned with the grid it is the
  flux per unit area; on staircase walls the total flux is $q$ times the
  number of wall links, not the true area.
- **Time-varying amplitude in Python** steps one at a time (one
  `update_boundary` per step); that costs little for large grids and
  noticeably for very small ones. `run_probes` raises an error
  with such an amplitude.

## 10. References

- Succi S. (2002) Mesoscopic modeling of slip motion at fluid-solid
  interfaces with heterogeneous catalysis. *Phys. Rev. Lett.* 89, 064502.
  (Title, author, year and DOI 10.1103/PhysRevLett.89.064502 checked; that
  the scheme there is the bounce-back/specular mix (4) is from memory,
  unverified.)
- Sbragaglia M., Succi S. (2005) Analytical calculation of slip flow in
  lattice Boltzmann models with kinetic boundary conditions. *Phys. Fluids*
  17, 093602. (Title, authors, year and DOI 10.1063/1.2044829 checked;
  content from memory, unverified. Relation (6) is derived here and checked
  numerically in §7.2, not taken from this paper.)
- Ginzburg I. (2005) Generic boundary conditions for lattice Boltzmann models
  and their application to advection and anisotropic dispersion equations.
  *Adv. Water Resour.* 28, 1171. (Title, author, year and DOI
  10.1016/j.advwatres.2005.03.009 checked; pages and content from memory,
  unverified; background for the link-wise flux and Robin conditions (10),
  (11), which are derived here.)
- Ladd A. J. C. (1994) Numerical simulations of particulate suspensions via
  a discretized Boltzmann equation. Part 1. *J. Fluid Mech.* 271, 285 (the
  moving-wall bounce-back (1)).
- Krüger T. et al. (2017) *The Lattice Boltzmann Method: Principles and
  Practice.* Springer. (Chapter 5 for bounce-back, anti-bounce-back and
  symmetry boundaries; chapter from memory, unverified.)
