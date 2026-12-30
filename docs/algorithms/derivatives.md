# Derivatives and vortex criteria — `include/lattiflow/detail/output/derivatives.hpp`

[← index](README.md) · physics: [methods §19](../methods.md#19-post-processing) ·
reductions: [reductions.md](reductions.md) · spectra, PDFs: [statistics.md](statistics.md) ·
guide: [post-guide.md §2–§3](../post-guide.md#2-velocity-gradients)

Finite-difference operators on grid fields, and the vortex criteria built on
the velocity gradient. They run on the device (Kokkos), in double, and only
read the fields: the time step is not touched.

Every function takes plain views plus the cell-id view (the fluid mask), so
any solver can call them on its own grid. Fields are double, C order on every
backend, shaped `(c, x, y, z)`: `c` components (1 scalar, dim vector,
dim·dim tensor). A cell is fluid unless `is_boundary(id)` (porous cells are
fluid). **Non-fluid cells get 0.**

## Stencils

Along axis $a$, at a fluid cell 0 with neighbours ±1, ±2, +3 (only fluid
neighbours are used; "+" stands for whichever side is fluid):

```{image} ../pictures/derivative_stencils.png
:alt: Three rows of cells with the cell of the derivative and the cells it reads: fluid on both sides, a wall on one side, one fluid neighbour only, each with the formula of the first and second derivative and its order
:width: 100%
:target: ../_images/derivative_stencils.png
```

*Three of the five cases of the table below. Click the picture to enlarge it.*

| fluid neighbours | $\partial f$ | $\partial^2 f$ | order |
|---|---|---|---|
| both ±1 | $(f_1 - f_{-1})/2$ | $f_1 - 2f_0 + f_{-1}$ | 2 |
| one side, +1, +2 (+3) | $(-3f_0 + 4f_1 - f_2)/2$ | $2f_0 - 5f_1 + 4f_2 - f_3$ | 2 |
| one side, +1, +2 only | — | $f_0 - 2f_1 + f_2$ | 1 |
| one side, +1 only | $f_1 - f_0$ | 0 | 1 |
| none | 0 | 0 | — |

Neighbours wrap periodically (the domain is periodic where no boundary cells
are placed). Derivatives are divided by `dx` (`dx²` for $\partial^2$). Axes
with fewer than 3 cells (z in 2D) have zero derivative. Central and one-sided
stencils are exact for quadratics, so on a smooth field the error is
$O(\Delta x^2)$ everywhere except where a wall leaves a single fluid cell.

Helpers: `GridExt {n[3], dim, inv_dx}`, `wrap_n` (any shift), `at_shift`,
`fluid_shift`, `d1`, `d2`, and `cell_gradient(u, c0, flags, g, x, y, z, G)`,
which fills the 3×3 gradient $G_{ij} = \partial u_i/\partial x_j$
(zero-padded in 2D).

## Operators

| function | in → out | definition |
|---|---|---|
| `gradient` | `(c, …)` → `(c·dim, …)` | `out(i·dim + j)` = $\partial f_i/\partial x_j$ |
| `divergence` | `(dim, …)` → `(1, …)` | $\sum_i \partial u_i/\partial x_i$ |
| `curl` | `(dim, …)` → `(3, …)` 3D, `(1, …)` 2D | $\nabla\times\mathbf u$; 2D: $\omega_z = \partial_x v - \partial_y u$ |
| `laplacian` | `(c, …)` → `(c, …)` | $\sum_a \partial_a^2 f_i$ |

`for_fluid_cells<Exec>(name, out, flags, body)` runs `body(x, y, z)` on every
cell (an MDRange) and zeroes the non-fluid ones.

## Quantities of the velocity gradient

`gradient_quantity<Exec>(kind, u, flags, g, nu, out)` computes $G$ at each
cell, then one pointwise function (`grad_quantity`). With
$S = (G + G^T)/2$, $W = (G - G^T)/2$, $|A|^2 = A_{ij}A_{ij}$:

| name | `GradQuantity` | value |
|---|---|---|
| `strain_rate` | `StrainRate` | $S_{ij}$, `(dim, dim, …)` |
| `dissipation` | `Dissipation` | $\varepsilon = 2\nu S_{ij}S_{ij}$ |
| `q_criterion` | `Q` | $Q = \tfrac12(\lvert W\rvert^2 - \lvert S\rvert^2)$ (Hunt, Wray & Moin 1988) |
| `lambda2` | `Lambda2` | middle eigenvalue of $S^2 + W^2$ (Jeong & Hussain 1995); 3D only |
| `liutex` | `Liutex` | $R\,\mathbf r$ (3D), signed $R$ (2D) |
| `liutex_magnitude` | `LiutexMag` | $R \ge 0$ |
| `omega_criterion` | `OmegaParts` → `omega_ratio` | $\Omega$ below |
| `liutex_omega` | `LiutexOmegaParts` → `omega_ratio` | $\Omega_R$ below |
| `delta_criterion` | `Delta` | $\Delta$ below |
| (internal) | `GradSquared` | $\partial_j u_i\,\partial_j u_i$ (Nusselt, [reductions.md](reductions.md)) |

$\lambda_2$ uses the trigonometric eigenvalues of a symmetric 3×3 matrix
(`symmetric_eigenvalues`, Smith 1961).

### Eigen-structure of $G$ (`eigen_structure`)

The characteristic polynomial $\lambda^3 + P\lambda^2 + Q\lambda + R = 0$ has
$P = -\operatorname{tr}G$, $Q = \tfrac12(P^2 - \operatorname{tr}G^2)$,
$R = -\det G$. With $\lambda = t - P/3$ it becomes $t^3 + pt + q = 0$, with
discriminant

$$ D = (q/2)^2 + (p/3)^3 . $$

$D > 0$: one real eigenvalue $\lambda_r$ and a complex pair
$\lambda_{cr} \pm i\lambda_{ci}$. They come from Cardano's formula, written
without cancellation: $s = \sqrt D$, $A = -\operatorname{sign}(q)\,(|q|/2 + s)^{1/3}$,
$B = -p/(3A)$, $\lambda_r = A + B - P/3$, $\lambda_{ci} = \tfrac{\sqrt3}{2}|A - B|$.
For a divergence-free $G$, $D = (Q/3)^3 + (R/2)^2$, the discriminant of
Chong, Perry & Cantwell (1990). **`delta_criterion` returns $D$**, in 2D
of $G$ padded with a zero third row and column ($D = (Q/3)^3 = \lambda_{ci}^6/27$
for $\nabla\cdot u = 0$). Vortices: $\Delta > 0$.

`real_eigenvector` gives the unit eigenvector $\mathbf r$ of $\lambda_r$ as the
largest cross product of two rows of $G - \lambda_r I$ (orthogonal to both
rows, so in the null space).

### Liutex (Rortex) — `liutex_of`

Liu et al. (2018, Phys. Fluids 30, 035103) define the Liutex vector
$R\,\mathbf r$: $\mathbf r$ is the real eigenvector of $G$, oriented so that
$\boldsymbol\omega\cdot\mathbf r > 0$, and $R$ is twice the rigid-rotation
angular speed. The explicit form (Wang et al. 2019, J. Hydrodyn. 31, 464,
eqs. 30–31):

$$ R = \boldsymbol\omega\cdot\mathbf r - \sqrt{(\boldsymbol\omega\cdot\mathbf r)^2 - 4\lambda_{ci}^2}, $$

and $R = 0$ ($\mathbf r = 0$) where all eigenvalues are real ($D \le 0$).
In 2D $\mathbf r = \mathbf e_z$ and $R$ carries the sign of $\omega_z$.
Checks (tests/test_postprocess.cpp): solid-body rotation $R = \omega$; pure
shear $R = 0$ with $\omega \ne 0$; Lamb–Oseen vortex
$R = 2\min(u_\theta/r,\ \mathrm du_\theta/\mathrm dr)$ where positive; 3D
Taylor–Green $R \le |\boldsymbol\omega|$ everywhere, $\mathbf r \parallel
\boldsymbol\omega$ on the core lines.

Round-off: $\sqrt{a^2 - b^2}$ with $a \approx b$ (near-rigid rotation) loses
half the digits, so $R$ there is accurate to about $\sqrt{\epsilon}\,|\omega|$
($10^{-8}$ relative in double).

### Omega and Liutex-Omega — `omega_ratio`

$$ \Omega = \frac{b}{a + b + \varepsilon},\quad a = |S|^2,\ b = |W|^2,\quad
\varepsilon = 0.001\,\max(b - a) $$

(Liu et al. 2016, Sci. China PMA 59, 684711; $\varepsilon$ as in Dong et al.
2018, J. Hydrodyn. 30, 541), and

$$ \Omega_R = \frac{\beta^2}{\alpha^2 + \beta^2 + \varepsilon},\quad
\beta = \tfrac12\,\boldsymbol\omega\cdot\mathbf r,\
\alpha = \tfrac12\sqrt{(\boldsymbol\omega\cdot\mathbf r)^2 - 4\lambda_{ci}^2},\quad
\varepsilon = 0.001\,\max(\beta^2 - \alpha^2) $$

(Dong, Gao & Liu 2019, Phys. Fluids 31, 011701; $\varepsilon$: Liu & Liu
2019, Phys. Fluids 31, doi 10.1063/1.5109437). $\Omega_R = 0$ where there is no Liutex. The
maxima are over the fluid cells of the current field (a tiny positive number
if the maximum is not positive). Both are in [0, 1]; the usual vortex
threshold is 0.52.

## Wall shear stress — `wall_shear`

At a fluid cell next to a wall (a no-slip wall or a velocity boundary; slip walls and outlets give 0)
along a grid axis $a$, with $n$ the normal into the fluid, the wall-normal
derivative is extrapolated to the wall, half a cell behind the cell centre,
from the fluid cells 0, 1, 2 along $n$:

$$ \left.\frac{\partial u_i}{\partial n}\right|_{\rm wall} = \frac{-2u_0 + 3u_1 - u_2}{\Delta x}
\quad(\text{exact for quadratic } u;\ (u_1 - u_0)/\Delta x \text{ with two fluid cells}), $$

$\tau_i = \rho\nu\,\partial u_i/\partial n$ for the tangential components
$i \ne a$, summed over the faces at corners: the force per area the fluid
exerts on the wall (positive along the flow on both walls of a channel).
Other cells: 0. Curved walls are seen as staircases; for the force on a body
use the momentum exchange ([momentum_exchange.md](momentum_exchange.md)).

## Stream function — `stream_function` (2D)

$u = \partial\psi/\partial y$, $v = -\partial\psi/\partial x$, $\psi = 0$ at
cell (0, 0), by the trapezoidal rule along grid lines, averaged over the two
paths (0,0)→(0,y)→(x,y) and (0,0)→(x,0)→(x,y). Boundary cells contribute
their stored velocity (0 at a still wall, so ψ is constant along it). Exact
path independence needs div **u** = 0; with the weakly compressible LBM the
two paths differ by $O(\mathrm{Ma}^2)$.

## Strain rate from the populations — `strain_rate_moments`

No finite differences: the Chapman–Enskog non-equilibrium stress with the
Guo correction (Krüger et al. 2017, §4.1 and §6.3),

$$ \Pi_{\alpha\beta} = \sum_i c_{i\alpha}c_{i\beta}\,(f_i - f_i^{eq} + F_i/2)
= -2\rho c_s^2\tau\,S_{\alpha\beta}, $$

holds for BGK, TRT and MRT (their stress moments all relax at $1/\tau$); with
LES, $\tau$ is the local Smagorinsky value. The stored populations are
post-collision, where the relation degenerates at $\tau = 1$, so each cell
first pulls its **pre-collision populations of the next step** (streaming and
boundaries exactly as in [time_step.md](time_step.md)) and evaluates ρ,
**u**, $f^{eq}$ and $F$ there. The result is therefore the strain rate one
step after `velocity()`: in a steady flow the two agree; in a transient they
differ by $\Delta t\,\partial_t S$. Selected with
`strain_rate(method="moments")`, also for `dissipation`. Second order,
local, no special stencil at walls.

## Using them from a solver

`GridPost::derived_post` (output/grid_post.hpp) resolves the input (a name or
a user array, see [Post-processing in brief](../user-guide/post-processing.md)) into a `(c, x, y, z)` double buffer and calls
these functions. Results: `Solver::derived()` (host copy, double) or
`device_derived()` (device, the solver's precision). `RefinedSolver` computes
them on the uniform grid of one level ([refined output](refined_output.md)).

## Tests

`tests/test_postprocess.cpp`: exactness on linear and quadratic fields in a
walled box (all stencils), second-order convergence of curl and div on a
periodic Taylor–Green field (orders 1.998 at N = 32, 64), Poiseuille du/dy
and wall shear against the exact profile (1e-10), moments against FD and the
exact strain rate (1e-10 at τ = 1), the vortex tests above, and CPU = GPU.
