# Finite-volume scalars with WENO5-Z

Source: `include/lattiflow/detail/weno_scalar.hpp` (the face fluxes and one
Runge-Kutta stage) and `include/lattiflow/detail/solver_impl.hpp`
(`advance_fv()`, the windows of flow steps). Selected with
`add_scalar(diffusivity, scheme="weno5")` (Python) or
`add_scalar(diffusivity, ScalarScheme::Weno5)` (C++). How to use it:
[../scalar-porous-guide.md](../scalar-porous-guide.md#28-sharp-scalars-the-weno5-scheme).

## What it solves

The same equation as the lattice scalars ([scalar.md](scalar.md)), in lattice
units,

$$
\frac{\partial C}{\partial t} + \nabla\cdot(\mathbf{j}\,C) = D\,\nabla^2 C + Q,
\qquad \mathbf{j} = \rho\mathbf{u},
\qquad Q = \text{rate} + \mathbf{g}\cdot\mathbf{j} + q(\mathbf{x}),
$$

with the mass flux $\mathbf{j}$ of the flow and the source of
`set_scalar_source`. The scalar is one value $C$ per cell
(`ScalarField::c`); it has no populations.

## Face fluxes

The update of a cell is conservative:

$$
\frac{dC_i}{dt} = Q_i - \sum_{\text{axes}} \left(F_{i+1/2} - F_{i-1/2}\right),
\qquad
F_{i+1/2} = j_f\,C_f - D\,(C_{i+1} - C_i),
\qquad
j_f = \tfrac12 (j_i + j_{i+1}).
$$

- $j_f$ is the mean of the mass fluxes of the two cells; the scheme does not
  reconstruct $j\,C$.
- $C_f$ is the fifth-order WENO-Z value at the face (Borges et al. 2008) from
  the upwind side (the sign of $j_f$): `weno5z_face(a, b, c, d, e)` with the
  upwind cell `c`, smoothness indicators $\beta_k$, $\tau_5 = |\beta_0 -
  \beta_2|$, weights $d_k\,(1 + (\tau_5/(\beta_k + 10^{-20}))^2)$ with
  $d = (0.1, 0.6, 0.3)$. In single precision the ratio is capped at $10^{15}$
  so that its square cannot overflow beside a flat region.
- The diffusive flux is central (second order).

Every face flux is computed once for each of its two cells from the same
values, so what leaves one cell enters the next: the total of $C$ changes only
by the sources and the fluxes through walls.

## Walls

Along each axis a cell looks up to three cells away. A boundary cell there is
a wall at the face before it (domain walls are whole planes of boundary
cells, half a cell outside the fluid).

- The flux through the wall face is set directly: $0$ (zero flux, the default
  `Auto` of a wall) or the diffusive flux to the wall value over half a cell,
  $-2D\,(C_w - C)$ for a wall on the high side (`ScalarBC::Value`). No mass
  flux crosses a wall.
- The faces near the wall read ghost values beyond it, mirrored about the
  wall face: $C_\text{ghost} = C_\text{mirror}$ (zero flux) or $2C_w -
  C_\text{mirror}$ (fixed value).
- The mass flux is 0 in boundary cells, so $j_f$ at the wall face is half the
  fluid cell's; it is not used there.
- An axis with walls needs at least 3 fluid cells.

## Time: one SSP-RK3 step per window of flow steps

`advance_fv(steps)` replaces the flow loop when a solver has a finite-volume
scalar:

1. `fv_mass_flux()`: $\mathbf{j} = \rho\mathbf{u}$ per cell from the
   populations, with half the force of the last step (the flux the lattice
   scalars use), and the window
   $m = \min\left(16, \max\left(1, \lfloor 0.5 / \textstyle\sum_\text{axes}
   \max|j_\text{axis}| \rfloor\right)\right)$, also at most
   $\lfloor 1/(4\,d\,D) \rfloor$ ($d$ the dimension) and at most the steps
   left in this `run()`. The CFL number of one window, measured with $\mathbf{j}$, is then at most 0.5.
2. `fv_advecting_flux()`: the flux at the middle of the window, extrapolated
   from this window's start and the last one's,
   $\mathbf{u}^* = (1 + r)\,\mathbf{j} - r\,\mathbf{j}_\text{prev}$,
   $r = m / (2 m_\text{prev})$, which is $1.5\,\mathbf{j} - 0.5\,\mathbf{j}_\text{prev}$
   for equal windows. After a new flow state (`set_fields`, `set_uniform`,
   `set_populations`) $\mathbf{u}^* = \mathbf{j}$.
3. `fv_rk3()`: SSP-RK3 (Shu & Osher) with the time step $m$, one kernel
   (`WenoStage`) per stage:
   $C^{(1)} = C + m R(C)$,
   $C^{(2)} = \tfrac34 C + \tfrac14 (C^{(1)} + m R(C^{(1)}))$,
   $C^{n+1} = \tfrac13 C + \tfrac23 (C^{(2)} + m R(C^{(2)}))$.
4. The flow feels the buoyancy of the middle of the window,
   $(C^n + C^{n+1})/2$ (`ScalarField::c_mid`), during the $m$ steps.
5. The $m$ flow steps run, with the lattice scalars as usual
   (`LatticeScalarsOnly` leaves the finite-volume scalars out of the kernel).

A window never crosses the end of a `run(steps)` call: the last one is
shortened, so the values after `run(n)` are at step $n$.

The diffusion limit: RK3 is stable on the negative real axis up to about
2.51, and the central Laplacian reaches $4dD$ per unit time, so
$m \cdot 4dD \le 1$ keeps a margin. `add_scalar` refuses $D > 1/(4d)$.

## What it does not support (yet)

`run()` raises for inlets and outlets, bodies (staircase, interpolated, IBM),
porous zones, sponge layers, walls with a velocity normal to them, Flux,
Robin and Outflow scalar boundaries, two-phase flow, the adjoint and ECS
steps. A finite-volume scalar has no populations (`populations(s)` raises)
and cannot be checkpointed. `RefinedSolver` and MPI refuse
`scheme="weno5"`.

## Validation

`tests/test_weno.cpp`: the error on a smooth wave carried across the box
falls by more than $2^4$ per grid doubling; the total is kept to round-off
(periodic and zero-flux walls, 2D and 3D, double and single); a uniform value
stays uniform; conduction between fixed-value walls is linear; case A of the
prototype (blob with a sharp edge in a uniform flow, $\kappa = 1/70000$,
$N = 128$) gives the prototype's error, with no value outside $[0, 1]$; a
lattice scalar beside a finite-volume one is unchanged bit for bit.
`python/tests/test_weno_scalar.py`: the API, the errors, and a short salt
finger run.

## What to check when it goes wrong

- Values outside the expected range near a front: WENO-Z is not bounded;
  overshoots of order $10^{-6}$ and below are expected (no limiter yet).
- The total drifts: a wall that is not a whole face, or a source term; with
  zero-flux walls and no source it is constant to round-off.
- Slow: each window costs three stage kernels; with $m = 16$ this is small
  next to the flow steps, at $m = 1$ (fast flow, large $D$) it is not.
