# Two-phase physics of one cell

Source: `include/lattiflow/detail/cell/phase_field.hpp`

[← index](README.md) · physics: [methods §18](../methods.md#18-two-phase-flow-conservative-phase-field)

Tutorial: [multiphase-guide.md §2–§3](../multiphase-guide.md#2-the-interface-the-conservative-allencahn-equation), every formula below derived and checked against NumPy.

Two immiscible fluids, light ($\phi = 0$) and heavy ($\phi = 1$), on the flow
lattice `S` (D2Q9, D3Q19, D3Q27). Two distributions per cell:

| Distribution | Moments | Equation |
|---|---|---|
| $h_i$ | $\phi = \sum_i h_i$ | conservative Allen–Cahn (interface) |
| $g_i$ | $p^* = \sum_i g_i$, $\mathbf{u} = \sum_i \mathbf{c}_i g_i + \mathbf{F}/(2\rho_m)$ | incompressible Navier–Stokes, velocity-based |

Every function here works on **one cell** and receives its neighbours through
lambdas, as `flow_cell()` does ([time_step.md](time_step.md)). Nothing here
knows the grid: the uniform solver calls it from
[phase_step.md](phase_step.md), and a refined level can call the same code.

```{image} ../pictures/phase_interface.png
:alt: Left, a heavy drop on a grid of cells with a blurred edge. Right, the phase field along a cut through the edge: it rises from 0 in the light fluid to 1 in the heavy fluid, and from 0.12 to 0.88 over the width W of 4 cells
:width: 100%
:target: ../_images/phase_interface.png
```

*The phase field $\phi$ across the interface, which the formulas below start from. Click the picture to enlarge it.*

## Formulas

| Quantity | Formula |
|---|---|
| density, viscosity | $\rho = \rho_L + \bar\phi(\rho_H - \rho_L)$, $\mu = \rho\nu = \mu_L + \bar\phi(\mu_H - \mu_L)$, $\nu = \mu/\rho$, $\bar\phi = \min(\max(\phi, 0), 1)$ |
| mean density | $\rho_m = \rho(\phi + \nabla^2\phi/4)$; along a line $[\rho(x-1) + 2\rho(x) + \rho(x+1)]/4$ |
| relaxation rates | $\omega = 1/(3\nu + ½)$ (flow), $\omega_\phi = 1/(3M + ½)$ (interface) |
| gradient | $\nabla\phi = 3\sum_i w_i \mathbf{c}_i\,\phi(\mathbf{x} + \mathbf{c}_i)$ |
| Laplacian | $\nabla^2\phi = 6\sum_i w_i\,[\phi(\mathbf{x} + \mathbf{c}_i) - \phi(\mathbf{x})]$ |
| behind a wall with the contact angle $\theta_c$ | $\phi - \bar\phi + \bar\phi/(\bar\phi + (1 - \bar\phi)\,e^{-k})$, $k = 4\cos\theta_c/W$ |
| chemical potential | $\mu_\phi = 4\beta\phi(\phi - 1)(\phi - ½) - \kappa\nabla^2\phi$, $\beta = 12\sigma'/W$, $\kappa = 3\sigma' W/2$, $\sigma' = \sigma/(1 - 4/(3W^2) + 3/W^4)$ |
| force | $\mathbf{F} = \mu_\phi\nabla\phi + \rho_m\mathbf{g} + \mathbf{F}_b - p^* c_s^2\nabla\rho + \mathbf{F}_\mu$ |
| viscous force | $\mathbf{F}_\mu = -3\nu\omega\,\Pi\cdot\nabla\rho$, $\Pi = \sum_i \mathbf{c}_i\mathbf{c}_i (g_i - g_i^{eq})$ |
| flow equilibrium | $g_i^{eq} = w_i[p^* + 3\mathbf{c}_i\cdot\mathbf{u} + 4.5(\mathbf{c}_i\cdot\mathbf{u})^2 - 1.5u^2]$ |
| flow forcing | $F_i = 3 w_i\,\mathbf{c}_i\cdot\mathbf{F}/\rho_m$ |
| flow collision | $g_i^* = g_i - \omega(g_i - g_i^{eq}) + (1 - \omega/2)F_i$ (or TRT / MRT) |
| interface equilibrium | $h_i^{eq} = f_i^{eq}(\phi, \mathbf{u})$ (`feq()` with $\rho \to \phi$) |
| interface source | $R_i = w_i\,\mathbf{c}_i\cdot\mathbf{n}\;4\phi(1 - \phi)/W$, $\mathbf{n} = \nabla\phi/\vert\nabla\phi\vert$ |
| interface collision | $h_i^* = h_i - \omega_\phi(h_i - h_i^{eq}) + (1 - \omega_\phi/2)R_i$ |
| pressure | $p = p^*\rho c_s^2$ |

## Functions

### `PhaseParams<Real>`
Fluid and interface parameters in lattice units of the grid: `rho_l`,
`rho_h`, `nu_l`, `nu_h`, `beta`, `kappa`, `four_over_w` ($4/W$), `omega_phi`,
gravity `g[3]` and the uniform body force `f[3]`. `set_interface(sigma, W)` sets
`beta`, `kappa` and `four_over_w`. It divides $\sigma$ by the part of it that an
interface of $W$ cells carries
([guide §6.2](../multiphase-guide.md#62-a-drop-at-rest-the-laplace-law-and-spurious-currents)).

### `phase_properties(pp, phi, rho, nu)`
$\rho(\phi)$ and $\nu = \mu(\phi)/\rho(\phi)$ (linear dynamic viscosity) with
$\phi$ clipped to $[0, 1]$. The clip matters
at large density ratios: an undershoot $\phi = -0.002$ at $\rho_H/\rho_L = 1000$
would give $\rho \approx -1$.

### `phase_gradients<S>(phi_nb, phi, grad, lap)`
Isotropic central differences on the flow stencil. `phi_nb(i)` returns
$\phi(\mathbf{x} + \mathbf{c}_i)$, and for a wall neighbour the value behind the wall
(`phase_in_wall()`). At a contact angle of 90° this is the $\phi$ of the fluid cell in front of that wall cell, so
$\partial_n\phi = 0$ at the wall.

### `phase_behind_wall(pp, phi, wet)`
The value behind a wall (table) for a fluid cell with the phase `phi` in front of it. `wet` is
$\cos\theta_c$, an entry of the [boundary table](boundary.md). Derivation:
[guide §2.6](../multiphase-guide.md#26-walls-the-contact-angle).

### `phase_in_wall<S>(pp, i, phi, wet, wall, at)`
The value for link $i$ when it ends in a wall. A diagonal link along a flat wall starts from the fluid cell in
front of the wall cell that it meets, so that all cells beside the wall see the same value in it. Where no such
cell exists, at a step of a staircase, it starts from the cell itself.

### `mean_density(pp, phi, lap)`
$\rho_m$ (table), which divides every force. With $\rho$ of the cell instead, a flat
interface passes only a part of the pressure and of the momentum on
([methods §18](../methods.md#18-two-phase-flow-conservative-phase-field)).

### `chemical_potential(pp, phi, lap)`
$\mu_\phi$ (table). With $\phi = ½ \pm ½\tanh(2r/W)$, the equilibrium profile,
$\mu_\phi = 0$.

### `pressure_eq<S>(i, ps, ux, uy, uz)`
$g_i^{eq}$. Its zeroth moment is $p^*$ and its first moment is $\mathbf{u}$:
the pressure no longer sits in the density, which keeps the scheme stable at
large density ratios.

### `viscous_force<S>(g, ps, u, nu, omega, drho, Fmu)`
$\mathbf{F}_\mu = \nu(\nabla\mathbf{u} + \nabla\mathbf{u}^T)\cdot\nabla\rho$
from the local non-equilibrium stress: in the velocity-based scheme
$\Pi \approx -(c_s^2/\omega)(\nabla\mathbf{u} + \nabla\mathbf{u}^T)$, so no
finite differences of $\mathbf{u}$ are needed ("improved locality",
Fakhari et al. 2017). This term turns the
$\rho\,\nabla\cdot[\nu(\nabla\mathbf{u} + \nabla\mathbf{u}^T)]$ that the
scheme gives into $\nabla\cdot[\mu(\nabla\mathbf{u} + \nabla\mathbf{u}^T)]$.

### `phase_boundaries<S>(table, nbr_id, own_g, own_h, g, h)`
Half-way bounce-back of both distributions for links that come from a wall:
$g_i = g^*_{\bar i} + 6 w_i\,\mathbf{c}_i\cdot\mathbf{u}_w$ (moving wall),
$h_i = h^*_{\bar i}$ (no flux of $\phi$ through the wall).

### `phase_cell<S>(pp, g, h, phi, phi_nb, store_g, store_h, model)`
The whole step of one fluid cell, after streaming:

1. gradients, $\mu_\phi$, $\rho$, $\rho_m$, $\nu$, $\omega$;
2. $p^*$, $\mathbf{j} = \sum_i \mathbf{c}_i g_i$, the force without
   viscosity and $\mathbf{u} = \mathbf{j} + \mathbf{F}/(2\rho_m)$;
3. $\mathbf{F}_\mu$ from $\Pi$ evaluated with that $\mathbf{u}$, then
   $\mathbf{u} \mathrel{+}= \mathbf{F}_\mu/(2\rho_m)$;
4. collision of $g$: BGK, or `CollisionModel::relax()` for TRT / MRT
   ([collision.md](collision.md)) with the local $\omega$;
5. collision of $h$ (BGK) with the new $\mathbf{u}$.

Returns $\rho$, $p$ and $\mathbf{u}$ for the outputs.

## What to check when it goes wrong

- Blow-up at a high density ratio: lower the velocities (gravity, forcing),
  raise $\nu_L$, use `collision="mrt"`, widen the interface ($W = 5$).
- The interface smears out or the droplet shrinks: $M$ too large or too
  small; $W \ge 3$ cells.
- Spurious currents grow with $\sigma$; they are measured by the Laplace test
  ([methods §18](../methods.md#18-two-phase-flow-conservative-phase-field)).
