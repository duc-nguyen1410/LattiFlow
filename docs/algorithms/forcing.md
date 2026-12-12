# Forces — `include/lattiflow/detail/forcing.hpp`

[← index](README.md) · physics: [methods §5](../methods.md#5-body-force-guo-forcing), [§8](../methods.md#8-buoyancy-boussinesq), [§9](../methods.md#9-porous-media-brinkmanforchheimer)

Tutorial: [lbm-guide.md §7](../lbm-guide.md#7-forces-the-guo-scheme), why Guo forcing needs the half force, with a derivation.
User guide (buoyancy parameters, the Guo–Zhao model derived, validations): [scalar-porous-guide.md](../scalar-porous-guide.md#4-boussinesq-buoyancy).

Three pieces: which force acts on a cell (`Forcing`), how a force enters the
collision (`guo_force`), and the drag of a porous zone (`porous_flow`).

## `Forcing<Real, CView>` — the force at a cell

$$
\mathbf{F}(\mathbf{x}) = \mathbf{f} + \sum_{s<n} \mathbf{b}_s\, C_s(\mathbf{x}) + \mathbf{f}_{IBM}(\mathbf{x})
$$

| Member | Meaning |
|---|---|
| `f[3]` | uniform part: body force $\mathbf{F}_{body}$ plus the buoyancy reference terms $\sum_s \mathbf{g}\beta_s C_{0,s}$ |
| `n`, `b[s][3]`, `c[s]` | buoyant scalars: $\mathbf{b}_s = -\mathbf{g}\beta_s$ and the per-cell value view $C_s$ |
| `ibm`, `ib[3]` | immersed-boundary force field, if there are IBM bodies ([ibm.md](ibm.md)) |

`at(x, y, z, fx, fy, fz)` returns $\mathbf{F}$ at one cell. The struct is built
on the host by `KokkosSolver::forcing()` ([solver.md](solver.md)) and copied
into the kernel.

**Buoyancy (Boussinesq):** $\mathbf{F} = -\rho_0\mathbf{g}\sum_s \beta_s (C_s - C_{0,s})$.
Folding $C_{0,s}$ into `f` leaves one multiply-add per scalar in the kernel.
$C_s(\mathbf{x})$ is the value the scalar step stored in the previous time step
(one-step lag).

## `guo_force<S>(i, ux, uy, uz, fx, fy, fz, inv_eps = 1)` — forcing term

$$
F_i = w_i \left[ 3\,\mathbf{c}_i\cdot\mathbf{F} + \frac{1}{\varepsilon}\Big( 9\,(\mathbf{c}_i\cdot\mathbf{u})(\mathbf{c}_i\cdot\mathbf{F}) - 3\,\mathbf{u}\cdot\mathbf{F} \Big) \right]
\qquad\text{(Guo, Zheng \& Shi 2002)}
$$

The collision adds $(1 - \omega/2)\,F_i$ ([collision.md](collision.md)).
Together with the half force in the velocity ([moments.md](moments.md)) this
gives the Navier–Stokes force term without discrete-lattice errors. Its
moments: $\sum_i F_i = 0$ (no mass source), $\sum_i \mathbf{c}_i F_i = \mathbf{F}$.

## `porous_flow(rho, j, Fb, eps, nuk, fe, u, F)` — porous zone

Guo & Zhao (2002). In a porous cell the drag depends on the velocity, so the
velocity is the root of a quadratic:

$$
\mathbf{v} = \frac{\mathbf{j} + \varepsilon\mathbf{F}_b/2}{\rho},\quad
c_0 = \tfrac12\Big(1 + \frac{\varepsilon\nu}{2K}\Big),\quad
c_1 = \frac{\varepsilon F_\varepsilon}{2\sqrt K},\quad
\mathbf{u} = \frac{\mathbf{v}}{c_0 + \sqrt{c_0^2 + c_1|\mathbf{v}|}},
$$

and the total force used by the collision is

$$
\mathbf{F} = -\rho\,\varepsilon\Big(\frac{\nu}{K} + \frac{F_\varepsilon}{\sqrt K}|\mathbf{u}|\Big)\mathbf{u} + \varepsilon\mathbf{F}_b .
$$

| Argument | Meaning |
|---|---|
| `rho`, `j[3]` | density and momentum from `density_momentum()` |
| `Fb[3]` | body force + buoyancy at the cell |
| `eps` | porosity ε |
| `nuk` | ν/K in the lattice units of the level |
| `fe` | $F_\varepsilon/\sqrt K$ in the lattice units of the level |
| `u[3]`, `F[3]` | outputs: superficial velocity and total force |

With ε = 1 and K → ∞ this reduces to clear fluid (`u = v`, `F = Fb`).

## Debugging tips

- To check a body force: a periodic channel with walls must give the
  Poiseuille profile $u(y) = \frac{F}{2\nu} y (H - y)$ (test `test_boundaries`).
- If buoyancy acts with the wrong sign, check the sign of β (salt: β < 0 in
  this convention) and the direction of $\mathbf{g}$.
