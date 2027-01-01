# Forces

Source: `include/lattiflow/detail/cell/forcing.hpp`

[← index](README.md) · physics: [methods §5](../methods.md#5-body-force-guo-forcing), [§8](../methods.md#8-buoyancy-boussinesq), [§9](../methods.md#9-porous-media-brinkmanforchheimer)

Tutorial: [lbm-guide.md §7](../lbm-guide.md#7-forces-the-guo-scheme), why Guo forcing needs the half force, with a derivation.
User guide (buoyancy parameters, the Guo–Zhao model derived, validations): [scalar-porous-guide.md](../scalar-porous-guide.md#4-boussinesq-buoyancy).

Four pieces: which force acts on a cell (`Forcing`), how a force enters the
collision (`guo_force`), the drag of a porous zone (`porous_flow`), and the
relaxation of a sponge layer (`sponge_force`).

```{image} ../pictures/force_path.png
:alt: Four boxes, a uniform body force, the buoyancy of each scalar, a force for each cell and immersed bodies, add up to the body force of a cell. A plain cell uses it as it is, a sponge layer and a porous zone add a drag that depends on the velocity. Half of the force goes into the velocity, the other half into the collision
:width: 100%
:target: ../_images/force_path.png
```

*The four pieces in the order a cell uses them. Click the picture to enlarge it.*

## `Forcing<Real, CView>` — the force at a cell

$$
\mathbf{F}(\mathbf{x}) = \mathbf{f} + \sum_{s<n} \mathbf{b}_s\, C_s(\mathbf{x}) + \mathbf{f}_{field}(\mathbf{x}) + \mathbf{f}_{IBM}(\mathbf{x})
$$

| Member | Meaning |
|---|---|
| `f[3]` | uniform part: body force $\mathbf{F}_{body}$ plus the buoyancy reference terms $\sum_s \mathbf{g}\beta_s C_{0,s}$ |
| `n`, `b[s][3]`, `c[s]` | buoyant scalars: $\mathbf{b}_s = -\mathbf{g}\beta_s$ and the per-cell value view $C_s$ |
| `ibm`, `ib[3]` | immersed-boundary force field, if there are IBM bodies ([ibm.md](ibm.md)) |
| `ff[3]` | given force per cell (`set_body_force_field`), or empty views. Part of `at()`. In `Forcing`, like the sponge members below |
| `sponge`, `sig`, `w[6]`, `ut[3]`, `utf[3]` | sponge layer: the rate view $\sigma(\mathbf{x})$, its factors per velocity component (`directions`) and the rotation vector (`rotation`), see `drag_matrix`, and the target velocity, uniform (`ut`) or per cell (`utf`, if allocated). `sigma(x, y, z)`, `matrix(x, y, z, m)` (the six numbers of `drag_matrix`) and `target(x, y, z, u)` read them. Not part of `at()`: the sponge force depends on the velocity. These members and `ff` are in `Forcing`; the others are in its base `ForcingBase`, which is all that the kernels without a force per cell, a sponge or scalar sources receive |

`at(x, y, z, fx, fy, fz)` returns $\mathbf{F}$ at one cell. The struct is built
on the host by `KokkosSolver::forcing()` ([solver.md](solver.md)) and copied
into the kernel.

**Buoyancy (Boussinesq):** $\mathbf{F} = -\rho_0\mathbf{g}\sum_s \beta_s (C_s - C_{0,s})$.
Folding $C_{0,s}$ into `f` leaves one multiply-add per scalar in the kernel.
$C_s(\mathbf{x})$ is the value the scalar step stored in the previous time step
(one-step lag).

## `ForcingRot<Real, CView, RotView>` — a Coriolis vector per plane

`set_rotation_profile` gives a Coriolis vector $\boldsymbol{\Omega}(z)$ per
plane of the $z$ axis (3D; the vortex force of a Stokes drift), with or without
a sponge layer of rate $s(\mathbf{x})$ and target $\mathbf{u}_t$. `ForcingRot`
is a `Forcing` with the table `rot(z, 4)`: the rate $r(z)$, the largest
component of $\boldsymbol{\Omega}$ in size, and the direction
$\boldsymbol{\Omega}/r$, as the uniform rotation of a sponge stores them. It
replaces two members:

- `sigma(x, y, z)` returns $\sigma = \max(s, r)$;
- `matrix(x, y, z, m)` returns $s/\sigma$ on the diagonal and
  $(r/\sigma)\,\boldsymbol{\Omega}/r$ as the rotation, so that
  $\sigma W = s\,I + [\boldsymbol{\Omega}\times]$.

Its target is the velocity $\mathbf{u}_t'$ at which the sponge and the rotation
cancel, $s\,\mathbf{u}_t' + \boldsymbol{\Omega}\times\mathbf{u}_t' = s\,\mathbf{u}_t$:

$$
\mathbf{u}_t' = \frac{s^2\,\mathbf{u}_t + (\boldsymbol{\Omega}\cdot\mathbf{u}_t)\,\boldsymbol{\Omega}
 - s\,\boldsymbol{\Omega}\times\mathbf{u}_t}{s^2 + |\boldsymbol{\Omega}|^2}
$$

(zero where $s = 0$; `KokkosSolver::update_rotation_target()` stores it per
cell when $\mathbf{u}_t$ is not zero). With these, `sponge_force` below gives

$$
\mathbf{F} = \mathbf{F}_b - \sigma\rho\,W(\mathbf{u} - \mathbf{u}_t')
 = \mathbf{F}_b - s\rho\,(\mathbf{u} - \mathbf{u}_t) - \rho\,\boldsymbol{\Omega}\times\mathbf{u},
$$

solved together with the velocity: the target belongs to the sponge alone.

The kernels are instantiated for `Forcing` and, for the 3D lattices with source
terms, a second time for `ForcingRot` (`LF_STREAM_COLLIDE_ROTATION` in
`src/uniform_advance.cpp.in`). A run without a rotation per plane executes the
kernels of `Forcing`, so it does not pay for the table. The time loop
(`KokkosSolver::run_steps`) and, for the initial state and the outputs,
`KokkosSolver::with_rotation` pick the type.

## `guo_force<S>(i, ux, uy, uz, fx, fy, fz, inv_eps = 1)` — forcing term

$$
F_i = w_i \left[ 3\,\mathbf{c}_i\cdot\mathbf{F} + \frac{1}{\varepsilon}\Big( 9\,(\mathbf{c}_i\cdot\mathbf{u})(\mathbf{c}_i\cdot\mathbf{F}) - 3\,\mathbf{u}\cdot\mathbf{F} \Big) \right]
\qquad\text{(Guo, Zheng \& Shi 2002)}
$$

The collision adds $(1 - \omega/2)\,F_i$ ([collision.md](collision.md)).
The velocity holds the other half of the force ([moments.md](moments.md)).
The moments of the term: $\sum_i F_i = 0$ (no mass source),
$\sum_i \mathbf{c}_i F_i = \mathbf{F}$ and
$\sum_i \mathbf{c}_i\mathbf{c}_i F_i = (\mathbf{u}\mathbf{F} + \mathbf{F}\mathbf{u})/\varepsilon$.

The last one is right where the force speeds the flow up. In a steady flow it is
a false stress, and `forcing="first_order"` (C++ `ForceTerm::FirstOrder`) drops
it: `CollisionModel` passes `second * inv_eps` in place of `inv_eps`, with
`second` = 0. It is a factor and not a branch, so the kernels of old runs keep
their results to the last bit. Derivation, sizes and which one to take:
[methods §5.1](../methods.md#51-steady-flow-and-the-time-step-forcingfirst_order).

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

## `sponge_force(sig, w, ut, rho, jx, jy, jz, fx, fy, fz, half = 1/2)` — sponge layer

`set_sponge` relaxes the velocity towards a target $\mathbf{u}_t$ at the rate
$\sigma(\mathbf{x}) \ge 0$ (per time step):

$$
\mathbf{F} = \mathbf{F}_b - \sigma\rho\,(\mathbf{u} - \mathbf{u}_t).
$$

The force depends on $\mathbf{u}$, and with the Guo scheme $\mathbf{u}$
depends on half the force, $\rho\mathbf{u} = \mathbf{j} + \mathbf{F}/2$. The
two linear relations are solved exactly in every cell, nothing is lagged:

$$
\mathbf{u} = \frac{\mathbf{j} + \mathbf{F}_b/2 + \sigma\rho\,\mathbf{u}_t/2}{\rho\,(1 + \sigma/2)},\qquad
\mathbf{F} = \mathbf{F}_b - k\,\big(\mathbf{j} + \mathbf{F}_b/2 - \rho\,\mathbf{u}_t\big),\quad k = \frac{\sigma}{1 + \sigma/2}.
$$

With a factor $w_a$ per component (`directions`) the same holds for each
component $a$ with $\sigma_a = w_a\sigma$ in place of $\sigma$. With a
rotation the three components are solved together.

The function replaces the body force `(fx, fy, fz)` $= \mathbf{F}_b$ (body
force, buoyancy, force per cell) by $\mathbf{F}$. After it `velocity(rho, j, F)`
returns the $\mathbf{u}$ above and the collision uses $\mathbf{F}$ like any
other force, so the sponge needs no other change in the step.

**Stability.** For a uniform state the momentum of a cell obeys
$\rho(\mathbf{u}^{n+1} - \mathbf{u}^n) = (\mathbf{F}^n + \mathbf{F}^{n+1})/2$,
the Crank–Nicolson rule, so

$$
\mathbf{u}^{n+1} - \mathbf{u}_t = \frac{1 - \sigma/2}{1 + \sigma/2}\,(\mathbf{u}^n - \mathbf{u}_t).
$$

The factor has magnitude below 1 for every $\sigma > 0$: the sponge is
unconditionally stable. For $\sigma < 2$ the decay is monotone, with the rate
$\ln\frac{1+\sigma/2}{1-\sigma/2} = \sigma\,(1 + \sigma^2/12 + \dots)$ per
step; at $\sigma = 2$ the difference vanishes in one step, and above 2 it
changes sign every step. The outputs read the velocity from the stored
post-collision momentum $\mathbf{j}^* = \mathbf{j} + \mathbf{F}$ as
$\rho\mathbf{u} = \mathbf{j}^* - \mathbf{F}/2$, which with the sponge is
(`half = -1/2`)

$$
\mathbf{u} = \frac{\mathbf{j}^* - \mathbf{F}_b/2 - \sigma\rho\,\mathbf{u}_t/2}{\rho\,(1 - \sigma/2)}
$$

and does not exist at $\sigma = 2$. `set_sponge` therefore requires
$0 \le \sigma < 2$ in every cell and throws otherwise. For an accurate rate
keep $\sigma \lesssim 0.3$ (rate error below 1 %).

**In a porous cell** (`sponge_porous`) the sponge force is a Darcy drag plus a
body force of the Guo–Zhao model: `porous_flow` is called with
$\nu/K \to \nu/K + \sigma/\varepsilon$ and
$\mathbf{F}_b \to \mathbf{F}_b + \sigma\rho\,\mathbf{u}_t/\varepsilon$, which
adds exactly $-\sigma\rho(\mathbf{u} - \mathbf{u}_t)$ to its total force. This holds
for one rate in all directions; other `directions` are refused with porous zones.

Where the sponge is used: `flow_cell` ([time_step.md](time_step.md)),
`cell_moments` and `add_half_force` ([fields.md](fields.md)),
`strain_rate_moments` ([derivatives.md](derivatives.md)) and the neighbour
velocities of the HRR collision (`post_collision_velocity`, `hrr.hpp`). The
scalars are relaxed by the same $\sigma$ through their source term
([scalar.md](scalar.md)).

## Debugging tips

- To check a body force: a periodic channel with walls must give the
  Poiseuille profile $u(y) = \frac{F}{2\nu} y (H - y)$ (test `test_boundaries`).
- Sponge check: in a periodic box with a uniform rate a uniform velocity
  must reach the target as $((1-\sigma/2)/(1+\sigma/2))^n$ to round-off, and
  with a body force settle at $\mathbf{u}_t + \mathbf{F}/(\sigma\rho)$
  (`tests/test_source_sponge.cpp`).
- If buoyancy acts with the wrong sign, check the sign of β (salt: β < 0 in
  this convention) and the direction of $\mathbf{g}$.
