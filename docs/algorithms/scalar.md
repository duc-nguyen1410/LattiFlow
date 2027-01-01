# Scalar transport

Source: `include/lattiflow/detail/cell/scalar.hpp`

[← index](README.md) · physics: [methods §7](../methods.md#7-scalar-transport), [§8](../methods.md#8-buoyancy-boussinesq)

User guide with derivations and runnable validations: [scalar-porous-guide.md](../scalar-porous-guide.md).
Source terms and sponge layers: [source-sponge-guide.md](../source-sponge-guide.md).

Up to four scalars $C_s$ (temperature, salinity, dye) obey the
advection–diffusion equation

$$
\partial_t C + \nabla\cdot(C\mathbf{u}) = \nabla\cdot(D\nabla C).
$$

Each scalar has its own populations $h_i$ on a small lattice
([lattice.md](lattice.md)): D2Q5 ($c_s^2 = 1/3$) or D3Q7 ($c_s^2 = 1/4$).

```{image} ../pictures/scalar_coupling.png
:alt: A cell of the flow with nine populations and a cell of a scalar with five. An arrow from the flow to the scalar: the mass flux of the flow carries the scalar. An arrow back: buoyancy pushes the flow. Below, the diffusivity from the relaxation time, seven populations in 3D, and up to four scalars
:width: 100%
:target: ../_images/scalar_coupling.png
```

*The populations of a scalar beside those of the flow, and the two links between them. Click the picture to enlarge it.*

## Formulas

| Quantity | Formula |
|---|---|
| value | $C = \sum_i h_i$ |
| equilibrium | $h_i^{eq} = w_i C\left(1 + \mathbf{c}_i\cdot\mathbf{j}/c_s^2\right)$, $\mathbf{j} = \rho\mathbf{u}$ |
| collision | $h_i^* = h_i - \omega_s (h_i - h_i^{eq})$ |
| diffusivity | $D = c_s^2(\tau_s - ½)$, $\omega_s = 1/\tau_s$ |

The equilibrium is linear in the flux: only the first two moments matter for
advection–diffusion ($\sum_i h_i^{eq} = C$, $\sum_i \mathbf{c}_i h_i^{eq} = C\mathbf{j}$).

With a reference value $C_0$ (`add_scalar(reference=)`) the flux carries only $C - C_0$:
$h_i^{eq} = w_i\left[C + (C - C_0)\,\mathbf{c}_i\cdot\mathbf{j}/c_s^2\right]$. The density changes a little
in time, so $\nabla\cdot\mathbf{j}$ is not exactly zero, and it would act on a large constant part of $C$.
Adding the same number to $C$ and $C_0$ does not change a run.

## Source terms — `ScalarSources<Real, CView>`

`set_scalar_source` and `set_sponge` add a source $Q$ to the equation,
$\partial_t C + \nabla\cdot(C\mathbf{u}) = \nabla\cdot(D\nabla C) + Q$, with

$$
Q_s = r_s + \mathbf{g}_s\cdot\mathbf{j} + q_s(\mathbf{x}) - \sigma(\mathbf{x})\,\big(C_s - C_{t,s}(\mathbf{x})\big) = a - \sigma C_s .
$$

$r_s$ is a constant, $\mathbf{g}_s$ a constant vector, $q_s$ a per-cell field,
$\sigma$ the sponge rate and $C_{t,s}$ the sponge target (a constant or a
per-cell field). $\mathbf{j} = \rho\mathbf{u}$ is the mass flux of the flow
step at the same cell and time step (the velocity includes the half force),
the same flux that advects the scalar: a background gradient
$-\mathbf{g}_s$ taken out of $C_s$ then acts exactly as the advection of the
full scalar would.

**Second order in time.** Adding $Q$ to the collision as it stands gives a
first-order scheme: the source would act on the value at the start of the
step. The standard remedy (the scalar counterpart of the Guo forcing,
[forcing.md](forcing.md)) redefines the populations as
$h_i \to h_i - \tfrac12 Q_i$, which turns the trapezoidal rule along the
characteristics into an explicit step. In terms of the stored populations:

| Quantity | Formula |
|---|---|
| value | $C = m + Q/2$, $m = \sum_i h_i$ after streaming |
| source populations | $Q_i = h_i^{eq}(Q, \mathbf{j}) = w_i Q\,(1 + \mathbf{c}_i\cdot\mathbf{j}/c_s^2)$ |
| collision | $h_i^* = h_i - \omega_s\,(h_i - h_i^{eq}(C, \mathbf{j})) + (1 - \omega_s/2)\,Q_i$ |
| stored sum | $\sum_i h_i^* = m + Q = C + Q/2$ |

The factor $(1 - \omega_s/2)$ removes the part of the source that the
relaxation of the shifted populations already supplies; without it the
effective diffusivity would act on the source as well. The first moment of
$Q_i$ ($Q\mathbf{j}$) cancels the part $\mathbf{u}\,Q$ of the known error term
$\partial_t(C\mathbf{u})$ in the diffusive flux of an equilibrium that is
linear in the velocity.

$Q$ depends on $C$ through the sponge, and $C$ on $Q/2$. The relation is
linear and is solved exactly in every cell (`solve`):

$$
C = \frac{m + a/2}{1 + \sigma/2},\qquad Q = a - \sigma C .
$$

With only the sponge acting, $C - C_t$ shrinks by $(1-\sigma/2)/(1+\sigma/2)$
per step (Crank–Nicolson): stable for every $\sigma \ge 0$, monotone for
$\sigma < 2$, and equal to $e^{-\sigma}$ up to a relative error
$\sigma^2/12$ in the rate.

A scalar with a source keeps its value $C$ per cell in `c_out` (as buoyant
scalars do), and the outputs read it from there: the sum of the stored
populations is $C + Q/2$, not $C$. Three places keep this consistent:

- `fill_scalar` stores $h_i^{eq}(C + Q/2, \mathbf{j})$, so the first step
  starts from the given $C$;
- `shift_scalar_source` ([fields.md](fields.md)) adds
  $h_i^{eq}((Q_{new} - Q_{old})/2, \mathbf{j})$ when the source changes, so
  $C$ does not jump and the order of `set_scalar` and `set_scalar_source`
  does not matter;
- `scalar_from_populations` ([fields.md](fields.md)) inverts
  $\sum_i h_i^* = C + Q/2$ after `set_populations`:
  $C = (m^* - a/2)/(1 - \sigma/2)$ (`value_post`; needs $\sigma < 2$).

| Member | Meaning |
|---|---|
| `on[s]` | scalar `s` has a source; if not, `update_source` calls `update` |
| `rate[s]`, `g[s][3]`, `q[s]` | $r_s$, $\mathbf{g}_s$, the view of $q_s$ (or empty) |
| `relax[s]`, `target[s]`, `tf[s]` | the sponge acts on `s`; $C_{t,s}$ as a constant or as a view |
| `sig` | $\sigma(\mathbf{x})$, shared with the flow ([forcing.md](forcing.md)) |
| `terms`, `solve`, `source`, `value_post` | $a$ and $\sigma$ at a cell; $C$, $Q$ from $m$; $Q$ for a given $C$; $C$ from $m^*$ |

## Reactions — `Reactions<Real>` (`detail/formula/formula.hpp`)

`set_reaction` adds a rate $R_s$ that depends on the values of the scalars and on the
position, $Q_s = a - \sigma C_s + R_s(C_0, C_1, \dots, \mathbf{x})$. How a cell evaluates
$R_s$ is in [formula.md](formula.md).

The value is again $C = m + Q/2$, so $C$ is on both sides, and $R$ is not linear. The
collision solves this with two evaluations of $R$. With $d = 1/(1 + \sigma/2)$:

| Step | Formula |
|---|---|
| 1 value without the reaction | $C^{(1)} = (m + a/2)\,d$ |
| 2 first rate, better value | $C^{(2)} = \big(m + (a + R(C^{(1)}))/2\big)\,d$ |
| 3 second rate, final value | $C = \big(m + (a + R(C^{(2)}))/2\big)\,d,\quad Q = a + R(C^{(2)}) - \sigma C$ |
| 4 collision | as in the table above, with this $C$ and $Q$ |

- **Accuracy.** The error of one step is of third order, so a run is of second order in
  time. A growth curve against its exact solution shows it:
  [halve the time step, a quarter of the error](../user-guide/own-terms.md#check-your-term).
- **Stability.** For a decay $R = -kC$ alone, one step multiplies the value by
  $1 - k + k^2/2$, which is $e^{-k}$ to second order. It stays below 1 for $k < 2$ per time
  step. A faster reaction needs a smaller time step.
- **Several scalars.** If a reaction reads another scalar, `reaction_rates()` does steps 1 to 3
  for all scalars of the cell together, so that each rate sees values of the same stage. What
  one scalar loses and the other gains is then equal to round-off. A scalar whose reaction reads
  no other one takes the shorter `reaction_rate()`.

Only runs with a reaction use the kernel with these steps (`React` in the code).

## Eddy diffusivity — `EddyModel<Real>` (`eddy_diffusivity.hpp`)

With the Smagorinsky model and `turbulent_prandtl` a scalar diffuses with $D + \nu_t/Pr_t$
([scalar guide §2.9](../scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model)).
`EddyModel` is a `CollisionModel` with one more number per scalar, `per_nu[s]` $= 1/(c_s^2 Pr_t)$, or 0 for a
scalar without an eddy diffusivity. In each cell of the flow step

| Step | Function | |
|---|---|---|
| 1 | `cell_collision(model, nu_t)` | the model of this cell; its `collide()` also gives $\nu_t = X / \big(6(\tau_0 + \sqrt{\tau_0^2 + X})\big)$, $X = 18\sqrt2\,C_s^2\lVert\Pi\rVert/\rho$ |
| 2 | `scalar_rate(model, s, omega[s], nu_t)` | $\omega_s / (1 + \omega_s\,\nu_t/(c_s^2 Pr_t))$, the rate `om` of `update` |
| 3 | `EddyScalars::keep()` | adds $\nu_t$ to the sum over the window, for the finite-volume scalars ([weno_scalar.md](weno_scalar.md#eddy-diffusivity)) |

The solver takes `EddyModel` only if a scalar asks for it. With every other model the three functions do
nothing, so these kernels and their results are the same as without this feature.

## Boundary rules (pull, wall half-way)

| Condition | Rule | Physical meaning |
|---|---|---|
| zero flux | $h_i = h^*_{\bar i}$ | bounce-back: insulated wall |
| value $C_w$ | $h_i = -h^*_{\bar i} + 2 w_i C_w$ | anti-bounce-back: fixed temperature / concentration |
| outflow | $h_i = h^*_i$ (own cell) | zero normal gradient (first order) |
| fixed flux $q$ | $h_i = h^*_{\bar i} + q$ | flux into the fluid |
| Robin $h$, $C_\infty$ | $h_i = \dfrac{(2w_i - h)\,h^*_{\bar i} + 2 w_i h C_\infty}{2 w_i + h}$ | flux $h(C_\infty - C_w)$ |

## Functions

### `scalar_feq<SS>(i, c, jx, jy, jz)`
$h_i^{eq}$ for value `c` and mass flux $\mathbf{j}$.

### `scalar_boundary<SS>(i, s, e, h_own)`
Incoming $h_i$ of scalar `s` at a fluid cell whose upstream neighbour is
boundary entry `e`; `h_own(k)` returns this cell's $h^*_k$. Implements the
table above.

### `ScalarSet<SS, Real, FView, CView>`
All scalars of the solver, as one struct copied into the flow kernel:

| Member | Meaning |
|---|---|
| `n` | number of scalars |
| `h_in[s]`, `h_out[s]` | input (read-only) and output population buffers |
| `c_out[s]` | per-cell value $C_s$ for buoyancy, or empty |
| `omega[s]` | $\omega_s$ |
| `src` | the `ScalarSources`. Only in `ScalarSet`; the members above and `update` are in its base `ScalarSetBase`, which is all that the kernels without sources receive |

`update(s, x, y, z, nx, ny, nz, flags, table, jx, jy, jz, om)` streams scalar `s`
into cell (x, y, z) (boundary rules where needed), sums $C$, stores it in
`c_out` if buoyancy needs it, and collides with the rate `om`: `omega[s]`, or the
one of the eddy diffusivity.

`update_source(...)`, same arguments, is what the kernels compiled with
`Sources = true` call ([time_step.md](time_step.md)): for a scalar with a
source (`src.on[s]`) it streams, solves for $C$ and $Q$, stores $C$ and
collides with the source term; for the other scalars it calls `update`. It is called from the flow kernel
right after the flow at the same cell ([time_step.md](time_step.md)), so the
flux $\rho\mathbf{u}$ is passed in registers and the cell ids are read once.

### `fill_scalar<S, SS, Exec>(h, h2, c_out, f, flags, table, forcing, nu, cvals, uniform, src, s)` (`fields.hpp`)
Initial state: $h_i = h_i^{eq}(C, \rho\mathbf{u})$ with $\rho\mathbf{u}$ taken
from the stored (post-collision) flow populations `f` by `cell_moments`
([fields.md](fields.md)): $\rho\mathbf{u} = \mathbf{j}^* - \mathbf{F}/2$ with the
whole force of the last step, the velocity that `velocity()` gives. $C$ comes
from the per-cell array `cvals`, or is the constant `uniform` if `cvals` is
empty. Fills both buffers and `c_out`. With a source on scalar `s` the
populations hold $C + Q/2$ (above).

### `cell_scalar<SS>(h, flags, table, s, x, y, z, stored)` and `compute_scalar<SS, Exec>(h, flags, table, out, s, stored)`
Output: $C = \sum_i h_i$ of one cell / per cell. Boundary cells report their
`scalar_value[s]`. `stored`: the per-cell value of a scalar with a source
(read instead of the sum), or an empty view. `probe_cells` ([fields.md](fields.md)) uses the same
`cell_scalar`.

## Debugging tips

- A uniform scalar must stay exactly uniform in any steady flow (this is why
  the flux is $\rho\mathbf{u}$, see [time_step.md](time_step.md)).
- `total_scalar(s)` is conserved in a closed box with zero-flux walls.
- Diffusion check: a sine mode decays as $C = 1 + A\,e^{-Dk^2t}\sin(kx)$;
  with a uniform flow U it also travels, $\sin(k(x - Ut))$. Between a hot
  and a cold wall the steady profile is linear. All three are in
  `tests/test_scalar.cpp`.
- Source checks (`tests/test_source_sponge.cpp`): a constant source in a
  periodic box gives $C = C_0 + r\,t$ to round-off in every cell; a uniform
  source between two walls at $C = 0$ the parabola $q\,y(H-y)/(2D)$; with
  only the sponge, $C - C_t$ shrinks by $(1-\sigma/2)/(1+\sigma/2)$ per step.
- If the value read back is off by half a step of the source, a kernel or an
  output summed the populations instead of using $C = m + Q/2$.
