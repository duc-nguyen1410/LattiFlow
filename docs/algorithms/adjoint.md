# Discrete adjoint

Source: `detail/adjoint/adjoint_cell.hpp`, `adjoint_step.hpp`, `adjoint_solver.hpp`, `unsteady_adjoint.hpp`, `shape_adjoint.hpp`

[← index](README.md) · theory: [adjoint guide](../adjoint-guide.md) · use: [guide §12](../adjoint-guide.md#12-how-to-use-it-in-lattiflow)

```{image} ../user-guide/adjoint_map.png
:alt: The loop of an optimization: design, steady flow, gradient from one adjoint solve, better design, with the call of each step, and the quantities that can be changed
:width: 100%
:target: ../_images/adjoint_map.png
```

*One turn of an optimization and the call of each step. This page describes what runs inside the adjoint
solve. Click the picture to enlarge it.*

## Idea

```{image} ../pictures/adjoint_order.png
:alt: Two rows: a time step runs stream and then collide; its adjoint step runs the transpose of collide and then the transpose of stream, from right to left
:width: 100%
:target: ../_images/adjoint_order.png
```

*The adjoint step runs the parts of a time step backward, each one transposed. On the way it gives the gradients of
the goal J, for every cell at once. Click the picture to enlarge it.*

One time step of the uniform solver maps the post-collision state $f^*$ to the
next one,

$$
f^*_{n+1} = \Phi(f^*_n, \alpha, p) = C\big(P(f^*_n, p), \alpha\big),
$$

with $P$ the pull streaming plus boundaries (bounce-back walls and velocity
inlets, anti-bounce-back pressure outlets; $p$ their prescribed values) and $C$
the collision with Guo forcing and a Brinkman drag $-\alpha\rho\mathbf u$ per
cell. The **discrete adjoint** is the exact transpose of this map, written by
hand kernel by kernel: an adjoint step is $P^{\mathsf T}$ after $C^{\mathsf T}$,

$$
\nu = C_f^{\mathsf T}\lambda + g_{\text{pre}}, \qquad
\lambda \leftarrow P_f^{\mathsf T}\nu + g_{\text{post}},
$$

where $g_{\text{pre}} = \partial J/\partial f$ (pre-collision) and
$g_{\text{post}} = \partial J/\partial f^*$ come from the objective. At a
steady state $f^* = \Phi(f^*)$ the adjoint is steady too, and

$$
\frac{dJ}{d\alpha} = \frac{\partial J}{\partial\alpha} + C_\alpha^{\mathsf T}\lambda,
\qquad
\frac{dJ}{dp} = \frac{\partial J}{\partial p} + P_p^{\mathsf T}\nu .
$$

No forward history is stored: the adjoint iterates around the one converged
state (the "stored-state-free" fixed point of the guide §6).

## The Brinkman collision — `adjoint_cell.hpp`

Per fluid cell, from the pre-collision $f_i$, the body force $\mathbf F_b$ and
$\alpha \ge 0$ (`brinkman_moments`):

$$
\rho = \textstyle\sum_i f_i,\quad
\mathbf v = (\mathbf j + \mathbf F_b/2)/\rho,\quad
s = \frac{1}{1+\alpha/2},\quad
\mathbf u = s\,\mathbf v,\quad
\mathbf F = \mathbf F_b - \alpha\rho\mathbf u .
$$

This is Guo & Zhao's (2002) implicit drag with porosity 1 and $\nu/K = \alpha$,
so `set_brinkman(alpha)` and a porous zone with $\varepsilon = 1$,
$K = \nu/\alpha$ and no Forchheimer term give the same flow (tested to
round-off), and $\alpha = 0$ is the ordinary step. Then `brinkman_collide` is
BGK (`collide()` of [collision.md](collision.md)) or TRT (`relax()`), with
$e_i = f^{\text{eq}}_i(\rho,\mathbf u)$ and $F_i$ = `guo_force(u, F)`.

The transpose `brinkman_collide_adjoint` splits the adjoint $\mu$ of the
output into its even and odd parts $\mu^\pm_i = (\mu_i \pm \mu_{\bar\imath})/2$:

| adjoint of | value |
|---|---|
| $f_i$ (explicit) | $\mu_i - \omega^+\mu^+_i - \omega^-\mu^-_i$ |
| $e_i$ | $\omega^+\mu^+_i + \omega^-\mu^-_i$ |
| $F_i$ | $(1-\omega^+/2)\mu^+_i + (1-\omega^-/2)\mu^-_i$ |

(BGK: $\omega^- = \omega^+$.) $\bar e_i$ and $\bar F_i$ go back to
$\bar\rho, \bar{\mathbf u}, \bar{\mathbf F}$ through the polynomials of
$f^{\text{eq}}$ and $F_i$, then `moments_adjoint` goes back through
$\mathbf F = \mathbf F_b - \alpha\rho\mathbf u$, $\mathbf u = s\mathbf v$ and
$\mathbf v = (\mathbf j + \mathbf F_b/2)/\rho$, which gives the adjoint of each
$f_i$ ($\bar\rho + \mathbf c_i\cdot\bar{\mathbf j}$) and of $\alpha$:

$$
\bar\alpha = -\rho\,\mathbf u\cdot\bar{\mathbf F} - \tfrac12 s^2\,\bar{\mathbf u}\cdot\mathbf v .
$$

`Dual` is a forward-mode number (value, derivative). The forward kernels are
templates on the number type, so running them with `Dual` gives the exact
tangent $J v$ (`tangent_step`), against which the transposes are tested.

## The adjoint streaming — `AdjointStream` (`adjoint_step.hpp`)

Pull streaming reads $f^*_k(\mathbf y)$ at the fluid cell
$\mathbf y + \mathbf c_k$, or, if that is a boundary cell, at $\mathbf y$ itself
as the bounced population $i = \bar k$. Its transpose therefore gathers too, so
no atomics are needed for the populations:

| neighbour $\mathbf y + \mathbf c_k$ | forward | adjoint $\lambda_k(\mathbf y)$ |
|---|---|---|
| fluid | $f_k(\mathbf y + \mathbf c_k) = f^*_k(\mathbf y)$ | $\nu_k(\mathbf y + \mathbf c_k)$ |
| wall / velocity (`bounce_back`) | $f_i = f^*_k + 6w_i\rho_w\,\mathbf c_i\cdot\mathbf u_w$ | $\nu_i(\mathbf y)$ |
| pressure (`anti_bounce_back`) | $f_i = -f^*_k + 2w_i\rho_w(1 + 4.5(\mathbf c_i\cdot\mathbf v)^2 - 1.5 v^2)$ | $-\nu_i(\mathbf y)$ + velocity terms |
| moving wall, balanced links (`local_rho`) | as wall, with $\rho_w = \rho^*(\mathbf y) = \sum_j f^*_j(\mathbf y)$ | $\nu_i(\mathbf y)$, plus $\sum_i \nu_i\,6w_i\,\mathbf c_i\cdot\mathbf u_w$ on every $\lambda_j(\mathbf y)$ |

Anti-bounce-back uses the cell's own velocity $\mathbf v = \mathbf j^*/\rho^*$
of $f^*$, so it adds $\bar\rho^* + \mathbf c_k\cdot\bar{\mathbf j}^*$ to every
$\lambda_k(\mathbf y)$ with
$\bar{\mathbf v} = \sum_i \nu_i\,2w_i\rho_w(9(\mathbf c_i\cdot\mathbf v)\mathbf c_i - 3\mathbf v)$,
$\bar{\mathbf j}^* = \bar{\mathbf v}/\rho^*$, $\bar\rho^* = -\bar{\mathbf v}\cdot\mathbf v/\rho^*$.
The derivatives with respect to the boundary values (wall or inlet velocity
and density, outlet density) are summed per boundary id with atomics into a
(256, 4) array: $(u_x, u_y, u_z, \rho)$.

## Objectives — `objective_cell`, `ObjectiveSum`, `ObjectiveSeed`

$J$ is a sum over fluid cells at the pre-collision state (so $\rho$ and
$\mathbf u$ are those of the collision), plus a force term:

$$
J = \sum_{\mathbf x}\Big[a\rho + \mathbf b\cdot\rho\mathbf u + \tfrac c2|\mathbf u - \mathbf u_t|^2
 + d\Big(\frac{\sigma:\sigma}{2\rho\nu} + \alpha\rho|\mathbf u|^2\Big)\Big]
 + \mathbf e\cdot\mathbf F_{\text{wall}} ,
$$

$\sigma = -(1-\omega/2)\,\Pi^{\text{neq}}$ with
$\Pi^{\text{neq}} = \sum_i \mathbf c_i\mathbf c_i f_i - \rho\mathbf I/3 - \rho\mathbf u\mathbf u + (\mathbf F\mathbf u + \mathbf u\mathbf F)/2$
the viscous stress (Guo's forcing correction included). The $d$ term is the
dissipation rate, viscous plus Brinkman. $\mathbf F_{\text{wall}}$ is the
momentum-exchange force of `boundary_force()` ([momentum_exchange.md](momentum_exchange.md))
on one wall id, a function of $f^*$ only: its seed is $2\mathbf e\cdot\mathbf c_k$
on $f^*_k$ for every link into the wall. The Python builders
(`lattiflow.adjoint`: `flow_rate`, `mean_pressure`, `pressure_drop`,
`dissipation`, `force`, `velocity_target`) fill in $a, \mathbf b, c, \mathbf u_t, d, \mathbf e$.

## The steady adjoint — `AdjointEngine::adjoint`

1. `pull`: $f = P(f^*)$ once (`BrinkmanStep` in mode `Pull`).
2. `ObjectiveSeed`: $g_{\text{pre}}$, $g_{\text{post}}$, $\partial J/\partial\alpha$, $\partial J/\partial p$ (force term).
3. Repeat `AdjointCollide` then `AdjointStream` from $\lambda = 0$ until
   $\max|\lambda_{n+1} - \lambda_n| \le \text{tol}\cdot\max|\lambda|$ (checked every `check_every` steps).
4. One more step with the $\alpha$ and boundary gradients switched on.

**Mass mode.** Without a pressure boundary the mass is conserved,
$\mathbf 1^{\mathsf T}\Phi_f = \mathbf 1^{\mathsf T}$, so the transposed step has
the eigenvalue 1 with eigenvector $\mathbf 1$ (all fluid populations): the
fixed point exists only up to a multiple of $\mathbf 1$, and the iteration
drifts along it. At every check the mean of $\lambda$ over the fluid
populations is removed (and the residual measured without the drift). This does
not change $dJ/d\alpha$, because the Brinkman drag conserves mass
($\Phi_\alpha^{\mathsf T}\mathbf 1 = 0$): the gradient is that at fixed total
mass. Derivatives with respect to boundary values that change the mass
(normal inflow without an outlet pressure) are then not meaningful;
`AdjointResult::mass_mode` says when this applies.

## Scalars and buoyancy — `scalar_adjoint.hpp`, `scalar_adjoint_solver.hpp`

With scalars (D2Q5 / D3Q7 populations $h_s$, [scalar.md](scalar.md)) the state
is $(f^*, h^*_s)$ and the step of a fluid cell, as `StreamCollide` fuses it, is

$$
\begin{aligned}
f &= P(f^*), \quad h_s = P_s(h^*_s), \qquad
C_s = \textstyle\sum_k h^*_{s,k}(\mathbf x), \\
\mathbf F_b &= \mathbf f_b + \textstyle\sum_{s<n_b} \mathbf b_s C_s, \qquad \mathbf b_s = -\mathbf g\beta_s, \\
f^{*\prime} &= C(f, \mathbf F_b, \alpha), \qquad \mathbf j = \rho\mathbf u, \\
h^{*\prime}_{s,k} &= h_{s,k} - \omega_s(\mathbf x)\big(h_{s,k} - w_k c_s(1 + \mathbf c_k\cdot\mathbf j/c_s^2)\big),
\quad c_s = \textstyle\sum_k h_{s,k},
\quad \omega_s = \frac{1}{D_s(\mathbf x)/c_s^2 + 1/2}.
\end{aligned}
$$

$C_s$ is the value the buoyancy force uses: the solver stores the previous
step's $\sum_k h_{s,k}$, which equals $\sum_k h^*_{s,k}$ of the state because
the scalar collision conserves $\sum_k h$ (they differ by round-off, checked
below). $\mathbf j$ is the mass flux of the Brinkman cell (half force and drag
included), $\mathbf u = s\mathbf v$ of `brinkman_moments`. $D_s(\mathbf x)$ is
the **per-cell diffusivity**, the second design field
(`set_diffusivity_field`), uniform $=$ `add_scalar()`'s value by default.
Scalar boundaries (pull, half-way, at a fluid cell whose upstream neighbour
$\mathbf x - \mathbf c_i$ is a boundary): zero flux $h_i = h^*_{\bar i}$,
value $h_i = -h^*_{\bar i} + 2w_iC_w$, outflow $h_i = h^*_i$ (own cell).

The transpose, per cell, from the adjoints $\mu$ of $f^{*\prime}$ and $\eta_s$ of
$h^{*\prime}_s$ (`CoupledAdjointCollide`):

* scalar collision (`scalar_collide_adjoint`): with $e_k = \omega_s\eta_k$,
  $\bar c = \sum_k e_k w_k(1 + \mathbf c_k\cdot\mathbf j/c_s^2)$,
  $\bar h_i = (1-\omega_s)\eta_i + \bar c$,
  $\bar{\mathbf j} \mathrel{+}= \sum_k e_k w_k c\,\mathbf c_k/c_s^2$,
  $\bar\omega_s = -\sum_k \eta_k(h_k - h^{\text{eq}}_k)$ and
  $\partial J/\partial D_s = \bar\omega_s\,(-\omega_s^2/c_s^2)$;
* $\mathbf j = \rho\mathbf u$ (`mass_flux_adjoint`): $\bar\rho = \bar{\mathbf j}\cdot\mathbf u$,
  $\bar{\mathbf u} = \rho\bar{\mathbf j}$, through `moments_adjoint` into $\bar f$,
  $\bar\alpha$ and $\bar{\mathbf F}_b$;
* flow collision: `brinkman_collide_adjoint`, now also returning $\bar{\mathbf F}_b$
  (the optional `Fbb` output: $\mathbf F_b$ enters $\mathbf F$ directly and
  $\mathbf v$ as $\mathbf F_b/2\rho$);
* buoyancy: $\bar C_s = \mathbf b_s\cdot\bar{\mathbf F}_b$, added to every
  $\lambda_{s,k}(\mathbf x)$ of the same cell (it is a function of $h^*$, not of $h$).

Then `AdjointStream` ($P^{\mathsf T}$, unchanged) and `ScalarAdjointStream`
($P_s^{\mathsf T}$): $\lambda_{s,k}(\mathbf x) = \nu_{s,k}(\mathbf x + \mathbf c_k)$ for a
fluid neighbour; at a boundary neighbour, with $i = \bar k$: zero flux
$\lambda_k \mathrel{+}= \nu_i$, value $\lambda_k \mathrel{-}= \nu_i$ and
$\partial J/\partial C_w \mathrel{+}= 2w_i\nu_i$, outflow $\lambda_i \mathrel{+}= \nu_i$;
then $+\bar C_s + g_{\text{post},s}$.

**Objectives** (`CoupledObjectiveSum` / `CoupledObjectiveSeed`). The flow
per-cell terms are evaluated with the buoyant $\mathbf F_b(\mathbf x)$, so they
seed $h^*$ through $C_s$; the force term is `ObjectiveSum`'s. Scalar terms:

$$
J_s = \sum_s\sum_{\mathbf x}\big[w_s c_s + \mathbf q_s\cdot\mathbf F_s\big]
 + \kappa\, Q, \qquad
\mathbf F_s = (1 - \tfrac{\omega_s}{2})\textstyle\sum_k \mathbf c_k h_{s,k} + \tfrac{\omega_s}{2} c_s\mathbf j,
\qquad Q = \sum_{\text{links into id}} (h_{\text{in}} - h^*_{\text{out}}),
$$

with $c_s$ the pre-collision value (what `scalar()` reports), $\mathbf F_s$ the
scalar flux of the cell (mean of the pre- and post-collision first moments:
advective plus diffusive) and $Q$ the net amount of scalar entering the fluid
from boundary `scalar_flux_id` per step (the heat rate of a heated wall).
Python builders: `mean_scalar`, `scalar_at`, `scalar_flux`, `boundary_flux`,
`nusselt` ($Q L/(A D\Delta T)$).

**Steady adjoint and conserved modes.** `ScalarAdjointEngine::adjoint` runs
the same fixed point as the flow-only engine on $(\lambda, \eta_s)$. The
total of scalar $s$ is conserved when no boundary in the geometry holds it at
a value or lets it out; then $(\mathbf 0, \mathbf 1_{h_s})$ is a left
eigenvector of the step with eigenvalue 1 (the scalar collision conserves
$\sum h$ whatever $f$, $\alpha$ or $D_s$), and its mean is projected out like
the flow's mass mode. $dJ/dD_s$ is unaffected ($\partial\Phi/\partial D_s$
conserves $\sum h$).

**Period-2 mode.** In a closed cavity with a porous design region (the heat
sink of the guide, section 14) the step has an eigenvalue close to $-1$: the
iterates alternate, the alternation decays by about $10^{-5}$ per step, and
the one-step change stalled near $5\times10^{-5}$ after $2\times10^5$ steps
while $dJ/d\alpha$ flipped by $1.5\times10^{-3}$ (relative) between
consecutive steps. At each check the engine therefore takes one more step and
continues from the mean $\bar\lambda = (\lambda_n + \lambda_{n+1})/2$; its
residual $\Phi^{\mathsf T}(\bar\lambda) - \bar\lambda = (\lambda_{n+2} - \lambda_n)/2$
is the two-step change, which is what `residual` reports. The same case then
converges to $10^{-13}$ in 43 900 steps (heat sink at 10 cells per unit,
$\mathrm{Gr}=640$, uniform $x = 0.5$; the gradient error is then about
$10^3\times$ the tolerance). The flow-only engine keeps the
one-step check.

**Run.** Once `set_brinkman` or `set_diffusivity_field` is called on a solver
with scalars, `run()` uses `CoupledStep` (the forward of this section); with
$\alpha = 0$ and uniform $D$ it equals `StreamCollide` to round-off.

## The unsteady adjoint — `UnsteadyAdjoint` (`unsteady_adjoint.hpp`)

Theory and checks: [guide §13](../adjoint-guide.md#13-unsteady-adjoint-and-checkpointing).
From the current state $f^*_0$, $N$ steps of `BrinkmanStep` in double and
$J = s\sum_{n=n_0}^N j(f^*_n) + j_T(f^*_N) + \langle w_T, f^*_N\rangle$.

1. Copy $f^*_0$ into slot 0. Walk the binomial schedule (`revolve_split`): a
   stack of segments $(a, b, \text{slot})$; a segment of more than one state
   runs $j$ steps from its slot into the next slot and splits; with no free
   slot it runs from its slot to every state.
2. Visit state $n$ (in the order $N, \dots, 0$): `BrinkmanStep` in mode `Pull`
   gives $P(f^*_n)$; `ObjectiveSum` adds $j_n$ to $J$; `ObjectiveSeed` gives
   $g_{\text{pre}}, g_{\text{post}}$, $\partial j_n/\partial\alpha$ and the force
   term's $\partial j_n/\partial p$ (with the objective pre-scaled by $s$;
   a final objective is seeded into second buffers and added; $w_T$ is added
   to $g_{\text{post}}$); then `AdjointCollide` ($\nu$, $C_\alpha^{\mathsf T}\lambda_{n+1}$
   added to the $\alpha$ gradient) and `AdjointStream` ($\lambda_n$, boundary
   gradient) with the forward state of step $n$.
3. Return $J$, $dJ/d\alpha$, $dJ/dp$ and $\lambda_0 = dJ/df^*_0$.

`gradient = false` runs forward once and only sums $J$. The force term on a
moving wall with balanced links takes its density from $f^*$ (as
`ObjectiveSum`), which matters away from a steady state, where
$\sum_i P(f^*)_i \ne \sum_i f^*_i$ locally.

`tangent()` (`Solver::tangent_steps`) packs the state with the perturbation
(zero on boundary cells) as `Dual` numbers and runs `BrinkmanStep` $N$ times:
the exact $N$-step tangent, against which the unsteady adjoint is tested.

## Shape sensitivities — `ShapeEngine` (`shape_adjoint.hpp`)

A body whose shape is a design variable is given explicitly, so that the step
is a smooth function of it: IBM markers $\mathbf X_m$ with weights $w_m$
(`set_shape_markers`) and/or interpolated bounce-back links (cell, $k$, $q_l$)
into static walls (`set_shape_links`). Then `run()` uses the shape step
(`ShapeEngine::step`, templated on the number type):

1. `shape_pull`: streaming and boundaries, with Bouzidi's rule on the links
   (`interpolated_bb` of `boundary.hpp`, $q$ of number type $R$);
2. IBM at the *box cells* (the union of the marker stencils, fluid cells
   only): $\rho$, $\mathbf u_0 = (\mathbf j + \mathbf F_b/2)/\rho$; $K = 4$
   iterations of `shape_ibm_interpolate`
   ($\mathbf u_m^k = \sum_x \delta_m(\mathbf u_0 + \mathbf g^k/2\rho)$,
   $\Delta\mathbf F_m^k = 2\rho_m(\mathbf U - \mathbf u_m^k)$,
   $\rho_m = \sum_x \delta_m\rho$) and `shape_ibm_spread`
   ($\mathbf g^{k+1} = \mathbf g^k + \sum_m w_m\Delta\mathbf F^k_m\delta_m$, a
   gather over a CSR list, so deterministic and `Dual`-safe) — the formulas of
   `ibm.hpp`;
3. `shape_collide`: `brinkman_collide` with $\mathbf F_b + \mathbf g^K$.

$\delta_m(\mathbf x) = \prod_a\phi(X_{m,a} - x_a)$ with Peskin's 4-point
$\phi$, which is $C^1$ ($\phi''$ jumps at $|r| = 0, 1$; $\phi = \phi' = 0$ at
$|r| = 2$), so the step is $C^1$ in $\mathbf X$; `shape_dphi` is its exact
derivative. With no markers, pull and collision are fused (one kernel).

The adjoint (`adjoint_one`) is the transpose kernel by kernel:
`AdjointCollide` (uniform force), then `ibm_reverse`: the box cells' collision
again with their cell force, plus $\bar{\mathbf g}^K = \sum_i \lambda_i\,
\partial C_i/\partial\mathbf F$ (three forward `Dual` collisions) and the
objective's $\partial J/\partial\mathbf F$; the $K$ iterations backwards
(`shape_adjoint_markers`: $\overline{\Delta\mathbf F}^k_m = \bar{\mathbf F}_m +
w_m\sum_x\delta_m\bar{\mathbf g}^{k+1}$, $\bar{\mathbf u}_m = -2\rho_m
\overline{\Delta\mathbf F}$, $\bar\rho_m$, $\bar w_m$ and $\bar{\mathbf X}_m$
through $\nabla\delta_m$; `shape_adjoint_cells`: $\bar{\mathbf u}_0$,
$\bar{\mathbf g}^k$, the $1/2\rho$ term); `shape_adjoint_moments` turns
$\bar\rho, \bar{\mathbf u}_0$ into the populations' adjoint. Then
`AdjointStream` (plain bounce-back on every wall) and `shape_adjoint_links`,
which replaces the plain bounce-back by Bouzidi's rule and gives $\bar q_l$:
$\partial f_i/\partial q = 2(f^*_k - f^*_k(\mathbf x - \mathbf c_k))$ for
$q < 1/2$, $(f^*_i - f^*_k)/(2q^2)$ for $q \ge 1/2$ (a kink at $q = 1/2$).
Objectives: everything of `ObjectiveSeed` plus the cell-force correction at
the box cells, the interpolated wall force on the links, and the marker force
$J_M = \mathbf e\cdot(-\sum_m w_m\mathbf F_m)$ (`shape_objective`,
`shape_adjoint(obj, e)`). The steady loop, the mass mode and the final
gradient step are those of `AdjointEngine::adjoint`.

## Checks — `tests/test_adjoint.cpp`, `python/tests/test_adjoint.py`

* dot-product tests $\langle Jv, w\rangle = \langle v, J^{\mathsf T}w\rangle$
  for the collision, the streaming and the whole step, separately for the
  populations, $\alpha$ and the boundary values;
* the Brinkman step against the ordinary step ($\alpha = 0$), against a porous
  zone, and Darcy flow $u = F/(\rho\alpha)$;
* one adjoint step against an independent NumPy reference
  ([../adjoint/adjoint_step_check.py](../adjoint/adjoint_step_check.py));
* steady gradients against central finite differences of steady states;
* unsteady (`tests/test_unsteady_adjoint.cpp`, `python/tests/test_unsteady_adjoint.py`):
  $N$-step dot-product tests of `tangent_steps` against `unsteady_adjoint`
  (CPU and GPU), checkpointed against stored gradients, the number of forward
  steps against the binomial optimum, gradients of time averages against
  finite differences, the ECS optimal perturbation against a dense SVD;
* shape (`tests/test_shape_adjoint.cpp`, `python/tests/test_shape.py`,
  [../adjoint/shape_fd_check.py](../adjoint/shape_fd_check.py)): dot-product
  tests of the shape step for populations, marker positions, marker weights
  and link fractions (D2Q9/D3Q19, BGK/TRT, CPU/GPU), shape gradients against
  4th-order central differences.

With scalars (`tests/test_scalar_adjoint.cpp`, `python/tests/test_scalar_adjoint.py`,
[../adjoint/scalar_gradient_check.py](../adjoint/scalar_gradient_check.py)):
the coupled step against `StreamCollide` ($\alpha = 0$, with buoyancy) and a
uniform $D$ field against `add_scalar()`; dot-product tests for populations,
$h$, $\alpha$, $D$, boundary values and scalar boundary values; steady
gradients of Nusselt number, mean temperature, heat flux, point temperatures
and a mixed objective against central differences.

Results: see [guide §12](../adjoint-guide.md#12-how-to-use-it-in-lattiflow),
[§14](../adjoint-guide.md#14-scalars-buoyancy-and-heat-transfer-optimization)
and [§15](../adjoint-guide.md#15-shape-sensitivities).

## Limits

Uniform `Solver` on one device. Not with MPI, the refined solver, a
phase field, IBM bodies of `add_geometry` (use `set_shape_markers`), porous
zones (use the Brinkman field), interpolated walls of `add_geometry` (use
`set_shape_links`), the Smagorinsky model, MRT, HRR or convective `Outflow`
boundaries: these throw `std::logic_error`. The shape step is steady-only
(no `unsteady_adjoint`), without scalars, with markers that do not move during
a run (a prescribed uniform velocity $\mathbf U$, not differentiated), and
cannot be combined with `set_brinkman`. Links are topology-fixed: a cell that
changes between fluid and solid is not differentiable; re-raster between
optimization steps.
The Brinkman field is in lattice units; $\alpha = 2$ exactly makes the
reported velocity $(\mathbf j^* - \mathbf F_b/2)/(\rho(1-\alpha/2))$ undefined
(the step itself is fine).
Scalars: no scalar flux (Neumann value) boundary; the per-cell diffusivity
is a per-cell relaxation rate, with no special treatment of a jump in $D$
between cells (the adjoint is exact for the step as written; the step's
accuracy at such interfaces was not measured).
