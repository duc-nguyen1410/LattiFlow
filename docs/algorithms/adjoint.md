# Discrete adjoint — `detail/adjoint_cell.hpp`, `adjoint_step.hpp`, `adjoint_solver.hpp`, `unsteady_adjoint.hpp`

[← index](README.md) · theory: [adjoint guide](../adjoint-guide.md) · use: [guide §12](../adjoint-guide.md#12-how-to-use-it-in-lattiflow)

## Idea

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
  finite differences, the ECS optimal perturbation against a dense SVD.

Results: see [guide §12](../adjoint-guide.md#12-how-to-use-it-in-lattiflow).

## Limits

Uniform `Solver` on one device. Not with MPI, the refined solver, scalars, a
phase field, IBM bodies, porous zones (use the Brinkman field), interpolated
(curved) walls, the Smagorinsky model, MRT, HRR or convective `Outflow`
boundaries: these throw `std::logic_error`.
The Brinkman field is in lattice units; $\alpha = 2$ exactly makes the
reported velocity $(\mathbf j^* - \mathbf F_b/2)/(\rho(1-\alpha/2))$ undefined
(the step itself is fine).
