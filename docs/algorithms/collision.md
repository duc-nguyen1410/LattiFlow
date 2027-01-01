# Collision

Source: `include/lattiflow/detail/cell/collision.hpp`

[← index](README.md) · physics: [methods §4](../methods.md#4-one-time-step-pull-streaming--bgk-collision), [§5](../methods.md#5-body-force-guo-forcing)

Tutorial: [lbm-guide.md §4–5](../lbm-guide.md#4-one-time-step-as-the-code-does-it), BGK, and where ν = c_s²(τ − ½) comes from.

## Formula

BGK (single relaxation time) with Guo forcing:

$$
f_i^* = f_i - \omega\left(f_i - f_i^{eq}(\rho, \mathbf{u})\right) + \left(1 - \frac{\omega}{2}\right) F_i,
\qquad \omega = \frac{1}{\tau}, \qquad \nu = \frac{\tau - 1/2}{3}.
$$

- $f_i$: populations after streaming and boundaries (pre-collision);
- $f_i^{eq}$: from [equilibrium.md](equilibrium.md), with the
  Guo velocity $\mathbf{u} = (\mathbf{j} + \mathbf{F}/2)/\rho$;
- $F_i$: Guo forcing term from [forcing.md](forcing.md);
- $f^*_i$: post-collision value, written to the second buffer. Streaming
  in the next step pulls it to the neighbour.

The collision conserves mass and momentum: $\sum_i f_i^* = \sum_i f_i$ and
$\sum_i \mathbf{c}_i f_i^* = \sum_i \mathbf{c}_i f_i + \mathbf{F}$.

## `collide<S, Real, Force>(i, fi, omega, rho, ux, uy, uz, fx, fy, fz, inv_eps = 1)`

| Argument | Meaning |
|---|---|
| `i`, `fi` | direction and its pre-collision population |
| `omega` | 1/τ |
| `rho`, `ux, uy, uz` | moments of this cell (from step 3) |
| `fx, fy, fz` | force at this cell |
| `inv_eps` | 1/ε in a porous zone, else 1 |
| `Force` | compile-time switch: `false` drops the force term (the fastest, fully periodic path) |
| returns | $f_i^*$ |

## Choosing τ

| τ | ν | Comment |
|---|---|---|
| 0.5 | 0 | limit; unstable |
| 0.51–0.55 | 0.003–0.017 | high Re on a coarse grid; BGK may become unstable |
| 0.6–0.8 | 0.033–0.1 | accurate walls and forces (recommended) |
| 1 | 1/6 | the equilibrium is reached in one step; walls shift slightly with BGK |
| above 1 | above 1/6 | few time steps; take TRT, and `forcing="first_order"` for a steady or slow flow under a force that differs from place to place ([methods §5.1](../methods.md#51-steady-flow-and-the-time-step-forcingfirst_order)) |

## TRT, MRT and LES: `CollisionModel<Real>` (both solvers)

Chosen with `Config::collision` (`BGK`, `TRT`, `MRT`), `Config::trt_lambda`
(Λ, default 3/16) and `Config::smagorinsky` ($C_s$, default 0 = off). With the
defaults the kernel never touches `CollisionModel`: `flow_cell()` gets the
empty tag `BgkOnly` and runs `collide()` above, so results are bit-identical
to the plain BGK solver. (`Config::forcing = FirstOrder` goes through
`CollisionModel` with BGK too: its member `second` is the factor of the
second-order part of $F_i$.) Physics and references: [methods §4.1](../methods.md#41-trt-mrt-hrr-and-the-smagorinsky-les-model).
User guide with worked examples and measurements: [collision-guide.md](../collision-guide.md).

```{image} ../pictures/collision_models.png
:alt: Five rows: the kind of flow, the collision model to use for it with its call, and what the model relaxes at which rate
:width: 100%
:target: ../_images/collision_models.png
```

*Which collision for which flow, and what each relaxes at which rate. Click the picture to enlarge it.*

| Step | Formula | Function |
|---|---|---|
| shear rate | $\omega_+ = 1/\tau$, or the LES value below | `CollisionModel::collide()` |
| odd rate | $\dfrac{1}{\omega_-} = \dfrac{\Lambda}{1/\omega_+ - 1/2} + \dfrac12$ | `omega_minus()` |
| TRT | $f_i^* = f_i - \omega_+(f_i^+ - f_i^{eq+}) - \omega_-(f_i^- - f_i^{eq-}) + (1-\tfrac{\omega_+}{2})F_i^+ + (1-\tfrac{\omega_-}{2})F_i^-$, with $g_i^\pm = (g_i \pm g_{\bar i})/2$ | `CollisionModel::collide()` |
| MRT | $f^* = f - M^{-1}\left[S\,M(f - f^{eq}) - (I - S/2)\,M F\right]$, computed as TRT + $\sum_{k \in \text{fixed}} \mathbf m_k\,(s_k - \omega_+)\,\mathbf m_k\cdot(f - f^{eq} + F/2)/\lVert \mathbf m_k\rVert^2$ subtracted | `CollisionModel::collide()`, `MrtBasis<S>` |
| LES | $\Pi_{\alpha\beta} = \sum_i c_{i\alpha}c_{i\beta}(f_i - f_i^{eq} + F_i/2)$, $\tau = \tfrac12\left(\tau_0 + \sqrt{\tau_0^2 + 18\sqrt2\,C_s^2\lVert\Pi\rVert/\rho}\right)$ | `smagorinsky_omega()`, `smagorinsky_rate()`, which also gives $\nu_t$ for an [eddy diffusivity](scalar.md#eddy-diffusivity--eddymodelreal-eddy_diffusivityhpp) |

`MrtBasis<S>` holds, per moment row $k$, the polynomial $m_k(\mathbf c_i)$,
its squared norm, and its relaxation class: conserved (ρ, **j**), shear
stress ($\omega_+$), odd ghost moments ($\omega_-$, as TRT) or other even
moments (fixed rate). A `static_assert` checks at compile time that the rows
are orthogonal with the stored norms. Only D2Q9 and D3Q19 have a basis; MRT on
D3Q27 is rejected when the solver is created. The moment equilibria are
$M f^{eq}$ of the same second-order $f^{eq}$ (no separate moment formulas).

Since TRT already relaxes every even moment at $\omega_+$ and every odd one
at $\omega_-$, MRT differs from TRT only on the fixed-rate even rows (D2Q9: e,
ε; D3Q19: e, ε, 3π_xx, π_ww), so the code runs TRT and subtracts the
projection of the difference on those rows. This is the same operator as the
full $M^{-1} S M$ product (the rates of the conserved rows drop out), with
2–4 moment sums instead of $Q^2$ products.

Momentum: all three give $\sum_i \mathbf c_i f_i^* = \mathbf j + \mathbf F$
(the momentum rate drops out), so `velocity()` and the outputs are unchanged.

`collide()` has two forms. TRT, BGK with an eddy viscosity and, on a GPU, MRT take two opposite
directions at a time (below). MRT on a CPU goes direction by direction (`collide_sums()`), because
there the pairs took 1.3 to 2 times as long (D3Q19, 8 cores): it computes $f_i^{eq}$, $F_i$ and the
(LES) rate, then calls `relax<S>(f, eq, F, wp, store)`, which does the relaxation for *any* given
equilibrium and forcing term. The two-phase hydrodynamics ([phase_field.md](phase_field.md)) call
`relax()` with their own $g^{eq}$ and $F_i$.

### Two opposite directions at a time: `collide_pairs()`

The equilibrium and the forcing term of $i$ and $\bar i$ are the same up to the sign of the odd
part, so each part is computed once for the pair. With $s = f_i + f_{\bar i}$ and
$d = f_i - f_{\bar i}$:

$$
\begin{aligned}
s^{eq} &= 2 w_i \rho \left(1 + \tfrac92 (\mathbf c_i \cdot \mathbf u)^2 - \tfrac32 \mathbf u^2\right), \\
d^{eq} &= 6 w_i \rho\, \mathbf c_i \cdot \mathbf u, \\
F^s &= 2 w_i \left(9\, (\mathbf c_i \cdot \mathbf u)(\mathbf c_i \cdot \mathbf F) - 3\, \mathbf u \cdot \mathbf F\right), \\
F^d &= 6 w_i\, \mathbf c_i \cdot \mathbf F, \\
E &= \tfrac12 \left[s - \omega_+ (s - s^{eq}) + \left(1 - \tfrac{\omega_+}{2}\right) F^s\right], \\
O &= \tfrac12 \left[d - \omega_- (d - d^{eq}) + \left(1 - \tfrac{\omega_-}{2}\right) F^d\right], \\
f_i^* &= E + O, \qquad f_{\bar i}^* = E - O.
\end{aligned}
$$

These are the sums of the table in another order, so the result is that of `collide_sums()` to
round-off (`tests/test_collision_pairs.cpp`). The two second-order parts are one product each,
because $s^{eq} - \tfrac12 F^s = w_i \left(A + 9\, (\mathbf c_i \cdot \mathbf u)(\mathbf c_i \cdot \mathbf a)\right)$ with
$A = 2\rho - 3\rho\, \mathbf u^2 + 3\, \mathbf u \cdot \mathbf F$ and $\mathbf a = \rho \mathbf u - \mathbf F$, and only
$c_{i\alpha} \in \{-1, 0, 1\}$ is left in the scalar products. The stress $\Pi$ of the eddy viscosity
needs only $s - s^{eq} + \tfrac12 F^s$, because the odd parts cancel in it. So do the moments
$\mathbf m_k \cdot (f - f^{eq} + F/2)$ of MRT: its fixed-rate rows are even, and their correction is
subtracted from $E$. With `forcing="first_order"` $F^s = 0$.

## HRR: `HrrModel<Real>` / `HrrCell<Real>` (`hrr.hpp`)

Chosen with `Config::collision = HRR` and `Config::hrr_sigma` (σ, default
0.995). Hybrid recursive regularized BGK (Jacob, Malaspinas & Sagaut 2018):
the non-equilibrium part is thrown away and rebuilt from a blend of the
projected stress and a finite-difference strain rate, with third-order
Hermite terms. User guide: [collision-guide.md §6](../collision-guide.md#6-hrr-hybrid-recursive-regularized-bgk).

| Step | Formula | Function |
|---|---|---|
| neighbour velocity | $\mathbf u = (\sum_i \mathbf c_i f^*_i - \mathbf F/2)/\sum_i f^*_i$ of the post-collision populations at time $t$ | `post_collision_velocity()` |
| strain | $\partial_b u_a$: central, or one-sided $(-3u_0 + 4u_1 - u_2)/2$ (first order if $u_2$ is not fluid) next to walls | `velocity_gradient()` |
| stress | $a^{(1)} = \sigma\,\Pi^{neq} - (1-\sigma)\,\rho c_s^2\tau(\nabla\mathbf u + \nabla\mathbf u^T)$, $\Pi^{neq} = \sum_i \mathbf c_i\mathbf c_i(f_i - f_i^{eq} + F_i/2)$ | `HrrCell::collide()` |
| recursion | $a^{(3)}_{abg} = u_a a^{(1)}_{bg} + u_b a^{(1)}_{ag} + u_g a^{(1)}_{ab}$ | `HrrCell::collide()` |
| collision | $f^*_i = f^{eq}_i + w_i\sum_k P_k [\rho\mathbf{uuu}]_k/N_k + (1-\omega)\,w_i\left[\tfrac{H^{(2)}_i : a^{(1)}}{2c_s^4} + \sum_k P_k [a^{(3)}]_k/N_k\right] + \tfrac12 F_i$ | `HrrCell::collide()` |

$P_k$ are the third-order Hermite polynomials the lattice supports
(`HrrBasis<S>`): D2Q9 $H_{xxy}, H_{xyy}$; D3Q19 $H_{xxy} \pm H_{yzz}$,
$H_{xzz} \pm H_{xyy}$, $H_{yyz} \pm H_{xxz}$ (no $H_{xyz}$); D3Q27 all seven
mixed ones. $N_k = \sum_i w_i P_k^2$ ($2c_s^6$, $6c_s^6$ for the D3Q19
differences, $c_s^6$ for $H_{xyz}$). A `static_assert` checks that they are
orthogonal to each other and to $1, c_a, c_a c_b$ with these norms, so the
third-order terms change neither mass, momentum nor stress. $f^{eq}$ is the
second-order equilibrium of `feq()` plus the third-order term.

Where the strain comes from. The time-step kernel is a single pull pass, so
the neighbours' velocities at $t+1$ do not exist yet. The kernel reads them at
time $t$ from the neighbours' post-collision populations, which it holds
anyway (`f_in`). No field is stored: the populations remain the whole state
(`run(a) + run(b)` equals `run(a + b)`, `set_populations()` and the ECS
Newton solver work unchanged). Cost: $Q$ extra loads per face neighbour
($2dQ$ per cell; mostly cache hits, since the same values are streamed by the
neighbouring cells) plus the arithmetic. The strain lags the cell by one time
step; it enters with weight $1 - \sigma$ only. The force at a neighbour is
`Forcing::at()` of the current step (the porous drag of a neighbour is not
included).

`HrrStreamCollide`, a copy of `StreamCollide` used only when the model is
`HrrModel` (so the kernels of the other operators are untouched), computes
the gradient and passes `HrrModel::at(g)`, an `HrrCell` holding σ and the
gradient, to `flow_cell()` as its model.

Not available: LES (`smagorinsky` must be 0), two-phase flow and the MPI
solver with more than one rank. `RefinedSolver` runs HRR on every level: halo
cells are rebuilt by `rebuild_hrr()` ([level_coupling.md](level_coupling.md));
for the velocity gradient next to an interface see
[refined_step.md](refined_step.md).

## Debugging tips

- HRR: `python docs/collision/check_hrr.py` compares one step with an
  independent NumPy implementation (round-off); σ = 1 with a zero velocity
  gradient is the projected recursive regularized BGK.

- TRT with $\Lambda = (\tau - 1/2)^2$ gives $\omega_- = \omega_+$, i.e. BGK
  (to round-off): a quick check of the even/odd split (`test_collision`).
- A Poiseuille channel with bounce-back walls must be exact to round-off with
  TRT or MRT at Λ = 3/16, for every τ ≥ 0.6 (below, Λ is bounded); with BGK the error grows with τ.

- NaN after a few hundred steps: τ too close to ½ or velocity too high
  (check $\max|\mathbf{u}| < 0.1$–0.15).
- For a decaying Taylor–Green vortex the kinetic energy must decay as
  $e^{-2\nu k^2 t}$ (test `test_taylor_green`); a wrong ν means a wrong ω.
