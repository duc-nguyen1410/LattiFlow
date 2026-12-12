# Collision — `include/lattiflow/detail/collision.hpp`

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

## TRT, MRT and LES: `CollisionModel<Real>` (regular `Solver` only)

Chosen with `Config::collision` (`BGK`, `TRT`, `MRT`), `Config::trt_lambda`
(Λ, default 3/16) and `Config::smagorinsky` ($C_s$, default 0 = off). With the
defaults the kernel never touches `CollisionModel`: `flow_cell()` gets the
empty tag `BgkOnly` and runs `collide()` above, so results are bit-identical
to the plain BGK solver. Physics and references: [methods §4.1](../methods.md#41-trt-mrt-and-the-smagorinsky-les-model).
User guide with worked examples and measurements: [collision-guide.md](../collision-guide.md).

| Step | Formula | Function |
|---|---|---|
| shear rate | $\omega_+ = 1/\tau$, or the LES value below | `CollisionModel::collide()` |
| odd rate | $\dfrac{1}{\omega_-} = \dfrac{\Lambda}{1/\omega_+ - 1/2} + \dfrac12$ | `omega_minus()` |
| TRT | $f_i^* = f_i - \omega_+(f_i^+ - f_i^{eq+}) - \omega_-(f_i^- - f_i^{eq-}) + (1-\tfrac{\omega_+}{2})F_i^+ + (1-\tfrac{\omega_-}{2})F_i^-$, with $g_i^\pm = (g_i \pm g_{\bar i})/2$ | `CollisionModel::collide()` |
| MRT | $f^* = f - M^{-1}\left[S\,M(f - f^{eq}) - (I - S/2)\,M F\right]$, computed as TRT + $\sum_{k \in \text{fixed}} \mathbf m_k\,(s_k - \omega_+)\,\mathbf m_k\cdot(f - f^{eq} + F/2)/\lVert \mathbf m_k\rVert^2$ subtracted | `CollisionModel::collide()`, `MrtBasis<S>` |
| LES | $\Pi_{\alpha\beta} = \sum_i c_{i\alpha}c_{i\beta}(f_i - f_i^{eq} + F_i/2)$, $\tau = \tfrac12\left(\tau_0 + \sqrt{\tau_0^2 + 18\sqrt2\,C_s^2\lVert\Pi\rVert/\rho}\right)$ | `smagorinsky_omega()` |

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

`collide()` computes $f^{eq}$, the Guo term and the (LES) rate, then calls
`relax<S>(f, eq, F, wp, store)`, which does the relaxation for *any* given
equilibrium and forcing term. The two-phase hydrodynamics
([phase_field.md](phase_field.md)) call `relax()` with their own
$g^{eq}$ and $F_i$.

## Debugging tips

- TRT with $\Lambda = (\tau - 1/2)^2$ gives $\omega_- = \omega_+$, i.e. BGK
  (to round-off): a quick check of the even/odd split (`test_collision`).
- A Poiseuille channel with bounce-back walls must be exact to round-off with
  TRT or MRT at Λ = 3/16, for every τ; with BGK the error grows with τ.

- NaN after a few hundred steps: τ too close to ½ or velocity too high
  (check $\max|\mathbf{u}| < 0.1$–0.15).
- For a decaying Taylor–Green vortex the kinetic energy must decay as
  $e^{-2\nu k^2 t}$ (test `test_taylor_green`); a wrong ν means a wrong ω.
