# Collision — `include/lattiflow/detail/collision.hpp`

[← index](README.md) · physics: [methods §4](../methods.md#4-one-time-step-pull-streaming--bgk-collision), [§5](../methods.md#5-body-force-guo-forcing)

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

## Debugging tips

- NaN after a few hundred steps: τ too close to ½ or velocity too high
  (check $\max|\mathbf{u}| < 0.1$–0.15).
- For a decaying Taylor–Green vortex the kinetic energy must decay as
  $e^{-2\nu k^2 t}$ (test `test_taylor_green`); a wrong ν means a wrong ω.
