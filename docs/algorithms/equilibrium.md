# Equilibrium

Source: `include/lattiflow/detail/cell/equilibrium.hpp`

[← index](README.md) · physics: [methods §1](../methods.md#1-the-lattice-boltzmann-method), [§9](../methods.md#9-porous-media-brinkmanforchheimer)

Tutorial: [lbm-guide.md §3](../lbm-guide.md#3-the-equilibrium-and-the-moments), the equilibrium as a truncated Hermite series, and a check against NumPy.
The porous form (1/ε on the quadratic terms) is derived in [scalar-porous-guide.md §5.2](../scalar-porous-guide.md#52-the-lattice-boltzmann-model-of-guo--zhao-2002).

```{image} ../pictures/cell_moments.png
:alt: Four steps at one cell: nine numbers, one for each direction; their two sums, density and velocity; the equilibrium for this density and velocity; and the collision, which moves every number towards its equilibrium
:width: 100%
:target: ../_images/cell_moments.png
```

*An example in 2D (D2Q9) without a force: ρ = 1, u = (0.1, 0). The area of a disc is its number.
In 3D a cell has 19 or 27 numbers. Click the picture to enlarge it.*

## Formula

The equilibrium is the state the collision relaxes towards. Second-order
Hermite form, with $c_s^2 = 1/3$:

$$
f_i^{eq}(\rho, \mathbf{u}) = w_i \rho \left[ 1 + \frac{\mathbf{c}_i\cdot\mathbf{u}}{c_s^2}
+ \frac{(\mathbf{c}_i\cdot\mathbf{u})^2}{2 c_s^4} - \frac{\mathbf{u}\cdot\mathbf{u}}{2 c_s^2} \right]
= w_i \rho \left[ 1 + 3\,\mathbf{c}_i\cdot\mathbf{u} + 4.5\,(\mathbf{c}_i\cdot\mathbf{u})^2 - 1.5\,u^2 \right].
$$

Its moments are exactly the ones Navier–Stokes needs:

$$
\sum_i f_i^{eq} = \rho, \qquad
\sum_i \mathbf{c}_i f_i^{eq} = \rho\mathbf{u}, \qquad
\sum_i \mathbf{c}_i\mathbf{c}_i f_i^{eq} = \rho c_s^2 \mathbf{I} + \rho\mathbf{u}\mathbf{u}.
$$

In a porous zone the quadratic terms are divided by the porosity
$\varepsilon$ (Guo & Zhao 2002).

## `feq<S, Real>(i, rho, ux, uy, uz, inv_eps = 1)`

| Argument | Meaning |
|---|---|
| `i` | direction index |
| `rho`, `ux, uy, uz` | density and velocity ($u_z = 0$ in 2D) |
| `inv_eps` | $1/\varepsilon$; 1 for clear fluid |
| returns | $f_i^{eq}$ |

Every constant is written `Real(3)`, `Real(4.5)`, ... so that in single
precision the GPU never issues a slow FP64 instruction.

Used by: `collide()` ([collision.md](collision.md)), the initial fields
`fill_uniform()` / `fill_from_fields()` ([fields.md](fields.md)), and the
refined solver's `rebuild()` ([refinement.md](refinement.md)).

## Worked example (D2Q9, ρ = 1, u = (0.1, 0))

| i | $\mathbf{c}_i$ | $w_i$ | $\mathbf{c}_i\cdot\mathbf{u}$ | $f_i^{eq}$ |
|---|---|---|---|---|
| 0 | (0,0) | 4/9 | 0 | 4/9·(1 − 0.015) = 0.437778 |
| 1 | (1,0) | 1/9 | 0.1 | 1/9·(1 + 0.3 + 0.045 − 0.015) = 0.147778 |
| 3 | (−1,0) | 1/9 | −0.1 | 1/9·(1 − 0.3 + 0.045 − 0.015) = 0.081111 |
| 2, 4 | (0,±1) | 1/9 | 0 | 1/9·0.985 = 0.109444 |
| 5, 8 | (1,±1) | 1/36 | 0.1 | 1/36·1.33 = 0.036944 |
| 6, 7 | (−1,±1) | 1/36 | −0.1 | 1/36·0.73 = 0.020278 |

Check: the sum is 1 and $\sum_i c_{ix} f_i^{eq} = 0.1$. This is a quick unit
test when you change the function.

## Debugging tips

- At rest ($\rho = 1$, $\mathbf{u} = 0$), $f_i^{eq} = w_i$ exactly.
- Some $f_i^{eq}$ can become negative only above
  $|\mathbf{u}| = 1/\sqrt3 \approx 0.58$, but a simulation usually blows up well
  before that ($|\mathbf{u}| \gtrsim 0.3$): reduce the velocity
  (Mach number) or refine the grid.
