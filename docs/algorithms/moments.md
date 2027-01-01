# Moments

Source: `include/lattiflow/detail/cell/moments.hpp`

[← index](README.md) · physics: [methods §1](../methods.md#1-the-lattice-boltzmann-method), [§5](../methods.md#5-body-force-guo-forcing)

Tutorial: [lbm-guide.md §3.3](../lbm-guide.md#33-moments-of-the-populations), the moments and the half force, derived.

```{image} ../pictures/cell_moments.png
:alt: Four steps at one cell: nine numbers, one for each direction; their two sums, density and velocity; the equilibrium for this density and velocity; and the collision, which moves every number towards its equilibrium
:width: 100%
:target: ../_images/cell_moments.png
```

*An example in 2D (D2Q9) without a force: ρ = 1, u = (0.1, 0). The area of a disc is its number.
In 3D a cell has 19 or 27 numbers. Click the picture to enlarge it.*

## Formulas

The fluid quantities are sums ("moments") of the populations:

$$
\rho = \sum_i f_i, \qquad \mathbf{j} = \sum_i \mathbf{c}_i f_i, \qquad
\mathbf{u} = \frac{\mathbf{j} + \mathbf{F}/2}{\rho}.
$$

The half force $\mathbf{F}/2$ belongs to Guo's forcing scheme: the force acts
over the whole time step, and adding half of it makes the velocity
second-order accurate (the force is applied "at mid-step"). Every velocity
LattiFlow reports includes it.

## `density_momentum<S>(f, rho, jx, jy, jz)`

Sums ρ and $\mathbf{j}$ over the Q populations in `f` (pre-collision, after
streaming and boundaries). In 2D, `jz` stays 0 and the z loop work is removed
at compile time.

## `velocity(rho, jx, jy, jz, fx, fy, fz, ux, uy, uz)`

$\mathbf{u} = (\mathbf{j} + \mathbf{F}/2)/\rho$. Pass $\mathbf{F} = 0$ when
there is no force. Porous cells do not use this function; they solve a
quadratic for $\mathbf{u}$ in `porous_flow()` ([forcing.md](forcing.md)).

## Where they are used

- `flow_cell()` step 3 ([time_step.md](time_step.md));
- `compute_moments()` for the outputs `density()` / `velocity()`
  ([fields.md](fields.md)) — there from the stored post-collision
  populations, whose momentum is $\mathbf{j} + \mathbf{F}$, so the half force
  is subtracted: $\rho\mathbf{u} = \mathbf{j}^* - \mathbf{F}/2$.

## Debugging tips

- ρ should stay close to 1 (within a few %). Large ρ deviations mean strong
  compressibility: the velocity is too high or a pressure boundary is wrong.
- If an output velocity looks off by $\mathbf{F}/(2\rho)$ or $\mathbf{F}/\rho$,
  check whether the populations are pre-collision ($+\mathbf{F}/2$) or
  post-collision ($-\mathbf{F}/2$). A body force against a wall must give
  $\mathbf{u} = 0$ exactly (`test_velocity_output.py`).
