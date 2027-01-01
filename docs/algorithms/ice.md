# Ice that melts and freezes

Source: `detail/uniform/solver_ice.hpp`, `detail/refined/refined_ice.hpp`

`add_ice()` keeps the heat of each cell and gets the temperature and the share of water from it. The flow sees
ice cells as walls at rest.

```{image} ../pictures/ice.png
:alt: Three panels. The temperature of a cell against its heat: it rises in the ice, stays at the melting point while the ice melts, and rises again in the water. A row of cells from ice to water with the share of water in each; the flow sees cells below one half as a wall. The melting point falls with the salt, freezing leaves the salt in the water and melting makes it fresher
:width: 100%
:target: ../_images/ice.png
```

*The idea: the heat of a cell (1), what the flow sees (2) and what salt changes (3). Click the picture to enlarge it.*

## The heat of a cell

$H$ is the heat divided by the heat capacity of the water, $L$ the latent heat in the same unit, $T_m$ the
melting point, $r$ and $k_i$ the heat capacity and the conductivity of the ice over those of the water, and
$\varphi$ the share of water:

| State | $H$ | $\varphi$ |
|---|---|---|
| ice, $T < T_m$ | $T_m + r (T - T_m)$ | 0 |
| melting, $T = T_m$ | $T_m + L \varphi$ | 0 to 1 |
| water, $T > T_m$ | $L + T$ | 1 |

$H$ grows with $T$ and $\varphi$, so $H$ gives both (`IceLaw::state()`).

## One step, after the step of the flow

```{image} ../pictures/ice_step.png
:alt: Four panels. Stream: heat comes into a cell from its four neighbours, ice or water. Read the state: a heat of 1.3 is water, 0.4 is melting ice with a share of water of 0.4, minus 0.2 is ice. Collide: in ice heat only diffuses, in water it also goes with the flow. Change cells: water becomes ice below a share of 0.45, ice becomes water above 0.55
:width: 100%
:target: ../_images/ice_step.png
```

*The four parts of the step, in the order of the list. Click the picture to enlarge it.*

1. **Stream.** The populations $h_i$ (D2Q5, D3Q7) come from the neighbours; heat passes between water and ice as
   between any two cells. Walls and other boundaries act as for a [scalar](scalar.md).
2. **State.** $H = \sum_i h_i$ gives $T$ and $\varphi$.
3. **Collide** with $h_i^{eq} = w_i T (a + \mathbf c_i\cdot\rho\mathbf u / c_s^2)$ for $i > 0$, $a = \min(1, r)$, and
   $h_0^{eq} = H - a (1 - w_0) T$, so that the sum is $H$ and the flux is that of $T$. The odd part relaxes with
   $\tau_- - ½ = D (\varphi + (1 - \varphi) k_i) / (a c_s^2)$. The even part relaxes with $(\tau_+ - ½)(\tau_- - ½) = ¼$ in
   ice, in melting cells and in the water beside ice, which places the front best. In the other water
   $\tau_+ = \tau_-$ up to 1, as for the [other scalars](scalar.md): there ¼ would turn small jumps of the flow
   beside a plate into jumps of the temperature.
4. **Change cells.** Water with $\varphi < 0.45$ becomes ice, ice with $\varphi > 0.55$ becomes water; the gap keeps
   a cell from changing in every step. Water that appears is at rest with the mean density of the water beside it.

The factor $a$ keeps the rest population of cold ice positive. With $a = 1$ and $r < 1 - w_0$ (2/3 in 2D, 3/4 in 3D; real
ice has 0.5) a pattern that changes sign from cell to cell grows in the ice.

No heat is lost: collisions keep $\sum_i h_i$ and streaming only moves it. `total_scalar()` of the temperature is the
sum over water and ice. The mass of the water is not kept when cells change.

## Salt water

The melting point is $T_m - G S$ and the salinity $S$ is a [finite-volume scalar](weno_scalar.md). A cell keeps its
salt $M$ when $\varphi$ changes; the salt is in the water of the cell, so $S = M / \varphi$ and

$$ H = T_m + L \varphi - \frac{G M}{\varphi} \left( \varphi + r (1 - \varphi) \right), $$

a quadratic equation for $\varphi$ (`IceLaw::state()`). The step has these additions:

- **Room for the salt.** The finite volumes use $\rho - 1 + \varphi$ in place of $\rho$ in water cells
  (`ice_capacity()`).
- **Ice cells hold salt**, that of the water in them. In each step an ice cell moves by 5 % towards the salt it would
  hold with water of the mean salinity beside it, and the cells beside it give or take the difference
  (`ice_exchange()`).
- **Corners.** Between two ice cells that touch at a corner the flow passes on a diagonal link, but the finite volumes
  have no face there. `ice_corners()` moves the salt of that water.
- **Salt on finer cells** (`finer=` of `add_scalar`): the melting point and the exchange use the fine cells at the ice
  ([fine_scalar.md](fine_scalar.md#with-ice)).
- **Freezing starts at ice or a wall.** Water away from them stays water and can be colder than its melting point.

The salt of water and ice together, `total_scalar()` of the salinity, is kept to round-off. Strong freezing makes
needles of ice one cell thin; `ice_needles()` gives their part of the surface, and `Solver.run` warns above 0.1.

## Refined grids

`RefinedSolver::add_ice()` takes the same step on every level (`ice_step()`), in fresh or salt water:

- **The surface lies on the finest level.** Only there cells melt, freeze and change their ids. Levels meet in water or in
  ice, where the heat is an ordinary scalar with the diffusivity of that phase. A run stops with an error when the surface
  reaches a coarser level.
- **Between levels** the records of the [coupling](level_coupling.md) hold $T$ and the flux in place of $H$ and the flux. The coupling
  makes the populations of the halo cells from them with the equilibrium of step 3 (`IceHalo`), and the scale factor of
  the non-equilibrium part is that of the phase.
- **Blocks that follow the surface** (`refined_ice_follow.hpp`): with adaptive refinement every block with a cell of the
  surface in it, or closer than 8 cells of the finest level, is on the finest level; the rule of the vorticity holds beside
  that. So a block that is made or removed holds water or ice alone. Its cells get $T$ and the part of the flux that the
  flow does not carry from the moments, as every scalar ([refined_follow.md](refined_follow.md)), with slopes from cells of the same phase; the share of water of a coarse
  cell goes to its fine cells unchanged. The first blocks come from the function of the ice, looked at in all cells of the finest level.
- **How often.** Needles of strong freezing grew by up to 0.7 fine cells per level-0 step and left the 8 cells when the blocks were looked at
  every 20 or 40 steps. With ice `Simulation` looks as often as with two fluids, each time `ref_velocity` crosses 2 cells of the finest level.
- **Force.** The momentum in step 3 has the constant force and the buoyancy. On a regular grid it can also have a force from
  `set_body_force_field`, also a formula that reads the temperature and the salinity (water that is densest near 4 °C); a cell
  that opens takes the last values of this force from the water beside it. On refined grids a force that differs from cell to
  cell raises an error, and so do a sponge, a drag and a rotation.
- **Heat** is kept as well as any scalar on refined grids, not to round-off: it changes where levels meet.
- **Salt** (`refined_ice_salt.hpp`). Room, exchange and corners as above, in every step of the finest level, which makes windows
  of one step. The coarser levels have no surface and move the salt as any finite-volume scalar. New blocks near the ice take over the salt that
  ice cells hold; a change of the blocks keeps the salt to round-off. In between the salt of water and ice together changes with the
  mass of the flow where levels meet ([finite volumes](weno_scalar.md)), here by $10^{-7}$ to $10^{-4}$ of it in 6 units of time. `RefinedSolver::ice_needles()`
  gives the part of the surface that is needles.

## Flat ice

Ice that melts much more slowly than heat and salt diffuse can stay where it is: its surface is a wall, and only the temperature
$T_b$ and the salinity $S_b$ on it change. `add_ice` with a wall does this (`detail/cell/flat_ice.hpp`,
`detail/uniform/solver_flat_ice.hpp`, `detail/refined/refined_flat_ice.hpp`; `Simulation.add_ice` with the name of a face).

```{image} ../pictures/ice_flat.png
:alt: Three panels. A ball of ice in the water gets smaller, and you read the share of water. Flat ice on top of the box: heat goes up to it, fresh meltwater comes down, its surface stays, and you read how fast it melts. Next to flat ice in salt water the temperature and the salinity are lower than below, and the layer of the salt is much thinner than that of the heat
:width: 100%
:target: ../_images/ice_flat.png
```

*Ice that changes its shape, flat ice, and the two values at the surface of flat ice in salt water. Click the picture to enlarge it.*
With the melting rate $m$ (cells per step, below 0 where water freezes) every face between a fluid cell and that wall has

$$T_b = T_m - G S_b, \qquad a_T (T_b - \theta) = -L m, \qquad a_S (S_b - \sigma) = -S_b\, m .$$

The left sides of the last two are the fluxes into the water of a wall with a fixed value. For $S_b$ they are those between the wall and
the middle of the cell: $a_T = 2 D_T$ with the temperature $\theta$ of the cell, $a_S = 2 D_S$ with its salinity $\sigma$ (with `finer = r`
$a_S = 2 D_S r$ and the mean of the finer cells at the face). The melt water has no salt, so the water loses $S_b m$ of it. Without $m$ and $T_b$ this is a quadratic equation,

$$\frac{a_T G}{L} S_b^2 + \Big( \frac{a_T (\theta - T_m)}{L} + a_S \Big) S_b - a_S\, \sigma = 0 ,$$

and its one root above 0 is taken in the form without cancellation. In fresh water $T_b = T_m$.

For both scalars the wall is insulated, and the fluxes are added beside it, as those of a shape with a flux by area:

1. At the start of a window of the salt: $S_b$ in every face. It stays for the window.
2. Before every step of the flow: $m = (a_T / L) (\theta - T_b)$ of a lattice wall with the value $T_b$, $a_T = 2 w_i$ and $\theta = h_{\bar i}^* / w_i$
   with the population that goes into the wall ([scalars](scalar.md)). $-L m$ is added to $h_{\bar i}^*$; the bounce-back at the wall
   brings it into the cell. $m$ is summed.
3. At the end of the window: the salt gets $-S_b \sum m$ as a source in the cells at the wall.

Step 1 must not use the $\theta$ of step 2. With a small time step $D_T$ per step is small, and this $\theta$ is nearly the $T_b$ of before: $S_b$ would
move by a small part of its way in every window. With sea water, 0.0014 cells² per step and windows of 128 steps the melting was then 40 % too low and
later 24 % too high; with the values of the cells it is right to 0.5 % (a copy of the scheme in 1D).

`melting_rate` is the mean of $m$ over the last window of the salt, what heat and salt have really used; with an odd number of steps the
step before it counts too, and in fresh water it is the mean of two steps. In water that is the same all along the
ice, with gravity, a small velocity changes its sign in every step and never fades: neither collision nor streaming nor a wall changes
$\sum (-1)^{y+t} j_y$. It carries heat in and out of the cell at the wall, so the flux of a single step jumps (sea water at rest 1 K above
its melting point: 14.8 and 4.4 mm of ice per day in turn, exact 9.7); in two steps this cancels. With plumes the flux also has a pattern as long as the window, because the salt, and
with it the weight of the water at the ice, moves once per window. `scalar_flux` takes the same steps for the same reason.

So heat and salt belong to the same melting to round-off. On a refined grid each level does this with its own
diffusivity; $m$ is a velocity and has the same value on all levels.

The volume of the melt water ($m$ per area and step) is not added to the water, and no heat goes into the ice. The first
is right while the ice moves slowly beside the diffusion of the salt, up to about 1 K above the melting point.

Water that flows along the ice, warm and salty: with 128 cells across the water the melting rate is 0.11 % off a separate
solution on average ([ice in a current](../ice/ice_current.md)). Beside an inlet it jumps from cell to cell: at a small diffusivity
per step the temperature has a small steady zigzag along a wall there ([pitfalls of the
scheme](../scalar-porous-guide.md#7-pitfalls-and-debugging)), and the flux from the populations makes it larger. The jumps nearly
cancel in the mean of two neighbouring cells.

Against the exact solution in 1D (`test_flat_ice.py`: water at rest beside the ice, $T_m = 0$, $G$ = 0.057, a salinity of 35),
error of the melting rate at the end, in double precision:

| Case | 32 cells | 64 cells |
|---|---|---|
| melting, water at 2, $L$ = 8, heat 10 times as fast as salt | 0.19 % | 0.052 % |
| freezing, water at -3, the same | 0.60 % | 0.15 % |
| melting, $L$ = 80, 100 times as fast, `finer=4` | 0.053 % | 0.015 % |
| fresh water | 0.045 % | 0.011 % |
| the first case, lower half on level 1 | 0.10 % | 0.025 % |

What heat and salt lose is what the wall takes, to $10^{-13}$ of it on one grid. On a refined grid this holds for the salt;
where levels meet, a lattice scalar keeps its total only nearly. In fresh water the difference is that of a wall of a fixed
temperature (`test_where_levels_meet_the_ice_loses_what_a_wall_loses`); with salt it is 0.15 % of the heat that the ice takes in 2D and
0.04 % in 3D, 2 and 1.4 times that of such a wall.

## Accuracy

Fronts in 1D against the exact solution of Neumann (`test_ice.py`), front minus exact front in cells:

| Case | Cells | Mean | Range |
|---|---|---|---|
| melting, ice as water | 16 | -0.05 | -0.10 to 0.02 |
| freezing, ice as water | 16 | -0.03 | -0.07 to 0.02 |
| melting, conductivity 2.76, heat capacity 0.51 | 8, 16 | 0.17, 0.18 | 0.10 to 0.26 |
| freezing, the same | 8, 16 | -0.38, -0.37 | -0.45 to -0.30 |
| salt water, melting, $G$ = 0, 0.5 | 16 | -0.01, 0.00 | -0.02 to 0.03 |
| salt water, freezing, $G$ = 0.05 | 16 | 0.06 | 0.03 to 0.11 |

In salt water heat diffuses 10 times as fast as salt and the ice is as water else. The front moves in jerks within a cell, so compare it at many times. With another conductivity the error is a fixed
part of a cell: first order.

A flat surface at rest stands on an edge between two cells. If it belongs there, a steady layer of ice between two plates is
exact to round-off (`test_steady_layer_of_ice`); else it is up to half a cell off. Runs without a flow, for an exact height
of the water of 0.1:

| Cells | 77 | 80 | 84 | 85 |
|---|---|---|---|---|
| Height of the water | 0.1039 | 0.1000 | 0.0952 | 0.1059 |

These runs are in double precision. In single precision a slow or steady run loses some heat: with 80 cells the heat
through the two plates differed by 1.5 %, in double precision by at most 0.03 %. With convection it matters less: in the
first case below the Nusselt number is 0.2 % higher in double precision.

Over water that convects the ice was compared with [two papers](../examples/melting_ice.md#against-two-papers). At a Rayleigh
number of 10⁶ the heat flux is 2.5 % below the published one with 160 cells across the box and 1.1 % below it with 320. On
blocks that follow the ice and the vorticity, with 32 % of the box in fine cells, the case with 160 cells gives the Nusselt
number 15.74 in place of 15.87.

On a refined grid, with fine cells around the ice only, compared with fine cells everywhere (warm water that melts ice above
it, 64 fine cells across the height, `test_melting_above_convection_on_a_refined_grid`): the gain of water differs by
0.03 %, the mean speed by 1.2 %. The heat changes by 0.45 % of the total there; with twice as many cells by 0.03 % of the heat of the warm water,
as without ice.

With blocks that follow the ice the same case gives the same differences to two digits (`test_blocks_follow_the_ice_above_convection`).
A front that melts from 0.05 to 0.51 of the height, while the fine blocks go with it and the water behind becomes
coarse, stays within 0.15 of a fine cell of the front with fine cells everywhere (128 across the height), and the heat within 0.3 %
(`test_blocks_follow_a_front`).
