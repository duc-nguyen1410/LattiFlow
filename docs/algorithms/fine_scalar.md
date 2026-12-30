# A scalar on finer cells than the flow — `detail/uniform/solver_fine_scalar.hpp`

`add_scalar(D, scheme="weno5", finer=2)` (or 4) puts one [finite-volume scalar](weno_scalar.md) on cells $r$ times finer in
each direction than those of the flow. Salt diffuses about 100 times more slowly than heat, so its layers are about 10
times thinner: the flow and the heat are resolved long before the salt is. Regular grid, 2D and 3D. How to use it:
[finer cells for the salt alone](../user-guide/scalars.md#finer-cells-for-the-salt-alone).

```{image} ../pictures/finer_scalar.png
:alt: Three panels. The heat changes over many cells of the flow and the salt within one, because salt spreads 100 times more slowly. One cell of the flow holds four cells of the salt, and the mass through a side of the cell is shared out to the small sides. The flow and the heat get the mean of the four small cells
:width: 100%
:target: ../_images/finer_scalar.png
```

*The three ideas, drawn for `finer=2`. Click the picture to enlarge it.*

## One window

The flow makes $m$ steps, as for every finite-volume scalar. They give the mass $J$ through the faces of the coarse cells and the
densities $\rho_0$, $\rho_1$ at the start and the end. Then:

1. **Share out the mass** (`fine_split()`). A fine cell has the density of its coarse cell. The fluxes $j$ through the fine faces
   must fulfil two conditions:
   - the $r^{d-1}$ fine faces on a coarse face carry $J$ together: both grids move the same mass;
   - the divergence of $j$ is the same in all $r^d$ fine cells of a coarse one: then a constant scalar stays constant.

   Along a coarse face $j$ follows the parabola through the means of three faces (one-sided beside a wall; in 3D the product of
   two parabolas). Across the cell it is linear between the two faces. That fulfils the first condition. The second
   needs a correction inside each coarse cell,

   $$ j \leftarrow j - \nabla\phi, \qquad \nabla^2\phi = \nabla\cdot j - \overline{\nabla\cdot j}, $$

   without flux through its sides. This is one small matrix, the same for all cells, computed once.
2. **Step the scalar** with `ScalarStage` of the finite volumes on the fine cells. In their units the mass flux per volume is
   $r^d j$, the diffusivity $r^2 D$, and a flux given at a wall counts $r$ times. The window is cut into as many parts as the CFL number
   and the diffusion in the fine cells need.
3. **Take the mean** over the $r^d$ fine cells. The buoyancy, reactions and the output use it.

Sources, a sponge layer, a reaction and the flux that a shape gives (`scalar_bc="flux"` of `add_geometry`) have one value per
coarse cell. Walls and bodies keep the shape that they have on the coarse cells.

## With ice

The ice, its heat and the share of water stay on the coarse cells ([ice.md](ice.md)). Every change of salt is made in the fine
cells, so mean and total stay right:

- the melting point of a water cell beside ice comes from its fine cells **at the ice**, not from its mean;
- ice cells exchange salt with these fine cells;
- when a cell freezes or melts in part, all its fine cells get saltier or fresher by the same factor.

With the mean in the first rule, finer cells for the salt gain nothing.

## Accuracy

Constant and total are kept to round-off, with ice too (`test_finer_scalar.py`, `test_ice.py`).

A wave with 16 and 8 cells per wavelength in a uniform flow, 2D, largest error after half a unit of time:

| Cells | Error |
|---|---|
| 16 for everything | 0.0182 |
| 16, the scalar 2 times finer | 0.00077 |
| 32 for everything | 0.00078 |
| 16, the scalar 4 times finer | 0.000041 |
| 64 for everything | 0.000041 |

Freezing of salt water, salt 100 times slower than heat: front minus exact front, in % of the unit length, while the front goes
through the last four cells of 0.8 lengths

| Cells per length | Salt on the same cells | 2 times finer | 4 times finer |
|---|---|---|---|
| 16 | 8.5 | 7.0 | 6.3 |
| 32 | 7.1 | 6.3 | |

Here the gain is small: the ice still freezes in coarse cells.

Ice above salt water that a warm plate stirs: Rayleigh number $10^6$, Prandtl number 7, salt 100 times slower than heat, two dimensions,
values after 30 units of time, the speed and the spread of the salinity as means over the second half; one run each on an RTX 2000
Ada, double precision:

| Cells across the height | Water gained | Mean speed | Spread of the salinity | Run time |
|---|---|---|---|---|
| 64 | 0.0880 | 0.0749 | 0.183 | 10 s |
| 64, the salt 2 times finer | 0.0887 | 0.0862 | 0.200 | 11 s |
| 64, the salt 4 times finer | 0.0887 | 0.0871 | 0.209 | 20 s |
| 128 | 0.0893 | 0.0895 | 0.209 | 34 s |
| 128, the salt 2 times finer | 0.0891 | 0.0893 | 0.219 | 44 s |
| 256 | 0.0893 | 0.0920 | 0.221 | 95 s |
| 256, the salt 2 times finer | 0.0892 | 0.0920 | 0.224 | 246 s |

```{image} ../pictures/fine_scalar_melting.png
:alt: Three pictures of the salinity under a layer of ice. With 64 cells for everything the plumes of fresh water are short and blurred. With the salt on cells 2 times finer their shape is closer to that with 256 cells for everything
:width: 100%
```

*The salinity at the end of three of these runs. Grey: ice, dark: fresh meltwater. `python docs/pictures/fine_scalar_runs.py`
repeats them and draws the picture; with `64:4 128:1 128:2 256:2` it prints the other rows.*

## Limits

Walls, free-slip, partial-slip and periodic sides; no inlet and no outlet. `weno5` without `bounds` and without
`turbulent_prandtl`. All scalars on finer cells have the same $r$. No restart file, as for every finite-volume scalar, and not in
`lattiflow.ecs`. Not on refined grids. Memory: $2 r^d$ values per cell of the flow for each such scalar, and $(1 + d)\,r^d$ once.

A round or slanted shape that gives off this scalar itself (`scalar_bc="flux"`): the amount is right, but values below 0
appear beside the shape while the layer is thinner than half a cell of the flow. The cell faces of such a shape have more
area than the shape. What they give too much is taken back with one value per coarse cell, so also from fine cells that
do not touch the shape. A rod 16 cells across in water at rest, lowest value in % of the largest one:

| Layer $\sqrt{Dt}$ in cells of the flow | 0.1 | 0.3 | 1 |
|---|---|---|---|
| 2 times finer | −19 | −2 | 0 |
| 4 times finer | −10 | −5 | 0 |

Shapes whose faces lie along the grid need no correction and have no such values.
