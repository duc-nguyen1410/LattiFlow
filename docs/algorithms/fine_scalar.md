# A scalar on finer cells than the flow — `detail/uniform/solver_fine_scalar.hpp`

`add_scalar(D, scheme="weno5", finer=2)` (or 4) puts one [finite-volume scalar](weno_scalar.md) on cells $r$ times finer in
each direction than those of the flow. Salt diffuses about 100 times more slowly than heat, so its layers are about 10
times thinner: the flow and the heat are resolved long before the salt is. 2D and 3D, on regular and [refined grids](#refined-grids).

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

Sources, a sponge layer and a reaction have one value per coarse cell. Walls and bodies keep the shape that they have on the
coarse cells.

## With ice

The ice, its heat and the share of water stay on the coarse cells ([ice.md](ice.md)). Every change of salt is made in the fine
cells, so mean and total stay right:

- the melting point of a water cell beside ice comes from its fine cells **at the ice**, not from its mean;
- ice cells exchange salt with these fine cells;
- when a cell freezes or melts in part, all its fine cells get saltier or fresher by the same factor.

With the mean in the first rule, finer cells for the salt gain nothing.

## Refined grids

`detail/refined/refined_fine_scalar.hpp`. The scalar is $r$ times finer than the flow **on every level**: a cell of level $L$ has $r^d$
fine cells, so refinement and `finer` multiply.

- **Blocks.** Each block of the flow is cut into $r^d$ blocks of fine cells. These are the blocks of a second `RefinedWeno` ([finite volumes on
  refined grids](weno_scalar.md)) on a grid with $r$ times as many blocks along each axis. Its levels meet at the same places as those of the flow,
  so the exchange between levels, the windows and the corrections are the code that exists already.
- **Mass.** `finer_split()` shares the mass out as above, in each level. Where the three faces of the parabola do not all lie on
  one level it is one-sided, and in the same way from both sides of a face.
- **Mean.** `RefinedWeno::take()` puts the mean of the fine cells into the cells of the flow after each window, and again when the
  finer level has corrected the cells beside it.
- **Blocks that change** ([adaptive refinement](refined_follow.md), `finer_transfer()`). A block that stays keeps its fine values. A new finer block takes
  them from the fine cells of the coarser level with limited slopes, a new coarser block as means. Then the cells get what they lack
  of the sum of $\rho C$, so the total is kept to round-off.

Ice on a refined grid with such a scalar raises an error.

## Accuracy

Constant and total are kept to round-off, with ice too (`test_finer_scalar.py`, `test_ice.py`). On refined grids the total changes with the
mass of the flow where levels meet, as for every finite-volume scalar; in a uniform flow it is kept (`test_refined_finer.py`).

On a refined grid (32 cells, a finer box in the middle) the largest error of a wave with 16 of these cells per wavelength along each axis went from 0.0096 to 0.0024 with `finer=2`
and 0.0006 with `finer=4`: second order, set by the edge of the levels.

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

Or blocks that follow the salt (`set_adaptive_refinement(scalars={"S": 0.1})`)? A thin layer of heavy salt sinks into fresh water, box 2 x 1, viscosity 0.0005,
salt 100 times slower, 1.5 units of time; one run each on an NVIDIA A30, double precision. Difference: root mean square of the salinity
beside the first row, on 256 cells across the height, the salinity between 0 and 1:

| Cells across the height | Run time | Difference |
|---|---|---|
| 1024 | 22.2 s | |
| 512, the salt 2 times finer | 4.9 s | 0.0003 |
| 512 | 3.1 s | 0.0006 |
| 256 | 0.5 s | 0.0050 |
| 256, blocks up to 1024 follow the salt | 14.4 s | 0.0003 |
| 256, blocks up to 512, the salt 2 times finer | 8.7 s | 0.0004 |

Here the blocks save a third of the time of fine cells everywhere, and finer cells for the salt alone save more than three quarters. Looking for new blocks 4 times
less often gives 13.2 s in place of 14.4 s, so the default of `every` stays.

## Limits

Walls, free-slip, partial-slip and periodic sides; no inlet and no outlet. `weno5` without `bounds` and without
`turbulent_prandtl`. All scalars on finer cells have the same $r$. No restart file, as for every finite-volume scalar, and not in
`lattiflow.ecs`. On refined grids not together with ice; there `save_checkpoint()` works. Memory: $2 r^d$ values per cell of the flow for each such scalar, and $(1 + d)\,r^d$ once.
