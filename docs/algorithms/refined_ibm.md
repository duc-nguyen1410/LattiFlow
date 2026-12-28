# refined_ibm.hpp: immersed bodies on refined grids

Source: `include/lattiflow/detail/refined/refined_ibm.hpp`, hooks in
`refined_impl.hpp` (`step_level`), `refined_bodies.hpp` (`ibm_forcing`, `add_geometry`) and
`refined_step.hpp` (`RefinedIbmField`). Physics: [methods §14.7](../methods.md#147-immersed-bodies-on-refined-grids);
tutorial with derivations, validation and usage:
[refined-ibm-guide.md](../refined-ibm-guide.md). The IBM kernels themselves
are those of the regular solver ([ibm.md](ibm.md)).

## Idea

A body lives on one level $L$ (the level of the leaf block containing its
centre) and runs the regular solver's multi-direct forcing on that level, in
level-$L$ units, at every level-$L$ step. Only the access to the Eulerian
fields changes: a level is a list of blocks, so cell $(x, y, z)$ is found
through a block lookup. The user sees level-0 units. With adaptive refinement
$L$ is the level of the body (`max_level` of `add_geometry`, default that of
`set_adaptive_refinement`), and the blocks of level $L$ are made around it at
every look at the flow
([refined_follow.md](refined_follow.md#shapes-and-bodies-that-move)).

```{image} ../pictures/ibm_on_level.png
:alt: A circular body with markers on its surface inside the fine cells of level 1, which coarse cells of level 0 surround. One marker reaches four by four cells. A dashed box, the body plus three cells, lies inside level 1
:width: 100%
:target: ../_images/ibm_on_level.png
```

*A body, its markers and the cells that must belong to its level. Click the picture to enlarge it.*

## Pieces

| Name | What it does |
|---|---|
| `RefinedIbmField` | the IBM force field of one level as `BlockStreamCollide` sees it: `add(p, b, Fx, Fy, Fz)` adds `f[a](p, b)`; off (`on = false`) on levels without bodies |
| `BlockLocator` | level cell $(x,y,z)$ → (block, padded cell index): dense table over the bounding box of the level's blocks, in block units; missing blocks map to the void block `nblocks` |
| `BlockCellField`, `BlockCellMoments` | adapters with the `(x, y, z)` / `(x, y, z, c)` call of a dense view, so `IbmInterpolate` and `IbmSpread` of `ibm.hpp` run unchanged |
| `BlockIbmMoments` | step 1: in a box around a body, clears the force field and computes ρ and $\mathbf u_0 = (\mathbf j + \mathbf F_L/2)/\rho$ from the pulled populations (bounce-back at walls; ρ = 0 at boundary cells); $\mathbf F_L$ is every other force of the cell: the uniform force, the buoyancy of the lattice scalars and the force per cell |
| `IbmAccumulate` | after the iterations: per marker, $-2^{-L(d-1)}\mathbf F_m w_m$ and $2^{-L}\mathbf X_m\times(\cdot)$, summed over the substeps (level-0 units) |
| `RefinedIbm::add` | registers a body; refuses `Staircase` (interpolated walls of resting bodies go to `add_wall_body()`, [refined_step.md](refined_step.md#curved-walls)); keeps the spring mount; centre and radius from level-0 markers |
| `RefinedIbm::mark_near` | `Refinement::near {body id, L}`: marks the samples within $R_0 + 4\cdot2^{-L} + \tfrac12$ of the centre so `make_leaves()` refines there |
| `RefinedIbm::built` / `place` | after `build()`: block lookups, then for every body the level, markers at scale $2^L$, enclosed volume (cells of level $L$ inside, as `Solver`), spring constants in level-$L$ units, region check |
| `RefinedIbm::check_region` | every block touching $[\lfloor c - R\rfloor - 3, \lceil c + R\rceil + 3]$ must be of level $L$; throws `invalid_argument` at placement, `runtime_error` during the run |
| `RefinedIbm::box` | adaptive refinement: the box that the blocks of the body's level must cover until the next look at the flow |
| `RefinedIbm::steps_inside` | for how many steps every body stays inside the cells that `check_region()` asks for |
| `RefinedIbm::keep` | new blocks during a run: the bodies stay as they are, the force field goes with the blocks that stay |
| `RefinedIbm::forcing` | per level-$L$ step: check, internal-mass sum, `BlockIbmMoments`, 4 × (`IbmInterpolate`, `IbmSpread`), `IbmAccumulate` |
| `RefinedIbm::move` | `spring_step()`, `IbmMove`, centres $\mathbf c \mathrel{+}= \mathbf V$ |
| `RefinedIbm::spring_step` | spring-mounted bodies: `IbmBodyForce`, `SpringBody::step()` over one level-$L$ step, the record of `body_history()` |
| `RefinedIbm::force` | sums the accumulators of the body, torque about the centre, adds the internal-mass term, divides by the number of substeps |

## Order inside `step_level(L)`

```
fill_halos(L)  ->  ibm_forcing(L)  ->  stream_collide(L) (+ ib field)  ->  swap  ->  ibm_.move(L)  ->  store_moments(L)  ->  2 x step_level(L+1)
```

`advance()` calls `ibm_.begin_step()` before every level-0 step, so
`boundary_force()` is the mean over the $2^L$ substeps of the last one.

## Spring-mounted bodies

The dynamics of [spring.hpp](ibm.md#spring-mounted-bodies-springhpp) run on
the level of the body, once per step of that level, with $\Delta t = 1$ in
level-$L$ units. `place()` converts the mount given in level-0 units
(cell and step of level $L$: $2^{-L}$ in level-0 units; density 1 and
velocities are the same numbers on every level):

$$m_L = 2^{dL} m,\qquad k_L = 2^{(d-2)L} k,\qquad c_L = 2\zeta\sqrt{k_L m_L} = 2^{(d-1)L} c .$$

The natural period is then $2^L$ times as many level-$L$ steps as level-0
steps, the same time. The inertia of the enclosed fluid uses the acceleration
of the previous level-$L$ step, as on a uniform grid of that resolution.

`body_history()` has one record per level-0 step, so `run(n)` adds $n$
records as on `Solver`: displacement and velocity at the end of the step, and
the mean force over its $2^L$ substeps, the value `boundary_force()` gives
after that step. `check_region()` runs before every step of the level, so a
body that swings out of its level stops the run before it forces a cell of
another level. A position that is not finite (an unstable coupling) is
reported too.

## Debugging tips

- Without refinement the refined solver must reproduce `Solver` with the same
  body to round-off (`test_refined_ibm`, case 1). If it does not, look at the
  block lookup (`BlockLocator::find`) and the field plumbing, not at the level
  coupling.
- A force too large by $2^L$ or $4^L$: the unit conversion (`fs` in
  `forcing()`, 2D $2^{-L}$, 3D $4^{-L}$) or a comparison with the uniform
  force not averaged over the same substeps.
- A body that "leaks" (fluid passes through): it may sit on a coarser level
  than you think; print `body_level(id)`.
- Force spikes when the motion changes: the internal-mass term
  $V_b\Delta\mathbf V$ is real; ramp the velocity.
