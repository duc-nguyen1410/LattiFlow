# Convective outflow and moving walls

Source: `include/lattiflow/detail/cell/boundary.hpp`

[← index](README.md) · see also [boundary.md](boundary.md) · physics: [methods §6.1–6.2](../methods.md#61-convective-outflow-boundarytypeoutflow) · tutorial: [outflow guide](../boundaries/outflow-guide.md)

Two additions to the flow boundaries of [boundary.md](boundary.md):

- `BoundaryType::Outflow` (Python `"outflow"`): a convective outlet that lets
  vortices and pressure waves leave with little reflection;
- moving walls (`BoundaryType::Wall` with a non-zero velocity) now use the
  **local fluid density** in their momentum term.

Both run in the same `apply_boundaries()` call as every other boundary, in
the regular `Solver` and in the `RefinedSolver`.

## Why a second outlet

The pressure outlet (anti-bounce-back) fixes the density at the outlet.
A fixed pressure is a mirror for sound: in the pulse test 62 % of a pressure
pulse comes back. The convective outflow sends back 18 %, and it distorts a
vortex crossing it slightly less. Numbers and the derivation:
[outflow guide](../boundaries/outflow-guide.md).

```{image} ../pictures/open_outlets.png
:alt: Four rows, one per kind of open outlet: a sketch of the last fluid cell and the outlet cell, the name of the kind, what it holds at the edge and what it suits
:width: 100%
:target: ../_images/open_outlets.png
```

*The convective outflow beside the three other open outlets. Click the picture to enlarge it.*

## The convective outflow

The populations that should enter the domain from the outflow cell are
treated as a quantity $\phi$ that is carried out of the domain with the
local flow (Orlanski-type convective condition):

$$
\frac{\partial \phi}{\partial t} + U_c \frac{\partial \phi}{\partial n} = 0 .
$$

LattiFlow applies it to each unknown population, with the outflow cell as a
**ghost node** that stores its own value $g_i = f^*_i(\mathbf{x} - \mathbf{c}_i)$.
For the fluid cell $\mathbf{x}$ and a link $i$ that comes from an outflow
cell, `convective_outflow()` takes one implicit upwind step along the link,
plus a weak pull (rate $\kappa$ = `BcEntry::relax` = 0.03 per step) towards
the cell's own population rescaled to the boundary's `density` $\rho_0$:

$$
g_i^{\text{new}} = \frac{g_i^{\text{old}} + \lambda_i\, f^*_i(\mathbf{x})
+ \kappa\,(\rho_0/\rho)\, f^*_i(\mathbf{x})}{1 + \lambda_i + \kappa},
\qquad
\lambda_i = -\mathbf{c}_i\cdot\mathbf{u},
\qquad
f_i(\mathbf{x}) = g_i^{\text{new}},
$$

with $\rho$, $\mathbf{u}$ the density and velocity of the fluid cell itself
(from its own $f^*$, the same as for the pressure outlet). If
$\mathbf{c}_i\cdot\mathbf{u} \ge 0$ (backflow through this link) the ghost
value is kept: $g_i^{\text{new}} = g_i^{\text{old}}$. The "interior" value
is taken along the link itself
($\mathbf{x} = \mathbf{x}_{\text{ghost}} + \mathbf{c}_i$), so the step needs
nothing beyond the cell's own data; $-\mathbf{c}_i\cdot\mathbf{u}$ is the
outflow speed $u_n$ plus, on diagonal links, the tangential velocity along
the link.

Properties:

- **Stable for every $\lambda \ge 0$** (implicit: a weighted average).
- **Steady state:** $g_i = f^*_i(\mathbf{x})$ (zero gradient) with
  $\rho = \rho_0$ at the outlet. Without the pull the mean density would be
  free and drift (a velocity inlet fixes $\rho u$, so the inflow speed would
  drift with it).
- **Mass:** not conserved exactly at the outlet (neither is it with the
  pressure outlet).

Choice: the convective condition was chosen over second-order extrapolation
of the populations because extrapolation needs two interior cells along the
normal (more memory traffic, and a normal that a cell does not know at
corners) and is known to be less stable at low viscosity; the convective
condition needs only the cell's own data plus one stored value per link.

### Where the ghost values live

The outflow cell's own population slots (which a boundary cell never uses
otherwise) hold $g_i$. Each pair (ghost cell, $i$) is fed by exactly one
fluid cell, $\mathbf{x} = \mathbf{x}_{\text{ghost}} + \mathbf{c}_i$, so the
fluid cell writes $g_i^{\text{new}}$ into the **output** buffer of the
ghost cell during its own update: no race, no extra kernel. The next step
reads it back as `nbr_f(i)` (the value streaming would have pulled).

| Code | Role |
|---|---|
| `convective_outflow<S>(i, g_old, f_own, rho, ux, uy, uz, b)` | the formula above ($\kappa$ = `b.relax`, $\rho_0$ = `b.rho`) |
| `apply_boundaries(table, nbr_id, nbr_f, own_f, f, links, ghost)` | calls it for `kBcOutflow` links, then `ghost(i, g_new)` |
| `moving_links_balanced<S>(table, nbr_id)` | whether the moving-wall terms into one cell cancel; only then the local density is used (below) |
| `NoGhost` | default `ghost`: no write, for passes that only rebuild $f$ (output, `StoreMoments`, derivatives); they get the same $f_i$ because the formula only reads the current buffer |
| `StreamCollide` (`time_step.hpp`) | `ghost` writes `f_out(x - c_i, i)` |
| `BlockStreamCollide` (`refined_step.hpp`) | `ghost` = `write_up()` (`refined_blocks.hpp`), the mirror of `read_up()` |

Initial ghost values come from `set_uniform()` / `set_fields()`, which fill
every cell, boundary cells included.

### Refined grids

The outflow face may lie on any level and may cross a level interface.
Ghost cells inside the same level are written in place in the neighbour
block; a ghost cell that lies across a level interface is a halo cell of the
block, and halo cells with a boundary id are no longer rebuilt by
`HaloFill` (only their id was ever read), so the block keeps its own ghost
values there.

### Not supported

- **MPI solver** (`Config::mpi_comm`): `add_boundary(Outflow)` throws; the
  ghost values of cells on a slab seam are not exchanged.
- **Two-phase flow:** rejected like pressure outlets.
- **ECS `FlowMap`:** the ghost values are not part of the state vector; a
  flow map resets them to their values when the map was created. Use the
  pressure outlet for Newton / Arnoldi work.

## Moving walls with the local density

The moving-wall term of half-way bounce-back is
$6\, w_i\, \rho_w\, \mathbf{c}_i\cdot\mathbf{u}_w$. Before, $\rho_w$ was the
boundary's `density` (default 1). Where the fluid next to the wall has
another density — hydrostatic stratification, a compressible start-up, a
pressure-driven flow — the wall then hands the fluid the momentum of the
wrong mass and the fluid next to it moves at about
$u_w \rho_w / \rho$ instead of $u_w$. Now, for `BoundaryType::Wall` with a
non-zero velocity, $\rho_w = \rho(\mathbf{x}) = \sum_j f^*_j(\mathbf{x})$, the
density of the fluid cell next to the wall (a common choice; Krüger et al.
2017, ch. 5, discuss the wall density — chapter from memory, unverified).

- `BcEntry::local_rho` is set by `make_bc_entry()` for moving walls only.
- Walls at rest are unchanged bit for bit (their term is zero and they take
  the old code path); velocity inlets keep their `density`.
- Only where the moving-wall terms of all links into one cell cancel (they
  then add no mass, e.g. next to a flat wall) is the local density used:
  `moving_links_balanced()`. In a cell where a moving wall meets a static
  one (the top corners of a lid-driven cavity) the terms do not cancel, so
  $\rho_w$ stays the boundary's `density` there; otherwise the mass added at
  the two corners would differ with their densities and the cavity would
  lose or gain mass every step (1.5 % in 64 000 steps in `cavity` of
  `test_boundaries.cpp`). With the rule, mass is conserved exactly as before.
- `momentum_exchange.hpp` uses the same density for wall forces.

**This changes moving-wall results** (intentionally): in the travelling-roll
test of `test_ecs.py` the excess drift of the rolls over the plate speed
went from +1.59 % to −0.11 % ([methods §6.2](../methods.md#62-moving-walls-use-the-local-density)).

## Debugging tips

- **Density near the outflow far from its `density`:** the pull towards
  $\rho_0$ is weak (time scale of a few hundred steps per domain length);
  a steady offset means the inflow and outflow do not balance (a closed
  domain with only an outflow, or a strong backflow that freezes the ghosts).
- **Waves still reflect:** the inlet is a velocity boundary and reflects
  sound like a wall; keep it far away or use a pressure inlet.
- **Outflow next to a wall corner:** the wall cell's links use bounce-back as
  before; only links from outflow cells use the ghost values.
