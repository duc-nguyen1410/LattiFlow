# Flow boundary conditions — `include/lattiflow/detail/cell/boundary.hpp`

[← index](README.md) · physics: [methods §6](../methods.md#6-boundary-conditions), [§11](../methods.md#11-interpolated-bounce-back-bouzidi)

## The idea

Boundary cells (ids 1–127, [boundary_table.md](boundary_table.md)) are not
updated. A fluid cell $\mathbf{x}$ next to one cannot pull $f_i$ from it, so
that population is **rebuilt** from the fluid cell's own post-collision values
$f^*(\mathbf{x})$ of the previous step. The wall sits half-way between the
fluid cell centre and the boundary cell centre.

![bounce-back](figures/bounce_back.svg)

Notation: $\bar i$ = `opp(i)`, $\mathbf{u}_w$ the wall / inlet velocity,
$\rho_w$ the density in the momentum term: the boundary's density (default 1)
for a velocity inlet, the local fluid density for a moving wall. The
convective outflow and the moving-wall density are explained in
[outflow.md](outflow.md).

## `bounce_back<S>(i, f_opp, b, rho_w)` — walls and velocity inlets

$$
f_i(\mathbf{x}) = f^*_{\bar i}(\mathbf{x}) + 6\, w_i\, \rho_w\, \mathbf{c}_i\cdot\mathbf{u}_w
\qquad\text{(Ladd 1994)}
$$

The population that left towards the wall comes back reversed. The second
term adds the momentum of a moving wall (lid-driven cavity) or of an inlet.

- Imposes $\mathbf{u} = \mathbf{u}_w$ at the wall, second-order accurate for
  flat walls aligned with the grid.
- `f_opp` = $f^*_{\bar i}(\mathbf{x})$; `b` = the boundary's `BcEntry`.

## `anti_bounce_back<S>(i, f_opp, rho_w, ux, uy, uz)` — pressure outlets

$$
f_i(\mathbf{x}) = -f^*_{\bar i}(\mathbf{x}) + 2\, w_i\, \rho_w \left[1 + 4.5\,(\mathbf{c}_i\cdot\mathbf{u})^2 - 1.5\,u^2\right]
$$

with $\mathbf{u}$ the velocity of the fluid cell itself. This imposes the
density $\rho_w$ (pressure $p = \rho_w/3$) at the wall position while letting
the velocity adjust. The bracket is the even part of $f^{eq}/(w_i\rho)$: the
sum of a population and its reverse at equilibrium.

## `interpolated_bb(links, k, i, f_k, f_i, fallback)` — curved static bodies

For bodies added with `add_geometry()` the true wall cuts the link from
$\mathbf{x}$ along $\mathbf{c}_k$ at a fraction $q \in (0, 1]$
([geometry.md](geometry.md)). With $i = \bar k$ (the population coming back):

$$
f_i(\mathbf{x}) =
\begin{cases}
2q\, f^*_k(\mathbf{x}) + (1 - 2q)\, f^*_k(\mathbf{x} - \mathbf{c}_k), & q < \tfrac12,\\[4pt]
\dfrac{1}{2q}\, f^*_k(\mathbf{x}) + \dfrac{2q - 1}{2q}\, f^*_i(\mathbf{x}), & q \ge \tfrac12
\end{cases}
\qquad\text{(Bouzidi et al. 2001)}
$$

- $q = ½$ gives back plain bounce-back.
- For $q < ½$ the value of the second cell $\mathbf{x} - \mathbf{c}_k$ is
  needed. If that cell is not fluid (a gap one cell wide), the plain
  bounce-back `fallback` is used.
- A negative $q$ means "no link data": `fallback` is returned.
- Effect: the Schäfer–Turek cylinder drag error drops from 1.7 % (staircase)
  to 0.06 %.

## `slip_link<S>(i, b, table, nbr_id, own_f, extra)` — free and partial slip

Free slip (`kBcSlip` with `b.slip < 0`) is specular reflection: for each
component $a$ of $\mathbf{c}_i$ whose axis neighbour
$\mathbf{x} - c_{ia}\mathbf{e}_a$ is a slip boundary (`normal_components`), that component is mirrored.
With $\mathbf{c}_j$ = $\mathbf{c}_i$ with the mirrored components negated and
$\mathbf{t}$ = $\mathbf{c}_i$ with them set to zero,

$$
f_i(\mathbf{x}) = f^*_j(\mathbf{x} - \mathbf{t}).
$$

Nothing mirrored (convex corner): bounce-back. At $\mathbf{x} - \mathbf{t}$ a
zero-gradient outlet stands for $\mathbf{x}$ ($f^*_j(\mathbf{x})$), any other
boundary gives bounce-back. A concave corner mirrors every component, which is bounce-back.
Partial slip (`b.slip` $= l_s \ge 0$, level-0 cells) mixes the two,

$$
f_i = r\,f^{bb}_i + (1 - r)\,f^{spec}_i,\qquad r = \frac{3\nu}{3\nu + l_s/\text{lev}}
$$

(`nu3` $= 3\nu$ and `lev` $= 2^{-L}$ come from `extra`; derivation and checks:
[boundary-guide.md §3](../boundaries/boundary-guide.md#3-partial-slip-navier-slip-length)).
$f^*_j(\mathbf{x} - \mathbf{t})$ is read through `extra.f_at(k, j)` =
$f^*_j(\mathbf{x} - \mathbf{c}_k)$ with $\mathbf{c}_k = \mathbf{t}$ (`direction<S>`).
With `NoBcExtra` (kernels without neighbour access, e.g. the adjoint) it is
bounce-back; the adjoint rejects slip boundaries.

## `profile_bounce_back<S>(i, f_opp, b, extra)` — inlet profiles

A velocity inlet with a profile (`b.profile`) uses the bounce-back formula above with the velocity
`extra.wall_u(i, u)` stored at the boundary cell $\mathbf{x} - \mathbf{c}_i$
(`set_boundary_profile`), times the amplitude `b.amp`.

### Extra neighbour data: `NoBcExtra`, `BcExtra`, `make_bc_extra`

`BcExtra` bundles `f_at(k, j)` (a population of another neighbour),
`wall_u(i, u)` (the profile at the upstream boundary cell, or an empty view),
`given(i, F)` (the force given in that cell, for the surface of a porous zone),
`nu3`, `nu3_level` and `lev`. Two template arguments say which rare rules the
kernel holds: `Stress`, the stress of a free-slip face, and `Porous`, the surface
of a porous zone. Each of them makes the step of every cell longer, so in the time
step the solvers set them only in the kernels with sources
([time_step.md](time_step.md#streamcollide--the-kernel)). `NoBcExtra` is the
default argument of `apply_boundaries`, `pull_cell` and `flow_cell`, so callers
that do not pass it compile unchanged.

### Link data: `NoLinks`, `LinkFns`, `make_link_fns`

The link fractions are passed as three small functions so that the same code
works in both solvers:

| Function | Returns |
|---|---|
| `q(k)` | link fraction of direction k, or < 0 |
| `far(k)` | $f^*_k(\mathbf{x} - \mathbf{c}_k)$ |
| `far_ok(k)` | whether $\mathbf{x} - \mathbf{c}_k$ is fluid |

`NoLinks` (all `q = −1`) is the default; with it the compiler removes the
interpolation code entirely.

## `apply_boundaries<S, Real>(table, nbr_id, nbr_f, own_f, f, links, ghost, extra)`

Fills every $f_i$ of one fluid cell whose upstream cell is a boundary. Two
passes:

1. For each direction i with a boundary upstream:
   - `kBcBounceBack` at rest or an inlet → `bounce_back()` (or
     `profile_bounce_back()` for an inlet profile) with the boundary's
     density, then `interpolated_bb()` if link data exist;
   - `kBcSlip` → `slip_link()`; `kBcZeroGradient` → `zero_gradient_link()`:
     $f_i = f^*_i(\mathbf{x} - \mathbf{t})$, $\mathbf{t}$ = $\mathbf{c}_i$ without
     the components crossing an outlet face (the outlet cell copies its fluid
     neighbour, zero normal gradient; $f^*_i(\mathbf{x})$ for the normal link
     or if $\mathbf{x} - \mathbf{t}$ is a boundary);
     `kBcPressureExtrapolated` → `extrapolated_pressure_link()`: the same
     $f^*_i(\mathbf{x} - \mathbf{t})$ with its density replaced by $\rho_w$,
     $+ f^{eq}_i(\rho_w - \rho, \mathbf u)$;
   - a moving wall, `kBcPressure` or `kBcOutflow` → remember the direction in
     a bit mask (`local_links`).
2. Only if some link was remembered: compute the cell's own
   $\rho = \sum_i f^*_i$, $\mathbf{u} = \sum_i \mathbf{c}_i f^*_i / \rho$ once,
   then apply `anti_bounce_back()` (pressure), `convective_outflow()` and
   `ghost()` (outflow, [outflow.md](outflow.md)) or `bounce_back()` with
   $\rho_w = \rho$ (moving wall; $\rho_w$ = `b.rho` if
   `moving_links_balanced()` is false, see [outflow.md](outflow.md)) to the
   remembered directions.

`nbr_f(i)` is the upstream cell's $f^*_i$ (used by the outflow); `ghost` is
`NoGhost` (no write) except in the two time-step kernels. The second pass is
skipped for the common case (only resting walls next to this cell), so walls
cost nothing extra.

## Debugging tips

- **Wall slip** (velocity not zero at a resting wall): check that the wall
  is where you think — half-way between cells, i.e. at $y = 1$ for a wall
  layer at cell row 0.
- **Mass drifts** in a channel with a pressure outlet: expected slightly
  (anti-bounce-back is not mass-conserving); in a closed box with walls only,
  `total_mass()` must be constant.
- **Wall position and τ:** with τ near 1 the effective wall position of
  bounce-back shifts slightly (BGK); keep τ ≲ 0.8 for accurate wall forces.
