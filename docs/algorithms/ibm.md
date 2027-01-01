# Immersed boundary method

Source: `include/lattiflow/detail/bodies/ibm.hpp`, `ibm_markers.hpp`, `spring.hpp`

[← index](README.md) · physics: [methods §13](../methods.md#13-immersed-boundary-method-moving-bodies)

Moving bodies cannot be walls of grid cells (they would have to change cells
every step). With the immersed boundary method (IBM) the body is a set of
**markers** on its surface; the fluid is pushed to follow the body by a force
spread over the cells near the surface. No cell is marked solid.

LattiFlow uses multi-direct forcing (Wang et al. 2008) with Peskin's 4-point
delta function. Bodies have prescribed rigid motion, or are spring-mounted
along some axes (fluid–structure interaction, [below](#spring-mounted-bodies-springhpp)).

```{image} ../pictures/ibm_step.png
:alt: Three drawings of a marker on the surface of a body and the 4 by 4 cells around it: the marker reads the velocity of the fluid, compares it with the velocity of the body, and pushes the same cells with a force
:width: 100%
:target: ../_images/ibm_step.png
```

*What one marker of a body does, four times in every time step. Click the picture to
enlarge it.*

## One step of IBM (inside the time loop)

```mermaid
flowchart TD
    A["ibm_forcing()"] --> B["IbmMoments: ρ, u₀ = (j + F_other/2)/ρ<br/>in a box around each body"]
    B --> C["f = 0, F_m = 0"]
    C --> D["IbmInterpolate: u_m = Σ (u₀ + f/2ρ) δ(x − X_m)<br/>ΔF_m = 2ρ_m (U_m − u_m), F_m += ΔF_m"]
    D --> E["IbmSpread: f(x) += ΔF_m w_m δ(x − X_m)"]
    E --> F{"4 iterations?"}
    F -- no --> D
    F -- yes --> S{"spring-mounted<br/>bodies?"}
    S -- yes --> T["spring_step(): the new velocity of the body<br/>and the force at it (spring_coupling.hpp)"]
    S -- no --> G
    T --> G["stream_collide() with f added to the force"]
    G --> H["swap_buffers()"]
    H --> I["ibm_move(): IbmMove, exact rigid motion"]
```

The iterations are needed because neighbouring markers' delta functions
overlap; one pass leaves a slip velocity at the surface.

## Constants

| Name | Value | Meaning |
|---|---|---|
| `kIbmIterations` | 4 | multi-direct forcing iterations |
| `kIbmSpacing` | 0.7 | largest marker spacing (cells) |
| `kIbmRetraction` | 0.5 | markers moved this far inside the surface (Breugem 2012); calibrated on circular Couette flow, checked on Schäfer–Turek (both within 0.6 %) |

## Functions and kernels

Host side, `ibm_markers.hpp` (made once, when a body is added):

| Name | Kind | What it does |
|---|---|---|
| `MarkerSet` | host struct | marker positions and weights (patch area / length) |
| `make_markers(mesh or polygon, placement, spacing, retraction)` | host | split triangles (edges) until ≤ spacing, one marker per piece at its centroid, retract inward along the normal |
| `merge_markers(set, h)` | host | merge markers in the same bin of size h (weighted mean position, summed weight) |
| `BodyState`, `step_rotation()` | host / device | centre, velocity **V**, angular velocity **Ω**, rotation for one step (Rodrigues) |

Device side, `ibm.hpp` (every time step), one kernel per step of the flowchart:

| Name | Kind | What it does |
|---|---|---|
| `peskin4(r)` | device function | 1D 4-point delta $\phi(r)$, support $\lvert r\rvert < 2$; 3D delta = $\phi(r_x)\phi(r_y)\phi(r_z)$ |
| `DeltaStencil<Dim>(X)` | device struct | the $4^{d}$ cells around marker **X** and their weights $\phi\phi(\phi)$; shared by interpolation and spreading, so both use the same delta |
| `wrap_far(v, n)` | device function | periodic index for any distance (markers are not wrapped, a body may move several periods) |
| `IbmMoments` | kernel | 1. streaming with plain bounce-back, then `density_momentum()` and `velocity()` ([moments.md](moments.md)): ρ and **u₀** without the IBM force, in the box around a body |
| `IbmInterpolate` | kernel, per marker | 2. interpolate velocity, compute ΔF_m, accumulate F_m |
| `IbmSpread` | kernel, per marker | 3. spread ΔF_m w_m to the cells (atomic adds) |
| `IbmMove` | kernel, per marker | 4. rigid motion: $\mathbf{X}_m \leftarrow \mathbf{c} + \mathbf{V} + R(\mathbf{X}_m - \mathbf{c})$ |
| `IbmBodyForce` | reduction over markers | $-\sum_m \mathbf{F}_m w_m$ of one body and its moments (spring-mounted bodies) |

In `solver_bodies.hpp` ([solver.md](solver.md)): `add_ibm_body()`,
`set_spring()`, `ibm_forcing()`, `ibm_move()`, `spring_step()` and `ibm_force()`.

## Force on the body: `ibm_force(b, centre)`

$$
\mathbf{F}_{body} = -\sum_m \mathbf{F}_m w_m + V_b \frac{\Delta\mathbf{V}}{\Delta t},
\qquad
\mathbf{T}_{body} = -\sum_m (\mathbf{X}_m - \mathbf{x}_c)\times\mathbf{F}_m w_m .
$$

The second term is the inertia of the fluid inside the body (Uhlmann 2005).
With a body force $\mathbf{G}$, subtract $\mathbf{G}V_b$ to get the drag.

## Spring-mounted bodies: `spring.hpp`

`SpringBody` holds the dynamics of one body along its free axes: mass $m$,
damping $c$, stiffness $k$, displacement $x$ and velocity $v$.
Turning about the centre is one more axis, with the moment of inertia, the angle and the
torque. `step(F, dt, dx, A)` advances them by Newmark's average-acceleration rule
under the force and torque $F - A\,(q' - q)$ at the new velocity $q' = (v', \omega')$ and
returns the displacement and the angle of the step. It knows nothing about the grid,
so the same code serves the [refined solver](refined_ibm.md#spring-mounted-bodies),
where a body moves with the time step of its level.

`spring_coupling()` in `spring_coupling.hpp` finds $F$ and $A$ and is used by both
solvers. Per step, `spring_step()` (called at the end of `ibm_forcing()`, before
stream–collide):

| Step | Code | |
|---|---|---|
| 1 | `IbmBodyForce`, `IbmInnerSum` | $F_{ibm} = -\sum_m \mathbf{F}_m w_m$ at the old velocity and $S + J$, the momentum that the fluid inside gains in the step ($J$: components 4 to 6 of `IbmMoments`), both with their moments about the centre |
| 2 | 4 × (`IbmInterpolate`, `IbmSpread`) with `IbmAtRest` | the marker forces for the velocity 1 in a fluid at rest; again for the angular velocity 1 of a body that turns |
| 3 | `IbmBodyForce`, `IbmInnerSum` | $R$ and $S_R$, the same sums for the forces of 2 |
| 4 | `SpringBody::step(F, 1, dx, A)` | $F = F_{ibm} + S + J$, $A = -(R + S_R)$ (both as forces on the body); gives $x, \theta, v', \omega'$ |
| 5 | `IbmAddResponse`, `IbmSpread` | the marker forces and the force field at $v'$ |
| 6 | `body.s.V = dx` (free axes), upload | `IbmMove` moves and turns the markers by `dx`; then `body.s.V = v'`, `body.s.W = ω'` |
| 7 | `history.push_back()` | displacement, velocity, $F_h$, angle, angular velocity, torque |

A spring-mounted body also has markers of a small weight deep inside
(`add_inner_markers()`), which damp the sound in the fluid there.

Bodies without a spring take none of these steps (bit-identical results).
Equations, stability and references:
[methods §13.1](../methods.md#131-spring-mounted-bodies-fluidstructure-interaction).

## Debugging tips

- Fluid leaking through the body: too few iterations or markers too far
  apart (spacing must stay below about one cell).
- Drag a few % too high: check the retraction (without it the body acts
  about half a cell larger).
- A sudden start in a small periodic box makes the force oscillate (sound
  waves); average over time.
- A spring-mounted body whose amplitude grows without bound: check
  $m^* = m / V_b$ (checked down to 0.5) and that the mass is per unit length
  in 2D (lattice units, density 1).
