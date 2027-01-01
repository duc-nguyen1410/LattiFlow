# Equations and their terms

You write down your equations, then switch on each term with one call. This page
lists every term that LattiFlow can solve and the call of `Simulation` that adds
it. Each call takes the coefficient in front of the term, in SI units or in
dimensionless units, whichever your equations use.

```{image} equations_map.png
:alt: The momentum equation and the scalar equation, with a box at each term that names the call of Simulation that sets it
:width: 100%
:target: ../_images/equations_map.png
```

*Every term with the call that sets it, all methods or arguments of `Simulation`.
Leave a call out and its term is zero. Click the picture to enlarge it.*

## The equations

$$
\begin{aligned}
\frac{\partial \mathbf{u}}{\partial t} + \mathbf{u}\cdot\nabla\mathbf{u} ={}&
-\frac{1}{\rho}\nabla p + \nu\nabla^2\mathbf{u}
+ \underbrace{\mathbf{a}}_{\text{force}}
+ \underbrace{\sum_i \mathbf{b}_i (C_i - C_{i,0})}_{\text{buoyancy}} \\
&- \underbrace{\mathbf{f}\times\mathbf{u}}_{\text{Coriolis}}
- \underbrace{\mathbf{r}\,\mathbf{u}}_{\text{drag}}
- \underbrace{\sigma\,(\mathbf{u} - \mathbf{u}_t)}_{\text{sponge}}
\end{aligned}
$$

$$
\nabla\cdot\mathbf{u} = 0
$$

$$
\frac{\partial C_i}{\partial t} + \mathbf{u}\cdot\nabla C_i = \kappa_i\nabla^2 C_i
+ \underbrace{q_i}_{\text{source}}
- \underbrace{\mathbf{G}_i\cdot\mathbf{u}}_{\text{background gradient}}
- \underbrace{\sigma\,(C_i - C_{i,t})}_{\text{sponge}}
$$

There can be up to four scalars $C_i$ (temperature, salinity, dye, ...). The
flow is weakly compressible: the speeds must stay small against the sound speed
of the method, which the choice of the time step takes care of
([physical units](../units-guide.md)).

## Terms of the momentum equation

| Term | Call | Coefficient |
|---|---|---|
| viscosity $\nu\nabla^2\mathbf{u}$ | `Simulation(..., viscosity=nu)` | $\nu$ |
| viscosity that depends on the shear rate, a scalar or the position, $\nabla\cdot(\nu(\nabla\mathbf{u} + \nabla\mathbf{u}^T))$ | `sim.set_viscosity(f)` | [your function](own-terms.md) or a [ready law](ready-formulas.md) |
| uniform force $\mathbf{a}$ | `sim.set_body_force((ax, ay))` | acceleration |
| mean pressure gradient | `sim.set_body_force(pressure_gradient=(gx, gy))` | pressure per length |
| force that depends on position, time, velocity or a scalar | `sim.set_body_force_field(...)` | acceleration per cell, or [your function](own-terms.md) |
| buoyancy $\mathbf{b}\,(C - C_0)$ | `sim.add_scalar(kappa, buoyancy=(bx, by), reference=C0)` | $\mathbf{b}$, e.g. `(0, 1)` in free-fall units |
| buoyancy from gravity | `sim.set_gravity((0, -g))` and `sim.add_scalar(kappa, expansion=beta, reference=C0)` | $g$ and $\beta$ |
| buoyancy towards or away from a centre | `sim.add_scalar(kappa, buoyancy=f)` | a function of the position |
| Coriolis force $-\mathbf{f}\times\mathbf{u}$ | `sim.set_rotation(f)`, in 3D also `sim.set_rotation((fx, fy, fz))` | Coriolis parameter, twice the rotation rate |
| Coriolis force that changes with $y$ (beta plane, 2D) | `sim.set_body_force_field(acceleration=lf.formula(g))` | `g(y, u, v)` returns `(f(y) * v, -f(y) * u)` ([guide](own-terms.md)) |
| vortex force of surface waves $(\nabla\times\mathbf{u}_s)\times\mathbf{u}$ and $-\nu\,d^2\mathbf{u}_s/dz^2$ (3D, [guide](../source-sponge-guide.md#8-wind-and-waves-on-a-flat-surface)) | `sim.set_stokes_drift(lambda z: (us, vs))` | Stokes drift $\mathbf{u}_s(z)$; $\mathbf{u}$ is then the Lagrangian mean |
| wind stress on a free-slip face | `sim.set_boundary("z+", "free_slip", stress=(tx, ty))` | force on the fluid per area |
| drag $-r_x u_x,\ -r_y u_y$ | `sim.set_drag((rx, ry))` | one rate per component |
| force of a strong magnetic field along $y$ (2D) | `sim.set_drag((Q * nu, 0))` | Chandrasekhar number $Q$ |
| background flow $\mathbf{U}(\mathbf{x})$, kept against viscosity | `Simulation(..., background_velocity=...)`; walls that move with it: `sim.set_boundary(face, "wall", total=False)` | a function of position |
| sponge $-\sigma\,(\mathbf{u} - \mathbf{u}_t)$ | `sim.set_sponge(rate, velocity=ut)` | $\sigma(\mathbf{x})$ from `sim.sponge_ramp(...)` |

## Terms of a scalar equation

Give each scalar a name: `sim.add_scalar(kappa, name="T")`. Every call that takes a
scalar takes the name, and `sim["T"]` is the field.

| Term | Call | Coefficient |
|---|---|---|
| diffusion $\kappa\nabla^2 C$ | `sim.add_scalar(kappa)` | $\kappa$ |
| eddy diffusion $\nabla\cdot(\nu_t/Pr_t\,\nabla C)$ with the eddy viscosity $\nu_t$ of the Smagorinsky model ([guide](../scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model)) | `Simulation(..., smagorinsky=Cs)` and `sim.add_scalar(kappa, turbulent_prandtl=Pr_t)` | turbulent Prandtl number $Pr_t$, for salt the turbulent Schmidt number |
| source $q$, uniform or per cell | `sim.add_scalar(kappa, source=q)`; `sim.set_scalar_source("T", ...)` changes it during a run | scalar unit per time |
| reaction $R$, which depends on the scalars | `sim.set_reaction("T", f)` | [your function](own-terms.md) or a [ready law](ready-formulas.md) |
| background gradient: $C = \mathbf{G}\cdot\mathbf{x} + C'$, solved for $C'$ | `sim.add_scalar(kappa, background_gradient=(Gx, Gy))` | $\mathbf{G}$ |
| latent heat $-L\,\partial\varphi/\partial t$ of [ice that melts and freezes](ice.md), with the share of water $\varphi$ | `sim.add_ice(region, temperature="T", latent_heat=L)` | latent heat $L$ over the heat capacity of the water |
| sponge $-\sigma\,(C - C_t)$ | `sim.set_sponge(rate, scalars={"T": Tt})` | the same $\sigma(\mathbf{x})$ as for the velocity |

**Drag or sponge?** Both slow the flow. A *drag* is part of your equations and
acts in the whole domain. A *sponge* is not part of them: it is a layer next to an
open boundary that absorbs waves and vortices before they reach it.

**Source or sponge?** A *source* adds a fixed amount per time. A *sponge* pulls
towards a target value, harder the further away the solution is.

## Boundary conditions

```{image} domain_map.png
:alt: A flow domain with inlet, outlet, walls, body, refined cells and sponge layer, with a box at each that names the call of Simulation that sets it
:width: 100%
:target: ../_images/domain_map.png
```

*A domain and the calls that set its faces, the body in it, the finer cells and
the start.*

Domains with curved walls, such as a bend or a pipe: [Domains](domains.md).

`sim.set_boundary(face, kind, ...)` with the face `"x-"`, `"x+"`, `"y-"`, `"y+"`
(3D also `"z-"`, `"z+"`). Axes are periodic where `Simulation(..., periodic=)`
says so.

| Condition | Call |
|---|---|
| no slip | `sim.set_boundary("y-", "wall")` |
| moving wall | `sim.set_boundary("y+", "wall", velocity=(U, 0))` |
| contact angle of [two fluids](two-phase.md#the-contact-angle-at-a-wall) at a wall, in degrees | `sim.set_boundary("y-", "wall", contact_angle=60)` |
| stress-free wall (free slip, symmetry plane), no flow through | `sim.set_boundary("y-", "free_slip")`; `"stress_free"` and `"symmetry"` are other names for it |
| wall moving or heated in time | `sim.set_boundary("y-", "wall", velocity=lambda t: (U * np.cos(w * t), 0), scalar={"T": lambda t: np.sin(w * t)})`; the same for inlets ([units guide](../units-guide.md#walls-inlets-and-bodies-that-depend-on-time)) |
| slip length | `sim.set_boundary("y-", "partial_slip", slip_length=b)` |
| given velocity (inlet) | `sim.set_boundary("x-", "velocity", velocity=(U, 0))` |
| given pressure | `sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)` |
| open outlet | `sim.set_boundary("x+", "outflow")` |
| scalar: given value | `scalar=1.0` in the same call |
| scalar: given flux | `scalar=q, scalar_bc="flux"` |
| scalar: exchange with the surroundings | `scalar=C_out, scalar_bc="robin", scalar_transfer=h` |
| surface of [ice that melts slowly](ice.md#flat-ice-that-melts-slowly): $T = T_m(S)$, the heat from the water melts the ice, the meltwater has no salt | `sim.add_ice("y+", temperature="T", salt="S", latent_heat=L, melting_point=f)` |

With several scalars, give the values by name: `scalar={"T": 1.0, "S": 0.0}`. All
kinds and their accuracy: [walls, inlets and outlets](../boundaries/boundary-guide.md).
Bodies in the flow: [bodies](bodies.md), also [warm ones](scalars.md#a-shape-that-is-warm-or-gives-heat).

## Initial conditions

| Start | Call |
|---|---|
| velocity | `sim.set_velocity(...)`: a vector, an array or a function of position |
| scalar | `sim.set_scalar(values, "T")`; `initial=` of `add_scalar` for a constant |
| small random noise | `sim.add_noise(velocity=1e-3, scalars=1e-3)` |

Set forces, drag and rotation before the initial state.

## Results

| Field | Call |
|---|---|
| velocity, pressure, density | `sim["u"]`, `sim["p"]`, `sim["rho"]` |
| scalar added with `name="T"` | `sim["T"]` |
| on a level of a refined grid, or with the background added | `sim.velocity(level=0)`, `sim.scalar("T", total=True)` |

## An example: your equations, then the script

A layer of fluid heated from inside, with friction, between two cold plates:

$$
\begin{aligned}
\frac{\partial\mathbf{u}}{\partial t} + \mathbf{u}\cdot\nabla\mathbf{u} &=
-\nabla p + \nu\nabla^2\mathbf{u} + T\,\mathbf{e}_y - r\,\mathbf{u},\\
\frac{\partial T}{\partial t} + \mathbf{u}\cdot\nabla T &= \kappa\nabla^2 T + q,
\end{aligned}
$$

with $T = 0$ and $\mathbf{u} = 0$ at $y = 0$ and $y = 1$, periodic in $x$.

```python
import lattiflow as lf

nu, kappa = 0.004, 0.004          # viscosity and diffusivity
r = 0.05                          # friction
q = 0.02                          # heating

sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=48, ref_velocity=0.5,
                    viscosity=nu, density=1.0, periodic=(True, False))
sim.add_scalar(kappa, buoyancy=(0, 1), source=q, name="T")    # kappa lap T + q,  and T e_y
sim.set_drag(r)                                               # - r u
sim.set_boundary("y-", "wall", scalar={"T": 0.0})
sim.set_boundary("y+", "wall", scalar={"T": 0.0})
sim.add_noise(scalars=1e-3)
sim.run(time=60.0)
print(f"highest temperature {sim['T'].max():.3f}; without flow q / (8 kappa) = {q / (8 * kappa):.3f}")
```

## What is not available

- A diffusivity that varies in space, other than the eddy diffusivity of
  `turbulent_prandtl` with the Smagorinsky model.
- The induced magnetic field, and the magnetic force in 3D.
- Some pairs of features in one run: [what works together](combinations.md).

## Which models take your own units, and which run on a refined grid

`Simulation` takes your own units (SI or dimensionless) and a refined grid with
`refine=[...]`. Models without a `Simulation` form are set up with
`Solver(...)` in lattice units; with `Solver(..., refine=[...])` the grid is refined.

| Model | Own units (`Simulation`) | Refined grid |
|---|---|---|
| Flow, scalars and every term on this page, bodies at rest | yes | yes |
| [Moving, spring-mounted and free bodies](bodies.md) | yes | yes |
| [Dye and grains](particles.md) | yes | yes |
| [Ice that melts and freezes](ice.md) | yes | yes, with [small cells at the ice](ice.md#small-cells-only-at-the-ice); [flat ice](ice.md#flat-ice-that-melts-slowly) on every level |
| [Porous media](porous-media.md) | yes | yes |
| [Two-phase flow](two-phase.md) | yes | yes, with [small cells around the interface](grid-refinement.md#two-fluids-small-cells-around-the-interface) |
| [Optimization (adjoint)](../workflows/adjoint-usage.md) | not yet | not yet |
| [Steady states and stability](../workflows/ecs-usage.md) | not yet | yes |

Where each term works (regular grid, refined grid, MPI, CPU and GPU):
[models at a glance](features.md). Two-phase flow and porous media have their own
pages, each with a picture like the ones above: [two-phase](two-phase.md),
[porous media](porous-media.md). Formulas and
accuracy of sources, sponge, drag and rotation:
[source and sponge guide](../source-sponge-guide.md).
