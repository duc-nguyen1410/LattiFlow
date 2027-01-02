# Models at a glance

What LattiFlow can compute. A card opens the page of its model. [What works together](combinations.md) says which
of them go into one run.

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} Flow and turbulence
:link: ../collision-guide
:link-type: doc
:img-top: ../pictures/model_flow.png
:img-alt: The surface of a turbulent sea with bright and dark streaks
:class-card: lf-model

One fluid, laminar or turbulent, in 2D and 3D. Four collision models and an eddy viscosity.
:::{card-footer}
`collision=`
:::
::::

::::{grid-item-card} Heat, salt and other scalars
:link: scalars
:link-type: doc
:img-top: ../pictures/model_scalars.png
:img-alt: A warm plume that rises from a heated floor
:class-card: lf-model

Up to four fields that the flow carries and that push the flow by buoyancy.
:::{card-footer}
`add_scalar`
:::
::::

::::{grid-item-card} Ice
:link: ice
:link-type: doc
:img-top: ../pictures/model_ice.png
:img-alt: Ice with a wavy lower surface above warm water that convects
:class-card: lf-model

Ice that melts and freezes, in fresh and in salt water.
:::{card-footer}
`add_ice`
:::
::::

::::{grid-item-card} Two-phase flow
:link: two-phase
:link-type: doc
:img-top: ../pictures/model_two_phase.png
:img-alt: A heavy fluid that sinks through a light one in fingers and drops
:class-card: lf-model

Two fluids with surface tension: bubbles, drops, a breaking dam.
:::{card-footer}
`add_phase_field`
:::
::::

::::{grid-item-card} Porous media
:link: porous-media
:link-type: doc
:img-top: ../pictures/model_porous.png
:img-alt: The wake behind a porous plate
:class-card: lf-model

Flow through a sponge, a bed of grains or a porous shape.
:::{card-footer}
`add_porous`
:::
::::

::::{grid-item-card} Bodies
:link: bodies
:link-type: doc
:img-top: ../pictures/model_bodies.png
:img-alt: The wake behind an ellipse that turns
:class-card: lf-model

Shapes, also from STL files: at rest, moving, on springs, turned by the flow, or falling.
:::{card-footer}
`add_geometry`
:::
::::

::::{grid-item-card} Dye and grains
:link: particles
:link-type: doc
:img-top: ../pictures/model_particles.png
:img-alt: Two spirals of dye in convection rolls
:class-card: lf-model

Points that go with the flow, and sand that sinks.
:::{card-footer}
`add_particles`
:::
::::

::::{grid-item-card} Your own terms
:link: own-terms
:link-type: doc
:img-top: ../pictures/model_own_term.png
:img-alt: A bright spiral wave on black
:class-card: lf-model

A reaction, a viscosity, a force or a source, written as a short Python function.
:::{card-footer}
`lattiflow.formula`
:::
::::

::::{grid-item-card} Refined and adaptive grids
:link: grid-refinement
:link-type: doc
:img-top: ../pictures/model_refined.png
:img-alt: A wake with small blocks of cells around its vortices
:class-card: lf-model

Small cells where they are needed. They can follow the flow.
:::{card-footer}
`refine=`
:::
::::

::::{grid-item-card} Optimization
:link: ../workflows/adjoint-usage
:link-type: doc
:img-top: ../pictures/model_adjoint.png
:img-alt: A slender body of least drag, with the circle it started from
:class-card: lf-model

Gradients of drag, pressure loss or heat, and shapes that improve them.
:::{card-footer}
`lattiflow.adjoint`
:::
::::

::::{grid-item-card} Steady states and stability
:link: ../workflows/ecs-usage
:link-type: doc
:img-top: ../pictures/model_steady.png
:img-alt: The unstable mode of a cylinder wake
:class-card: lf-model

Steady flows and orbits, also unstable ones, and where new ones begin.
:::{card-footer}
`lattiflow.ecs`
:::
::::

::::{grid-item-card} All terms of the equations
:link: equations
:link-type: doc
:img-top: ../pictures/model_equations.png
:img-alt: Terms of the momentum equation with the calls that set them
:class-card: lf-model

Forces, sources, rotation, drag, backgrounds, and the call for each.
:::{card-footer}
`Simulation`
:::
::::

:::::

## Feature table

| | |
|---|---|
| Flow lattices | 2D: **D2Q9** · 3D: **D3Q19** (default), **D3Q27** (option for fully turbulent flows) |
| Scalars | up to 4 advection–diffusion fields (temperature, salinity, concentration, dye) on **D2Q5** (2D) / **D3Q7** (3D), carried by the flow; fixed-value, zero-flux, outflow, fixed-flux and Robin (convective) boundaries; or, for a sharp scalar of very low diffusivity, finite volumes: second order with a limiter, which keeps a scalar between its bounds (`scheme="fv"`), or fifth-order WENO-Z (`scheme="weno5"`), also between given limits (`bounds=(0, 1)`), on regular and refined grids ([algorithm](../algorithms/weno_scalar.md)); on a regular grid also on cells 2 or 4 times finer than those of the flow ([how](scalars.md#finer-cells-for-the-salt-alone)) |
| Buoyancy | Boussinesq: scalars act back on the flow through gravity → natural, Rayleigh–Bénard and double-diffusive (thermohaline) convection; the density as a straight line, or the real one of seawater and of fresh water ([how](ready-formulas.md#the-sea-surface-ocean)) |
| Precision | double (default) or single, chosen at run time |
| Collision | BGK (default), TRT (D2Q9 / D3Q19 / D3Q27), MRT (D2Q9, D3Q19), HRR (hybrid recursive regularized, all three); optional Smagorinsky LES (not with HRR); both solvers (HRR: not MPI). Experimental: `equilibrium="corrected"` for D3Q19 on a regular grid |
| Boundaries | periodic, no-slip / moving walls, free slip (stress-free, symmetry), partial slip (Navier slip length), velocity inlet (uniform or per-cell profile, time-varying amplitude), pressure outlet or inlet, zero-gradient outlet; any cell can be a boundary ([guide](../boundaries/boundary-guide.md)) |
| Outflow | convective outflow (`"outflow"`): reflects 3.5 times less sound than the pressure outlet and keeps a wake shedding even 3 diameters behind a body ([guide](../boundaries/outflow-guide.md)) |
| Forcing | uniform body force plus per-cell buoyancy (Guo scheme); a force per cell; in `Simulation` a Python function of time, or of position and time ([how](../units-guide.md#forces-and-sources-that-depend-on-time)); walls, inlets and body motion as functions of time ([how](../units-guide.md#walls-inlets-and-bodies-that-depend-on-time)) |
| Your own terms | a reaction, a viscosity, a force, a source or a buoyancy as a Python function, evaluated in every cell on the GPU or CPU; regular and refined grids ([how](own-terms.md)) |
| Ready formulas | laws for blood, paint and mud, water and air, chemistry, plankton, patterns, the sea, the mantle, wind and smoke, heating, packed beds and small channels ([list](ready-formulas.md)) |
| Combinations | almost every feature works with every other one; the exceptions are in [one table](combinations.md) |
| Source terms and sponge layers | scalar sources (constant, proportional to the velocity, per-cell field), second order in time; sponge layers relaxing the velocity and the scalars to constants or profiles, solved exactly per cell; uniform solver, also with MPI, and `RefinedSolver` ([guide](../source-sponge-guide.md)) |
| Rotation and drag | Coriolis force about any axis (`set_rotation`); a drag with a rate per velocity component (`set_drag`), e.g. the force of a strong magnetic field in 2D; uniform and refined grids ([all terms](equations.md)) |
| Wind and waves on a flat surface | the stress of a wind on a free-slip face (`set_boundary(..., stress=)`, 2D and 3D) and the Stokes drift of surface waves (`set_stokes_drift`: Craik-Leibovich vortex force, 3D); uniform and refined grids ([guide](../source-sponge-guide.md#8-wind-and-waves-on-a-flat-surface)) |
| Bodies | STL meshes (3D) and polygons (2D): static bodies with interpolated bounce-back; flow inside a shape, with openings in any direction ([domains](domains.md)); moving bodies (prescribed translation + rotation) with the immersed boundary method; spring-mounted bodies (fluid–structure interaction, mass–spring–damper on chosen axes); bodies that the flow turns (2D) and bodies that fall or rise freely ([how](bodies.md)); shapes that are warm or give heat ([how](scalars.md#a-shape-that-is-warm-or-gives-heat)); force and torque |
| Dye and grains | points that go with the flow, and small spheres with a weight that sink or rise, with inertia and a drag that holds up to a Reynolds number of 800; uniform and refined grids ([how](particles.md)) |
| Ice | melting and freezing with latent heat; the conductivity and heat capacity of ice; salt that lowers the melting point and stays in the water; uniform grids, and refined grids that follow the surface of the ice; flat ice as a wall, which tells how fast it melts ([how](ice.md)) |
| Porous media | REV-scale porous zones (Guo & Zhao 2002 Brinkman–Forchheimer): porosity, permeability, Ergun or custom Forchheimer drag; mixed with clear fluid, walls, scalars and buoyancy; both solvers. A shape filled with a zone in one call, `add_geometry(shape, porosity=..., permeability=...)`, one call per shape (polygons, STL; both solvers; in your own units with `Simulation`); with `velocity`, `angular_velocity` or `spring` the porous shape moves like a body, and `force(id)` gives the drag on its solid matrix. Pore-scale: solid grains as wall cells |
| Two-phase flow | conservative phase field (Allen–Cahn) + velocity-based hydrodynamics (Fakhari et al. 2017): density ratio up to 1000, surface tension, gravity, a contact angle for each wall ([how](two-phase.md#the-contact-angle-at-a-wall)); the interface moved by lattice Boltzmann or by finite volumes ([which one](two-phase.md#finite-volumes-for-the-interface)); uniform grids, and refined grids whose finest level follows the interface ([how](two-phase.md#small-cells-only-around-the-interface)), in 2D and 3D; in your own units with `Simulation` |
| Grid refinement | separate `RefinedSolver` (D2Q9, D3Q19, D3Q27): block-structured refinement, blocks of 16^d (or 32^d, 64^d) cells, any number of levels, boxes and automatic refinement around chosen boundaries, local time stepping; adaptive refinement, in which the levels follow the flow or [a scalar such as salt](grid-refinement.md#small-cells-where-a-scalar-changes-quickly) and the blocks around a moving body go with it ([how](grid-refinement.md#adaptive-refinement)); scalars and buoyancy included; bodies with an interpolated wall, and immersed (IBM) bodies with prescribed motion or on springs ([guide](../refined-ibm-guide.md)) |
| Exact coherent structures | `lattiflow.ecs` (Python): steady states by Newton–Krylov with a hookstep trust region, linear stability by Arnoldi, parameter continuation with the bifurcations along a branch and the step to the new branch, symmetries of a state; on uniform and refined grids; with lattice scalars, and on uniform grids with finite-volume scalars (best with `scheme="weno5"`); Krylov vectors stay on the GPU when CuPy is installed |
| Adjoint and optimization | `Simulation.gradient()`, in the units of the simulation, and `Solver.adjoint()` (Python): discrete adjoint of the uniform solver (BGK / TRT, walls, inlets, outlets), steady gradients of drag, pressure drop, dissipation, flow rate or a velocity target with respect to a Brinkman design field; scalars and Boussinesq buoyancy with a per-cell diffusivity design field and heat objectives (Nusselt number, heat rate, mean or point temperature); topology optimization with MMA (`lattiflow.optimize`, `lattiflow.heat`); unsteady adjoint of time-averaged objectives with binomial checkpointing (`Solver.unsteady_adjoint()`), exact tangent and transpose of the N-step map for `lattiflow.ecs`; shape sensitivities with respect to IBM marker positions and interpolated bounce-back link fractions (`lattiflow.shape`) |
| Devices | CUDA GPU and OpenMP CPU, **chosen at run time** in the same build |
| Interfaces | Python package `lattiflow` (NumPy in/out) and C++ library |
| Shapes on the grid | `lattiflow.geometry` (Python): masks and id arrays for `Solver.geometry`: rectangle, box, circle, sphere, ellipse, polygon, a channel with walls, inlet and outlet in one call, random porous media (overlapping or packed grains, target porosity, fixed seed), STL import ([guide](../geometry-guide.md)) |
| Plotting | `lattiflow.viz` (Python, optional: `pip install lattiflow[viz]`): Matplotlib plots of speed, vorticity, streamlines and scalar fields, a convergence plot and an animation, from NumPy or device arrays ([guide](../viz-guide.md)) |
| Checks before a run | `lattiflow.check(sim)` (Python): findings with a suggested fix before a long run: relaxation time near 0.5 or large, Mach number, memory, number of cell updates, too few cells between walls; for `Solver`, `RefinedSolver` and `Simulation` ([how](preflight.md)) |
| Run manager | `lattiflow.runner` (Python): the time loop with schedules (every N steps, every T of simulated time, every W seconds of wall-clock time, at given steps or times), callbacks, progress lines, a check for a blow-up, VTK and NumPy output on a schedule, automatic checkpoints with rotation, pickup after an interruption, a wall-clock limit for batch jobs ([how](running.md)) |
| Analysis | derived fields, vortex criteria, integrals and means over a box, profiles, spectra, time averages, points in time: one call each, in SI units with `Simulation` ([which call for what](post-processing.md)) |
| Output | VTK ImageData (`.vti`, binary) + `.pvd` time series for ParaView / VisIt, in SI units with `Simulation` ([how](paraview-output.md)) |
| Checkpoint and restart | `save_checkpoint()` / `load_checkpoint()`: the full state in one binary file; a restarted run continues bit for bit; both solvers and MPI ([how](checkpoint.md)) |
| Validation | Taylor–Green, Poiseuille, Couette, lid-driven cavity (Ghia), inlet/outlet channel, cylinder shedding; scalar diffusion, advection–diffusion, conduction, conservation; heated cavity (de Vahl Davis), Rayleigh–Bénard and salt-finger onset; Laplace law, layered Poiseuille, Rayleigh–Taylor, rising bubble (Hysing) |

## Highlights

- **Dynamical-systems tools built in.** Newton–Krylov for steady states and
  periodic orbits, Arnoldi stability, continuation in a parameter and
  symmetries ([ECS guide](../ecs-guide.md)), all running the solver itself on
  the GPU. The cylinder wake's Hopf point comes out at Re 45.7 against 46.05
  from a spectral-element code.
- **As fast as the hardware allows.** Single-precision GPU runs reach 97–98 % of
  the memory-bandwidth limit on large grids ([GPU guide](../gpu-guide.md)).
- **One code for CPU and GPU.** The same source runs on CPUs (OpenMP)
  and GPUs (CUDA) through Kokkos. MPI is paused ([MPI guide](../mpi-guide.md)).
- **Reproducible.** CPU and GPU give bit-identical populations on the tested
  cases, and the refined solver matches
  the uniform one bit for bit when nothing is refined.
- **Gradients and optimization.** A discrete adjoint of the solver gives
  gradients of drag, pressure drop, dissipation or flow rate with respect to
  a design field or the shape of a body, and drives topology and shape
  optimization ([adjoint guide](../adjoint-guide.md)).
- **Python and C++ on equal terms.** NumPy in and out, and GPU fields handed to
  CuPy or PyTorch without a copy.
- **Analysis where the data are.** Derivatives, vortex criteria, time averages,
  spectra and probes are computed on the device
  ([post-processing guide](../post-guide.md)).
- **Broad physics in one solver.** BGK, TRT, MRT and HRR collisions with LES,
  convective outflow, scalars with buoyancy, ice that melts and freezes, porous
  media, two-phase flow (phase field), dye and grains, bodies by interpolated
  bounce-back or immersed boundaries (moving, on springs, or falling freely), and
  refined grids with adaptive refinement, whose levels follow the flow.
- **Documented down to the derivations.** Guides derive each method and every
  command in them runs from a fresh clone; the numbers come from committed
  scripts.

## The method in one paragraph

BGK lattice Boltzmann with pull streaming fused into the collision kernel
(one read and one write of the populations per time step, two buffers),
textbook populations f_i (double precision by default), Guo forcing, half-way
bounce-back walls, anti-bounce-back pressure outlets, interpolated
bounce-back for curved bodies, the immersed boundary method for moving
bodies, Guo–Zhao porous zones, and block-structured refinement with
moment-based level coupling, fixed or following the flow.
