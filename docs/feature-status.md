# Feature status

This page says which features of LattiFlow are stable, which are experimental
and what is not included, in the version of the documentation you are reading.

- **Stable**: a test in the repository checks the feature against a number: an
  exact solution, a published value, or another configuration of LattiFlow.
  The test file is named in each row.
- **Experimental**: the feature runs, but it has no such test, or the test
  covers too little, or an open issue affects it. Results and interface may
  change. The row says what is missing.
- **Not included**: the feature does not exist in this version.

How to read the tables:

- **Solver**: *uniform* is `Solver` on one device, *refined* is
  `RefinedSolver`, *MPI* is the uniform solver on several ranks. MPI is paused:
  what the tables say about it was last tested with 0.3.1 ([MPI guide](mpi-guide.md)).
- **Interface**: C++, Python, or both. MPI runs are driven from C++ only.
- **Backed by**: files in `tests/` (C++, run by `ctest`) and in
  `python/tests/` (run by `pytest`). A script in `docs/` or `examples/`
  reproduces a number but is not run by the test suites; it is named after
  the tests. "no test" means that no test in these two folders checks the
  feature.
- A stable feature is stable for the cases that its tests cover. The
  "Limits" column names what is outside.

The evidence behind each row, with line numbers and tolerances, is in the
[feature catalogue](feature-catalogue.md). Open issues are in
[Known issues and limits](known-issues.md).

## The notice for experimental features

The Python package prints a notice the first time an experimental feature is
used in a session. It is a Python warning of the category
`lattiflow.ExperimentalWarning`. It is given once per feature. It names the
feature and gives the address of this page.

`import lattiflow` alone gives no notice, and a run that uses only stable
features gives none.

To silence the notice:

```python
import warnings, lattiflow as lf
warnings.simplefilter("ignore", lf.ExperimentalWarning)
```

To turn it into an error, for example in a test suite, use `"error"` in place
of `"ignore"`.

These calls give the notice:

| Call | Experimental feature |
|---|---|
| `Solver(..., smagorinsky=Cs)` or `RefinedSolver(..., smagorinsky=Cs)` with `Cs > 0` | Smagorinsky LES |
| `Solver(..., equilibrium="corrected")` | Corrected equilibrium of D3Q19 |
| `add_geometry(mesh, spring=...)` of a 3D `Solver` or `RefinedSolver` | Spring-mounted body in 3D |
| `add_scalar(..., expansion=...)` or `set_buoyancy` with a non-zero expansion on a 3D solver | Buoyant convection in 3D |
| `RefinedSolver.add_geometry(mesh)` on a 3D solver | Immersed body on a refined grid in 3D |
| `lattiflow.ecs.FlowMap(solver)` with a 3D solver | Exact coherent structures in 3D |
| `lattiflow.optimize.topology_optimize` | Topology optimization |
| `lattiflow.heat.heat_topology_optimize` | Heat-sink optimization |

Some experimental features give no notice, because the call is the same as for
a stable feature:

- two-phase flow with a moving interface: `add_phase_field` is also the call
  for the stable cases at rest;
- Floquet multipliers: `lattiflow.ecs.stability` is also the call for steady
  states;
- shape optimization: it is a script, and the functions of `lattiflow.shape`
  that it calls are the stable shape adjoint.

The C++ interface gives no notice.

## Stable

### Lattices and precision

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| D2Q9 lattice (2D) | uniform, refined, MPI | C++, Python | `test_taylor_green.cpp`, `test_boundaries.cpp` | |
| D3Q19 lattice (3D, default) | uniform, refined, MPI | C++, Python | `test_taylor_green.cpp`, `test_boundaries.cpp`, `test_refined_3d.cpp` | |
| D3Q27 lattice (3D) | uniform, refined, MPI | C++, Python | `test_taylor_green.cpp`, `test_boundaries.cpp`, `test_refined_3d.cpp` | No MRT collision on this lattice. Not tested with MPI. |
| Single precision | uniform, refined, MPI | C++, Python | `test_taylor_green.cpp` | The mass drifts by 1e-5 to 1e-4 over long runs. Not tested with MPI. |

### Collision models

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| BGK collision | uniform, refined, MPI | C++, Python | `test_taylor_green.cpp`, `test_boundaries.cpp`; scripts `docs/turbulence/taylor_green_re1600.py`, `docs/turbulence/channel_re180.py` | The wall position of bounce-back depends on the relaxation time. Turbulent channel at Re_τ = 180 ([page](turbulence/channel_re180.md)): the peak of the streamwise intensity is 6 % above the spectral reference and does not converge with the grid; cause open. |
| TRT collision | uniform, refined, MPI | C++, Python | `test_collision.cpp`, `test_collision_pairs.cpp`, `test_collision.py`, `test_refined_stability.cpp` | Λ has an upper bound for a relaxation time below 0.6 (another one for two fluids on a refined grid, none for two fluids on a uniform grid). |
| MRT collision | uniform, refined, MPI | C++, Python | `test_collision.cpp` | D2Q9 and D3Q19 only. Not tested with MPI. |
| HRR collision | uniform, refined | C++, Python | `test_collision.cpp`, `test_collision.py`, `test_refined_hrr.cpp`, `test_two_buoyant_scalars.py` | Not with MPI, not with LES. In a porous zone a shear wave with drag agrees with TRT to 0.1 %; no other validation there. |

### Forcing and flow boundaries

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Uniform body force | uniform, refined, MPI | C++, Python | `test_boundaries.cpp`, `test_velocity_output.py` | A force changed during a run starts at the same time on every level. |
| Periodic edges | uniform, refined, MPI | C++, Python | `test_taylor_green.cpp` | |
| No-slip wall | uniform, refined, MPI | C++, Python | `test_boundaries.cpp` | |
| Moving wall | uniform, refined, MPI | C++, Python | `test_boundaries.cpp`, `test_outflow.py` | |
| Velocity inlet, uniform | uniform, refined, MPI | C++, Python | `test_boundaries.cpp` | |
| Inlet velocity profile (array or function) | uniform, refined, MPI | C++, Python | `test_boundaries.cpp`, `test_boundary_types.py`, `test_refined.cpp` | |
| Inlet amplitude that varies in time | uniform, refined | C++, Python | `test_boundaries.cpp`, `test_boundary_types.py`, `test_refined_parity.py` | `run_probes` refuses it with an error. |
| Pressure outlet | uniform, refined, MPI | C++, Python | `test_boundaries.cpp` | Reflects sound. |
| Pressure outlet or inlet by extrapolation (`pressure_extrapolated`) | uniform, refined | C++, Python | `test_boundaries.cpp`, `test_refined_parity.py` | For a relaxation time close to 1/2. Reflects sound. The density holds at the centre of the boundary cell. |
| Pressure inlet | uniform, refined | C++, Python | `test_boundaries.cpp`, `test_boundary_types.py`, `test_refined_parity.py` | |
| Convective outflow | uniform, refined | C++, Python | `test_boundaries.cpp`, `test_outflow.py`; script `docs/boundaries/cylinder_outflow.py` | Needs a velocity inlet. In a sheared flow the profile is distorted in the last half channel height before the outlet (issue 6). |
| Zero-gradient outlet | uniform, refined, MPI | C++, Python | `test_boundaries.cpp`, `test_refined.cpp` | First order. For outflows without a pressure gradient along the flow. |
| Free slip (symmetry) | uniform, refined, MPI | C++, Python | `test_boundaries.cpp`, `test_boundary_types.py` | Flat walls on grid lines. |
| Partial slip (Navier) | uniform, refined, MPI | C++, Python | `test_boundaries.cpp`, `test_boundary_types.py` | Flat walls. Use TRT. |

### Scalar boundaries

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Fixed value | uniform, refined, MPI | C++, Python | `test_scalar.cpp` | |
| Zero flux (adiabatic) | uniform, refined, MPI | C++, Python | `test_scalar.cpp` | |
| Fixed flux | uniform, refined, MPI | C++, Python | `test_boundaries.cpp`, `test_boundary_types.py`, `test_refined.cpp`, `test_refined_api.py`, `test_fv_walls.py` | Lattice scalars and finite-volume scalars (these not with MPI). The flux is per link: on staircase walls it is not the true area. |
| Robin (convective wall) | uniform, refined, MPI | C++, Python | `test_boundaries.cpp`, `test_boundary_types.py`, `test_refined_api.py` (refined: a slab with the level interface across and along the walls), `test_fv_walls.py` | Lattice scalars and finite-volume scalars (these not with MPI). |
| Scalar outflow | uniform, refined, MPI | C++, Python | `test_scalar.cpp`, `test_outflow.py` | First order. |

### Bodies and geometry

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Geometry input: polygons (2D), STL meshes (3D), `sphere`, `circle` | uniform, refined | C++, Python | `test_geometry.py` | |
| Flow inside a closed surface, `add_geometry(..., fluid="inside")` | uniform, refined | C++, Python | `test_fluid_inside.py` | Blocks without fluid are left out on a refined grid, except with adaptive refinement, two fluids and staircase walls. |
| Openings of such a surface: `Simulation.add_opening` (speed or pressure, in any direction), `Solver.mark_opening` | uniform, refined | C++, Python | `test_openings.py`; script `examples/branching_vessel.py` | A flat round cut. The place of the opening is right to one cell. |
| Flow rate through an opening or a boundary, `flow_rate` (C++ `boundary_flow`) | uniform, refined | C++, Python | `test_openings.py` | Exact for the populations. With an opening the pressure in `force` counts from its reference, 0 at rest. Interpolated curved walls lose a little fluid: 0.7 % in a bent pipe 12 cells across, nothing with `method="staircase"`. |
| Value or flux of a scalar on a shape at rest, `add_geometry(scalar=, scalar_bc=)`, and the heat that it gives, `scalar_flux` | uniform, refined | Python (`Simulation`); `scalar_flux` also `Solver`, `RefinedSolver` and C++ | `test_shape_scalar.py` | Steady conduction between two circles, T = 1 and 0: largest error 1.4 % at an inner radius of 7.3 cells and 0.8 % at 14.5, the heat right to 0.7 %; a fixed flux is per area of the shape, its heat right to 0.5 % there; for single circles up to 3 % too large at a radius of 7 to 10 cells, 1.2 % from 12 cells on, and 4 to 7 % where cell centres lie exactly on the circle. `scalar_flux` is the change of the total to rounding, also with a flow past a staircase body; at a level face the grid itself loses or gains a little of a lattice scalar ([known issue 66](known-issues.md)). Mean Nusselt number of a cylinder in a stream, Pr 0.7, 48 cells per diameter: 2.454 and 3.267 at Re 20 and 40 (published 2.463 and 3.278, [arXiv 2403.02293](https://arxiv.org/abs/2403.02293)), 5.16 at Re 100 (published 5.02 and 5.09), `examples/heated_cylinder.py`. The surface follows the cell faces. Not for moving shapes, porous ones or `method="ibm"`; a flux not with `method="staircase"`. |
| Shear stress on the surface of a shape, `Simulation.surface_shear_stress` | uniform, refined | Python | `test_openings.py` | Shapes at rest. Round pipe, steady: mean stress 6.5, 1.7 and 0.9 % too small with 8, 16 and 32 cells across. A layer of a beating flow needs about 3 cells. |
| Interpolated bounce-back, static bodies | uniform, refined | C++, Python | `test_geometry.cpp`, `test_refined_curved.cpp`, `test_simulation_refined.py` | On a refined grid the surface must lie inside one level (an error names the place otherwise) and the body is added before `build()`. 3D there: one sphere, against the uniform solver. |
| Staircase bodies | uniform, refined | C++, Python | `test_geometry.py` (cells of the body), `test_boundaries.cpp` (the wall rule) | First-order wall position. No test checks the drag: `test_geometry.cpp` prints it. |
| Immersed boundary, static body | uniform, refined | C++, Python | `test_ibm.cpp` | |
| Immersed boundary, prescribed motion | uniform, refined | C++, Python (`Solver` in lattice units, `Simulation` in SI units) | `test_ibm.cpp`, `test_ibm.py`, `test_units_bodies.py` | |
| Spring-mounted body, 2D | uniform, refined | C++, Python (`Solver` in lattice units, `Simulation` in SI units) | `test_ibm.cpp`, `test_ibm.py`, `test_refined_ibm.cpp`, `test_refined_ibm.py`, `test_units_bodies.py`; script `examples/viv_cylinder.py` | Mass ratio 0.5 or more, checked without flow against the exact solution of the linear flow equations; 12 cells per diameter or more. Refined: the whole path must lie inside one level (checked every step). |
| Body that the flow turns, 2D: `spring=dict(inertia=, torsion=)` | uniform, refined | C++, Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_body_turns.py` (exact frequency, angular momentum of body and fluid, shift and turn together, restart) | Alone or with a shift. Checked for inertia ratios of 0.1 to 10 and with an ellipse in shear flow (methods §13.1), whose period is a few per cent too long at 8 cells per half axis. Not for porous shapes, not in 3D. |
| Free body, 2D and 3D: `add_geometry(shape, density=)` with `set_gravity` | uniform, refined | C++, Python (`Solver`, `RefinedSolver` with the density over that of the fluid, `Simulation` in kg/m³) | `test_free_bodies.py` (momentum of body and fluid, Euler's equations of a heavy brick, level one against the fine grid, restart, stop near a wall) | Density ratio 0.5 or more. No contact model: the run stops within about two cells of a wall or three of another body. Settling sphere: methods §13.1. Not for porous shapes, not with `buoyancy=` of a scalar (use `expansion=`). |

### Scalars, buoyancy and porous media

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Passive scalars (up to 4) | uniform, refined, MPI | C++, Python | `test_scalar.cpp`, `test_scalar.py` | |
| Finite-volume scalars (`add_scalar(..., scheme="fv")`: MUSCL with a limiter, keeps the bounds; `scheme="weno5"`: WENO5-Z; `lf.FiniteVolume` for others; `bounds=(lower, upper)`: limits for any of them), for sharp scalars at high cell Peclet number; mixed with lattice scalars | uniform, refined | C++, Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_weno.cpp`, `test_weno_inner.cpp`, `test_flow_flux.cpp`, `test_weno_scalar.py`, `test_fv_scalar.py`, `test_scalar_schemes.py`, `test_scalar_bounds.py`, `test_refined_parity.py`, `test_fv_walls.py` | Every rule for a scalar at a boundary, resting bodies and sponge layers; not with immersed bodies, porous zones, the adjoint or MPI; `lattiflow.ecs` on uniform grids only; checkpoints on `RefinedSolver` only. Diffusivity at most 1/(4 dim 2^L), L the finest level. A constant stays constant to round-off; the kept total is the sum of rho C, which at level edges follows the mass error of the flow. `"weno5"` can leave the bounds unless `bounds` are given; what a source, a wall with a given flux or the initial values put outside them is not cut off, with `"fv"` too. `"fv"` damps small waves that the flow carries through the grid: a loss below 1 % per wavelength travelled needs about 50 cells per wavelength, with `"weno5"` 13. Growth of salt fingers at Le 100 and 2230 within 0.6 % of linear theory from 64 cells per unit length and viscosity 1/6 on. The lattice scheme costs less and is accurate enough where the grid resolves the scalar (cell Peclet number below about 20). |
| Natural convection (Boussinesq), 2D | uniform, refined, MPI | C++, Python | `test_convection.cpp`, `test_buoyancy.py`, `test_refined.cpp`, `test_mpi.cpp` | |
| Double-diffusive convection, 2D | uniform | C++, Python | `test_convection.cpp` | |
| Force term of first order (`forcing="first_order"`): no false stress in a steady flow at a large time step | uniform, refined | C++, Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_force_term.py`, `test_force_term.cpp` | For steady or slowly changing flow under a force that differs from place to place, with TRT or MRT; no gain with BGK. Refused with HRR, two fluids, the adjoint and MPI. |
| Body force per cell (`set_body_force_field`) | uniform, MPI, refined | C++, Python (`Solver` and `RefinedSolver` in lattice units, `Simulation` in SI units) | `test_body_force_field.py`, `test_refined_sources.cpp`, `test_mpi.cpp` | Steady; in `Simulation` also a function of time (next row). With immersed (IBM) bodies on the regular and on refined grids. Not with a phase field or the adjoint. Not in a checkpoint. |
| Body force and scalar source from a formula (`lattiflow.formula` in `set_body_force_field` and `set_scalar_source`); buoyancy as a function of position (`add_scalar(buoyancy=)`) | uniform, refined | C++, Python (`Solver` in lattice units, `Simulation` in SI units) | `test_force_formula.py`, `test_refined_formula.py` | At most 64 operations per component. The force can read the velocity and the scalars, a source the position and the time only. Not with a phase field, `lattiflow.ecs` or the adjoint |
| Walls (velocity, scalar value or flux), inlets, pressure and prescribed body motion as Python functions of time | uniform, refined | Python (`Simulation`) | `test_units_time_walls.py` | Oscillating wall and wall temperature: second order against the exact solution. Uniform along a wall; an inlet can have a profile in time. Not with `run_probes`, the adjoint or `lattiflow.ecs`. |
| Body force and scalar source as Python functions of time, or of position and time | uniform, refined | Python (`Simulation`) | `test_units_functions.py` | Second order in time against exact solutions. A function of position and time is slow on a GPU when evaluated at every step (`every=`). Not with `run_probes`, the adjoint or `lattiflow.ecs`. |
| Scalar source terms (constant, proportional to the velocity, per-cell field) | uniform, MPI, refined | C++, Python (`Solver` and `RefinedSolver` in lattice units, `Simulation` in SI units) | `test_source_sponge.cpp`, `test_source_sponge.py`, `test_mpi.cpp`, `test_refined_sources.cpp`, `test_refined_source_sponge.py` | Not with the adjoint. `lattiflow.ecs` takes a steady source (`test_ecs.py`, `test_ecs_refined.py`). Refined: rates per level-0 time step; a field is a function of position or an array on the level-0 grid. |
| A scalar on cells 2 or 4 times finer than those of the flow (`finer=` of `add_scalar`) | uniform, refined, with adaptive refinement too | C++, Python (`Solver`, `Simulation`) | `test_finer_scalar.py`, `test_refined_finer.py`, `test_ice.py` | `weno5` without bounds and turbulent Prandtl number. Walls, free-slip and periodic sides, no inlet or outlet. With ice in salt water on a regular grid. A wave has the error of a grid that is as fine for everything; a freezing front gains less. No restart file on a regular grid, not in `lattiflow.ecs` |
| Reactions of scalars (`set_reaction`): a formula of the scalars and the position, or a law of `lattiflow.reactions` | uniform, refined | C++ (`Formula`), Python (`Solver` in lattice units, `Simulation` in SI units) | `test_reaction.py`, `test_reaction_fv.py`, `test_refined_formula.py` | At most 64 operations for all scalars together. Lattice or finite-volume scalars; in a solver with both only the finite-volume ones react, with each other. A run warns above a rate of 1 per time step. Not with `lattiflow.ecs` or the adjoint |
| Ice in fresh or salt water that melts and freezes (`add_ice`, `liquid_fraction`) | uniform, refined, with adaptive refinement too | C++, Python (`Solver` in lattice units, `Simulation` in SI units) | `test_ice.py` | Exact fronts in 1D: mean error 0.03 to 0.07 cells, with the conductivity of real ice up to 0.38 cells (first order); in salt water up to 0.06 cells. The salinity needs a finite-volume scheme; no other scalars. Strong freezing of salt water makes needles that the grid does not resolve (a warning). No restart file with salt on a regular grid. On refined grids the surface must stay on the finest level; adaptive refinement puts it there; there not with a viscosity formula, a sponge, a drag, a rotation or a force that differs from cell to cell. Not with two fluids, bodies with interpolated walls, porous zones, sources of the temperature or the adjoint. Melting under convection at a Rayleigh number of 10⁶ against two papers: heat flux 1.1 % and effective Rayleigh number 3 % below Toppaladoddi (2021), height of the water at the end within 2 % of Purseed et al. (2020). A flat surface at rest stands on the edge of a cell (known issues, section 3). No comparison with an experiment yet. |
| Flat ice at a wall (`add_ice` with a face, `melting_rate`) | uniform, refined, with adaptive refinement too | C++, Python (`Solver` in lattice units, `Simulation` in SI units) | `test_flat_ice.py` | Exact solution in 1D: error of the melting rate 0.05 % (melting) and 0.15 % (freezing) with 64 cells; linear shear with heat and salt over the ice: within 0.33 % of a separate solution with 48 cells, also when the salt moves once in many steps; heat and salt that the water loses are what the wall takes, to round-off on a regular grid. The volume of the melt water is not added and no heat goes into the ice. Not with an eddy diffusivity (`turbulent_prandtl`), ice of a region, two fluids or the adjoint. No comparison with a published case yet. |
| Viscosity of each cell from a formula (`set_viscosity`): shear rate, scalars, position | uniform, refined | C++ (`Formula`), Python (`Solver` in lattice units, `Simulation` in SI units) | `test_viscosity.py`, `test_refined_formula.py` | At most 64 operations. The shear rate is that of the step before. Not with LES, HRR, finite-volume scalars, porous zones, two fluids, `lattiflow.ecs` or the adjoint |
| Sponge layers (velocity and scalars relaxed to constants or profiles) | uniform, MPI, refined | C++, Python (`Solver` and `RefinedSolver` in lattice units, `Simulation` in SI units) | `test_source_sponge.cpp`, `test_source_sponge.py`, `test_mpi.cpp`, `test_refined_sources.cpp`, `test_refined_source_sponge.py` | Rate below 2 per time step (refined: per level-0 time step). Not with moving (IBM) bodies, a phase field or the adjoint; in `lattiflow.ecs` only a sponge that relaxes the velocity alone. The density is not relaxed. |
| Drag with a rate per velocity component (`set_drag`) and Coriolis force (`set_rotation`) | uniform, refined | C++ (`Sponge::directions`, `Sponge::rotation`), Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_source_sponge.py` | Below 2 per time step. A drag not with a sponge layer (a rotation: see the row on the sponge with a rotation). Not with moving (IBM) bodies, a phase field or the adjoint; not with porous zones, except a drag equal in every component. Constant in space, except a rotation with one vector per plane of z (3D, uniform grid). MPI: not tested. |
| Wind stress on a free-slip face (`set_boundary(face, "free_slip", stress=...)`), 2D and 3D | uniform, refined (fixed boxes, adaptive) | C++ (`Boundary::stress`), Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_boundaries.cpp`, `test_stokes_drift.py`, `test_refined_ocean.py` | Added to the populations that the face reflects: a linear shear flow is exact in every cell (MRT: up to an error of order u²). Steady and uniform. On a refined grid the same number on every level; exact with a level edge parallel to the face, an error of the level coupling where an edge crosses it ([known issues](known-issues.md), NN); not with two fluids |
| Stokes drift of surface waves (`set_stokes_drift`, `stokes_drift`): Craik-Leibovich vortex force and viscous term for a steady drift u_s(z), 3D; in lattice units a Coriolis parameter per plane (`Solver.set_rotation` with an array `(nz, 3)`) | uniform, refined (fixed boxes, adaptive) | C++ (`Solver::set_rotation_profile`, `RefinedSolver::set_rotation_profile`), Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_stokes_drift.py`, `test_refined_ocean.py` | Validated on laminar layers (Ekman layer with waves) and on Langmuir cells against a spectral solution; Langmuir turbulence compared with Oceananigans ([guide](source-sponge-guide.md), §8.6). Vertical faces: walls or free slip. A sponge layer relaxes the Eulerian mean. On a refined grid every level takes the differences of the drift on its own cell size. Not with `set_drag`, bodies, porous zones, a phase field, the adjoint or MPI: these raise an error. |
| Sponge layer together with a rotation (`set_sponge` with `set_rotation` or `set_stokes_drift`), 3D | uniform, refined (fixed boxes, adaptive) | C++ (`set_sponge` with `set_rotation_profile`), Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_stokes_drift.py`, `test_refined_ocean.py` | The two forces are solved together with the velocity; the target belongs to the sponge alone. Not with `set_drag`, in 2D or with MPI: these raise an error. |
| Background velocity held against viscosity (shear layers) | uniform, refined | Python (`Simulation`) | `test_background_velocity.py` | Steady profile. |
| Random noise on the start (`add_noise`) | uniform, refined | Python (`Simulation`) | `test_add_noise.py` | Size, seed, zero divergence, fading at walls and equal noise on both grids tested on the CPU |
| Porous zones (Darcy, Brinkman, Forchheimer) | uniform, refined, MPI | C++, Python | `test_porous.cpp`, `test_porous.py` | A zone must lie inside one refinement level. Not tested with MPI. |
| A shape filled with a porous zone, `add_geometry(shape, porosity=...)` | uniform, refined | Python (`Solver` and `RefinedSolver` in lattice units, `Simulation` in SI units) | `test_porous_shapes.py`, `test_refined_api.py` (refined in 3D), `test_units_two_phase.py` (SI units) | On the refined solver the shape goes before `build()` and must lie inside one level. `boundary_force(id)` / `force(id)`: the drag of the fluid on the medium and the pressure on its solid part, on both solvers. Any order with bodies on `Solver`. In `Simulation` the boundaries go before the zones. |
| A porous shape that moves or sits on springs, `add_geometry(shape, porosity=..., velocity=..., angular_velocity=..., spring=...)`, `set_body_motion` | uniform, refined (fixed blocks and adaptive refinement) | C++ (`Solver::move_porous`, `RefinedSolver::move_porous`), Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_porous_motion.py`, `test_porous_motion_refined.py` | On a refined grid the shape lies on one level, as an immersed body, and its edge is one cell of that level wide. Not with checkpoints, sponge layers, finite-volume scalars, two fluids, the adjoint. The spring mass is that of the solid matrix. With an eddy viscosity (LES) the pore term uses the rate of the molecular viscosity. 3D coverage from 2 x 2 x 2 samples per cell. |

### Two-phase flow

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Two-phase flow at rest or steady (phase field) | uniform, refined | C++, Python (`Solver` in lattice units, `Simulation` in SI units) | `test_multiphase.py`, `test_contact_angle.py`, `test_units_two_phase.py`, `test_refined_two_fluids.py`, `test_refined_two_fluids_3d.py` | Static drops and layered flow. Drops at rest on a flat wall with a contact angle from 30 to 150 degrees, within 2 degrees (`test_contact_angle.py`; interface 4 cells wide; in 3D at 150 degrees 5.3 off for a drop of radius 14 cells, 2.1 for 20 and 1.4 for 28); one angle per wall, no difference between an advancing and a receding edge. A moving edge, measured on liquid that is drawn into a gap of 20 cells: the pull is within 1 % of theory, the friction at the edge and the two ends equals 43 more cells of gap. On a refined grid the finest level holds the interface, with fixed boxes or with `set_adaptive_refinement` (row in the next table). Not with scalars, porous zones, pressure, outflow or zero-gradient boundaries, slip walls, velocity profiles, bodies (a staircase wall works), LES or probes. A velocity boundary of `Solver` lets in volume without its phase; `Simulation` refuses it. |
| The interface of two fluids moved by finite volumes (`add_phase_field(..., scheme="weno5")`), the flow by lattice Boltzmann | uniform, refined | C++, Python (`Solver`, `RefinedSolver` in lattice units, `Simulation` in SI units) | `test_multiphase.py`, `test_contact_angle.py`, `test_checkpoint.py`, `test_refined_two_fluids.py`, `test_refined_two_fluids_3d.py`, each with both schemes | Chosen with the first call. Mobility below 0.375 (D3Q27: 0.346) in cells and time steps of the finest level. The limits of the rows on two-phase flow hold for both schemes. |

### Refined solver

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Block refinement, 2D flow | refined | C++, Python | `test_refined.cpp`, `test_refined.py`, `test_refined_api.py`, `test_refined_rows.cpp` (on a CPU: rows of cells against single cells) | The refined solver has no adjoint and no MPI; the [grid refinement guide](user-guide/grid-refinement.md) lists what is not yet on refined grids. |
| Block refinement, 3D flow | refined | C++, Python | `test_refined_3d.cpp`, `test_refined.py`, `test_refined_rows.cpp` | As in 2D. |
| A refined grid from the inputs of a uniform one: `Simulation(..., refine=...)` in your own units, `Solver(..., refine=...)` in lattice units | refined | Python | `test_simulation_refined.py`: without boxes the uniform run (bit for bit), with boxes the same case on `RefinedSolver` with `build()` (bit for bit) | Resting bodies have interpolated walls; the surface must lie inside one level. Not yet: the calls that the [grid refinement guide](user-guide/grid-refinement.md) lists; they raise an error that says so. The blocks are fixed after the first step, unless they follow the flow (next row). |
| Adaptive refinement, the levels follow the flow or a scalar (`scalars=`): `Simulation(..., refine="adaptive")`, `Simulation.set_adaptive_refinement`, `RefinedSolver.set_adaptive_refinement` | refined | C++, Python | `test_follow.py` (error against the finest level everywhere, body and wake, restart), `test_refined_rebuild.py`, `test_refined_rebuild_walls.py` (mass, momentum and force the same before and after a change of the blocks), `test_refined_rebuild_models.py` (every moment of new blocks, for each collision model), the same in 3D in `test_follow_3d.py` and `test_refined_rebuild_3d.py`, `test_refined_layout.cpp`; with forces, scalars, layers and zones: `test_refined_rebuild_force.py`, `test_refined_rebuild_scalars.py`, `test_refined_rebuild_fv.py`, `test_refined_rebuild_sponge.py`, `test_refined_rebuild_porous.py` (the same blocks: the same bits; sums kept; rest stays rest; against the finest level everywhere); with bodies that move and a level for each shape: `test_follow_bodies.py`, `test_follow_bodies_3d.py` | Velocity and pressure, bodies at rest and moving (`"ibm"`, also on springs), body forces (uniform, per cell), scalars of every scheme, sponge layers, drag, rotation, Brinkman fields, porous zones (a zone stays on one level). Not with time averages: an error says so. The blocks around a shape are on `max_level` or on the level given for it (`add_geometry(..., max_level=)`) and go with a moving body; those beside an outlet other than `"pressure"` stay on the level of the start, and a body must keep away from them. |
| Two fluids whose interface the finest level follows: `add_phase_field` with `set_adaptive_refinement(max_level=)` | refined | C++, Python | `test_refined_two_fluids.py`: against the uniform grid with the cells of the finest level (one level: the same numbers to round-off; drops and layers at rest, a falling drop), the amount of each fluid is that of the start to round-off after each correction (every 8 steps of level 0); a short run of `examples/rising_bubble.py --adaptive` in `test_examples.py`. 3D: `test_refined_two_fluids_3d.py`, against the regular solver and against 2D | Walls, periodic sides, gravity, a uniform body force; BGK, TRT, MRT; bodies with `method="staircase"`. Not with scalars, other bodies, LES, HRR, sponge layers, time averages or checkpoints: an error says so. The rising bubble on both grids: [example page](examples/rising_bubble.md). |
| Scalars and buoyancy on refined grids | refined | C++, Python | `test_refined.cpp`, `test_refined_3d.cpp`, `test_refined.py` | Buoyancy is validated in 2D only. |
| Immersed boundary on refined grids, 2D | refined | C++, Python | `test_refined_ibm.cpp`, `test_refined_ibm.py` | Checked against the uniform solver. Prescribed motion or a spring mount. One level per body. |

### Parallel runs and devices

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| MPI (slab decomposition) | MPI | C++ | `test_mpi.cpp` | Checked bit for bit against one device. Built only with `LATTIFLOW_ENABLE_MPI`. The [MPI guide](mpi-guide.md), section 5, lists what runs under MPI. |
| OpenMP (CPU) | uniform, refined, MPI | C++, Python | every test | |
| CUDA (GPU) | uniform, refined, MPI | C++, Python | `test_taylor_green.cpp`, `test_collision.cpp`, `test_python.py` | A build without CUDA leaves the GPU checks out. |

### Output and restart

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| VTK output (`.vti`, `.pvd`) | uniform, MPI | C++, Python | `test_vtk.py`, `test_mpi.cpp` | Under MPI rank 0 writes one file. |
| VTK output for refined grids (`.vtm`) | refined | C++, Python | `test_refined.py`, `test_refined_state.py` | With derived fields (`extra=`). |
| Restart in memory (`populations`, `set_populations`) | uniform, refined, MPI | C++, Python | `test_python.py`, `test_refined_state.cpp`, `test_refined_state.py` | Refined grids: exact on one level; with more levels the run goes on close to the first one (the values exchanged between levels are derived again), and exactly with `interface_records` and `set_interface_records`. |
| Checkpoint and restart (`save_checkpoint`, `load_checkpoint`) | uniform, refined, MPI | C++, Python | `test_checkpoint.cpp`, `test_checkpoint.py`, `test_mpi.cpp` | With MPI the restart needs the same number of ranks. |
| Run manager (`lattiflow.runner`): schedules, callbacks, progress lines, blow-up check, VTK and NumPy output on a schedule, checkpoints with rotation, pickup, wall-clock limit | uniform, refined | Python | `test_runner.py` | Tested on the CPU with `Solver`, `RefinedSolver` and `Simulation` in 2D; the GPU cases of the test run only on a build with CUDA. The steps of a wall-clock schedule depend on the machine. A pickup does not restore what callbacks hold in Python, and the `.pvd` file of a `VtkSeries` lists the snapshots of the last job only. No time-averaged output; no NetCDF. |
| HDF5 output with an XDMF file for ParaView (`runner.H5Series`, `runner.load_h5`): one file per run, file and snapshot attributes, gzip compression, appending after a pickup | uniform, refined | Python | `test_runner_h5.py` | Needs `h5py` (`pip install "lattiflow[io]"`). Serial; no MPI. A refined grid is stored resampled on the uniform grid of its finest level, without the levels and blocks. Tested on the CPU with `Solver`, `Simulation` and `RefinedSolver` in 2D and 3D. The XDMF files of the four `Solver` and `Simulation` cases were opened in ParaView 6.2.0-RC1 with both of its XDMF readers, and the values read there equal the solver's; this check is not part of the automatic tests. A job killed while a snapshot is written can damage the file. |

### Post-processing

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Gradient, divergence, curl, Laplacian, vorticity | uniform, refined | C++, Python | `test_postprocess.cpp`, `test_postprocess.py`, `test_refined_post.cpp`, `test_refined_post.py` | Refined grids: first order next to a level interface, second order elsewhere. |
| Strain rate, dissipation, wall shear stress | uniform, refined | C++, Python | `test_postprocess.cpp`, `test_refined_post.cpp`, `test_refined_post.py` | |
| Vortex criteria (Q, lambda-2, Liutex, Omega, Delta) | uniform, refined | C++, Python | `test_postprocess.cpp`, `test_postprocess.py`, `test_refined_post.cpp`, `test_refined_post.py` | |
| Stream function (2D) | uniform, refined | Python | `test_postprocess.py`, `test_refined_post.py` | |
| Reductions (integral, mean, RMS, norm, maximum, plane average, flux, kinetic energy, enstrophy) | uniform, refined | C++, Python | `test_postprocess.cpp`, `test_postprocess.py`, `test_refined_post.cpp`, `test_refined_post.py` | |
| Nusselt and Sherwood numbers, buoyancy flux, thermal dissipation | uniform, refined | C++, Python | `test_postprocess.cpp`, `test_postprocess.py`, `test_refined_post.cpp`, `test_refined_post.py` | |
| Force and torque on bodies (`boundary_force`) | uniform, refined | C++, Python | `test_geometry.cpp`, `test_ibm.cpp`, `test_refined_force.cpp`, `test_refined_ibm.cpp`, `test_refined_force.py`, `test_refined_ibm.py` | Not correct on slip walls. Refined grids: bounce-back boundaries of the `build()` geometry (momentum exchange, value at the end of the level-0 step) and IBM bodies (mean over the sub-steps of the body's level), in level-0 units. Curved walls are interpolated there too. |
| Time averages, RMS, Reynolds stress | uniform, refined | C++, Python | `test_postprocess.cpp`, `test_postprocess.py`, `test_refined_post.cpp`, `test_refined_post.py`; script `docs/turbulence/channel_re180.py` | Refined grids: not stored in a checkpoint. |
| Spectra, PDFs, skewness, flatness (`lattiflow.post`) | uniform, refined | Python | `test_postprocess.py`, `test_refined_post.py` | |
| Time series, dominant frequency, Strouhal number | uniform | Python | `test_postprocess.py` | |
| Particles that follow the flow, without weight (`add_particles`) | uniform, refined | C++, Python (`Solver` in lattice units, `Simulation` in SI units) | `test_particles.py` | Second order in time. A curved wall of radius `R` cells lies for them about `dim / (8 R)` cells too deep. Immersed bodies (`method="ibm"`) are not walls for them. |
| Grains: small heavy or light particles that settle or rise (`add_particles(start, diameter=, density=)`) | uniform, refined | C++, Python (`Solver` in lattice units, `Simulation` in SI units) | `test_grains.py` | One way: the flow does not feel them. Diameter up to half a cell, particle Reynolds number up to 800, a warning beyond. No history force, no lift. They stay where they meet a wall. Not with two fluids, a viscosity per cell or a rotation. |
| Probes (`probe`, `run_probes`) | uniform, refined, MPI | C++, Python | `test_device_arrays.py`, `test_refined.cpp`, `test_mpi.cpp` | Cell values, no interpolation. |
| Zero-copy device arrays (DLPack) | uniform, refined | C++, Python | `test_device_arrays.py` | |

### Physical units

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Physical-units front end (`lattiflow.units`: `Simulation`, `Units`) | uniform, refined | Python | `test_units.py`, `test_simulation_refined.py` | |
| Names of fields in `Simulation`: `add_scalar(..., name="T")`, `sim["T"]`, `sim["u"]`, `sim["p"]`, `sim["rho"]`, names in `set_boundary`, `set_scalar`, `scalar`, `add_noise`, `set_scalar_source`, `set_sponge` | uniform, refined | Python | `test_field_names.py` | |
| Scalars in `Simulation`: `add_scalar` (diffusivity in m²/s), `set_scalar`, `scalar`, `set_boundary(..., scalar=..., scalar_bc=..., scalar_transfer=...)` with the flux (scalar unit × m/s) and Robin (transfer coefficient in m/s) rules, buoyancy (`expansion`, `set_gravity` in m/s²) | uniform, refined | Python | `test_units_scalar.py` | |
| Add-ons, ready formulas and inputs for one field: `bio`, `rheology`, `materials`, `chemistry`, `ecology`, `patterns`, `ocean`, `geo`, `atmosphere`, `energy`, `porous`, `microfluidics` | uniform, refined | Python (`lattiflow.<name>`), for `Simulation` in SI units | `test_addons.py`, `test_examples.py` | The limits of the call that takes the formula. Not included: drops |
| Table of combinations (`lattiflow.combinations.table()`): what runs together; the same table gives the errors | uniform, refined | Python | `test_combinations.py` | Pairs of features only |
| Analysis and ParaView files in SI units on `Simulation`: `integrate`, `mean`, `max`, `plane_average`, `flux_through`, `grad`, `q_criterion`, `wall_shear_stress`, `pdf`, `energy_spectrum`, `time_rms`, `probe`, `run_probes`, `write_vtk`, `vtk_series` and the others of the class | uniform, refined | Python; units of the files also C++ (`VtkOptions::units`) | `test_simulation_analysis.py` (each against a value known in SI units, the files read back) | The adjoint, `lattiflow.ecs` and populations stay in lattice units |
| Preflight checks (`lattiflow.check`): relaxation time, Mach number, lattice diffusivity of each scalar, memory, cell updates, grid | uniform, refined | Python | `test_preflight.py` | Reads the current velocity field only. No comparison with the free GPU memory. The grid check of a refined grid evaluates the geometry function of `build()` again. |

### Exact coherent structures (`lattiflow.ecs`)

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Newton–Krylov search for steady states, 2D | uniform, refined | Python | `test_ecs.py`, `test_ecs_refined.py`; script `examples/ecs_cylinder.py` (`--refine`) | Needs SciPy. Refined grids: not with the convective outlet (`"outflow"`). |
| Arnoldi stability of steady states, 2D | uniform, refined | Python | `test_ecs.py`, `test_ecs_refined.py`; scripts `docs/ecs/onset_rbc.py`, `examples/ecs_cylinder.py` | |
| Periodic orbits, 2D | uniform | Python | `test_ecs.py`; script `examples/ecs_cylinder_orbit.py` | |
| Travelling waves and symmetries (shift, reflection), 2D | uniform, refined | Python | `test_ecs.py`, `test_ecs_refined.py` | Refined grids: only where the refinement has the symmetry; the operators are tested, no travelling wave was computed. |
| Continuation in a parameter, 2D | uniform, refined | Python | `test_ecs.py`, `test_ecs_refined.py`; scripts `docs/ecs/cylinder_branches.py`, `docs/ecs/rbc_bifurcation.py` | A branch stops at a fold, with `arclength=True` it goes around it. |
| Bifurcations along a branch (`bifurcations`: fold, pitchfork, transcritical, Hopf) and the first point of the new branch (`switch_branch`), 2D | uniform, refined | Python | `test_ecs_branches.py` | The critical mode must be among the modes that `continuation` computes (`stability_kw`). Not: orbits with a second period, which begin on a branch of orbits. |
| Symmetries of a state (`find_symmetries`, `symmetry_distance`), several imposed at once (`symmetry=[R1, R2]`), 2D | uniform, refined | Python | `test_ecs_branches.py` | Mirrors and shifts; not those that change the sign of a scalar. Refined grids: shifts by half the length only. |
| Finite-volume scalars (`scheme="weno5"`, `"fv"` and the other schemes of `lf.FiniteVolume`) in the state of `FlowMap`, 2D: steady states, stability, travelling waves, continuation, period search | uniform | Python | `test_ecs_weno.py`, `test_weno_scalar.py` | `"weno5"` is the recommended scheme: the limiters of `"fv"` and `"fv-minmod"` are not smooth, so a multiplier can be wrong by 10⁻³ and Newton stops at a larger residual for some orbits ([ECS guide §2.7](ecs-guide.md#27-the-scheme-of-a-finite-volume-scalar)). The window of the scalar is fixed when the `FlowMap` is made and does not follow the flow afterwards; a flow too fast for the bounds of `"fv"`, `"fv-minmod"` and `"fv-upwind1"`, or of any scheme with `bounds` or `turbulent_prandtl`, is an error. Not on refined grids, not for `tangent`, `vector_jacobian` and `optimal_perturbation`. A shift by a part of a cell is not an exact symmetry: use `symmetry=` to fix the position of a steady structure. Period search: only a travelling wave seen from the box as a periodic orbit. |

### Adjoint

The gradients are checked against finite differences of the forward solver
and by dot-product tests ([decision 18](decisions.md)).

| Feature | Solver | Interface | Backed by | Limits |
|---|---|---|---|---|
| Gradient from `Simulation`, in its units (`Simulation.gradient`): steady, and over a time of an unsteady flow | uniform | Python | `test_simulation_gradient.py` (finite differences) | Those of the steady and the unsteady adjoint below. |
| Steady adjoint of the flow | uniform | C++, Python | `test_adjoint.cpp`, `test_adjoint.py` | BGK and TRT. |
| Unsteady adjoint, optimal perturbations | uniform | C++, Python | `test_unsteady_adjoint.cpp`, `test_unsteady_adjoint.py` | No scalars. |
| Scalar adjoint (heat, buoyancy) | uniform | C++, Python | `test_scalar_adjoint.cpp`, `test_scalar_adjoint.py` | Steady only. |
| Shape adjoint (marker positions, link fractions; `lattiflow.shape`) | uniform | C++, Python | `test_shape_adjoint.cpp`, `test_shape.py` | |

## Experimental

| Feature | Solver | Interface | Backed by | What is missing |
|---|---|---|---|---|
| Smagorinsky LES | uniform, refined, MPI | C++, Python | `test_collision_pairs.cpp`; `test_collision.cpp`, `test_collision.py`: stability and added viscosity only | Langmuir turbulence is compared with another LES code, Oceananigans ([page](examples/langmuir_turbulence.md)); no comparison with a direct simulation. No wall damping. Not tested with MPI. |
| Eddy diffusivity of scalars with the Smagorinsky model (`add_scalar(..., turbulent_prandtl=)`), for lattice and finite-volume scalars | uniform, refined | C++, Python (`Solver`, `RefinedSolver`, `Simulation`) | `test_eddy_diffusivity.py`, `test_scalar.cpp`: exact solutions (a wave across uniform shear, a scalar that follows the velocity, a steady flux between two walls), bounds and total, a run from a checkpoint | Checked against exact solutions, and in one turbulent flow with the `weno5` scalar ([Langmuir turbulence](examples/langmuir_turbulence.md)); there is no turbulent reference for the flux of the scalar itself. It does not make a lattice scalar stable where the flow is at rest. No wall damping, and the stratification does not enter. Not with MPI, the adjoint or `nusselt()`. |
| Corrected equilibrium of D3Q19 (`equilibrium="corrected"`) | uniform | C++, Python | `test_equilibrium.cpp`, `test_equilibrium.py`: moments of the equilibrium, no rolls from a pure streak | D3Q19 only. Not on a refined grid, not with MPI, two-phase flow or the adjoint. Validated on streaks about plane Couette flow and on its equilibrium EQ1 (BGK, TRT); with MRT a part of the error stays. |
| Reference state for `lattiflow.ecs` (`set_reference_state`) | uniform | Python (`Simulation`) | `test_reference_state.py`: the state 0 stays 0, results of the total flow unchanged, an error for a state that is not steady | Not on a refined grid, not with a finite-volume scalar. Used for the equilibria of plane Couette flow. |
| Spring-mounted body, 3D | uniform, refined | C++, Python | `test_refined_ibm.cpp`: a sphere on level 1 against the uniform grid | No 3D validation. |
| Buoyant convection, 3D | uniform, refined | C++, Python | no test; example `examples/convection3d.py` | No 3D reference value. |
| Two-phase flow with a moving interface, density ratio 10 | uniform, refined | C++, Python | short runs of the examples in `test_examples.py`; scripts `examples/rayleigh_taylor.py`, `examples/rising_bubble.py` | The benchmark is reproduced by a script, not by a test: rise velocity, circularity and centre of mass to 1 % with the default grid ([example page](examples/rising_bubble.md)). |
| Two-phase flow with a moving interface, density ratio 1000 | uniform, refined | C++, Python | a short run of `examples/rising_bubble.py --case 2` in `test_examples.py` | The first peak of the rise velocity is right from 64 cells across the bubble on; the thin tails that grow later need a finer grid ([example page](examples/rising_bubble.md)). |
| Immersed boundary on refined grids, 3D | refined | C++, Python | `test_refined_ibm.cpp`: one sphere, the whole grid on one level | No case with a body near a level interface. |
| Floquet multipliers of a periodic orbit | uniform | Python | `test_ecs.py`: a model equation only | The multipliers of a flow do not yet match the reference code. |
| Exact coherent structures in 3D | uniform | Python | `test_ecs.py`: reflection symmetry only | The equilibria EQ1 to EQ11 of plane Couette flow are compared with spectral references by scripts, not by a test ([page](examples/ecs_couette.md)). |
| Topology optimization (`lattiflow.optimize`) | uniform | Python | no test; script `docs/adjoint/double_pipe.py` | The benchmark is reproduced by a script, not by a test. |
| Shape optimization | uniform | Python | `test_examples.py` (short run of `examples/adjoint_shape.py`); script `docs/adjoint/shape_optimize.py` | The benchmark shape is not reproduced. |
| Heat-sink optimization (`lattiflow.heat`) | uniform | Python | no test; script `docs/adjoint/heat_sink.py` | The optimization does not converge. |

## Not included

| Feature | Use instead |
|---|---|
| MPI runs from Python | The C++ interface, see the [MPI guide](mpi-guide.md). |
| Refined solver on several MPI ranks | One device. |
| Under MPI: bodies, phase field, HRR, convective outflow, derived fields, reductions, time averages, device arrays | One device, or the features of the MPI guide, section 5.1. |
| HRR collision together with LES | BGK, TRT or MRT. |
| MRT collision on D3Q27 | D3Q19, or TRT. |
| Adaptive refinement with time averages | Boxes that stay during the run (`refine=`). |
| On the refined solver: `device=True`, `method="moments"`, averages of a derived field | The default method, NumPy results. |
| Adjoint with MRT, HRR, LES, a phase field or convective outflow; unsteady adjoint with scalars | BGK or TRT; the steady adjoint for scalars. |
| Zou–He and regularized boundaries; a velocity inlet by non-equilibrium extrapolation; non-reflecting boundaries; slip on curved walls | The boundaries of the [boundary catalogue](boundaries/boundary-guide.md). |
| For `add_geometry`: primitives other than circle and sphere; boolean operations; signed-distance input | A polygon, an STL mesh, or the cell masks of `lattiflow.geometry`. |
| Rotation of an STL mesh on input; repair of its holes | Prepare the mesh in another program. With `fluid="inside"`, a hole that is not flat is an error. |
| Output as `.vtp` surfaces, parallel `.pvti`; HDF5 output under MPI | `.vti`, `.vtm` and `.pvd` files; serial HDF5 with XDMF (a refined grid is stored on the uniform grid of its finest level). |
| A function that reads result files back | Checkpoints for restarts; a VTK reader for the output. |
| Probes with interpolation between cells | Cell values. |
| A command-line program | A Python or C++ script. |
| Compressible flow | Not available. `docs/compressible/` holds a design note only. |
