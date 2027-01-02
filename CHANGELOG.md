# Changelog

All notable changes to LattiFlow are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[semantic versioning](https://semver.org/). The first release is 0.1.0.

## Unreleased (towards 0.7.0)

### Added

- **Gradients from `Simulation`**: `sim.gradient(objective)` gives the derivative of an objective with respect to the
  resistance of every cell, the inlet and outlet values and the diffusivity, in the units of the simulation; with `time=` it is the
  gradient over a time of an unsteady flow. The builders of `lattiflow.adjoint` take the simulation in place of the solver.
- **Bifurcations**: `ecs.bifurcations(branch)` finds folds, pitchforks, transcritical and Hopf bifurcations along a branch of
  `ecs.continuation` and computes more points until the place is known; `ecs.switch_branch` gives the first point of the branch that begins there.
- `ecs.find_symmetries` lists the mirrors and shifts of a solution, `ecs.symmetry_distance` tells whether two solutions are copies of each
  other, and `symmetry=` of `newton`, `stability` and `continuation` takes a list of symmetries.
- The writers of `lattiflow.runner` (`.npz` and HDF5) take the names of scalars: `fields=["T"]`.
- Pictures on pages that had only text: the words of the method at their places on the grid (glossary); the first run of the quick start for
  students with its computed profile (`docs/pictures/first_channel_run.py`); and on the Methods pages one step of the ice, of a grain, of two
  fluids and of Newton's method, two fluids on a refined grid, a restart, the stored populations, and the four ways to read a refined grid;
  the window of a finite-volume scalar, and what a block gets when the grid changes during a run; in the longer tutorials TRT and its wall, the moments of MRT and their rates, the small
  steps of an immersed body on a fine level, the four kinds of bifurcations, the
  eddy viscosity of a cell, and the bytes that a cell update moves; the adjoint of a time step; a scalar about a background gradient; the
  balance of a finite-volume scalar at the edge between two levels; wind and waves on a flat surface; a pulse of pressure that meets
  an outlet; what the collision HRR keeps and drops; why the interface between two fluids keeps its
  width, what the viscosity does inside it, and why the pressure in a drop is higher.
  The way from molecules to nine numbers in a cell opens the longer tutorial on the method, and `docs/methods.md`
  shows the force on a cell, a Newton step and two fluids beside their equations. The tutorial on the adjoint shows
  why one run backward replaces one run for each cell. The tutorial on exact coherent structures shows states as points and runs as
  lines, and how many steps one run of Newton's method should take.
- How to cite LattiFlow: the readme and the page "How to cite" (`docs/resources/citing.md`) give its DOI on Zenodo, 10.5281/zenodo.25783574, and an
  entry for BibTeX.
- The page Validation (`docs/resources/validation.md`) opens with eight figures that compare results with published ones; the page on physical
  units has the picture of its topic in four sections.
- Page "Models at a glance" (`docs/user-guide/features.md`, before: "Features at a glance"): one card with a picture and the call for each model.
- The quick start for students shows each of the seven notebooks as a card: a picture of its flow, what it teaches, and what it is compared
  with. A click opens the notebook.

### Changed

- The site is sorted by topic. The user guide has five groups: set up a case, models, grid and speed, run and look at results, optimize and
  analyse. The longer tutorials fold out below their topic in the menu, and the Methods pages stand in groups with the same names. A line
  below the title links the pages of a topic: guide, tutorial, theory, code, example, validation. Validation is in the top menu, and its table
  is sorted by topic. The search leaves out the records of the project. Every page keeps its address.

### Fixed

- Adaptive refinement: a boundary that becomes an outlet during a run keeps its level beside it, as one made before the run does.
- An immersed body whose position is no longer finite stops the run with an error that names the body. Before, the run went on with NaN.
- A run that stops with an error, for example because a body nears a wall, counts the steps before it: `sim.time` and the times of
  `body_history` are right afterwards (known issue 69).
- Inputs that are NaN or infinite are refused with an error that names the input: velocities, density, scalars, sources, buoyancy.
- A source whose strength changes in time (`set_scalar_source` with a function of time) sends only its rate after the first step, not the
  whole field, and clearing the force field of bodies no longer waits for the GPU.
- A formula that is wider than the text goes on in a new line (`mathjax4_config` in `docs/conf.py`). Before, 90 formulas on 33 pages were cut
  off at the edge of the text, and 315 on a phone. The systems of equations on the example pages have one
  equation in each row.
- The 14 notebooks and their pages show their 33 figures again. Since 0.5.0 a warning of Matplotlib stood in place of each.
  `notebooks/run_notebooks.py --save` now keeps the figures also where `MPLBACKEND=Agg` is set, and the strict build of the pages stops when a
  cell draws a figure and none is stored.

## 0.6.0 (2027-01-01)

### Added

- Ice that melts and freezes in fresh or salt water: `Simulation.add_ice(region, temperature=, salt=, latent_heat=,
  melting_point=, conductivity=, heat_capacity=)` and `Simulation.liquid_fraction()` (C++ `Solver::add_ice`). The ice is a wall for the flow and
  conducts heat; its shape follows from the run, and the heat is kept to round-off. With `salt=` the melting
  point can fall with the salinity (`lambda S: -0.057 * S`), freezing leaves the salt in the water, and all salt is kept. 2D and 3D,
  no other scalars, on regular grids and, in fresh water, on refined grids: with `refine="adaptive"` the finest level
  follows the surface of the ice; with boxes refine the region where ice melts or freezes, because the surface must stay on the finest level. A run warns when strong freezing makes needles of ice that the grid does not resolve.
  Melting under convection against two papers at a Rayleigh number of 10⁶: Toppaladoddi (2021), heat flux 1.1 % and effective Rayleigh number 3 %
  below; Purseed et al. (2020), height of the water at the end within 2 %.
  On a regular grid the force can be a formula of the temperature and the salinity, for water that is densest near 4 °C.
- Example `melting_ice.py`: ice above warm water, fresh or salty.
- Flat ice: `sim.add_ice("z+", temperature="T", salt="S", latent_heat=80.0, melting_point=lambda S: -0.057 * S)` makes a wall the surface of
  ice that melts slowly and stays in place. The temperature and the salinity on it follow from the melting, and `sim.melting_rate("z+")`
  gives its speed (m/s, negative where water freezes). Regular, refined and adaptive grids, also with `finer=`. For water up to about 1 K above
  the melting point; the volume of the melt water is not added (C++: `Solver::add_ice` with the id of a wall, `Solver::melting_rate`).
- Adaptive refinement that follows a scalar: `sim.set_adaptive_refinement(scalars={"S": 0.1})` makes the cells small where S changes by more
  than 0.1 across a cell, alone or beside the rule of the vorticity (C++: `AdaptiveRefinement::scalars`).
- Ice in salt water on refined grids: `sim.add_ice(..., salt="S")` with `refine=`, also with adaptive refinement.
- A scalar on finer cells than the flow: `S = sim.add_scalar(D, scheme="weno5", finer=2)` (or 4), for salt, whose layers are much
  thinner than those of heat and momentum. The flow, the other scalars and the output get the mean over the finer cells, ice the
  salt beside it; `sim.scalar(S, finer=True)` and `sim.coordinates(finer=2)` give the values on the finer cells and their
  positions. Mass, a constant scalar and the total are kept to round-off. 2D and 3D, on regular and refined grids, with walls, free-slip or periodic
  sides, without `bounds` and `turbulent_prandtl` (C++: `finer` of `Solver::add_scalar`, `Solver::finer_scalar`).
- Particles that follow the flow (tracers): `dye = sim.add_particles(start)` with the start points in metres, then `dye.positions()`
  and, for ParaView, `dye.write_vtk(path)` (`Solver.add_particles`, `Solver.particle_positions` in cells; C++ the same names). They move
  with the velocity between the cells, second order in time, on regular and refined grids, adaptive refinement included; they do not
  enter walls and bodies at rest, and stay where they leave the domain through an outlet. In checkpoints. Not with porous zones, `set_brinkman`,
  the adjoint or `lattiflow.ecs`, which raise an error. Example `dye_in_convection.py`.
- Grains that settle or rise: `sand = sim.add_particles(start, diameter=1e-4, density=2650.0)` with `sim.set_gravity(...)`. Small
  spheres with drag (Stokes, with the correction of Schiller and Naumann up to a particle Reynolds number of 800), weight, inertia and added
  mass; the flow does not feel them. The time step can be much longer than their response time. They stay where they meet a wall.
  Regular and refined grids, adaptive refinement included; in checkpoints. A warning says when a grain is too large or too fast for the law. Not
  with two fluids, `set_viscosity`, `set_rotation` and `buoyancy=` of `add_scalar` (use `expansion=`). Example `settling_grains.py`.
- A run and `lattiflow.check` warn when a force formula has a large constant part, which between walls changes only the pressure, but on the
  lattice also the density (more than 5 % across the box). The warning says which number to subtract.
- Example `dam_break.py`: water and air as two fluids, the front against measurements; up to Re 4000 with 128 cells across the column.
  `--width` runs it in 3D, in a channel with side walls: at Re 500 the front is 6.8 % behind the measurements on average (2D: 4.9 %).
- Heat on shapes: `Simulation.add_geometry(shape, scalar={"T": 1.0})` holds a scalar at a value on the surface of a shape at rest, and
  `scalar_bc="flux"` with it gives a flux per area of the shape, in the units and with the sign of `set_boundary`. Lattice and
  finite-volume scalars, 2D and 3D, regular and refined grids. Moving and porous shapes raise an error, and so does a flux with
  `method="staircase"`.
- `Simulation.scalar_flux(body, "T")`: the heat, or amount of a scalar, that a shape or wall at rest gives to the fluid per unit time,
  positive into the fluid (`Solver.scalar_flux`, `RefinedSolver.scalar_flux` in lattice units; C++ `Solver::scalar_flux`). It is what the
  time step itself exchanges with the wall, as the mean over the last steps, because the flux of one step can jump. A run that does not ask for it has no extra cost. The mean Nusselt number of a warm cylinder
  (Pr 0.7) is within 0.4 % of published values at Re 20 and 40 from 48 cells per diameter on, and 1 to 4 % above them at Re 100.
- Example `heated_cylinder.py`: the heat that a stream carries away from a warm cylinder, on a refined grid, against published values.
- Bodies that the flow turns, in 2D: `add_geometry(shape, spring=dict(inertia=, torsion=))` with the moment of inertia and the spring
  against turning (default 0: it turns freely), alone or together with a shift (`mass=`, `stiffness=`, `dof=`). `body_history()` has
  `angle`, `angular_velocity` and `torque` too. Regular and refined grids, adaptive refinement and checkpoints included; not for porous
  shapes. C++: `SpringMount::inertia`, `SpringMount::torsion`.
- Bodies that fall or rise freely, in 2D and 3D: `add_geometry(shape, density=1120.0)` (kg/m³) with the gravity of `set_gravity()`. The
  body shifts and turns by its weight and the force of the fluid, about every axis in 3D; `body_history()` returns the path. No model
  for contact: the run stops with a message within about two cells of a wall or three of another body. C++: `GeometryOptions::density`.
- User guide: pages "Ice that melts and freezes" and "Dye and grains", and sections about warm shapes, finer cells for the salt and
  bodies that fall freely, with complete scripts, pictures drawn from the scripts as printed (`docs/pictures/*_runs.py`), accuracy and limits.
- User guide, grid refinement: section "Small cells where a scalar changes quickly" with a script, two pictures and the run times of three ways to
  small cells for salt; the pages about ice and scalars say what works on refined grids, with a picture of the blocks around melting ice.
- User guide, ice: section "Flat ice that melts slowly" with two pictures, a script for sea water and the error in warm water; section
  "Fresh water is heaviest at 4 °C" with a script and a picture of ice in water of 4, 6 and 10 °C.
- User guide, own terms: section "A buoyancy: water that is heaviest at 4 °C" with a script, a picture, and the reason to leave the constant
  part out of a force formula; the preflight page explains the check `constant_force`.
- Page "Ice in a current": warm salty water flows over flat ice, `docs/ice/ice_current.py` against a separate solution of the same
  equations (`docs/ice/ice_current_reference.py`) and a formula for thin layers.
- Examples page: cards and pages for `dye_in_convection.py`, `settling_grains.py`, `dam_break.py`, `heated_cylinder.py` and `melting_ice.py`; the
  last one with both published cases of melting ice, which `docs/ice/two_papers.py` runs again.
- Validation list: rows for bodies that turn and fall, warm shapes, ice, the dam break and grains.
- Porous media and GPU guide: how much longer a step with a porous zone takes on an NVIDIA A100.

### Fixed

- Two fluids on refined grids with TRT or MRT: runs at a small relaxation time ended in NaN although the regular grid of the
  finest cells runs, e.g. a dam break at a Reynolds number of 500 (known issue 65). The limit of Λ was too low. Results on refined grids with two
  fluids change slightly where τ is below 0.6.
- A moving body that lies across a periodic side of the box when it is added: the fluid inside it was counted only up to the side, so
  its force was wrong when its velocity changes, and a body on a spring moved wrongly (known issue 67).
- `Simulation` on a refined grid: with a scalar source or the velocity of a face as a function of the position, its memory was never
  freed (known issue 68).
- Two fluids on refined grids: `run()` stops with an error when the flow is not finite any more. Before, the results were NaN
  without a message.
- Bodies on springs (`spring=`), regular and refined grid: light bodies are stable, checked in 2D for mass ratios down to 0.5. Before,
  0.5 ended in NaN within a few steps and 1 after some hundred to thousand steps. The velocity of the body and the force of the fluid at that velocity are
  now solved together, and the momentum of the fluid inside the body is summed instead of taken from the acceleration of the step before.
  Results change: a body released with a velocity in fluid at rest swings by the right amount (before, too little by the
  ratio of the displaced mass to its own mass: 50 % at mass ratio 2, 10 % at 10), and the amplitude of a cylinder in a stream
  (Re = 100, mass ratio 2 and 10, reduced velocity 5) is 4 % larger at 16 cells per diameter and 1 % at 32. A checkpoint of a run with a body on
  springs from an older version cannot be loaded, because such a body now has markers inside it as well.
  The cylinder in a stream of `docs/viv` at Re = 150: amplitudes 1 to 10 % below the published values at reduced velocities 5 to 8 (before,
  6 to 15 %), 5 % and 2.5 % above them at 3 and 4 (before, equal and 0.4 % above).

### Documentation

- [Performance](https://duc-nguyen1410.github.io/LattiFlow/dev/resources/performance.html): speed of 0.4.0 and 0.5.0 for six small
  cases on a GPU and a CPU, drawn by `scripts/plot_speed.py` from `docs/speed.csv`. The earlier tables are on a page of their own,
  "More speed measurements".
- The documentation PDF, `docs/Lattiflow_documentation.pdf`: its links to pages and files outside it open the site or GitHub. Before, they
  were folders of the computer that printed the PDF, and opened nothing.

## 0.5.0 (2026-12-30)

### Added

- Reactions of scalars: `Simulation.set_reaction(name, f)` and `Solver.set_reaction(i, f)` (C++ `Solver::set_reaction` with a
  `Formula`). `f` is a Python function of the scalars and the position, e.g.
  `sim.set_reaction("c", lambda c: 2.0 * c * (1 - c))`, or a ready law of `lattiflow.reactions`: `decay`, `logistic`,
  `michaelis_menten`, `second_order`. The function is recorded once and evaluated in every cell by the solver, on the CPU and the
  GPU, without Python and without compiling. Second order in time. Lattice and finite-volume scalars on regular and refined grids,
  adaptive refinement included; a run warns when the reaction is too fast for the time step. Not with `lattiflow.ecs` or the adjoint,
  which raise an error.
- Viscosity of each cell from a formula: `Simulation.set_viscosity(f)` and `Solver.set_viscosity(f)` (C++ `Solver::set_viscosity`),
  with `f` a function of the shear rate, the scalars and the position, e.g.
  `sim.set_viscosity(lambda shear_rate: 1e-6 + 1e-5 / (1 + 2 * shear_rate))` for a shear-thinning fluid. `lowest=` and `highest=` limit
  the values; without them a warning says when the formula leaves the safe range. `viscosity_field()` returns the viscosity of each
  cell; the dissipation and the wall shear stress use it. Regular and refined grids; not with LES, the HRR collision, finite-volume scalars,
  porous zones, two fluids, `lattiflow.ecs` or the adjoint, which raise an error.
- `lattiflow.formula(f)`: a body force (`set_body_force_field`) or a scalar source (`set_scalar_source`, `add_scalar(source=)`) that the
  solver evaluates itself before every step, on the GPU too, in place of Python. A force can also read the velocity and the scalars:
  `sim.set_body_force_field(acceleration=lf.formula(lambda u, v, c: (-a * c * u, -a * c * v)))`. Second order in time. A run and
  `lattiflow.check` warn when such a drag is too strong for the time step. Functions without the marker work as before. Regular and refined grids (every level at its own time); a force with every scheme
  of a scalar, a source with the lattice scheme. C++: `set_body_force_formula`, `set_scalar_source_formula`.
- `add_scalar(buoyancy=f)` with a function of the position: buoyancy whose direction changes in space, e.g. gravity towards a centre
  (C++ `Solver::set_buoyancy_field`). Regular and refined grids, every scheme of a scalar.
- Water as it is: `ocean.buoyancy(gravity, temperature, salinity)`, the weight of seawater from its temperature and salinity as a force
  (`set_body_force_field(acceleration=)`), and without a salinity that of fresh water, which is heaviest at 4 degrees. With it
  `ocean.freshwater_density`, and `density_ratio`, `turner_angle` and `flux_ratio` of double diffusion. Example: `examples/cold_water.py`.
- `Simulation` has the calls that needed `sim.solver` before, in metres and seconds: numbers of the run (`steps`, `num_cells`,
  `num_fluid_cells`, `mlups`, `run_seconds`, `device`, `precision`, `shape`, `mass`), shapes by hand (`add_boundary`,
  `update_boundary`, `add_porous`, `update_porous`, `set_geometry`, `geometry`, `torque`), checkpoints (`save_checkpoint`,
  `load_checkpoint`), time averages (`start_averaging`, `stop_averaging`, `time_average`, `reynolds_stress`) and derived fields
  (`vorticity`, `kinetic_energy`, `enstrophy`, `dissipation`, `nusselt`). `sim.solver` stays.
- The analysis of a flow and files for ParaView in SI units, as calls of `Simulation` on regular and refined grids, with positions in
  metres. Files: `write_vtk`, `vtk_series` (for `Runner.add_output`), scalars under their names. Points: `probe`, `run_probes`.
  Derivatives: `grad`, `div`, `curl`, `laplacian`, `strain_rate`. Vortices: `q_criterion`, `lambda2`, `omega_criterion`,
  `delta_criterion`, `liutex`, `liutex_magnitude`, `liutex_omega`, `stream_function`. Walls: `wall_shear_stress`. Totals and averages:
  `integrate`, `mean`, `min`, `max`, `norm`, `rms`, `plane_average`, `surface_integral`, `flux_through`, each for a field by its name
  or an array, and in a part of the domain (`region=`). Statistics: `pdf`, `joint_pdf`, `skewness`, `flatness`, `energy_spectrum`,
  `scalar_spectrum`, `time_rms`, `time_covariance`. Heat and mass: `thermal_dissipation`, `buoyancy_flux`, `sherwood`,
  `reynolds_number`. `lf.VtkSeries` still writes lattice units. C++: `VtkOptions::units`, a factor for each array of a file.
- Contact angle of two fluids at a wall: `contact_angle=` (degrees, measured in the heavy fluid, default 90) in `set_boundary` and
  `add_boundary`, and in `add_geometry(..., method="staircase")`, e.g. `sim.set_boundary("y-", "wall", contact_angle=60)`: water that
  spreads on glass, drops on a coated surface. Regular and refined grids in 2D and 3D; `update_boundary` changes it during a
  run. Without the argument every wall has 90 degrees. Example: `examples/drop_on_a_wall.py`. C++: `Boundary::contact_angle`.
- Two fluids by finite volumes: `add_phase_field(..., scheme="weno5")` moves the interface by finite volumes, while the flow stays
  lattice Boltzmann. About 40 % fewer values per cell than the populations of `scheme="lattice"`, the default, and the amount of each
  fluid stays the same to round-off. Regular, refined and adaptive grids in 2D and 3D, walls with a contact angle, checkpoints on the regular grid.
  On an RTX 2000 Ada a regular grid runs 1.3 times as fast in single precision and 0.6 (2D) to 0.7 times (3D) in double; on a CPU it runs at
  about half the speed. C++: `PhaseField::scheme`. Option `--scheme` of `examples/rising_bubble.py`.
- Two fluids on refined and adaptive grids in 3D too, with the calls of 2D: `refine=` or `set_adaptive_refinement(max_level=)`. The
  finest level holds the interface, coarser blocks hold one fluid. Before, `add_phase_field` raised an error there. On refined grids
  `Simulation` also takes bodies with `method="staircase"` next to two fluids.
- Flow inside a shape: `add_geometry("artery.stl", fluid="inside")` makes the fluid cells inside the closed surface and the solid
  outside it, with the wall at its exact position, in 2D (a closed polygon) and 3D, on a regular and a refined grid. Before, the
  surface had to be put as a hole into a solid box. On a refined grid the blocks without fluid are not made, which saves their memory
  and time; the results are the same. C++: `GeometryOptions::fluid_inside`.
- Inlets and outlets on a flat cut through such a vessel, in any direction: `Simulation.add_opening(centre, normal, radius,
  velocity=` or `pressure=)`, also as a function of time (a heartbeat) and with the profile of a long tube (`profile="parabolic"`), and
  `Solver.mark_opening` (C++ too). The mesh may be open or closed there; what it holds behind the cut is closed off. Regular and refined grids.
- Results for a vessel: `flow_rate(id)`, the exact flow through an inlet or outlet (C++ `boundary_flow`), and
  `Simulation.surface_shear_stress(id)`, the shear stress on each triangle of a curved wall (Pa). With an opening the pressure in
  `force(id)` counts from its reference, so that a vessel at rest feels no force. Example: `examples/branching_vessel.py`.
- The phase of two fluids is a field by name on a regular grid too (`Solver.mean("phase")`, `extra=("phase",)` of `write_vtk`).
- One table of what works with what, `lattiflow.combinations`: every pair of features that cannot be used together, with the reason
  and a way out (`print(lf.combinations.table())`). The call that adds the second feature raises the error, in place of the run
  after the whole setup, and `lattiflow.check` reads the same table. The errors are both a `RuntimeError` and a `ValueError`.
- Twelve add-ons, one for each field, as plain Python on the public calls: `lattiflow.bio` (viscosity of blood by Carreau and Casson,
  a heartbeat at an inlet), `rheology` (power law, Cross, Carreau, Bingham, Herschel-Bulkley, Casson, and the exact channel profile of
  any law), `materials` (water, air, glycerine and oils at a temperature), `chemistry` (a + b, Arrhenius), `ecology` (predator and prey,
  plankton and light), `patterns` (Gray-Scott, Brusselator, Fisher), `ocean` (Stokes drift, wind stress, heat flux, density of
  seawater), `geo` (viscosity that depends on the temperature, gravity towards a centre), `atmosphere` (wind profiles, smoke source),
  `energy` (heat fluxes in watts, Nusselt number along a channel), `porous` (Ergun, Kozeny-Carman, a reaction in a bed) and
  `microfluidics` (slip length, pressure drop, mixing). Most functions return a formula for `set_viscosity`, `set_reaction`,
  `add_scalar` or `set_boundary`; every constant is an argument with its source in the help text. One example for each add-on.
- Six examples of other fields, each with a result that is known: air in a room (`room_air.py`), waste water in a river
  (`river_outfall.py`), waves in heart tissue (`heart_waves.py`), wind turbines (`wind_farm.py`), a pulse in a capillary
  (`capillary_pulse.py`) and convection inside a planet (`planet_core.py`).
- `lattiflow.ecs.FlowMap(sim)` takes a `Simulation`; `sim.solver` works as before.
- User guide: page "Write your own terms" on reactions, viscosities, forces and sources as Python functions, with four
  complete scripts, three of them against exact solutions, what a formula can use and costs, and how to check it. Its pictures are drawn from the
  scripts as printed (`docs/pictures/own_terms_runs.py`).
- User guide: page "Ready formulas for your field": what each of the twelve add-ons gives and for which call, the lines
  that matter, the picture of its example, and where the constants come from.
- User guide: "Post-processing in brief" starts from the question (how often does the wake swing, how much water passes, where is a vortex) with a
  complete script in SI units, its picture and tables of the calls; "ParaView output" starts from `Simulation` too.
- User guide: the contact angle of two fluids at a wall, and which of the two schemes moves the interface, with a picture and
  a table; the multiphase guide derives both. Page of `drop_on_a_wall.py`; the page of the rising bubble shows both schemes
  side by side.
- Ready formulas for the sea: the real density of seawater and fresh water as buoyancy, and the numbers of double diffusion. Page
  of `cold_water.py`, water under ice, against published numbers.
- Algorithm pages, GPU guide and Performance: the kernel for the surfaces of porous zones, the rows of a block on a GPU, the short
  form of sharp scalars with `bounds` and eddy diffusivity.
- User guide: a table of what works with a scalar of finite volumes. Porous media: how accurate a porous shape that moves is.
- User guide: a bubble in 3D on an adaptive grid, and the memory that its start needs. Multiphase guide: where the
  largest mobility of the finite volumes comes from. Methods: the force on a vessel with openings.
- LBM guide: formula (2.1) is there again. Browsers showed an error message in its place.
- Source and sponge guide: how strong a drag from a formula can be, with its analysis and runs. Methods: a reaction of a finite-volume
  scalar in its window of flow steps.
- User guide: page "What works together": a matrix and lists made from `lattiflow.combinations` at every build of the pages,
  in place of lists typed by hand.
- User guide: page "Domains": which domains work, a bend and a channel in any direction as complete scripts, pipes and
  vessels from an STL file or a scan, and curved and slanted walls against three exact solutions.
- Examples page: twelve new cards, each with a page of its own (problem, reference, result, how to run).
- Examples page: ordered by field (health, water, air and Earth, buildings and machines, materials, flow basics, methods), with
  a tile for each field at the top and short cards. The table by feature and the notes about the scripts stand at the end.
- Pages of `room_air.py`, `river_outfall.py`, `heart_waves.py`, `wind_farm.py`, `capillary_pulse.py`, `planet_core.py` and
  `stokes_ekman.py`.
- Page of `branching_vessel.py`: blood in an artery that branches twice, with a picture of the three steps of the set-up
  (surface, openings, blocks).
- Page of `rising_bubble.py`: two films of a grid whose blocks follow the bubble, with cells 16 times as large far away as at the
  interface (`--adaptive --max-level 4`).
- Methods: page "Functions of the user in every cell" with a picture, and the time scheme of a reaction on the page about scalars.
- Reading the code: the picture of the layers and the tables name the folders of `include/lattiflow/detail/`.
- Pitfalls: a run on the CPU that almost stops because other programs are busy, with measured times and the remedy.
- Build option `LATTIFLOW_LATTICES`: only the lattices named there are compiled, e.g. `-DLATTIFLOW_LATTICES=D2Q9` for work in 2D.
  A solver with another lattice raises an error that names the option. The default is all of them.
- A build without a GPU uses `ccache` if it is installed.
- `scripts/speed.py`: the time per step of six typical cases in both precisions, on the CPU or the GPU, written to a CSV file, to compare
  versions of LattiFlow on one machine.

### Changed

- Refined grids are faster on a GPU: the rows of a block start at a 32-byte place of the memory. On an RTX 2000 Ada a 3D grid of blocks
  runs 1.36 times (double precision) and 1.60 times (single) as fast as before, 2D 1.09 and 1.53 times; 3D with a box of finer cells runs
  1.15 and 1.3 times as fast as with 0.4.0. The populations take 11 % (double)
  or 33 % (single) more memory. The numbers and the checkpoint files stay the same. Builds for a CPU keep the short rows.
- Sharp scalars (`scheme="weno5"`) with an eddy diffusivity or with `bounds` are faster on a GPU. On an RTX 2000 Ada, single precision:
  1.8 to 2.0 times in 2D and 1.3 to 1.6 times in 3D; double precision up to 1.1 times. The numbers stay the same to round-off.
- One iteration of the adjoint takes 3 to 14 % less time on the same GPU, with the same numbers.
- Two fluids: where the interface meets a wall without a contact angle, or another boundary, it stands at 90 degrees more exactly: a drop at
  rest has 90.0 degrees, before 89.4. Results with an interface at a wall change slightly.
- The pip packages have the block size 16 only, the default. For `block_size=32` or `64` build from source with
  `-DLATTIFLOW_BLOCK_SIZES="16;32;64"`; the error of a solver with such a size names the option.

### Fixed

- `ecs.newton` and `ecs.continuation` with `krylov_reuse` could stop without converging when the state has very few free directions:
  a direction made of round-off only was used as a new one.
- Page of the Langmuir example: the run time given for Oceananigans contained the 11 s of its start. Without them LattiFlow takes
  1.4 to 1.7 times as long in double precision, and about as long in single precision.
- Linux: programs and processes started from a Python that has imported `lattiflow` ran on one processor core. They now have all
  cores of that Python (known issue 46).
- CPU runs that almost stopped with the default number of threads when other programs were busy: the default is now one thread per
  processor core, not one per hardware thread. On Windows a waiting thread sleeps 1 ms at most, before up to 15 ms (known issue 51).
- Regular grid: a moving body added after a moving porous shape no longer ends the program (known issue 47).
- Porous zones and porous shapes at rest: the pressure is continuous at their surface. Before, porosity x pressure was, and the
  pressure drop of a bed across a channel came out too small by the factor of the porosity (known issue 48). `boundary_force()` and
  `Simulation.force()` of a zone contain the pressure on its solid part. Results of flows through or around a porous body with a
  porosity below 1 change. The surface of a zone takes extra time: on an RTX 2000 Ada, with a zone over a quarter of a box of
  160 x 160 x 160 cells, a step takes 1.13 (double) or 1.6 (single precision) times as long as in 0.4.0; in 2D at most 1.05 times.
- Porous shapes that move (`velocity=`, `spring=`): the pressure on their solid part acts on the shape and on the fluid. Before, the
  shape felt the drag alone, and the force came out too small, for a disc in slow flow by 24 % at porosity 0.4 (known issue 48).
  In faster flow the force on such a shape is still up to 3 % (porosity 0.4) or 16 % (0.25) too high (known issue 64).
- Scalars with a large constant part, such as 300 K: `add_scalar(reference=300)` leaves the constant out of the transport, so that
  small changes of the density do not act on it (known issue 49). `lattiflow.check` warns when the reference is missing. Runs with a
  reference value other than 0 change by the size of the compressibility error.
- Bodies with an interpolated wall that cross a periodic side: the links that go over the side see the surface too, so that a cylinder
  along a periodic axis changes nothing along it (known issue 50). In a channel that crosses the sides at a slant the error is 7 times
  smaller (2.4e-4 to 3.3e-5 of the largest speed). A face that goes exactly through cell centres, and a flat face of
  a mesh, no longer lose or gain single cells and links by rounding (known issue 53). Forces on such bodies change slightly.
- A porous shape that moves and is about as long as the box has its whole drag (known issue 52).
- `update_porous()` between two runs, and the removal of a moving body, no longer change the outputs of the step that is already done;
  the new values show from the next step on (known issue 54).
- `nusselt()` with two buoyant scalars: `dissipation_u` counts the work of both. `delta` may be negative, as for salt with more at the
  top; before, it was ignored (known issue 55).
- `boundary_force()` is right at pressure boundaries and raises an error at slip and outflow boundaries, where it used the formula of a
  wall (known issue 57). The HRR collision sees the porosity and the drag of porous zones (known issue 58).
- `lattiflow.ecs` refuses bodies that move and scalar sources of the time, which are not part of its state (known issue 56).
- Errors in place of a setting that vanished: `set_geometry` after a porous shape on a regular grid, cells marked with the id of a
  porous shape that moves, and, in C++ on refined grids, `set_brinkman` after a rotation that changes with height (known issue 59). Adjoint: a wall
  under `set_shape_links` that starts to move (known issue 63). A motion that is refused no longer blocks the corrected call.
- `Runner` with finite-volume scalars: the result no longer depends on the speed of the computer; the run is cut into pieces of a
  fixed number of steps (known issue 60).
- `populations()` with a reference state after a change of the equations (known issue 61). Adaptive refinement with a moving body on a
  finer level and a force that is a function of time (known issue 62).
- C++: numbers in VTK files and in STL files as text do not follow the locale of the program.
- A page with the LattiFlow logo to download ([Logo](docs/resources/logo.md)): with the tagline, the
  name alone and the icon, as SVG and PNG, for light and dark backgrounds. The logo at the end of
  every page opens it, and the icon marks the browser tab.

## 0.4.0 (2026-12-26)

### Added

- Porous shapes as bodies, first parts. `boundary_force(id)` on `Solver` and `RefinedSolver` and
  `Simulation.force(id)` take the id of a porous shape or zone (`add_geometry(shape, porosity=...)`,
  `add_porous`) and return the force and the torque of the fluid on its medium: the sum over its cells of
  `rho eps (nu / K + F_eps |u| / sqrt(K)) u`, the drag that the collision took from the fluid in the last
  step; on a refined grid the cells of every level with their volume. Porous shapes and bodies with an
  interpolated wall or IBM bodies can be added in any order on `Solver` (C++ `Solver::mark_porous`); the
  order was an error before.
- Porous shapes that move, on the regular grid and on refined grids: `add_geometry(shape, porosity=...,
  velocity=..., angular_velocity=..., spring=...)` on `Solver`, `RefinedSolver` and `Simulation`, and `set_body_motion`, `body_position`,
  `body_displacement`, `body_velocity`, `body_history` and `boundary_force` / `force` with the id of the
  shape, as for an immersed body (C++ `Solver::move_porous`, `RefinedSolver::move_porous`, `PorousCoverage`). The medium fills the part of
  each cell that the shape covers, so the force is smooth while the shape crosses cells; the drag acts on the
  velocity of the fluid relative to the body, and the momentum flux `u u / porosity` of the pores is taken
  in the frame of the body. A shape with velocity 0 gives the force of the same shape at rest within 0.3 to
  1.6 %, and a shape moving through fluid at rest the force of the shape at rest in a stream within 0.2 %
  (cylinder, Re 20 and 100, Darcy number 1e-2 to 1e-4, porosity 1, 0.7, 0.4). The force is the drag of the
  fluid on the solid matrix, so the `mass` of `spring=` is the mass of the matrix without the fluid in the
  pores. With a small permeability the shape on springs follows an IBM body of the mass of matrix plus
  fluid inside within 2.5 to 5 %. On a refined grid the shape lies on one level under the rules of an
  immersed body: the blocks of the level cover its path, or go with it with adaptive refinement
  (`set_adaptive_refinement`, `max_level=`); its edge is one cell of that level wide, whether it is added
  before or after the blocks are made. Not yet: checkpoints, sponge layers, finite-volume scalars, two
  fluids and the adjoint together with a moving porous shape (each gives an error).
- Four inputs of the uniform grid now work on a refined grid (`refine=[...]`, and with adaptive
  refinement), with the same calls: the wind stress on a free-slip face (`stress=` of `add_boundary`, `update_boundary` and
  `Simulation.set_boundary`), a rotation that differs from plane to plane of z (`set_rotation` with an
  array `(nz, 3)`), the Stokes drift (`Simulation.set_stokes_drift`) and a sponge layer together with a
  rotation (3D). Every level takes the values at the centres of its own cells; the stress is the same
  number on every level, the Coriolis parameter and the sponge rate of a level-L step are 2^-L of the
  level-0 values. Without boxes (`refine=[]`) the results are those of the uniform solver to round-off
  (below 1e-15 in the velocity), and a box that is refined as a whole gives the uniform grid of its
  cells (2e-15). When the blocks change during a run (adaptive refinement) a steady flow under
  a stress stays as it is (8e-12 of the velocity), and so does the fixed point of a sponge with a
  rotation per plane (2e-14). C++:
  `RefinedSolver::set_rotation_profile`.
- `set_rotation` of `Solver` and `RefinedSolver` also takes a function `f(z)` of the height of the cell
  centres that returns an array `(len(z), 3)`; `Simulation.stokes_drift(level=None)` gives the drift on
  the uniform grid of a level of a refined grid, like `velocity()`.

- `add_scalar(D, scheme="fv")` on `Solver`, `RefinedSolver` and `Simulation` (C++ `ScalarScheme::Muscl`): a
  finite-volume scalar that keeps its bounds. One that starts in [0, 1] stays there to round-off, also with
  diffusion and at walls and inlets; its total is kept and a constant stays constant, as with `"weno5"`. MUSCL
  face values with the limiter of van Albada, second order where the scalar is smooth, SSP-RK2.
  On a refined grid one step of the scalar covers up to four flow steps of level 0 on every level, with the bounds kept
  across the levels.
  `scheme` also takes an object, `lf.FiniteVolume(advection=...)` with `lf.MUSCL(limiter="van_albada" | "minmod")`,
  `lf.WENO(order=5)`, `lf.UpwindBiased(order=3 | 1)` or `lf.Centered(order=2)`; `"fv"` is `lf.FiniteVolume()` and
  `"weno5"` is `lf.FiniteVolume(advection=lf.WENO())`, with the same results as before. `check()` names
  `"weno5"` and `"fv"` where it warns that the relaxation time of a lattice scalar is
  close to 1/2. Guide: [scalar-porous-guide §2.8](docs/scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes),
  algorithm: [docs/algorithms/weno_scalar.md](docs/algorithms/weno_scalar.md).
- Eddy diffusivity of scalars with the Smagorinsky model: `add_scalar(D, turbulent_prandtl=Pr_t)` on `Solver`,
  `RefinedSolver` and `Simulation` (C++ `add_scalar(D, scheme, Pr_t)`). The scalar diffuses with D + ν_t/Pr_t, where ν_t
  is the eddy viscosity of the flow in the same cell and step; for salt the number is the turbulent Schmidt number. For
  lattice and finite-volume scalars, on regular and refined grids, with the same flux of the scalar on both sides of a level edge.
  Without the argument a scalar keeps D alone and its results do not change. Checked against exact solutions; experimental, like the model
  itself. Not with MPI, the adjoint or `nusselt()`. Guide:
  [scalar-porous-guide §2.9](docs/scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model).
- `--scheme fv` for the salt in `examples/double_diffusive_wake.py` and `examples/salt_fingers_unbounded.py`.
- Guide §2.8, "Which scheme for which diffusivity": `"lattice"`, `"weno5"` and `"fv"` compared at six diffusivities
  against an exact solution (`docs/scalar_porous/which_scheme.py`), in the growth of salt fingers, on a periodic orbit of
  salt fingers and in the double-diffusive wake.
  `"weno5"` is the choice for salt beside heat, with `bounds` where a value outside the limits does harm. `"fv"` keeps
  the bounds by itself, but its limiter damps small waves that the flow carries through the grid: a loss below 1 % per
  wavelength travelled needs about 50 cells per wavelength, with `"weno5"` 13.
- Validation of the finite-volume scalars at Lewis numbers 100 and 2230: the growth rate of salt fingers in uniform
  gradients is within 0.6 % of linear theory with 64 cells per unit length and a viscosity of 1/6 in lattice units, and within
  0.15 % with 128, on uniform and refined grids ([docs/algorithms/weno_scalar.md](docs/algorithms/weno_scalar.md)).
  In the double-diffusive wake at a diffusivity ratio of 0.01 the refined grid gives the drag, rms lift and Strouhal number of
  the uniform grid of its fine cells to 0.11 %, and no false salt appears at the faces between the levels
  ([docs/examples/double_diffusive_wake.md](docs/examples/double_diffusive_wake.md)).
- Finite-volume scalars (`scheme="fv"`, `"weno5"` or `lf.FiniteVolume(...)`) take walls with a given flux and
  walls that exchange with their surroundings (`scalar_bc="flux"` and `"robin"`), also at inlets and outlets,
  on the regular and on the refined grid; `run()` raised an error before. Values and signs are those of the
  lattice scalars, so that a script changes only `scheme=`. A linear profile is exact, the error is of second
  order, the total changes by exactly the flux that is put in, and neither the flux nor the transfer
  coefficient shortens the time step of the scalar. A wall with a given flux can take a scalar with `"fv"` out
  of the range that it started in, on the side of the flux
  ([docs/algorithms/weno_scalar.md](docs/algorithms/weno_scalar.md#walls-bodies-inlets-and-outlets)).
- `add_scalar(..., bounds=(lower, upper))` on `Solver`, `RefinedSolver` and `Simulation` (C++ `set_scalar_bounds`):
  limits for a finite-volume scalar of any scheme, for instance `"weno5"` with `(0, 1)` for a dye or `(0, None)` for a
  concentration. The flow, the diffusion, walls with a fixed value and walls with exchange take no value out of them, on
  regular and refined grids. The total is kept, and a smooth scalar stays as accurate as without limits. What starts
  outside, or what a source, a wall with a given flux or an inlet puts there, is moved by the flow and not cut off. The
  method is flux-corrected transport over the window of flow steps; it needs dim + 1 values per cell and more time per
  step: two more passes over the cells per window, and on a GPU no short form of the stages.
  Without `bounds` nothing changes.
  Guide: [scalar-porous-guide §2.8](docs/scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes).
- `forcing="first_order"` on `Solver`, `RefinedSolver` and `Simulation` (C++ `Config::forcing`): the force term
  without its second-order part. In a steady or slowly changing flow under a force that differs from place to place
  (buoyancy, `set_body_force_field`) the usual term of Guo et al. leaves a false stress that grows with the square of
  the time step. With the new option and `collision="trt"` or `"mrt"` this stress is gone.
  Salt fingers at a diffusivity ratio of 0.01: the error of the mean salt flux falls from 21 % to 6 % on 64 cells and
  from 6 % to 1.5 % on 128, with the same number of steps. The default stays `"guo"`, which is right where the force
  speeds the flow up quickly, and old scripts give the same results. Not with HRR, two fluids, the adjoint or MPI.
  `lattiflow.check` gives a note where the option can matter. Derivation, measurements and which one to take:
  [methods §5.1](docs/methods.md#51-steady-flow-and-the-time-step-forcingfirst_order).
- `examples/salt_fingers_unbounded.py`: unbounded salt fingers at a diffusivity ratio of 0.01, compared
  with a relative periodic orbit of the spectral code DECS. It runs with the option above (`--forcing guo`: without).
- Adaptive refinement (dynamic refinement), in 2D and 3D: the levels follow the flow.
  `Simulation(..., refine="adaptive")` turns it on with its defaults;
  `Simulation.set_adaptive_refinement(vorticity=0.1, max_level=2, every=None)` and
  `RefinedSolver.set_adaptive_refinement(vorticity, velocity, max_level, every)` set the limit, the finest level and
  the time between two looks at the flow (C++ `RefinedSolver::set_adaptive_refinement`, `rebuild`). During the
  run the grid becomes finer where the velocity changes quickly from cell to cell, for instance along the vortices
  of a wake, and coarser again behind them. Mass and momentum are the same before and after a change of the blocks.
  In the wake of a cylinder at Re = 100, drag, lift and Strouhal number are those of a grid with the finest level
  everywhere to 0.2 %, with 13 % of the cell updates.
  It works with walls, inlets, outlets, bodies at rest, every collision model and LES, and with the inputs of a fixed
  refined grid: a uniform body force (`set_body_force`, also one that changes during the run) and a force per cell
  (`set_body_force_field`), scalars of the lattice and of the finite-volume schemes (`add_scalar`: buoyancy, sources,
  bounds, eddy diffusivity, every boundary rule of a scalar), sponge layers, drag and rotation (`set_sponge`,
  `set_drag`, `set_rotation`), Brinkman fields (`set_brinkman`) and porous zones (`add_porous`,
  `add_geometry(shape, porosity=...)`). A change of blocks keeps the mass, the momentum and the total of each scalar
  to round-off; a fluid at rest under a force that the pressure balances stays at rest. A porous zone stays on one
  level: a porous shape is held like a body at rest, a zone of the geometry function keeps the level of the start.
  A force per cell now also works with immersed bodies on a refined grid, with fixed and with adaptive blocks
  (it was an error; the regular grid had it).
  Time averages are still an error at the start of the run. Example:
  `examples/cylinder_refined.py --adaptive`; guide:
  [adaptive refinement](docs/user-guide/grid-refinement.md#adaptive-refinement).
- Adaptive refinement with moving bodies, in 2D and 3D: an immersed body (`method="ibm"`: a velocity, a function of
  time, or on springs) needs no refined box over its path any more. The blocks of its level are made around it at
  the start, go with it, and become coarse again behind it. If a body became faster than it was at the last look at
  the flow, the next look comes earlier, before the body leaves its blocks. New blocks change neither the mass nor
  the force of the step in which they come; a run in pieces and a restart from a checkpoint give the same run.
  Measured at Re = 100: a cylinder that oscillates across the stream has the drag, the lift and the frequency of a
  run with the finest level in a fixed box to 0.01 %, with 32 % of its cell updates (16 % of those of a regular
  grid with these cells); a cylinder on a spring reaches the same amplitude, 0.5216 diameters against 0.5216 in
  the fixed box and 0.5217 on the regular grid.
- `add_geometry(shape, ..., max_level=None)` on `Simulation` and on the refined solver: the level of the blocks
  around this shape with adaptive refinement, for every kind of shape (a body at rest or moving, a porous zone), for
  example `sim.add_geometry(shape, max_level=3)`. The blocks around the shape are on exactly this level from the
  first step on, with no `refine` box and no `refine_near`, and the rule of `set_adaptive_refinement` makes no finer
  ones there. Default: the `max_level` of `set_adaptive_refinement`, or the level of a finer `refine` box that the
  shape lies in. A box that is coarser is refined around the shape; a box that is finer than a `max_level` given is
  an error that names both, and so is `max_level` without adaptive refinement (also on the regular `Solver`,
  which takes the argument for that).
- `refine_near` of `RefinedSolver.build()` (C++ `Refinement::near`) takes the id of a porous zone (`add_porous`,
  `add_geometry(..., porosity=)`): the blocks around the zone are refined like those around a body.
- Two fluids on a refined grid in 2D, with the small cells around the interface: `add_phase_field` and `set_phase` work
  with `refine=` (C++ `RefinedSolver::add_phase_field`, `set_phase`, `phase`), and after
  `sim.set_adaptive_refinement(max_level=3)` the finest level moves with the interface. Every block of a coarser level holds one fluid. The default
  `width` and `mobility` of `Simulation` count in cells and time steps of the finest level; `RefinedSolver` takes the width
  in cells of the finest level and the other values in units of level 0. The amount of each fluid is corrected to round-off
  every 8 steps of level 0.
  Case 1 of the rising-bubble benchmark with 64, 128 and 256 cells across the bubble needs 50, 30 and 16 % of the
  cell updates of the uniform grid, and the height of the bubble at the end is the same to 0.1 %. On an NVIDIA A30 the
  run with 256 cells takes about half the time of the uniform grid; those with 64 and 128 cells take longer.
  Works with walls, moving walls, periodic sides, gravity, a uniform body force and `"bgk"`, `"trt"`, `"mrt"`; 3D and
  everything else stops with an error that names it. Example: `examples/rising_bubble.py --adaptive`; guide:
  [small cells around the interface](docs/user-guide/grid-refinement.md#two-fluids-small-cells-around-the-interface).
- `ecs.newton`: `gmres_rel_tol` stops each linear solve at a relative residual, and
  `krylov_reuse=n` preconditions it with the Krylov directions of the earlier Newton iterations
  (flexible GMRES, `ecs.KrylovReuse`; no extra flow map). Both are off by default and follow DECS.
- Fluctuation form with walls: `Simulation.set_boundary(face, "wall", total=False)` makes the wall
  move with `background_velocity` on that face, so the fluctuation `velocity(total=False)` is zero
  on it (a constant `velocity` comes on top), and `set_velocity(u, total=False)` also takes an array
  on a uniform grid. Plane Couette flow can so be set up as in the spectral codes: the base flow
  `background_velocity=(y, 0, 0)` and the fluctuation with zero walls
  (`docs/ecs/couette_equilibria.py`).
- `equilibrium="corrected"` (`Solver`, `Simulation`; C++ `Config::equilibrium`), off by default: on
  D3Q19 the standard second-order equilibrium has a term `-rho u_g^2 / 6` in the fourth moment
  `sum_i c_a^2 c_b^2 f_i` that the Maxwell distribution and D3Q27 do not have, and in a shear flow
  it lets streaks drive rolls. The option removes it; mass, momentum and the momentum flux are
  unchanged. Regular grid on one device, every collision model; other lattices, `refine`, MPI,
  two-phase flow and the adjoint raise an error. Without the option every result is the same bit
  for bit (docs/methods.md section 1.1).
- Reference state for `lattiflow.ecs` on fluctuations about a base flow:
  `Simulation.set_reference_state()` (and `Solver.set_reference(populations)`) takes the current
  steady state as the reference, after which `populations()`, `set_populations()` and so the state of
  `ecs.FlowMap` are the difference from it. The base flow is then exactly the state 0 (the reference
  is advanced with the run), as in the fluctuation form of spectral channel codes. `lattiflow.ecs`
  itself has no option for it; the results (velocity, pressure, output, checkpoints) stay those of the
  total flow. Uniform grids only.
- `ecs.FlowMap.reflect(x, axis, same_boundaries=False)` mirrors across an axis whose two walls have
  different boundary ids (two walls moving in opposite directions, mirrored together with the flow
  direction): it then asks only that the pattern of fluid cells is mirror symmetric.
- Two-phase flow in your own units: `Simulation.add_phase_field(density=(light, heavy),
  surface_tension, viscosity=, width=, mobility=)`, `Simulation.set_phase(phi)` or
  `set_phase(distance=...)`, and `Simulation.phase()`. `set_phase` computes the start pressure: the
  one that the two fluids at rest take at once under gravity and surface tension. From it the run
  starts with hardly any sound waves, and the rising bubble at a density ratio of 1000 follows the
  benchmark, which it did not before (docs/multiphase-guide.md, section 6.4).
- `lattiflow.shape.CurveShape(outline, n_markers)`: a body with an outline of your own, a function
  `outline(p, s)` of the design variables and of the position along the curve, for shape sensitivities
  and shape optimization with the adjoint. `FourierShape`, where the radius is a function of the angle,
  stays.
- Porous bodies in your own units: `Simulation.add_geometry(shape, porosity=, permeability=,
  forchheimer=)`, with the permeability in m^2.
- Example `examples/rising_bubble.py`, the second two-phase example: a bubble rising in a heavier
  fluid with surface tension, the two test cases of the benchmark of Hysing et al. (2009) (density
  ratio 10, and `--case 2` with 1000). It prints the rise velocity, the height of the centre of mass
  and the circularity next to the reference ranges; its page gives the numbers on four grids and
  their limits.
- `--snapshot PATH` saves a picture of the flow in `adjoint_bend.py`, `channel_physical.py`,
  `cylinder_refined_ibm.py` and `porous_channel.py`; in `taylor_green_re1600.py` and `channel_re180.py` it
  saves the velocity field (`.npz`), which `taylor_green_snapshot.py` and `channel_snapshot.py` draw. The
  pages show the pictures.
- Almost every example card of the documentation opens a page of its own: the problem as it is solved, the
  reference, the result with the source of each number, the run time and the options. The cavity page compares the run time
  with Oceananigans on the same hardware, the Rayleigh-Benard page adds a spectral solution
  (`docs/examples/reference/`).
- `ecs.continuation(..., arclength=True)`: pseudo-arclength continuation. The parameter is corrected
  together with the state, so a branch goes around a fold (saddle-node) instead of ending there.
  The default is unchanged (parameter fixed in the corrector). `ecs.newton` takes the matching
  `arclength=` argument and returns the parameter in `NewtonResult.param`.
- `lattiflow.ecs` takes the equations as they are set on the solver, also with a steady scalar
  source: the perturbation equations about a background gradient (`background_gradient=` of
  `Simulation.add_scalar`, `set_scalar_source` on `Solver` and `RefinedSolver`). `FlowMap` raised
  an error for them. Rest is an equilibrium of these equations, and `ecs.stability` there gives the
  growth rate of salt fingers 0.9 % below the exact value on 32 x 32 cells. A sponge that relaxes
  a scalar and sources that depend on time are still refused.
- `lattiflow.ecs.FlowMap(solver)` takes finite-volume scalars (`scheme="weno5"`, `"fv"` and the other schemes of
  `lf.FiniteVolume`) on a uniform grid, also beside lattice scalars and with steady scalar sources. The
  state holds two values per cell of such a scalar (now and one window ago), and `FlowMap` fixes the
  window of the scalar when it is made (`fmap.fv_window`), so a flow map depends on its state and the
  number of steps only. Newton, `stability`, shifts and reflections, `continuation` and the period
  search work on it; refined grids, `tangent`, `vector_jacobian` and `optimal_perturbation` raise
  `NotImplementedError`. New on `Solver` (C++ and Python): `scalar_scheme(i)`, `fv_state(i)`,
  `set_fv_state(values, i)`, `fv_last_window`, `fv_window` (a fixed window; 0 keeps the solver's choice) and
  `fv_adaptive_window()`. A flow that is too fast for the fixed window of a scheme with bounds (`"fv"`,
  `"fv-minmod"`, `"fv-upwind1"`, every scheme with `bounds`) or with `turbulent_prandtl` is an error,
  `ecs.WindowTooLong`, that names a window which fits.
  `"weno5"` is the scheme to use here; the guide compares all of them.
  Guide: [ECS guide §2.1, §2.2, §2.7](docs/ecs-guide.md#27-the-scheme-of-a-finite-volume-scalar),
  [docs/algorithms/weno_scalar.md](docs/algorithms/weno_scalar.md).
- `ecs.stability` warns if its state is not a fixed point of the flow map, for example a state of another
  scheme that was not converged again.
- Validation of developed turbulence against spectral references, with a page each
  (`docs/turbulence/`). Taylor-Green vortex at Re = 1600 (`taylor_green_re1600.py`): the peak of
  the energy loss differs from the pseudo-spectral solution with 512³ modes by -3.7 %, +2.3 % and
  +0.4 % with 128³, 256³ and 384³ cells (BGK, D3Q19). Turbulent channel at Re_tau = 180
  (`channel_re180.py`) against Moser, Kim & Mansour (1999): with 64 cells across the half height
  the mean velocity is within 0.30 u_tau and 0.5 % low at the centre. The peak of the streamwise
  intensity is 6 % too high and does not converge with the grid; the cause is open. The reference
  files are not in the repository.
- Bifurcation diagram of Rayleigh-Benard convection with `lattiflow.ecs`
  (`docs/ecs/rbc_bifurcation.py`, ECS guide section 5.4): onset, branch switching and continuation
  of the rolls. Ra_c is 1708.6 against 1707.9 of linear theory (Pr = 1, k = pi, 64 cells across
  the layer) and 1707.9 against 1707.8 (Pr = 0.71, k = 3.117, 126 cells); the Nusselt number of
  the rolls is within 0.05 % of Dedalus on the finest grids, at about second order.
- Bifurcation diagram of the cylinder wake on a refined grid (`docs/ecs/cylinder_branches.py --refine 1
  --outlet pressure_extrapolated`, ECS guide section 4.8): the steady wake from Re 40 to 100 and the
  shedding orbits from Re 48 to 100 on two levels, compared at every point with the uniform grid and
  with nekecs. From Re 60 on the two grids agree to 0.0002 U/D in the growth rate, 0.03 % in the
  frequency and 0.08 % in the period. Below, the outlet changes the results: up to 2.3 % in the
  frequency at Re 40 and 0.4 % in the period at Re 50 with `pressure_extrapolated`.
- Unstable eigenvalues of the plane Couette solutions EQ1 to EQ11, counted and compared with table 1
  of Gibson, Halcrow & Cvitanović (2009) on 32 and 48 cells across the gap, EQ8 and EQ11 also on 64:
  the counts agree for EQ1 to EQ5, EQ7, EQ9 and EQ10, for EQ8 within one marginal pair and for EQ11
  in the total; EQ6 goes from 18 to 27 along its branch, the paper has 19
  (`docs/examples/ecs_couette.md`).
- `docs/ecs/cylinder_branches.py` keeps the eigenvalue that continues the one of the point above (by
  the overlap of the modes), and no longer a standing sound wave of the box, which decays more slowly
  than the shedding mode below Re 44. A run on a refined grid has its own result files.

### Changed

- `RefinedSolver.add_geometry` takes `spring` before `porosity`, the order of `Solver` and `Simulation`; this matters
  only for a script that gives them without names.
- `ecs.newton`, `ecs.stability` and `ecs.jacobian_vector`: the finite-difference perturbation `eps`
  defaults to `1e-7 max(|x|, 1)` instead of the fixed `1e-7`, as in DECS; a number given for `eps`
  is used as before.
- The Python package is split by solver: `python/lattiflow/solver.py` holds `Solver`, the meshes and
  shapes, `python/lattiflow/refined.py` holds `RefinedSolver`; `__init__.py` only brings the names
  together. Every name is used as before (`lattiflow.Solver`, `lf.RefinedSolver`, ...); no call
  changes.
- The window of flow steps that one step of a finite-volume scalar (`"weno5"`) covers on the uniform grid follows
  from the fastest cell: the largest sum of `|rho u|` over the axes in one cell, instead of the sum of the largest
  components wherever they occur. The limit 0.5 stays. Where the components are largest in different places
  the scalar needs fewer steps: in Langmuir turbulence 0.10 to 0.11 instead of 0.14 to 0.16 per flow step. Results
  change within the error of the time step of the scalar. A fixed `fv_window`, refined grids and
  `lattiflow.ecs` are as before; `Solver.fv_adaptive_window(margin=True)` gives the earlier rule, for a window that
  is to be fixed.
- `examples/porous_channel.py`, `rayleigh_taylor.py` and `adjoint_bend.py` build their case with
  `lattiflow.Simulation`; the adjoint is reached through `sim.solver`. The printed results are the
  same as before, except for `rayleigh_taylor.py`: with the new start pressure and the two corrections of
  two fluids under Fixed its bubble and spike heights are up to 0.013 of the width smaller.
- `examples/adjoint_shape.py` builds its case with `lattiflow.Simulation` and optimizes the body at a
  Reynolds number of 40 (`--reynolds`, 5 before) with an outline that suits slender bodies (`CurveShape`).
  The final body is smooth, about five times as long as thick and pointed at both ends: C_D falls from
  4.71 to 2.72 with the default command, and from 4.55 to 2.55 with 96 cells across the channel.
  `--modes` is now the number of design variables.
- `examples/oscillating_cylinder.py`, `statistics.py`, `convection3d.py` and the scripts for exact
  coherent structures (`ecs_onset.py`, `ecs_rbc_mode.py`, `ecs_rbc_validation.py`, `ecs_cylinder.py`,
  `ecs_cylinder_orbit.py`) build their case with `lattiflow.Simulation` too, and give the same
  results as before. `statistics.py` prints them in units of the box side and the starting velocity,
  no longer in lattice units, and `--gif PATH` saves an animation of the vorticity.
- `examples/cylinder_refined.py` and `cylinder_refined_ibm.py`, the last two scripts in lattice units,
  build their case with `lattiflow.Simulation`. The first gives the same results as before; the lift
  amplitude of the second is 1 % larger, because the channel walls now have the corner cells that they
  share with the inlet and the outlet.
- Faster time steps on a CPU: the rules for boundaries, bodies and the wind stress run only in the
  cells beside a boundary cell, and TRT leaves out the correction that only MRT needs. On a regular
  grid, runs with walls, a body, a force or an eddy viscosity are 1.2 to 3.7 times as fast as with
  0.3.2 (16 threads, median 1.8); on a refined grid, runs with a body are 1.1 to 1.8 times as fast.
  The results agree with those of 0.3.2 to round-off, no longer bit for bit.
- TRT, BGK with an eddy viscosity (`smagorinsky`) and, on a GPU, MRT collide the two populations of
  opposite directions together, with far fewer operations per cell. The results agree with those of
  0.3.2 to round-off, no longer bit for bit. On 8 cores of an AMD EPYC 7H12, TRT is 1.05 to 1.3 times
  as fast as before in 3D and 1.3 to 1.6 times in 2D; MRT is 2 to 10 % slower there.
- Refined grids with D2Q9 and D3Q19 are faster on a CPU: the 16 cells of a row of a block are
  computed together, with the vector instructions of the processor, and so are the values at the
  edges between the levels and the mass flux for finite-volume scalars. On 8 cores the wake of a
  cylinder takes 3.6 s with two levels and 8.8 s with three, instead of 9.6 s and 24.1 s
  ([table](docs/user-guide/grid-refinement.md#with-simulation-in-your-own-units)). In 3D, where the
  memory sets the speed, steps are about 2 times as fast on one core and 1.2 times on 16. Averages
  (`start_averaging`) cost much less time per step, on regular grids too. D3Q27, and runs with
  `collision="hrr"` or an eddy diffusivity, still compute the flow step cell by cell. The results
  agree with those of before to round-off. The files of the refined solver take 1.5 times as long to
  compile.
- Finite-volume scalars (`"fv"`, `"weno5"`) on a uniform grid are faster on a GPU and need two values per
  cell less memory in 2D, three in 3D: a short form of their step runs in the cells away from
  boundaries, and the kernel of the flow step adds up the mass that crosses the cell faces. The
  results agree with those of before to round-off. The example of
  [Langmuir turbulence](docs/examples/langmuir_turbulence.md#run-time) takes 37 s on an NVIDIA A30 in
  double precision and 25 s in single, instead of 78 and 46 s. On a refined grid the short form runs in the
  blocks without boundary cells: a step in 2D on two levels with one `"weno5"` scalar takes 0.75 instead of
  1.0 ms ([table](docs/algorithms/weno_scalar.md#what-to-check-when-it-goes-wrong)).
- Faster time steps on a GPU; BGK without an eddy viscosity and HRR give the same results bit for bit.
  On an NVIDIA A30 in double precision and 3D, runs with walls are 1.2 (BGK, HRR) to 2 (TRT, MRT) times
  as fast as with 0.3.2, runs with an eddy viscosity 1.8 (BGK) to 2 (TRT, MRT) times; in 2D, grids up to
  256 x 256 cells gain up to 29 % ([numbers](docs/gpu/results/boundaries_a30.csv)). A periodic box
  without an eddy viscosity is as fast as before.
- A shorter GPU build from source: the time steps of the uniform 3D solvers are compiled in three files per
  collision model (the flow, the scalars, two fluids), the slowest files first. With 32 compilers on 32 cores
  of an AMD EPYC 7H12 the library takes 13 minutes instead of 23
  ([installation](docs/getting-started/installation.md)). A build for a CPU has the same files as before.
- The name is written LattiFlow in every text. The package, the import and the C++ namespace stay
  `lattiflow`.
- One look for every page of the documentation, in light and dark (`docs/_static/theme.css`), and a
  shorter menu bar. The readme is new: one line of Python per term of the equations, and a first
  script that can be copied.
- A new home page. A window shows six kinds of flow in fourteen steps, each with its equation, its
  script and a clip of the run; two clips with a slider show when a wake starts to swing and how the
  drag of a body falls. The page is made from plain files in [docs/home](docs/home/README.md).
- Pictures on pages of the user guide and of the methods that had little but text: the parts of a
  script and the page of the user guide for each (user guide, quick start), the interface between
  two fluids as the phase field holds it (two-phase flow), the two buffers of a time step and the
  order of their bytes (GPUs and CPUs), which way to install fits your computer (getting started,
  installation), what six common mistakes look like (pitfalls), the nine numbers of a cell, their
  two sums, the equilibrium and the collision (methods, LBM fundamentals, equilibrium, moments), one
  time step and the first simulation for beginners (the method in 30 minutes, which now has six
  pictures), how a shape becomes solid cells and cut links (geometry, methods), the number in each
  cell and the table that it points to (boundary table), how the forces on a cell add up and where
  they enter the time step (forces, LBM fundamentals), the populations of a scalar and its two links
  to the flow (scalars), the layers of the code from a script down to Kokkos (reading the code), an
  immersed body on a refined grid with its markers and the margin it needs (immersed bodies on
  refined grids), the force on a wall as the momentum that crosses its links (bodies, methods), what
  a marker of an immersed body does in a time step (methods, immersed bodies on refined grids), what
  `Simulation` chooses from your inputs (physical units), what is due at which time step of a run
  (running a simulation), the blocks of a refined grid drawn from `sim.blocks` and what adaptive
  refinement does during a run (grid refinement), the three ways to put a body on the grid (bodies),
  the limits of `lf.check()` as bars (preflight checks), what a no-slip, a free-slip and a
  partial-slip wall send back into the fluid (boundary catalogue), how a finite-volume scalar is
  moved (scalar guide, finite-volume scalars), what crosses the edge between two levels (level
  coupling), which collision model fits which flow (collision operators), where a sponge layer acts
  and how its rate rises towards the face (source terms and sponge layers), what each of the four
  open outlets holds at the edge of the domain and what it suits (open outlets, boundary catalogue,
  convective outflow), the files a run can write and what opens each (running a simulation, ParaView
  output, checkpoint and restart), how a shape becomes a mask of cells (shapes on the grid), what
  each way of getting data out of a GPU run costs (GPU guide), what a run can tell you, the call for
  each and when to ask (post-processing, reductions, statistics), the cells a derivative uses in the
  fluid and next to a wall (post-processing guide, derivatives), and the velocity sets, one time
  step at one cell and the order of the levels in time (numerical methods, LBM fundamentals).
  `docs/pictures/draw.py` draws them. The pictures of the collision models and of the open outlets
  are also in the numerical methods, and the map of an optimization is also on the page of the
  discrete adjoint.

### Fixed

- Inputs that were dropped or misread without a message now give an error: a spring with a mass of 0 or less (the
  body stood still), a stiffness or damping that is negative or not a number, `dof="z"` in 2D; a third component
  of a force, gravity or velocity in 2D; a number or an array without components in `Simulation.set_velocity` (it
  went to all components); a negative `forchheimer` (it meant Ergun's value).
- Regular grid: a scalar set after `set_brinkman` and the initial flow started with a mass flux without the Brinkman
  term; its first steps were off by about 1e-4 of the scalar for alpha up to 0.05. The refined solver was right.
- `load_checkpoint` warns when the viscosity in lattice units is not that of the run that wrote the file, as with
  another time step of `Simulation`, where velocities in m/s changed silently. Files of earlier versions load as
  before, without this check.
- Adaptive refinement: a checkpoint of step 0 was lost when an input was set after `load_checkpoint`;
  `set_populations` before the first step is refused at the call (the run failed later).
- Refined grid with fixed blocks: a porous shape that moves can be added during a run, as on a regular grid.
- `Runner` says at the start of a run, not when the first one is due, that a setup cannot write checkpoints.
- Warnings for a body faster than 0.3 cells per step, and for `Simulation.set_velocity` after a run in which a body
  has moved (it stays where it is). A shape that `add_geometry` refuses no longer blocks `set_boundary`.
- Two fluids: an interface passed too little pressure and momentum from one fluid to the other. With an interface
  4 cells wide the heavy fluid kept 92 % of a uniform pressure at a density ratio of 10, 60 % at 100 and 30 % at 1000,
  and layers that a force drives across their interfaces were accelerated 3, 18 and 32 % too slowly. Every
  force is now divided by the mean density of the cell and its neighbours; both cases are exact
  ([methods, section 18](docs/methods.md#18-two-phase-flow-conservative-phase-field)). **Results of two-phase runs change**,
  by this and the next item: the rising-bubble benchmark by up to 2 %, layered flows at large density ratios much
  more (at a ratio of 1000 the heavy layer of a channel flow ran at 0.73 of its speed, now at 0.998).
- Two fluids: an interface had less surface tension than the value given, 0.93 of it with the default width of 4 cells
  and 0.98 with 8, on every grid. It now has the value given: the pressure jump of a drop at rest is right to 1.4 % at a radius of
  12 cells and to 0.3 % at 32, at density ratios up to 1000
  ([multiphase guide, section 6.2](docs/multiphase-guide.md#62-a-drop-at-rest-the-laplace-law-and-spurious-currents)).
- VTK files of a run with two fluids hold the pressure that `pressure()` gives. Before, they held the pressure of the
  one-fluid model, computed from the density of the mixture, also on a uniform grid.
- A finite-volume scalar with a diffusivity below about 5e-11 in lattice units was advanced in windows of one flow
  step only, and a fixed `fv_window` was refused: a number had become too large for an integer. Runs were slow, not wrong.
- Notebooks, run again with 0.3.2: the flows past a body (N03, N06, N07) take the outlet
  `"pressure_extrapolated"`, as the documentation recommends since 0.3.1, and the solution of N02 on the
  time step sets `trt_lambda=0.05`, so that the collision is the same for all time steps under the limit
  on Λ that came with 0.3.1. The text and the run times are those of the new output.
- `lattiflow.ecs.FlowMap` raises a `ValueError` if a state `x` has another length than the states of its solver. Before,
  a longer `x`, for example from a run with one more scalar, was cut without a word.
- `lattiflow.ecs` refuses a solver with two fluids (`add_phase_field`). Before, it took the flow without the
  phase as the state, and Newton worked on something that is not the state of the run.
- `Simulation.set_boundary` called after a porous zone was set on `sim.solver` removed the zone
  without a message; it is now an error that says to set the boundaries first.
- `Simulation` with `lattice_velocity=0.1` warned that "lattice velocity 0.1 is above 0.1" for some cell
  sizes, because of rounding. The limit itself now passes.
- `Simulation` with an inlet or an outlet beside a free-slip face: a uniform stream did not stay
  uniform. The free-slip face had the corner cells (3D: the cells of the edge), and there it acted on
  the stream as a wall at rest. In an empty channel of 64 × 32 cells the velocity at the corners of the
  outlet was wrong by 30 to 50 % of the inflow and in the middle of the channel by 1.0 to 1.4 %. The
  inlet or outlet now has these cells, on regular and refined grids, and the stream is exact to
  round-off. **Results change** for such cases: `examples/double_diffusive_wake.py`, whose sides are 20
  diameters from the cylinder, gives the drag coefficient 1.117 instead of 1.129 and the Strouhal
  number 0.1502 instead of 0.1513; its run over 250 D / U with 64 cells across the cylinder gives 1.063
  instead of 1.099 and 0.1456 instead of 0.1480. Cases without a free-slip face beside an inlet or
  outlet, and free-slip faces with a wind stress, give the same results as before. With `Solver` and
  `RefinedSolver` you paint the corners yourself:
  [boundary guide, section 9](docs/boundaries/boundary-guide.md#9-limits).
- `Simulation.set_boundary` on a refined grid after the first step: a change between a wall and a
  free-slip face beside an inlet or outlet is an error that says to set the faces before the first
  step, because the boundary cells of a refined grid are marked only once.
- Site: a long file or API name in a heading goes on the next line; it ran over the edge of the text on
  narrow windows and phones.

## 0.3.2 (2026-12-24)

### Added

- Stokes drift of surface waves on a flat surface (Craik-Leibovich equations), on the uniform
  grid in 3D: `Simulation.set_stokes_drift(profile)` takes the steady drift `(u_s, v_s)` as a
  function of the height z. The velocity that is solved and returned is the Lagrangian mean
  u = u_E + u_s; `Simulation.stokes_drift()` returns the drift on the grid, so the Eulerian
  mean is `velocity() - stokes_drift()`. The vortex force is the Coriolis force of the vector
  (dv_s/dz, -du_s/dz, 0), solved together with the velocity (it does no work), and adds to
  `set_rotation`; the viscous term -nu d²u_s/dz² keeps the viscosity on the Eulerian mean.
  A wall of the vertical axis has no slip for u_E, a free-slip face is stress-free for u_E.
  Guide: [source-sponge-guide §8](docs/source-sponge-guide.md#8-wind-and-waves-on-a-flat-surface),
  example: [examples/stokes_ekman.py](examples/stokes_ekman.py). Not with refined grids,
  `set_drag`, bodies, porous zones, a phase field, the adjoint or MPI: these raise an error.
- A sponge layer together with a rotation, on the uniform grid in 3D: `set_sponge` can be
  combined with `set_rotation` and with `set_stokes_drift`, in either order of the calls (it
  raised `NotImplementedError` before). The force is -rate (u - target) - f x u, solved
  together with the velocity; the target belongs to the sponge alone. With a Stokes drift the
  sponge relaxes the Eulerian mean, like the walls: the flow is pulled towards
  `velocity + u_s(z)`. Not with `set_drag`, in 2D or on refined grids.
- Wind stress on a free-slip face: `Simulation.set_boundary(face, "free_slip", stress=...)`,
  the force of the wind on the fluid per area (Pa), steady and uniform, in 2D and 3D. The face
  adds it to the populations that it reflects, so a linear shear flow is exact in every cell,
  for every viscosity (MRT: a relative error of about 1e-6 at a lattice speed of 0.01). In lattice
  units `Solver.add_boundary("free_slip", stress=...)`, in C++ `Boundary::stress`. Not on refined grids.
- `Solver.set_rotation(f)` also takes an array of shape `(nz, 3)` in 3D: one Coriolis vector
  per plane of the z axis (C++: `Solver::set_rotation_profile`). With the same vector in every
  plane the result equals that of one vector to round-off. These runs have kernels of their own.

### Changed

- `weno5` scalars on a regular grid with walls are much faster on a GPU: the rules for walls run only
  for the cells beside a boundary, and the sum of the mass through the other cell faces has a
  shorter form. On an NVIDIA A30, salt fingers between walls on 128 x 32 x 66 cells take 0.39 ms per
  step, from 6.45 ms in 0.3.1, with the same results bit for bit (known issue 29); in 2D, on
  512 x 130 cells, 0.063 ms from 0.097 ms.
- The flow step does less arithmetic on GPUs (products with the zeros of the lattice velocities,
  and the MRT correction in TRT runs, are left out). On an NVIDIA RTX 2000 Ada in double precision,
  D3Q19 goes from 134 to 168 million cell updates per second with TRT and from 99 to 122 with MRT.
  On an NVIDIA A30 the speed is the same without walls, 3 % higher with walls and about 10 % higher with
  an eddy viscosity, rotation and a force field.
  The results agree to round-off, on the CPU too.
- Speed of D3Q19 on the CPU against 0.3.1 (16³ cells, one thread): periodic runs in double precision take 2 to
  12 % less time per step. Runs with walls can take up to 6 % more, runs with free-slip faces 6 to 13 %
  (known issue 34).
- MPI is paused: the code stays, but LattiFlow is now built and tested with OpenMP and CUDA only. The last
  version tested with MPI is 0.3.1. Contributors who need runs on many nodes are welcome to continue it
  ([MPI guide](docs/mpi-guide.md)).

### Fixed

- `ecs.newton` could stall above the tolerance, or end with a larger residual than it had reached.
  The smallest step, `trust_radius_min`, was 1e-4 whatever the size of the state. A step of that size
  was taken even if it raised the residual, and a step to a value that is not a number at any size.
  The default now follows the size of the state (`1e-10 ||x0||`, at most 1e-4), a step is taken only
  if it lowers the residual, and Newton stops if none does. The solver of the limited step ends after
  1000 iterations; with a singular Jacobian it did not end.
- `ecs.continuation` could repeat the same failing step without end. After a failed Newton solve
  the step was halved, then enlarged again to its old size when the residual of the prediction was
  below `guess_error_min`. A halved step is now kept until a point converges, so the branch ends at
  `ds_min`.
- Inlet profiles on a uniform grid: a velocity profile given as a function raised a `TypeError` in 3D. A
  profile given as an array was not copied, so an array filled again for a second inlet before the
  geometry was set changed the first inlet too.

## 0.3.1 (2026-12-22)

### Added

- Finite-volume scalars with fifth-order WENO-Z: `add_scalar(diffusivity, scheme="weno5")`
  on `Solver` and `Simulation` (C++: `add_scalar(diffusivity, ScalarScheme::Weno5)`). One
  value per cell, face fluxes from the mass flux of the flow and the WENO-Z value from the
  upwind side, SSP-RK3 once every few flow steps (chosen from the largest mass flux, at
  most 16, on refined grids 4), buoyancy at the middle of each window. For sharp scalars of very low
  diffusivity that the grid does not resolve, such as salt beside heat; it mixes with
  lattice scalars. Not more accurate than the lattice scheme where the grid resolves the
  scalar. On regular and refined grids, with walls, resting bodies, inlets with a fixed
  value, outlets and sponge layers. It is advected by the mass flux of the lattice links, so
  a constant stays constant to round-off in any flow, also beside a body and across the
  level edges; the total that it keeps is the sum of rho C, which `total_scalar` returns. `run()` raises for what it does not support. Guide:
  [scalar-porous-guide §2.8](docs/scalar-porous-guide.md#28-sharp-scalars-the-finite-volume-schemes),
  algorithm: [docs/algorithms/weno_scalar.md](docs/algorithms/weno_scalar.md).
- CMake option `LATTIFLOW_REFINED_3D` (default ON). With `-DLATTIFLOW_REFINED_3D=OFF` the refined
  solver for D3Q19 and D3Q27 is not compiled, which makes the GPU build much shorter; creating a
  3D refined solver then raises an error that names the option.
  `lattiflow._core.refined_3d_available()` and `lattiflow::refined_3d_available()` tell which
  kind of build is running.
- CMake option `LATTIFLOW_BLOCK_SIZES` and `lattiflow::refined_block_sizes()`
  (`lattiflow._core.refined_block_sizes()`): the block sizes of the refined solver in a build.

### Changed

- A build from source has double precision only, which halves the number of kernel files.
  `precision="single"` needs `-DLATTIFLOW_SINGLE_PRECISION=ON`; without it the solver raises an
  error that names the option. The pip packages keep both precisions.
  `lattiflow::single_precision_available()` (`lattiflow._core.single_precision_available()`) tells
  which kind of build is running. The examples now run in double precision by default.
- The readme, the guides and the examples use the outlet `"pressure_extrapolated"`, which is also stable
  for a relaxation time close to 1/2, and `lattiflow.check(sim)` warns about a `"pressure"` boundary
  with τ below 0.53 (known issue 23). `"pressure"` itself is unchanged; the adjoint and `set_brinkman`
  need it.
- TRT and MRT on a regular grid use at most Λ = s (1/10 + 20 s) with s = τ − 1/2, as refined grids
  already did. Results at the default `trt_lambda = 3/16` change for τ < 0.6 only: runs that ended in
  NaN stay stable, and bounce-back walls are no longer exactly half-way there. BGK, HRR and two-phase
  flow are unchanged (known issue 26).
- A build from source compiles the refined solver for block size 16 (the default) only, which
  halves the number of its kernel files. If your script uses `block_size=32` or `64`, configure with
  `-DLATTIFLOW_BLOCK_SIZES="16;32;64"`; without it the solver raises an error that names the
  option. The pip packages keep all three sizes.
- Faster first build: the solver kernels are compiled in many small units (one per lattice and
  precision for the regular grid, and per lattice, precision and block size for the refined
  grid, with the time step in further units per collision model; for 3D refined grids also per group
  of kernels), generated by CMake from
  `src/uniform_instance.cpp.in`, `src/refined_instance.cpp.in` and `src/*_advance.cpp.in`,
  so they compile in parallel. They replace `src/uniform_<lattice>.cpp` and
  `src/refined_<lattice>.cpp`.

### Fixed

- MPI: when `save_checkpoint()` failed on one rank, the other ranks had already replaced their files,
  and the earlier checkpoint was lost. Now the files are replaced only when every rank has written
  its own.
- `load_checkpoint()` of a file without running averages kept the samples that the solver had already
  taken and mixed them with those of the restarted run. The averages now start again from zero, with
  the same settings, as on a refined grid.
- A disk that became full at the very end of a `.vti`, `.vtm`, `.pvd` or STL file (`save_stl`) gave an
  incomplete file and no error. These writers now raise an error that names the file, and an earlier
  file of that name stays as it was. (For a `.vtm`, the level files written before the error are
  already the new ones.)
- `Runner.write_checkpoint()` without a checkpointer raises a `ValueError` that says to call
  `add_checkpointer()` first (it was an unclear `TypeError`).
- `velocity()`, `probe()` and the other outputs in porous cells (`add_porous`) and in cells with a
  Brinkman drag (`set_brinkman`): after `set_tau()` or `set_brinkman()` between two runs they used the
  new viscosity or drag for the last step. The flow itself was right.
- MPI: when `write_vtk()` or a `VtkSeries` failed (full disk, missing folder), only rank 0 raised the
  error, and a program that caught it could wait forever. Every rank raises it now.
- `memory_bytes` counts all arrays of the `"weno5"` scalars, and adding one that does not fit on the
  device raises an error that says how much memory is needed and free.
- The package asks for Python 3.10 or newer. It said 3.9, for which there are no wheels and no tests.

## 0.3.0 (2026-12-16)

### Added
- `set_drag(rate)` on `Solver`, `RefinedSolver` and `Simulation`: a drag on the velocity in the whole
  domain with one rate per component. `sim.set_drag((Q * nu, 0))` is the magnetic force on a
  conducting fluid in a strong field along y (2D, quasi-static limit);
  `examples/magnetoconvection.py`. In C++ `Sponge::directions`. Test:
  `python/tests/test_source_sponge.py`.
- `set_rotation(f)` on the same classes: the Coriolis force of a rotating frame, about z or in 3D
  about any axis, solved together with the velocity so that it does no work. In C++
  `Sponge::rotation`. Test: `python/tests/test_source_sponge.py`.
- `lattiflow.ecs` works with a drag, a rotation and a sponge that relaxes the velocity only.
- Documentation page "Equations and their terms": every term of the equations with the call that
  adds it.
- The seven teaching notebooks are pages of the documentation site, with their saved figures and
  results: section 3 of the [quick start for students](docs/getting-started/student-quickstart.md).
- `Simulation(ref_length=, ref_velocity=)`: clearer names for the reference length and velocity,
  which set the cell size and the time step and do not drive the flow. The older names `length` and
  `velocity` work as before. `density` is now 1 if it is not given. The guides and the examples use
  the new names and `import lattiflow as lf`, and the first script of the readme is shorter. Test:
  `python/tests/test_reference_names.py`.
- Names for the fields of a `Simulation`: `add_scalar(kappa, name="T")`, then `sim["T"]`, and
  `sim["u"]`, `sim["p"]`, `sim["rho"]` for velocity, pressure and density. Every call that takes a
  scalar takes the name: `set_boundary("y-", "wall", scalar={"T": 1.0, "S": 0.0})`, `set_scalar`,
  `scalar`, `add_noise`, `set_scalar_source`, `set_sponge`. The numbers of the scalars work as
  before. The examples with scalars use names. Test: `python/tests/test_field_names.py`.
- Teaching: a section [Students](docs/students/index.md) in the documentation: the lattice Boltzmann
  method in 30 minutes (from the Navier–Stokes equations to a first simulation), pitfalls (symptom,
  cause, remedy) and a glossary. The exercises of the seven notebooks are solved in
  [`notebooks/solutions/`](notebooks/README.md), with executed output.
  [`notebooks/run_notebooks.py`](notebooks/run_notebooks.py) runs the notebooks from the command line
  and reports whether their checks pass; the continuous integration runs it on the CPU.
- Forces and scalar sources as Python functions of time in `Simulation`, on uniform and refined
  grids: `set_body_force(f(t))`, `set_body_force_field(f(x, y[, z], t))`,
  `add_scalar(source=f(x, y[, z], t))` and `set_scalar_source(rate=f(t), field=f(x, y[, z], t))`;
  sources also as functions of position. Evaluated every time step or at the interval `every=`;
  second order in time, no offset from an oscillating force, the same result after a restart. Test:
  `python/tests/test_units_functions.py`.
- Walls, inlets and prescribed body motion as functions of time in `Simulation`, on uniform and
  refined grids: `set_boundary(velocity=f(t), pressure=f(t), scalar={"T": f(t)})`, an inlet profile
  `velocity=f(x, y[, z], t)`, `add_geometry` and `set_body_motion` with `velocity=f(t)` and
  `angular_velocity=f(t)`. Test: `python/tests/test_units_time_walls.py`.
- Moving and spring-mounted bodies in `Simulation`, on uniform and refined grids:
  `add_geometry(..., velocity=, angular_velocity=, spring=dict(mass=, stiffness=,
  damping_coefficient=, dof=))`, `set_body_motion`, `body_position` and `body_history` with SI units
  (2D: per metre of depth). `examples/viv_cylinder.py` is written with it. Test:
  `python/tests/test_units_bodies.py`.
- `Simulation.set_scalar` takes a function of position, as `set_velocity` does.
- `lattiflow.ecs` on refined grids: `FlowMap` takes `Solver(..., refine=[...])` and `RefinedSolver`,
  and `newton`, `stability` and `continuation` keep their arguments and results; one step is one
  level-0 step. The state holds the cells that each level solves, weighted by volume, and the records
  that the levels exchange, so that a restart equals the uninterrupted run. `stability` also leaves out
  the odd-even modes of the finer levels (`FlowMap.fine_odd_even`). `shift` and `reflect` work where
  the refinement has the symmetry. Not yet: `tangent`, `vector_jacobian`, `optimal_perturbation`, the
  convective outlet.
  Steady cylinder wake at Re = 100 (32 finest cells across it) on two levels against the uniform
  grid: drag coefficient 1.1089 against 1.1088, leading eigenvalue 0.12532 ± 0.73342i against
  0.12531 ± 0.73337i, with 29 % of the cells; Newton took 413 s against 1715 s.
  `examples/ecs_cylinder.py` has `--refine`.
  New on `RefinedSolver`: `interface_cells`, `interface_records`, `set_interface_records` (C++ and
  Python), the part of the state that `populations` does not hold.
  Tests: `python/tests/test_ecs_refined.py`, `tests/test_refined_state.cpp`.
- Spring-mounted bodies on refined grids: `add_geometry(shape, spring=dict(...))` and
  `body_history(id)` of `RefinedSolver` and of `Solver(..., refine=[...])`, with the arguments, units
  (level-0 lattice units) and arrays of `Solver`; in C++ `GeometryOptions::spring` and
  `RefinedSolver::body_history()`. The body moves with the time step of its level and the history has
  one row per level-0 step. With `refine=[]` the history equals that of `Solver` to round-off. A
  body that swings out of its level stops the run with the place. Checkpoints keep the motion and the
  history. Vortex-induced vibration of a
  cylinder (Re = 100, 16 finest cells across it) on two levels against the uniform grid: amplitude
  +0.1 %, frequency +0.02 %, with 37 % of the cells. `examples/viv_cylinder.py` has `--refine`. Tests: `tests/test_refined_ibm.cpp`,
  `tests/test_checkpoint.cpp`, `python/tests/test_refined_ibm.py`.
- HRR collision on refined grids: `collision="hrr"` and `hrr_sigma` on `RefinedSolver` and with
  `refine=` on `Solver` and `Simulation` (D2Q9, D3Q19, D3Q27). Second order through level edges
  along and across the flow, with errors below BGK's in the tests, and stable in a double shear
  layer at Re = 10⁵ where BGK ends in NaN. Not together with LES, as on `Solver`. Test:
  `tests/test_refined_hrr.cpp`.
- Boundary kind `"pressure_extrapolated"` (`BoundaryType::PressureExtrapolated`): a pressure outlet
  or inlet by non-equilibrium extrapolation for a relaxation time close to 1/2, where `"pressure"`
  starts a cell-to-cell oscillation and ends in NaN (known issue 23). The density holds at the
  centre of the boundary cell, half a cell outside the face. Not with the adjoint solvers or
  two-phase flow. `"pressure"` is unchanged. Test: `tests/test_boundaries.cpp`.
- `Simulation(background_velocity=...)`: a steady background flow, e.g. a shear layer
  `lambda x, z: (np.tanh(z), 0.0)`, on uniform and refined grids. The simulation starts from it and
  a force keeps viscosity from smoothing it; `velocity(total=False)` gives the flow without it, and
  inlets and sponges take it by default. `set_velocity` also takes a function of position and, with
  `total=False`, a disturbance on top of the background.
  Test: `python/tests/test_background_velocity.py`.
- A steady body force that varies in space, added to the uniform one: `set_body_force_field` of
  `Solver` (array `(dim, *shape)`), `RefinedSolver` (array on the level-0 grid or a function of
  position evaluated on every level) and `Simulation` (acceleration in m/s² or force per volume in
  Pa/m, array or function). Second order, with BGK, TRT, MRT and HRR, scalars, sponge layers and
  MPI. Not with a phase field or the adjoint, and on a refined grid not with immersed bodies; it is
  not in a checkpoint. Tests: `python/tests/test_body_force_field.py`,
  `tests/test_refined_sources.cpp`, `tests/test_mpi.cpp`.
- `Simulation.add_noise(velocity=, scalars=, seed=)`: random noise on top of the start, so that an
  instability can grow; sizes in the units of the run, velocity noise without divergence, the same
  noise with and without `refine=`. Test: `python/tests/test_add_noise.py`. The convection and
  salt finger examples use it; their printed numbers changed with the start.
- Six new examples: `examples/porous_channel.py` (flow over and through a porous bed, against the
  exact Brinkman solution), `examples/stl_body.py` (drag of a 3D body from an STL file, checked by a
  momentum balance), `examples/oscillating_cylinder.py` (prescribed motion, force against Stokes'
  solution), `examples/taylor_green_turbulence.py` (BGK, MRT, LES and HRR at Re = 19200),
  `examples/long_run.py` (checkpoint, restart and HDF5 output) and `examples/mpi_vortices.cpp`
  (program `lattiflow_mpi`, built with the `mpi` preset). Tests: `python/tests/test_examples.py` (the
  five scripts).
- New example `examples/kelvin_helmholtz.py`: billow of a stratified shear layer, with the grid
  refined around the layer, and a chaotic case with several waves.
- New example `examples/double_diffusive_wake.py`: wake of a cylinder in a background of heat and
  salt on a refined grid, with sponge layers, the convective outlet and a smooth start from rest
  (drag coefficient 1.106, rms lift coefficient 0.180, Strouhal number 0.1472 with 64 cells across
  the cylinder).
- `RefinedSolver` has the derived fields, reductions, averages and statistics of `Solver`
  (`vorticity`, `q_criterion`, `nusselt`, `mean`, `time_average`, `energy_spectrum`, ...) with the
  same arguments plus `level=` (default: the uniform grid of the finest level). With `refine=[]`
  they equal `Solver` to 3·10⁻¹³ of the largest value. Derivatives are second order inside every
  level and first order in the cells next to an interface. Not on a refined grid:
  `method="moments"`, `device=True` and averages of derived fields; the averages are not in a
  checkpoint. Tests: `tests/test_refined_post.cpp`, `python/tests/test_refined_post.py`;
  [docs/algorithms/refined_output.md](docs/algorithms/refined_output.md).
- `RefinedSolver` has `set_fields`, `populations`, `set_populations`, `set_tau`,
  `set_scalar_diffusivity`, `set_brinkman`, `brinkman` and `write_vtk(extra=...)` of `Solver`, and
  `Simulation.set_velocity` takes an array on a refined grid (known issue 15). Arrays are on the
  level-0 grid (`set_populations`: the finest grid), `tau`, diffusivity and `alpha` are the level-0
  values. With `refine=[]` the runs equal `Solver` to 2·10⁻¹³. On two levels the viscosity measured
  after `set_tau` is within 0.07 % and the drag of a Brinkman patch within 0.01 % of a fine uniform
  grid. `set_brinkman` does not work with a sponge layer, porous zones or immersed bodies and is not
  in a checkpoint. Tests: `tests/test_refined_state.cpp`, `python/tests/test_refined_state.py`.
- `Simulation.add_scalar(..., background_gradient=None, source=None)`: the source of a scalar is
  given where the scalar is added, in your own units. `source` is the amount created per unit
  time, a number or an array with a value per cell. `background_gradient=G` makes the scalar the
  perturbation about a linear background with that gradient (per metre, one number per axis); the
  term -G·u is added for you. `sim.scalar(i)` returns the perturbation and
  `sim.scalar(i, total=True)` adds G·x at the cell centres of `sim.coordinates()`; `print(sim)`
  names the background and the source. Without the two arguments nothing changes and the scalar
  has no source term. `set_scalar_source` is unchanged and is the call for changing a source
  during a run: it replaces the source, the background stays. The result equals
  `set_scalar_source(i, velocity=-G)` bit for bit (`python/tests/test_scalar_background.py`).
  `examples/lee_waves.py` is written this way and prints the same numbers as before (wavelength
  2.910 D, residual velocities 1.6·10⁻³ and 8.6·10⁻⁴; with `--cells 32` 2.904 D); new example
  `examples/salt_fingers_gradient.py`: salt fingers in uniform gradients in a doubly periodic
  box (growth rate 0.0871 U / H, flux ratio 0.82).
- Refined grids are set up with the inputs of a uniform grid plus one argument, `refine=`: a list
  of boxes `(lower corner, upper corner, level)`. The same script without `refine=` is the uniform
  run. Guide: [docs/user-guide/grid-refinement.md](docs/user-guide/grid-refinement.md), with the
  tables of what works; tests: `python/tests/test_simulation_refined.py`; example:
  `examples/cylinder_refined_si.py`.
  - `lattiflow.Simulation(..., refine=[...])`, in your own units (SI or dimensionless). Boxes are
    in the coordinates of the domain; `cells` counts the cells of the coarsest level. Boundaries,
    body force, gravity, the initial velocity, bodies, scalars with buoyancy, `run`,
    `force` and the fields work as on a uniform grid. `velocity()`, `pressure()`, `density()`,
    `scalar(i)` and `coordinates()` are on the uniform grid of the finest level, or of `level=`.
    `print(sim)` gives cell size, time step, relaxation time, cells and region of every level;
    new: `sim.tau(level)`, `sim.cell_size(level)`, `sim.levels`, `sim.blocks`, `sim.level_map()`. Bodies of
    `add_geometry` work with every method (see the next entry). The grid is filled up to whole blocks with
    boundary layers outside the domain; a periodic axis must be a multiple of the block size.
  - `lattiflow.Solver(shape, ..., refine=[...])`, in lattice units: returns a `RefinedSolver` set
    up from the inputs of `Solver` (`add_boundary`, `sim.geometry = ids`, `add_geometry`,
    `set_uniform`, `body_force`, scalars, `run`, the field getters). The blocks are created at the
    first run or read, so the calls come in the order of a uniform script; no `build()`. Without
    `refine` the call is the uniform `Solver` as before. A call of `Solver` that a refined grid
    lacks raises `NotImplementedError`: "Solver.<name> is not available on a refined grid yet".
  - `RefinedSolver`: `build(geometry=...)` and the new `geometry` property take an id array on the
    level-0 grid, the form of `Solver.geometry`, besides the function;
    `add_geometry(shape, method="staircase")` adds a resting body as a wall (the cells of every
    level whose centre is inside) and returns its id for `boundary_force`; the constructor takes
    `refine=`. Existing calls are unchanged.
  - Checked: without boxes `Simulation` and `Solver` give the uniform run (velocity, density and
    pressure bit for bit in double precision; the force to 1.4·10⁻¹⁴ relative, a sum taken block
    by block); with boxes they equal the same case written by hand on `RefinedSolver` with
    `build()` in lattice units, bit for bit. Cylinder at Re = 100 for 150 D/U, staircase wall,
    refined (10 coarse cells per diameter) against the uniform grid as fine at the cylinder: drag
    coefficient 2.1304 against 2.1306 with 20 cells per diameter and 2.0915 against 2.0971 with
    40; Strouhal number 0.2367 against 0.2371 and 0.2382 against 0.2389
    ([runs](docs/user-guide/cylinder_refined_si_runs.txt)).
- Curved walls on refined grids: `add_geometry(shape)` puts the wall of a resting body at its exact
  position by interpolated bounce-back on every level, with the fractions the uniform grid as fine
  as that level has. 2D polygons and 3D meshes; C++ (`RefinedSolver::add_geometry`) and Python
  (`Simulation`, `Solver(..., refine=...)`, `RefinedSolver`). `force` / `boundary_force` work with
  it. The surface must lie inside one level, two of its cells away from the others; otherwise an
  error names the place. Checked: without boxes the velocity
  equals `Solver` bit for bit and the force to round-off, in 2D and 3D; with level 1 everywhere the
  same holds against the uniform grid with twice the cells. In a channel inclined by atan(1/2) the
  error falls with a mean order of 1.70 (staircase wall: 0.96). Cylinder at Re = 100 for 150 D/U
  against the uniform grid as fine at the cylinder: drag coefficient 2.0752 against 2.0736 with 20
  cells per diameter, 2.0645 against 2.0691 with 40; Strouhal number 0.2390 against 0.2391 and
  0.2395 against 0.2401 ([runs](docs/user-guide/cylinder_refined_si_runs.txt)). Tests:
  `tests/test_refined_curved.cpp`, `python/tests/test_simulation_refined.py`.
  How it works: [docs/algorithms/refined_step.md](docs/algorithms/refined_step.md#curved-walls).
- Example `examples/adjoint_shape.py`: shape optimization with the shape adjoint. A body of fixed
  area in a channel at a Reynolds number of 5, held by immersed-boundary markers; the script checks
  the adjoint derivative of the drag coefficient against a finite difference, then lowers the drag
  with L-BFGS-B (22.46 to 16.79 with the defaults, about a minute on 8 CPU threads). `--gif PATH` saves the
  shape per iteration. On the examples page under "Adjoint and optimization"; run briefly by
  `python/tests/test_examples.py`. The animation of `examples/adjoint_bend.py` no longer cuts its
  title and marks the iteration where `q` changes.
- Refined grids: scalar source terms and sponge layers. `RefinedSolver.set_scalar_source` and
  `RefinedSolver.set_sponge` (C++ and Python) take the arguments of `Solver`; before, they raised
  `NotImplementedError`. Rates are per level-0 time step and level L uses them times 2^-L, like the
  body force. A per-cell rate, source or target is a function of position, evaluated on every
  level, or an array on the level-0 grid (C++: `RefinedScalarSource`, `RefinedSponge`,
  `level0_field`). Layers and source regions may cross level interfaces. Without refinement the
  results equal the regular solver (below 3 × 10⁻¹⁴ in double precision); with two levels a
  balanced uniform state stays uniform to round-off, and a channel case with a layer and a source
  across the interfaces agrees with the fine uniform grid within 9.0 × 10⁻³ (velocity) and
  7.2 × 10⁻³ (scalar). Not with immersed bodies (sponge); in `lattiflow.ecs` only a sponge that relaxes the velocity alone; not stored in a
  checkpoint ([docs/source-sponge-guide.md](docs/source-sponge-guide.md), section 7).
- Refined grids: `RefinedSolver.boundary_force(id, centre)` (C++ and Python) returns the force and
  torque on bounce-back boundaries of the `build()` geometry (channel walls, a moving lid, a
  staircase body) by momentum exchange, as `Solver.boundary_force` does. Before, it worked for
  immersed (IBM) bodies only and raised an error for other ids. The links are summed on the level
  of their fluid cell and the result is in level-0 lattice units, at the end of the last level-0
  step. With one level it equals `Solver`; with level 1 everywhere it equals the uniform fine grid
  (round-off). An id that is no registered boundary raises an error. Tests:
  `tests/test_refined_force.cpp`, `python/tests/test_refined_force.py`; text:
  `docs/user-guide/grid-refinement.md`, `docs/algorithms/momentum_exchange.md`.
- Python: `RefinedSolver` takes more of the calls of `Solver`
  ([docs/user-guide/grid-refinement.md](docs/user-guide/grid-refinement.md) lists what works and
  what is not yet on refined grids). Existing calls are unchanged.
  - `set_scalar(array)` and an inlet profile `add_boundary("velocity", velocity=array)`: arrays on
    the level-0 grid (shape `shape`, `(dim, *shape)`). Every cell of every level takes the value of
    the level-0 cell that holds its centre, without interpolation; the result equals that of the
    function `lambda x, y: array[floor(x), floor(y)]`.
  - `pressure(level=None)` (ρ/3, as `Solver.pressure` for one phase) and `viscosity`.
  - `add_geometry(mesh, porosity=..., permeability=...)` in 3D (it was 2D only): `build()` marks
    the cells of every level whose centre is inside the surface. Without refinement the run equals
    the uniform solver's bit for bit.
  - `runner.H5Series` writes a `RefinedSolver` (it raised a `TypeError`): the fields on the uniform
    grid of the finest level, as `NpzSeries` stores them, with an XDMF file of that grid;
    `runner.load_h5` returns what `runner.load_npz` returns. The levels and blocks are not stored.
  - `lattiflow.check` runs its grid check (fewer than 8 fluid cells across a non-periodic axis) on
    a `RefinedSolver`, counting each plane of the finest grid in cells of the finest level present
    in it.
- `Simulation.add_scalar(..., buoyancy=)`: the buoyancy of a scalar as the vector in front of it in
  the momentum equation (the fluid feels `buoyancy * (C - reference)`), without `set_gravity` and
  an expansion coefficient. With it, equations made dimensionless are entered as they are written:
  viscosity for the momentum equation, one diffusivity and one buoyancy vector per scalar.
  `docs/units-guide.md` has the table for the free-fall and the diffusive scaling of
  Rayleigh-Benard convection; both give the same Nusselt number.
- Python: HDF5 output with an XDMF file for ParaView. `runner.H5Series(path, fields=("density",
  "velocity"), compression=None)` is a writer for `Runner.add_output` that puts all snapshots of a
  run into one file `path.h5` (one group per snapshot, attributes for the grid, the units and the
  version, optional gzip compression) and keeps `path.xdmf` up to date, which ParaView opens as a
  time series. Fields follow the rules of `NpzSeries`; with a `Simulation` values and coordinates
  are in SI units. A run picked up from a checkpoint appends to the file. `runner.load_h5(path)`
  reads the file back as the same dict that `runner.load_npz` returns. Serial, for `Solver`,
  `RefinedSolver` and `Simulation`. Needs `h5py`: `pip install "lattiflow[io]"` (new optional extra); without it the
  package works as before. Guide: `docs/user-guide/running.md`.
- Python: flux and Robin scalar boundaries in the SI-units interface.
  `Simulation.set_boundary(..., scalar=q, scalar_bc="flux")` takes the flux into the fluid in the
  scalar's unit times m/s (−κ ∂C/∂n with the normal pointing into the fluid), and
  `scalar_bc="robin"` with the new argument `scalar_transfer` (m/s) exchanges with surroundings at
  the value `scalar`. Both convert like a velocity (× Δt/Δx). These two names raised an error
  before; other calls are unchanged ([docs/units-guide.md](docs/units-guide.md), section 4).
- Python: `lattiflow.check` reports the lattice diffusivity of each scalar (check `"scalar"`). With
  τ_s = ½ + D/c_s² (c_s² = 1/3 in 2D, 1/4 in 3D): a note above 1.2 and a warning above 1.75, where a
  wave of 32 cells diffuses more than 1 % and 5 % too slowly (measured); a note below 0.55 and a
  warning below 0.51 ([docs/user-guide/preflight.md](docs/user-guide/preflight.md)).
- Teaching: three notebooks for readers who know fluid mechanics and are new to the lattice Boltzmann
  method, in [`notebooks/`](notebooks/README.md), stored with the output of a run on the CPU build:
  `N01_poiseuille_couette.ipynb` (units, relaxation time, walls, body force; plane Poiseuille and Couette
  flow against the exact profiles, grid convergence), `N02_lid_driven_cavity.ipynb` (Re = 100 on two
  grids against the table of Ghia, Ghia and Shin (1982) held in `examples/cavity.cpp`, vortex centre)
  and `N03_cylinder_wake.ipynb` (the case of `examples/cylinder.py` with 16 cells across the diameter:
  drag, lift, Strouhal number, blockage). Each ends with a check cell that asserts the result within a
  stated bound, and with three exercises. A page of the site,
  [Quick start for students](docs/getting-started/student-quickstart.md), covers the installation with
  pip, a first run, the notebooks and the three numbers to watch (relaxation time, Mach number, cells
  across the smallest length).
- Teaching: four more notebooks in [`notebooks/`](notebooks/README.md), in the same form:
  `N04_scalars_convection.ipynb` (a blob carried by a uniform flow against the exact solution; heated
  cavity at Ra = 10³, 10⁴ and 10⁵ against de Vahl Davis (1983)), `N05_porous_media.ipynb` (permeability
  from the flow between grains, Darcy and Forchheimer laws, a porous zone and its Brinkman layer against
  the exact solutions), `N06_complex_geometry.ipynb` (polygons and STL files, staircase and interpolated
  walls, force and torque; cylinder at Re = 20 against Schäfer and Turek (1996), array of spheres against
  Sangani and Acrivos (1982)) and `N07_refined_grids.ipynb` (the cylinder of N03 with `refine=`: accuracy
  and cost against the uniform grid). N04 and N07 need version 0.3.0.
- `Simulation`: source terms and sponge layers in SI units. `set_scalar_source(i, rate, velocity,
  field)` (scalar unit per second), `sponge_ramp(widths, rate)` (metres, 1/s) and
  `set_sponge(rate, velocity, scalars)`; before, they were reached through `Simulation.solver` in
  lattice units.

### Changed

- `add_geometry` on a refined grid: `method="auto"` now gives a resting body the interpolated wall,
  as on the uniform grid, and it is the default of `RefinedSolver.add_geometry` too. In 0.2.0
  `RefinedSolver` (Python default and `"auto"`, C++ `WallMethod::Auto`) made a resting body an
  immersed-boundary body. Pass `method="ibm"` (`WallMethod::IBM`) to keep that, also for a resting
  body added after `build()`, which only the immersed boundary allows. Moving bodies are immersed
  bodies as before.
- Immersed bodies on a refined grid: the enclosed volume in the force is now the number of cells
  inside the body on its level, as in `Solver` (before: the exact polygon area or mesh volume). Only
  the force on an accelerating body changes, by 0.3 % of its maximum for a cylinder of radius 6 cells.
- Documentation: the front page of the site shows the same first simulation as the readme (`Simulation`,
  cylinder at Re = 100); it showed the lattice-unit `Solver` script. In the readme, the quick start and
  the front page the script names the Reynolds number and computes the viscosity from it.
- The Rayleigh–Taylor animation (`examples/rayleigh_taylor.py --gif`) shows four periods side by side,
  a square picture, instead of one tall 1 : 4 strip.
- Examples: the folder is now a collection with one script per feature, listed with interface, run
  time and check in [examples/README.md](examples/README.md) and on the
  [examples page](docs/examples/index.md), which is arranged by feature and ends with a table of
  what has no example yet. `python/tests/test_examples.py` runs 25 of the scripts briefly on the
  CPU, and one of them with `--gif`.
  - New `examples/cavity.py`: lid-driven cavity at Re = 100 with `Simulation`, compared with the
    table of Ghia, Ghia & Shin (1982) that `examples/cavity.cpp` holds (largest deviation 0.0054 U
    with 64 x 64 cells).
  - `rayleigh_benard.py`, `salt_fingers.py` and `lee_waves.py` are rewritten on `Simulation`. The
    inputs are the dimensionless numbers (Rayleigh, Prandtl, Lewis number and density ratio;
    Reynolds and Froude number), from which the script computes the viscosity, the diffusivities
    and the buoyancy coefficients; the docstring states the equations as solved. The options
    changed: `--rayleigh`, `--prandtl`, `--cells`, `--length`, `--time` (and `--lewis`,
    `--density-ratio`; `--reynolds`, `--froude`) replace `--height`, `--steps`, `--diameter`,
    `--re`. They print the Nusselt number, the Nusselt and Sherwood numbers with the flux ratio,
    and the lee wavelength on the line y = D. The defaults are shorter than before; `--cells 128`
    gives the earlier grid of the two convection scripts.
  - `rayleigh_taylor.py`, `adjoint_bend.py`, `ecs_onset.py`, `viv_cylinder.py` and
    `cylinder_refined.py` keep their physics and get `--device`, a size option and a time or steps
    option where one was missing, a docstring that states the equations and the numbers of the
    case, and a default that is short on a CPU. The earlier, longer case is named in each
    docstring (`--width 128 --time 4`, `--cells 48 --iterations 80`, `--cells 24 --time 150`,
    `--levels 4 --steps 30000`). `viv_cylinder.py` still accepts `--D` and `--periods`, and
    `adjoint_bend.py` still accepts `--n`. `cylinder_refined.py` also prints the mean wake
    velocity of both grids.
  - `--gif PATH` on the scripts whose flow changes in time (`cylinder.py`, `rayleigh_benard.py`,
    `salt_fingers.py`, `lee_waves.py`, `rayleigh_taylor.py`, `viv_cylinder.py`,
    `cylinder_refined.py`): the script also saves an animated GIF, with the same colour range in
    every frame. `adjoint_bend.py --gif` animates the optimization, one frame per iteration. It needs matplotlib and Pillow. The examples page shows these animations.

### Fixed
- Refined grids: at the start with a body force, a drag, a rotation or a scalar source, the cells next
  to a level edge got a kick in the first step, and an error proportional to speed times force at every
  step (known issue 25). Test: `python/tests/test_refined_start.py`.
- `lattiflow.ecs` works on the CPU when CuPy is installed but finds no usable GPU; it stopped with a CUDA
  error before.
- `run_probes`, `unsteady_adjoint` and `lattiflow.ecs` raise an error when a term or a boundary depends
  on time; they held its last value without a message. The warning of a low relaxation time names
  `collision='hrr'` first.
- A `free_slip` or `partial_slip` face holds the scalar value it is given, for example the temperature
  of a heated wall; the value was ignored without a message and the face was insulated. Test:
  `python/tests/test_slip_wall_scalar.py`.
- Refined grids: an error while the grid is built (a wall on a refinement edge, a body without a
  cell) can be caught; the next call used to crash. `load_checkpoint` starts running averages again
  from zero instead of mixing two histories. `Simulation.set_sponge` and a scalar source per cell
  work for every domain size. Test: `python/tests/test_refined_review.py`.
- `RefinedSolver` with more than one level: a body force changed during a run started earlier on the
  finer levels, which left a constant velocity error of a quarter of the change (known issue 13). A force
  set after the initial state starts half a level-0 step later on every level; set a steady force
  before it.
- `set_scalar` / `set_scalar_uniform` after a run: the flux of the new scalar uses the velocity that
  `velocity()` gives, not the force set for the next step (known issue 14, both solvers).
- `RefinedSolver.set_uniform` left the buoyancy force out of the initial populations: with gravity
  set before it, the first velocities differed from `Solver` by half a step of that force.
- `RefinedSolver`: `velocity(0)` and the other getters with a `level` before the first step raised
  "call build() first" with `refine=` in the constructor; they create the blocks now.
- `write_vtk` of a refined grid on which every level-0 block is refined ended with a memory error.
- `examples/ecs_cylinder.py` uses 20 cells across the cylinder diameter by default (before: 8, which
  gave NaN during the warm-up at Re = 100). The plain command is now the validated case of the ECS guide.
- Python: an `NpzSeries` of a `RefinedSolver` stored the coordinates `x`, `y` (`z`) of the level-0
  grid next to fields on the finest grid, so their lengths did not match. They are now the
  cell-centre coordinates of the finest grid in level-0 cells (level-0 cell `i` centred on `i`).
  With one level nothing changes.
- TRT and MRT on a refined grid at a relaxation time close to 1/2: a shear flow through a level
  edge ended in NaN (known issue 24). With more than one level, Λ on level L is now
  min(`trt_lambda`, s(1/10 + 20 s)) with s = τ_L − 1/2. Results of refined TRT and MRT runs change
  where τ_L is below 0.6 (default Λ); BGK, uniform grids and larger τ do not change. Test:
  `tests/test_refined_stability.cpp`.
- The flux and Robin scalar walls on refined grids now have a test (`python/tests/test_refined_api.py`: a slab with the level
  interface across and along the walls, error below 4e-10 of the scalar difference).
- Two-phase flow: "velocity", "density" and "pressure" by name (derived fields, integrals, averages)
  used the populations as in a single-phase run; they are now those of `velocity()`, `density()` and
  `pressure()`. Quantities that need one viscosity or density raise an error.
- `set_uniform` / `set_fields`: the velocity in a porous zone under a sponge layer is the given one;
  the force of an immersed body from an earlier run no longer enters the new state; scalars keep their
  values and move with the new velocity, whichever of the two is set first.
- `set_gravity` after a run without gravity uses the present scalar values, not those of the start.
- `curl`, `enstrophy` and others of a field given as `"vorticity"` read a buffer they wrote.
- Cells of an inlet with a profile report the profile in `velocity()` and the probes, and
  `boundary_force` on such an inlet uses it.
- `nusselt` / `sherwood` with a flux, transfer or no-flux wall returned a wrong number; they raise an
  error. So do a moving velocity given to a body with an interpolated wall, and a profile for a boundary
  that is not a velocity boundary.
- `add_geometry`: a wall that passes exactly through a cell centre lost its link.
- Refined grids: fields on a grid coarser than the finest mixed wall cells into fluid cells; a
  `build()` that failed left the solver marked as built; scalars next to a level edge could be one state
  old when `set_uniform` followed a run; steps done before an error in `run()` count in `time_step`.
- Adjoint: a flow or an adjoint that became NaN was reported as converged. A number given to
  `set_scalar_diffusivity` replaces a diffusivity per cell.
- Tests of the corrections above: `python/tests/test_readback.py`.
- Python inputs: a refused call on a refined grid before the first step no longer comes back at the
  next one; inputs are copied when given; an error inside a geometry function is reported as it is;
  the components of an inlet profile are checked (one may be a number); negative bounds of a
  `region` box count from the end, as in NumPy; `populations` needs the right shape.
- `Simulation`: a body with a motion that starts from rest is an immersed one (it was taken for a
  body at rest, then refused its motion); a uniform inlet or a wall given after an inlet profile
  replaces the profile; `body_history` starts again with the state; `post.TimeSeries` works with a
  `Simulation`; `viz.animate` leaves masked cells blank.
- `lattiflow.ecs` refuses the convective outlet (`"outflow"`) on a uniform grid too: its own values
  are not in the state, and Newton's method reported a solution that was none.
- Tests: `python/tests/test_inputs.py`.
- `scripts/setup_wsl_env.sh` reads the type of the GPU with `nvidia-smi`: one command for every NVIDIA
  card from the GTX 10xx to the RTX 50xx. It built for an RTX 40xx unless `KOKKOS_ARCH` was set.
- `examples/rayleigh_benard.py`, `salt_fingers.py` and `docs/ecs/cylinder_branches.py` did not run with
  Python 3.10 and 3.11. The ECS examples choose the device themselves (`--device auto`).

## 0.2.0 (2026-12-15)

### Added
- For contributors: `CONTRIBUTING.md` (build, tests, branches, what a change must contain), issue and
  pull request templates, and a release checklist (`docs/release-checklist.md`); both are pages of the site.
- Python: scalars in the SI-units interface. `Simulation.add_scalar(diffusivity, initial=0.0)` takes
  the diffusivity in m²/s and returns the index of the scalar; `Simulation.set_scalar(values, i=0)`
  and `Simulation.scalar(i=0)` set and read it on the fluid cells (shape `sim.shape`);
  `Simulation.set_boundary(face, kind, ..., scalar=..., scalar_bc="auto")` gives the value on a
  face, one entry per scalar for several. Scalar values keep the unit they are given in. Buoyancy:
  `add_scalar(..., expansion=, reference=)` with `Simulation.set_gravity(gravity)` in m/s². The
  flux and Robin scalar boundaries stay with `Simulation.solver`. Existing calls are
  unchanged ([docs/units-guide.md](docs/units-guide.md), section 4).
- Python: preflight checks. `lattiflow.check(sim, steps=None, show=False)` looks at a `Solver`,
  `RefinedSolver` or `Simulation` before a long run and returns a list of findings, each with a
  level ("warning" or "note"), a message and a suggested fix: relaxation time near 0.5 or large,
  Mach number of the velocity field (boundary velocities included), memory (with the number of
  CPU threads on the CPU), number of cell updates
  for `steps`, and fewer than 8 fluid cells across a non-periodic axis. It prints nothing unless
  `show=True` (or `print(report)`) and is never called automatically
  ([docs/user-guide/preflight.md](docs/user-guide/preflight.md)).
- Post-processing without the simulation: the snapshot files of `runner.NpzSeries` hold the
  cell-centre coordinates `x`, `y` (and `z`), `runner.load_npz` returns them, and the plot functions
  of `lattiflow.viz` take `x=` and `y=`, so the axes show the positions of the domain.
- Scalar source terms: `Solver.set_scalar_source(i, rate, velocity, field)` (C++:
  `Solver::set_scalar_source(s, ScalarSource)`) adds Q = rate + velocity·ρu + field(x) to the equation
  of one scalar, second order in time. With `velocity` a background gradient can be taken out of a
  scalar, for stratified flow in perturbation form (internal waves are validated against
  ω = N kx/|k|). Uniform solver, 2D and 3D, CPU and GPU, also with MPI.
- Sponge layers: `Solver.set_sponge(rate, velocity, scalars)` (C++: `Solver::set_sponge(Sponge)`)
  relaxes the velocity and chosen scalars towards targets at a rate given per cell; a target is a
  constant or a per-cell profile (for example a background shear). The relation between the force and
  the velocity is solved exactly in each cell; the rate must be below 2 per time step.
  `lattiflow.sponge_ramp` builds the usual layers next to chosen faces. Guide:
  [docs/source-sponge-guide.md](docs/source-sponge-guide.md); example `examples/lee_waves.py`.
  Not yet on the refined solver, with moving (IBM) bodies, a phase field, the adjoint or
  `lattiflow.ecs`: these raise an error that names the combination.
- Python: porous shapes. `Solver.add_geometry(shape, porosity=..., permeability=..., forchheimer=None)`
  fills a shape (2D polygon, 3D STL file or mesh, placed with `scale` and `offset` like a solid
  body) with a new porous zone and returns the zone id: the cells whose centre is inside the shape
  are marked, one call per shape, each with its own porosity. Boundary cells and bodies stay; where
  two porous shapes overlap the later one takes the cells; porous shapes go before bodies with an
  interpolated wall and IBM bodies (an error otherwise). `RefinedSolver.add_geometry` takes the
  same arguments for 2D polygons, before `build()`. Calls without `porosity` are unchanged, and
  `add_porous` with ids written into `geometry` remains
  ([docs/user-guide/porous-media.md](docs/user-guide/porous-media.md)).
- A feature status page ([docs/feature-status.md](docs/feature-status.md)): the stable features, the
  experimental features and what is not included, each with the solver, the interface and the test
  that backs it.
- Python: a notice the first time an experimental feature is used in a session, as a warning of the
  new category `lattiflow.ExperimentalWarning`. It is given once per feature and names the status
  page. It is given for Smagorinsky LES, spring-mounted bodies in 3D, buoyant convection in 3D,
  immersed bodies on a refined grid in 3D, `lattiflow.ecs` on a 3D solver,
  `lattiflow.optimize.topology_optimize` and `lattiflow.heat.heat_topology_optimize`. Results do not
  change. To silence it: `warnings.simplefilter("ignore", lattiflow.ExperimentalWarning)`.
- `lattiflow.geometry` (Python): masks and cell-id arrays for `Solver.geometry` from shapes on the
  grid. `rectangle`, `box`, `circle`, `sphere`, `ellipse`, `polygon`; `channel` (walls, inlet and
  outlet in one call); `porous_media` (random overlapping or packed discs and spheres with a target
  porosity and a seed); `from_stl` (the library's voxelizer); `porosity`, `as_ids`.
  Guide: [docs/geometry-guide.md](docs/geometry-guide.md).
- `lattiflow.viz` (Python): Matplotlib plots of 2D fields. `plot_speed`, `plot_vorticity`,
  `plot_streamlines`, `plot_scalar`, `plot_convergence`, `animate`, and `vorticity` (NumPy). They
  take NumPy arrays and the arrays of `device_array`, and return the figure and axes. Matplotlib
  stays optional: `pip install lattiflow[viz]`. Guide: [docs/viz-guide.md](docs/viz-guide.md).
- `lattiflow.runner` (Python): a run manager that owns the time loop. `Runner(sim, stop_step=...,
  stop_time=..., wall_time_limit=...)` for a `Solver`, a `RefinedSolver` or a `Simulation`;
  schedules `EverySteps`, `EveryTime`, `EveryWallTime`, `AtSteps`, `AtTimes`; `add_callback`
  (a callback may stop the run); progress lines; a check that the run has not blown up;
  `add_output` for a `VtkSeries` or the new NumPy writer `NpzSeries` (whole fields, a plane, a
  line or a point; `load_npz` reads the series back); `add_checkpointer` (checkpoints on a
  schedule, the newest two kept, written under a temporary name and renamed) and
  `run(pickup=True)`, which continues from the newest checkpoint with everything due at the same
  steps as in a run that was not interrupted. The solver advances in the largest pieces the
  schedules allow; the results are the same bits as one `run(steps)`. `examples/cylinder.py` uses
  it. Guide: [docs/user-guide/running.md](docs/user-guide/running.md).
- Examples: a progress line about every two seconds while a script runs (step, speed in MLUPS, time
  passed, time left), from the helper `examples/progress.py`.
- Continuous integration: the workflow `ci.yml` builds LattiFlow without a GPU on every push to
  `development` and `main` and on every pull request to them, and runs the short C++ tests, the
  Python tests and, in a second job with MPI, the MPI tests. It has no GPU job.
- CTest label `long` on the five long C++ suites (`refined`, `refined_3d`, `refined_ibm`, `geometry`,
  `ibm`). `ctest` still runs every test; `ctest -LE long` runs the short set.
- Tests: checkpoint and restart is now also tested for D3Q27 with a scalar and a body force, and for
  the refined solver in 3D (two levels; D3Q19, D3Q27, D3Q19 with a scalar), bit for bit.

### Changed
- The animation of the front page (`docs/lattiflow3d.gif`) shows the wake of the first example:
  Reynolds number 100, cylinder at the origin, 800 x 200 cells. `examples/wake2d.py` is that case on
  `Simulation` (before: Re 150 on 2048 x 512 cells in lattice units).
- Docs: the recorded MPI checks were rerun on 2026-12-15 (CPU). `docs/mpi/mpi_checks.cpp` prints for the two
  former traps on which ranks the call threw and its message; `docs/mpi-guide.md` sections 7.1, 7.5 and 7.6
  quote the new output (both calls throw on every rank).
- C++: `Config::lattice` defaults to the new value `Lattice::Auto`, which is D2Q9 when `nz` is 1 and
  D3Q19 otherwise, as in Python. A program that set `nz > 1` without naming a lattice ran in 2D
  before (nz was ignored) and now runs in 3D on D3Q19. Programs that name the lattice are unchanged.

- Docs: the MPI guide, the Part B table of the feature catalogue and the comments of
  `docs/mpi/mpi_checks.cpp` say what the code does now (refined solver and `set_geometry` errors
  under MPI, HRR and convective outflow not available with MPI, source terms and sponge with MPI,
  checkpoints, runner, units).
- `examples/cylinder.py` is written with `Simulation`, like the first example of the readme:
  lengths in cylinder diameters, velocities in the inflow speed, the cylinder at the origin. It
  prints the drag coefficient and takes the Strouhal number from the lift. Its options are now
  `--time` (D/U), `--cells` (across the diameter) and `--height` (diameters) instead of `--steps`,
  `--diameter` and `--ny`; the dye is gone (scalars have their own examples). The figure
  `docs/cylinder.png` shows the vorticity alone.
- The first example of the readme and the quick start prints one line every 10 time units.
- `examples/channel_physical.py` gives its domain as `x=(0, length), y=(0, h)`.
- `Simulation(x=(min, max), y=(min, max)[, z=(min, max)], ...)`: the domain of the SI-units interface
  given by its extent along each axis; positions of bodies and `coordinates()` are then in these
  coordinates. `size=(Lx, Ly[, Lz])` still works (corner at 0).
- `Simulation.add_geometry(shape, ...)` is the name of the call that adds a body in the SI-units
  interface, the same name as on `Solver` and `RefinedSolver`. The earlier name `add_body` still works.
- Python error messages for combinations that are not supported now name the combination and say
  what to use instead: `unsteady_adjoint` with scalar objective terms; `ecs.tangent`,
  `ecs.vector_jacobian` and `ecs.optimal_perturbation` on a solver with scalars; the sum of two
  `adjoint.Objective` with two velocity targets, forces on two boundaries or two boundary fluxes.
- Examples: `examples/convection.py` is split into `examples/rayleigh_benard.py` and
  `examples/salt_fingers.py`, each with its own picture.
- Documentation: the readme is now a short overview (what LattiFlow does, installation, a first
  simulation, links). Its sections moved to the documentation site without loss: installation, quick
  start, MPI, validation and performance hold their text themselves instead of including the readme;
  new pages "Features at a glance", usage pages per feature (scalars, bodies, porous media, two-phase
  flow, grid refinement, ParaView output, checkpoint, post-processing, exact coherent structures,
  adjoint), "Project layout" and "Roadmap". The guides link to these pages instead of the readme.
### Fixed
- Tests: `test_arnoldi_drops_odd_even_modes` no longer requires the second copy of a repeated
  eigenvalue, which a Krylov method finds only through rounding (it failed on the Windows wheel
  build). The same reason as the change of 0.1.2, in the second half of the test.
- HRR collision with a buoyant scalar on several CPU threads: two identical runs gave different
  results (about 1e-8 in the populations after a few steps on 8 threads), and the result depended on
  the number of threads. The kernel read the neighbours' stored scalar value while the same pass
  wrote it. It now takes that value from the scalar populations of the previous step. Results of HRR
  runs with a buoyant scalar change at that level; BGK, TRT, MRT and HRR without a buoyant scalar
  are bit-identical. Not tested on a GPU.
- `set_uniform` / `set_fields`: `velocity()` now returns the given velocity in porous zones (uniform
  and refined solver) and in cells of a Brinkman field. Before, it returned
  $(u_0 - F/2\rho)/(1 - \alpha/2)$: 0.6 % off in a zone of porosity 0.6 and permeability 5, 33 % off
  with a Brinkman field of 0.5. Runs started in such cells change accordingly.
- Refined solver with more than one level: `set_scalar` after a run no longer changes the flow or
  the other scalars at the level interfaces (velocity differences of 9e-4 in one test).


## 0.1.2 (2026-12-15)

### Fixed
- Windows wheel: a run used one CPU thread unless `lattiflow.initialize(num_threads=...)` was called.
  It now starts with every logical core, like the Linux wheel. Measured with the 0.1.1 wheel on a
  1024 x 1024 grid in single precision: 10 MLUPS with one thread, 36 with 16 threads; the Linux wheel
  on the same machine under WSL2 reaches 192, so on Windows WSL2 remains the faster way.

## 0.1.1 (2026-12-14)

### Added
- Ready-made wheels on PyPI for Linux (x86-64, also under WSL2), Python 3.10 and newer:
  `pip install lattiflow` needs no compiler, no conda and no Kokkos. CPU build (OpenMP), Kokkos 5.1.0
  inside. The workflow `release.yml` builds them and runs the Python tests on each.
- A wheel for Windows itself (x86-64, Python 3.12 and newer), built with the Microsoft compiler and
  Kokkos with C++ threads in place of OpenMP. It passes the Python tests on a Windows machine of the
  build service; its speed has not been measured.

### Changed
- `pip install` from the source package now downloads Kokkos 5.1.0 and builds it into the module
  (CMake option `LATTIFLOW_FETCH_KOKKOS`), instead of needing an installed Kokkos. To build against an
  installed Kokkos (a GPU build, a conda package): `pip install . -C cmake.define.LATTIFLOW_FETCH_KOKKOS=OFF`;
  `scripts/install_python.sh` does this.
- pip builds no longer use `-march=native` (0.1.0 did, so a module built on one machine could stop with
  "illegal instruction" on another). `scripts/install_python.sh` and the CMake presets still tune for
  the build machine.

### Fixed
- 0.1.0: `pip install lattiflow` on a machine with an NVIDIA GPU and conda's CUDA build of Kokkos
  stopped with "Could not find `nvcc`". The default pip build no longer looks for an installed Kokkos.
- CPU: a scalar with values next to exact zeros (a dye between 0 and 1, for example) ran about four
  times slower in single precision, because the edge of the scalar fills with denormal numbers
  (below 1.2e-38). During a run the CPU threads now treat such numbers as zero; the earlier mode is
  restored after the run. `examples/cylinder.py` (800 x 200 cells, 8 threads) ran at 20 MLUPS with the
  dye against 91 without it; now the two run at the same speed (43 and 45 MLUPS in one test on a
  busy machine).
  Results change only in values below 1.2e-38 (single) or 2.2e-308 (double).

## 0.1.0 (2026-12-14)

First release. It was tagged at the owner's request before the 0.1 checklist was complete: there is no
continuous integration yet, no page that lists stable and experimental features, and no ready-made
wheels. Fixes follow in 0.1.x.

**Baseline, 2026-12-14:** branch `development` at commit `9265922`. Test counts and run times are in
[docs/baseline.md](docs/baseline.md). Entries below are changes after this baseline; the list under
"Before the baseline" names the changes of December 2026 that alter results.

### Added
- Packaging: a source package for PyPI (licence, author and links in `pyproject.toml`; `docs/` is not
  in the package), built and uploaded by the workflow `release.yml` from the tag. `pip install lattiflow`
  compiles the code and needs Kokkos 5.1 or newer; it was tested against Kokkos 5.3 from conda-forge
  (OpenMP, no GPU).
- This changelog, the decision log ([docs/decisions.md](docs/decisions.md)), the list of known issues
  ([docs/known-issues.md](docs/known-issues.md)) and the baseline record.
- The feature catalogue ([docs/feature-catalogue.md](docs/feature-catalogue.md)): for each feature, the
  test or script that validates it and a proposed status for 0.1; the standard features still missing.
- A documentation site built with Sphinx from the guides in `docs/`, with Python API pages generated
  from the docstrings ([docs/README-site.md](docs/README-site.md) gives the build commands), published at
  <https://duc-nguyen1410.github.io/LattiFlow/>.
- A CPU-only build for machines without a GPU: `bash scripts/setup_wsl_env.sh --cpu` builds a Kokkos
  with OpenMP only in its own folder, and the CMake preset `cpu` (`bash scripts/build.sh cpu`) uses it.
  It needs no CUDA toolkit. The GPU build is unchanged.
- A physical-units front end over the uniform solver, Python (`lattiflow.units`, decision 19):
  `Simulation` takes the domain size, viscosity, density and velocities in SI units, chooses the cell
  size and the time step, checks the lattice velocity and the relaxation time, and returns velocity,
  pressure, density and forces in SI units; `Units` is the conversion alone
  ([docs/units-guide.md](docs/units-guide.md), `examples/channel_physical.py`). `Solver` now warns
  when a boundary or initial velocity is above 0.3 in lattice units; its results do not change.
- Checkpoint and restart: `save_checkpoint(path)` and `load_checkpoint(path)` on the uniform, refined
  and MPI solvers, C++ and Python. The file holds everything that changes in time; the setup is
  rebuilt by the same script, and the run then continues as the one that wrote the file
  ([docs/algorithms/checkpoint.md](docs/algorithms/checkpoint.md)). With MPI, the restart needs the
  same number of ranks.

### Changed
- In a build without a GPU backend, the error for `device="gpu"` now says that the build has no GPU
  support and where to find how to build one.

### Before the baseline (changes in December 2026 that alter results)
- `set_uniform` / `set_fields` with a body force store the state so that `velocity()` returns the
  velocity that was set. Runs with a force start half a step later in the transient than before.
- `velocity()`, `density()`, `probe()` use the force of the last step, not the force that is set
  now (uniform, MPI and refined solvers). `probe()` applies the Brinkman correction.
- Post-processing: the 2D Delta criterion uses the 3D discriminant; spectra count wall cells as
  zero; `TimeSeries.run` runs the remaining steps; the MRT strain rate from the moments uses the
  bulk relaxation rate for the trace.
- `refine_near` keeps a margin of two fine cells, so that a wall does not touch a refinement
  interface. Layouts made by `refine_near` can contain more blocks than before.
- MPI: `set_geometry` with a bad id fails on every rank. `make_refined_solver` refuses a
  communicator with more than one rank.
- Timers use a steady clock.
- New boundary types: free slip, partial slip, zero gradient; scalar flux and Robin conditions;
  inlet profiles (`set_boundary_profile`).
