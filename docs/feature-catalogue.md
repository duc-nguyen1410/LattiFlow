# Feature catalogue (SF-0 audit)

This file lists what LattiFlow can do today and what proof of correctness the
repository holds for each feature. It was written on 2026-12-14 from the
`development` branch at commit `9265922`.

References of the form `readme.md:line` are to the readme of that commit. On
2026-12-14 the readme was shortened and its sections became pages of the
documentation site: the [validation table](resources/validation.md), the
[performance page](resources/performance-details.md), the [roadmap](resources/roadmap.md)
and the usage pages of the [user guide](user-guide/index.md).

How it was made:

- Every statement comes from a file that was opened. The source is given as
  `path:line`, a test name, or a guide section.
- No test, build or example was run for this audit. Numbers are copied from
  the files cited, not recomputed.
- "none found" means the files listed in the last section were searched and
  nothing was found. It does not mean the feature is wrong.

Short names used below:

- C++ tests are in `tests/`, Python tests in `python/tests/`. A bare name such
  as `test_boundaries.cpp:98` means `tests/test_boundaries.cpp`, line 98, and
  `test_outflow.py::test_outflow_channel` means that test in `python/tests/`.
- **U** = uniform `Solver`, **R** = `RefinedSolver`, **M** = uniform `Solver`
  with MPI. **Py** = Python API.

Kinds of evidence:

- **test**: asserted in a test that the suites run. `ctest` registers 16 C++
  suites (`CMakeLists.txt:72-78`) and the Python tests
  (`CMakeLists.txt:129-135`).
- **script**: a committed script reproduces a number given in a guide or in the
  readme. No test asserts it.
- **readme only**: a number is stated, but no test and no script was found.
- **consistency**: one configuration of LattiFlow compared with another
  (CPU = GPU, MPI = one device, refined = uniform, finite differences,
  dot-product tests). These are listed in their own column. They are not
  counted as validation against an independent reference.

Proposed status for v0.1:

- **stable**: at least one test or script compares the feature with an
  independent reference, and no open issue gives wrong results in the
  documented use.
- **stable (validated scope only)**: validated for a stated subset. The subset
  is named.
- **experimental**: implemented, but the validation is incomplete or an open
  issue affects the documented use. The reason is given.

---

## Part A. Features that exist

Columns: feature; where it is supported; validation evidence against an
independent reference; consistency-only checks; known limits or open issues;
proposed v0.1 status.

### A.1 Lattices and precision

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 1 | D2Q9 lattice | U, R, M; 2D; C++, Py | test: Taylor–Green vortex against the exact decay, amplitude error < 1e-2 (`test_taylor_green.cpp:108`; 0.13 % in `readme.md:1223`). test: Poiseuille against the exact parabola, L2 < 5e-3 (`test_boundaries.cpp:98`). | CPU = GPU < 1e-10 (`test_taylor_green.cpp:116`). Single vs double < 1e-4 of U (`:122`). MPI = one device (`test_mpi.cpp:105`). Refined = uniform (`test_refined.cpp:139`). | none found | stable |
| 2 | D3Q19 lattice (default) | U, R, M; 3D; C++, Py | Same two tests as row 1 (`test_taylor_green.cpp:108`; `readme.md:1230` says all lattices). | As row 1. Refined 3D = uniform < 1e-12 (`test_refined_3d.cpp:114`). | none found | stable |
| 3 | D3Q27 lattice | U, R, M; 3D; C++, Py | Same two tests as row 1. | As row 2. | MRT is not available on D3Q27 (`include/lattiflow/lattiflow.hpp:63-78`). | stable |
| 4 | Single precision | U, R, M; C++, Py | test: Taylor–Green on all lattices in single precision (`test_taylor_green.cpp:108`). | Single vs double < 1e-4 of U (`test_taylor_green.cpp:122`). | Mass drift 1e-5 to 1e-4 over long runs (`readme.md:1281-1283`). Tests use looser tolerances in single, e.g. 3e-3 for Darcy flow (`test_porous.cpp:83`). | stable |

### A.2 Collision models and turbulence

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 5 | BGK collision | U, R, M; 2D, 3D; C++, Py | test: rows 1 to 3. test: lid-driven cavity at Re = 100 against Ghia, Ghia & Shin (1982), deviation < 0.02 of the lid speed (`test_boundaries.cpp:185`). | CPU = GPU (`test_taylor_green.cpp:116`). | The wall error of bounce-back grows with tau (`test_collision.cpp:103`; table in `docs/collision-guide.md` §8.1). | stable |
| 6 | TRT collision | U, R, M; 2D, 3D; C++, Py | test: Poiseuille exact for every tau, error < 1e-8 (`test_collision.cpp:106`; `test_collision.py::test_poiseuille_exact_for_any_tau`). test: Taylor–Green decay < 1e-2 (`test_collision.cpp:183`). | TRT with Lambda = (tau − 1/2)² equals BGK to 1e-15 (`test_collision.cpp:244`). CPU = GPU < 1e-10 (`:187`). | none found | stable |
| 7 | MRT collision | U, R, M; D2Q9 and D3Q19 only; C++, Py | test: Poiseuille exact, < 1e-8 (`test_collision.cpp:106`). test: Taylor–Green decay < 1e-2 (`:183`). | CPU = GPU (`:187`). | Rejected on D3Q27 (`include/lattiflow/lattiflow.hpp:63-78`; `docs/collision-guide.md` §8.1). | stable |
| 8 | HRR collision | U, R, one device; 2D, 3D; C++, Py | test: Poiseuille converges at second order, order between 1.95 and 2.05 (`test_collision.cpp:125`). test: Taylor–Green decay < 1e-2 (`:183`). test: second order on refined grids (`test_refined_hrr.cpp`). | Restart is seamless (`test_collision.py::test_hrr_restart_is_seamless`). | Rejected with MPI (`src/mpi.cpp:415-416`) and with LES (`test_collision.cpp:346-348`). Not with a phase field. In porous zones it runs but is "Not validated" (`docs/collision-guide.md` §6.8). | stable (validated scope only): one device, no LES, no porous zones, no phase field |
| 9 | Smagorinsky LES | U, R, M (`docs/mpi-guide.md:396`; `docs/collision-guide.md` §5.5); not with HRR; C++, Py | none found. The only test is a stability test: 3D Taylor–Green at Re about 19 200 on 32³, BGK blows up, BGK or TRT with LES stays stable and the energy decays (`test_collision.cpp:313-329`; `readme.md:1228` names the reference "stability"). | LES switched off equals BGK bit for bit (`test_collision.cpp:269`). `test_collision.py::test_les_adds_viscosity`. | No wall damping, so the model is too dissipative near walls and the wall shear stress is wrong; it adds viscosity in laminar shear; the result depends on C_s (`docs/collision-guide.md` §5.4). | experimental: no comparison with a turbulent reference flow |

### A.3 Forcing and flow boundaries

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 10 | Uniform body force | U, R, M; C++, Py | test: Poiseuille driven by a body force, L2 < 5e-3 (`test_boundaries.cpp:98`; 2–4e-4 in `readme.md:1230`). | Zero velocity in a hydrostatic state (`test_velocity_output.py`). | none found | stable |
| 11 | Periodic edges | U, R, M; C++, Py | test: Taylor–Green in a periodic box (`test_taylor_green.cpp:108`). Periodic is the default on every edge without boundary cells (`docs/methods.md:385`). | none | none found | stable |
| 12 | No-slip wall | U, R, M; C++, Py | test: Poiseuille (`test_boundaries.cpp:98`), cavity against Ghia et al. (`:185`). | Mass drift < 1e-11 (`test_boundaries.cpp:103`). | Wall position error depends on tau with BGK (row 5). | stable |
| 13 | Moving wall | U, R, M; C++, Py | test: Couette against the linear profile, < 1e-3 (`test_boundaries.cpp:135`; 2e-11 in `readme.md:1231`). test: Couette with a density gradient, < 2e-3 (`:357`). test: cavity (`:185`). | Refined: `test_outflow.py::test_moving_wall_uses_local_density`. | none found | stable |
| 14 | Velocity inlet, uniform | U, R, M; C++, Py | test: inlet and outlet channel; flux constant to < 1e-3, flux against U·H < 2e-2, u_max/u_mean against 1.5 < 2e-2 (`test_boundaries.cpp:239-243`). | `test_python.py::test_update_boundary_changes_inflow`. | The corner links make the flux U(H − 1/3), not U·H (`docs/boundaries/boundary-guide.md` §9). | stable |
| 15 | Inlet velocity profile (array or callable) | U, R, M; C++, Py | test: parabolic inlet; flux constant < 1e-9, profile against the inlet < 1e-2, shape < 1e-2 (`test_boundaries.cpp:541-551`; `test_boundary_types.py::test_profile_inlet`). Refined: `test_refined.cpp:686-689`. | Array = callable (`test_boundary_types.py::test_profile_array_equals_callable`). Refined = uniform to 1e-12 (`::test_refined_profile_matches_uniform`). | The adjoint rejects profiles (`docs/boundaries/boundary-guide.md` §9). | stable |
| 16 | Time-varying inlet amplitude | U; C++, Py (R and M not checked) | test: flux follows a(t), < 1e-2 and < 3e-2 (`test_boundaries.cpp:575-577`; `test_boundary_types.py::test_time_varying_amplitude`). | none | In Python the amplitude is applied one step at a time, and `run_probes` does not apply it (`docs/boundaries/boundary-guide.md` §9). | stable |
| 17 | Pressure outlet | U, R, M; C++, Py | test: channel with a pressure outlet, same checks as row 14 (`test_boundaries.cpp:239-248`). | none | Reflects sound: reflection coefficient 0.617 for an acoustic pulse (`docs/boundaries/outflow-guide.md` §6). Not with a phase field (`readme.md:803-806`). | stable |
| 18 | Pressure inlet | U; C++, Py (R and M not checked) | test: pressure inlet and pressure outlet against Hagen–Poiseuille, < 2e-2; flux constant < 1e-3 (`test_boundaries.cpp:663-673`; `test_boundary_types.py::test_pressure_inlet`). | none | none found | stable |
| 19 | Convective outflow | U, R; not M, not with a phase field (`docs/boundaries/outflow-guide.md` §8); C++, Py | test: channel with outflow, mass balance and developed parabola (`test_boundaries.cpp:239-248`). script: cylinder at Re = 100 against a long domain with a pressure outlet (St 0.2015, C_d 1.699), within 1 % down to L = 6D (`docs/boundaries/cylinder_outflow.py`; `outflow-guide.md` §6). | Reflection less than 0.4 of the pressure outlet on three lattices (`test_boundaries.cpp:304-305`; `test_outflow.py::test_outflow_reflects_less_than_pressure`). Refined: `test_outflow.py::test_refined_outflow`, `::test_refined_outflow_3d`. | "Known limitation: sheared flow at the outlet": in a Poiseuille channel the centreline to mean ratio is 1.5 + 0.16 at the outlet, against + 0.030 for the pressure outlet (`outflow-guide.md:537-558`). `test_outflow.py::test_outflow_channel` pins these values. Needs a velocity inlet. Backflow is not controlled. | stable (validated scope only): uniform and refined solver, with a velocity inlet, results taken at least one channel height before the outlet |
| 20 | Zero-gradient outlet | U, R, M; C++, Py | test: free-slip channel, flux constant < 1e-9, density change < 1e-9 (`test_boundaries.cpp:627-632`). Refined: `test_refined.cpp:739-742`. | none | "First order". With no-slip walls mass piles up: outflow stays at 0.787 of the inflow and the mean density rises from 1.07 to 2.88 (`docs/boundaries/boundary-guide.md` §7.5; `include/lattiflow/lattiflow.hpp:108-136`). | stable (validated scope only): outflows without a streamwise pressure gradient |
| 21 | Free slip (symmetry) | U, R, M; C++, Py | test: half channel with a free-slip wall against the parabola, < 5e-3; plug flow < 1e-10 (`test_boundaries.cpp:425-439`). | Half channel = full channel < 1e-12 (`test_boundaries.cpp:424`; `test_boundary_types.py::test_free_slip_half_channel_equals_full`). | Flat walls on grid lines only. Not on bodies. `boundary_force()` is not correct on slip walls. The adjoint rejects it (`docs/boundaries/boundary-guide.md` §9). | stable |
| 22 | Partial slip (Navier) | U, R, M; C++, Py | test: Navier-slip Poiseuille for slip lengths 0, 1, 4, 16; tolerance 1e-5 with TRT and 1e-3 with BGK (`test_boundaries.cpp:479-483`; `test_boundary_types.py::test_partial_slip_poiseuille`). | none | With BGK there is extra numerical slip; use TRT. Flat walls only (`docs/boundaries/boundary-guide.md` §9). | stable |

### A.4 Scalar boundaries

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 23 | Fixed value (Dirichlet) | U, R, M; C++, Py | test: conduction between a hot and a cold wall, < 1e-6 (`test_scalar.cpp:128`). | none | none found | stable |
| 24 | Zero flux (adiabatic) | U, R, M; C++, Py | test: insulated walls in shear flow, drift < 1e-12 (`test_scalar.cpp:202`). test: heated cavity with adiabatic walls (row 36). | none | none found | stable |
| 25 | Fixed flux (Neumann) | U, R, M; C++, Py | test: exact linear profile, < 1e-9 in double (`test_boundaries.cpp:725`; `test_boundary_types.py::test_scalar_flux_and_robin`). Refined: `test_refined.cpp:773`. | none | The flux is per link, so on staircase walls it is not the true area. The scalar adjoint rejects it (`docs/boundaries/boundary-guide.md` §9). | stable |
| 26 | Robin (convective wall) | U, R, M; C++, Py | test: exact linear profile for h = 0.01 and 1, < 1e-9 in double (`test_boundaries.cpp:725`). | none | The scalar adjoint rejects it (`docs/boundaries/boundary-guide.md` §9). | stable |
| 27 | Scalar outflow | U, R, M; C++, Py | test: channel filled from the inlet, < 3e-3 away from the outlet and < 2e-2 with the outlet layer (`test_scalar.cpp:168-169`). | `test_outflow.py::test_outflow_scalar_leaves`. | First order; error in a layer of about 10 cells (`readme.md:596-597`). | stable |

### A.5 Bodies and geometry

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 28 | Geometry input: polygons (2D), STL meshes (3D), `sphere`, `circle` | U, R (IBM only); not M (`docs/mpi-guide.md:424`); C++, Py | test: STL round trip, binary and ASCII (`test_geometry.py::test_stl_round_trip`; the ASCII file is read at lines 15-18). test: volume of a rasterised sphere within 5 % (`::test_3d_body_from_file`). Used by rows 29 to 32. | none | No watertightness check, rotation or boolean operations were found (Part B). | stable |
| 29 | Interpolated bounce-back, static bodies | U only; 2D, 3D; C++, Py | test: Schäfer & Turek (1996) cylinder 2D-1, C_D within 1e-2 of 5.5795 and C_L within 0.01 of 0.0106 (`test_geometry.cpp:73-74`; 5.5826 in `readme.md:599-632`). test: sphere array against Sangani & Acrivos (1982), K within 1.5e-2 (`test_geometry.cpp:122`). | Momentum-exchange force = body force < 1e-2 (`test_geometry.cpp:120`). | With BGK the drag drifts with tau: −0.7, −1.7, −2.7 % at tau 0.6, 0.8, 1.0 (`readme.md:629-632`). Not on `RefinedSolver`, not with MPI, not with a phase field. | stable |
| 30 | Staircase bodies | U only; C++, Py | readme only: C_D = 5.6746 (+1.7 %) (`readme.md:599-632`). The test runs this case with a tolerance of 1.0, "reported for comparison only" (`test_geometry.cpp:132`). | Differs from interpolated (`test_geometry.py::test_interpolated_differs_from_staircase`). | First-order wall position. | stable (validated scope only): the wall rule is the half-way bounce-back of row 12; the body force is reported, not asserted |
| 31 | Immersed boundary, static body | U, R; 2D, 3D; C++, Py | test: Schäfer–Turek C_D within 0.015 (`test_ibm.cpp:78`; 5.5613 in `readme.md:634-677`). test: sphere array, K within 0.03 (`test_ibm.cpp:182`). | none | Not with MPI, not with a phase field. | stable |
| 32 | Immersed boundary, prescribed motion | U, R; 2D, 3D; C++, Py | test: circular Couette, L2 < 0.02 and torque < 0.015 (`test_ibm.cpp:142-143`). | Galilean invariance < 0.02 (`test_ibm.cpp:100-102`). `test_ibm.py::test_moving_cylinder`. | Two bodies closer than about four cells interact through their delta functions (`docs/refined-ibm-guide.md` §7). | stable |
| 33 | Spring-mounted body, 2D | U only; translation only; C++, Py | test: integrator against the exact damped oscillator, frequency < 1e-6 (`test_ibm.cpp:236-250`). test: added mass against potential flow plus the Stokes term, difference < 0.25; "the check is loose" (`test_ibm.cpp:295`; `docs/methods.md:864-872`). script: vortex-induced vibration at Re = 150 against Qin et al. (2020): A/D 0.553 against 0.551 at U* = 4 (`examples/viv_cylinder.py`; `docs/viv/viv_sweep.csv`; `readme.md:1224`). | `test_ibm.py::test_spring_mounted_cylinder`. | Light bodies are unstable: use m* ≥ 2 (`readme.md:703-704`; `docs/methods.md:824-827`). Amplitude 6–15 % low on the upper branch, cause "not yet tested" (`docs/viv/README.md:29-31`). Rotation stays prescribed. Not on `RefinedSolver` (`include/lattiflow/refined.hpp:207`). | stable (validated scope only): 2D, one degree of freedom, m* ≥ 2; peak amplitude validated, upper branch 6–15 % low |
| 34 | Spring-mounted body, 3D | U only; C++, Py | none found. `readme.md:681` states 2D and 3D. | none found | As row 33. | experimental: no 3D validation found |

### A.6 Scalars, buoyancy and porous media

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 35 | Passive scalars (D2Q5, D3Q7; up to 4) | U, R, M; C++, Py | test: diffusion of a sine mode and advection–diffusion at U = 0.05, amplitude < 1e-2, phase < 1e-2 rad (`test_scalar.cpp:91-93`). test: conduction < 1e-6 (`:128`). | Drift < 1e-12 in double (`test_scalar.cpp:96`). | Single precision note in `readme.md:593-595`. | stable |
| 36 | Natural convection (Boussinesq), 2D | U, R, M; C++, Py | test: heated cavity against de Vahl Davis (1983), Nu = 1.118, 2.243, 4.519 at Ra = 1e3, 1e4, 1e5, within 1e-2 (`test_convection.cpp:101`, `:228-232`; `test_buoyancy.py::test_heated_cavity_nusselt`). test: Rayleigh–Bénard onset within 1e-2 of 1707.76 (`test_convection.cpp:189`). | MPI = one device (`test_mpi.cpp`, case `convection`). | none found | stable |
| 37 | Double-diffusive convection, 2D | U; C++, Py | test: salt-finger onset against linear theory, within 2e-2; stable with equal diffusivities (`test_convection.cpp:212-218`). | none | none found | stable |
| 38 | Buoyant convection, 3D | U; C++, Py | none found. `examples/convection3d.py` exists (`readme.md:108-109`), with no reference value. | 3D scalar transport is tested (row 35). | none found | experimental: no 3D reference comparison found |
| 39 | Porous zones (Darcy, Brinkman, Forchheimer) | U, R, M; 2D, 3D; C++, Py | test: uniform medium against Darcy's law and the Forchheimer root, < 1e-6 in double (`test_porous.cpp:83-84`; `test_porous.py::test_darcy_flow`). test: Brinkman channel and layered channel < 1e-2 (`test_porous.cpp:176`); convergence ratio > 3.0 (`:151`). script: Darcy limit over five decades of Da, within 0.7 % (`docs/scalar_porous/porous_channel.py`; `docs/scalar-porous-guide.md` §5.8). | Refined = uniform < 5e-3 (`test_porous.cpp:236`). | A zone must lie inside one refinement level (`test_porous.cpp:250`). A Brinkman layer thinner than a cell is not resolved (`docs/scalar-porous-guide.md` §5.8). Scalars have no porosity or heat-capacity factor, so transients run at the wrong speed if the ratio is not 1 (`docs/scalar-porous-guide.md` §5.7). | stable |

### A.7 Two-phase flow (phase field)

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 40 | Static and steady two-phase flow | U only; 2D, 3D; C++, Py | test: Laplace law at density ratio 1 and 1000, pressure jump within 0.1; spurious currents < 1e-4 (`test_multiphase.py::test_laplace_and_mass`, lines 23-28). test: layered Poiseuille, error < 0.03 (`::test_layered_poiseuille`, line 53). script: `docs/multiphase/laplace.py` (`readme.md:1259`). | Mass < 1e-10 (`test_multiphase.py:23`). Hydrostatic start (`::test_hydrostatic_start`). | At interface width 4 and ratio 1 the pressure jump is about 7 % low for every radius (`docs/multiphase-guide.md` §6.2). Not with scalars, porous zones, pressure boundaries, bodies, LES or probes; no refined solver, no MPI (`readme.md:803-806`; `docs/multiphase-guide.md` §7.3). Contact angle fixed at 90°. No C++ test. | stable (validated scope only): static drops and layered flow, pressure jump within 10 % |
| 41 | Dynamic two-phase flow, low density ratio | U only; 2D; C++, Py | script: rising bubble, Hysing et al. (2009) case 1 (ratio 10), D = 100: V_max 0.2430 against 0.2417, y_c(3) 1.0787 against 1.0813 (`docs/multiphase/rising_bubble.py`; `docs/multiphase-guide.md` §6.4). script: Rayleigh–Taylor growth rate −3.9 % and −2.6 % (`examples/rayleigh_taylor.py`; `readme.md:1261`). | none | No test covers a dynamic case. The reference values are "as quoted in `rising_bubble.py`; not rechecked against the paper here" (`docs/multiphase-guide.md:1026-1029`). Oscillating drop period 5–8 % long after the viscous correction (`docs/multiphase-guide.md` §6.3). | stable (validated scope only): density ratio up to 10, by script only |
| 42 | Dynamic two-phase flow, high density ratio | U only; 2D; C++, Py | none. Hysing case 2 (ratio 1000) is "not reproduced": y_c 0.928 against 1.125–1.138 (`docs/multiphase-guide.md:1049-1059`; `readme.md:1263`). | none | A bubble at ratio 1/1000 blows up with BGK after 734 steps (`docs/multiphase-guide.md` §6.3). "Dynamic flows are validated up to ratio 100" is stated (`docs/multiphase-guide.md:1131-1139`), but no reference comparison at ratio 100 was found. | experimental: the ratio 1000 benchmark is not reproduced |

### A.8 Refined solver

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 43 | Block refinement, 2D flow | R; D2Q9; C++, Py | test: Couette through level interfaces < 2e-5 (`test_refined.cpp:157`), block sizes 16, 32, 64 (`:248`). test: Poiseuille < 1e-3 or < 3 times the uniform error (`:188-190`). test: boundary types across interfaces (`:640-773`). | No refinement = uniform solver (`test_refined.cpp:139`). script: cylinder at Re = 100, St 0.1918 on both grids (`examples/cylinder_refined.py`; `docs/boundaries/cylinder_refined_runs.txt`). | With flow through a refined region the mass drifts by about −2e-9 per level-0 step at u = 0.05 (`readme.md:959-963`); the test allows 1e-4 (`test_refined.cpp:416`). HRR rejected (row 8). No phase field, no adjoint, no derived fields. Extra VTK fields are ignored (`include/lattiflow/vtk.hpp:49`). With `mpi_comm` set, every rank runs the whole grid without an error (`docs/mpi-guide.md:928-931`). | stable |
| 44 | Block refinement, 3D flow | R; D3Q19, D3Q27; C++, Py | test: Couette with interfaces normal to x, y, z < 2e-5 (`test_refined_3d.cpp:127`). test: Poiseuille < 1e-3 or < 3 times the uniform error (`:144-146`). | No refinement = uniform < 1e-12 (`test_refined_3d.cpp:114`). | As row 43. | stable |
| 45 | Scalars and buoyancy on refined grids | R; 2D, 3D; C++, Py | test: conduction through an interface < 1e-5 (`test_refined.cpp:321`; 3D `test_refined_3d.cpp:214`). test: heated cavity at Ra = 1e4, Nu within 1e-2 of 2.243 (`test_refined.cpp:401`). | Scalar = uniform < 1e-12 (`test_refined.cpp:293`; `test_refined_3d.cpp:192`). | Buoyancy is validated in 2D only. | stable |
| 46 | Immersed boundary on refined grids, 2D | R; prescribed motion only; C++, Py | none found against an independent reference. The oscillating-cylinder script uses the set-up of Dütsch et al. (1998) but compares with the uniform grid (`docs/refined-ibm-guide.md` §5.3). | test: force of an oscillating cylinder within 3 % of the uniform fine grid (`test_refined_ibm.cpp:149`). script: cylinder at Re = 100, refined vs uniform C_D −0.36 %, St −0.65 % at D = 20 (`docs/refined_ibm/cylinder_re100.py`; `docs/refined-ibm-guide.md` §5.2). | One level per body; static refinement; spring mounts throw; no MPI (`docs/refined-ibm-guide.md` §7). | stable (validated scope only): 2D, by agreement with the uniform immersed boundary of rows 31 and 32 |
| 47 | Immersed boundary on refined grids, 3D | R; C++, Py | none found | Smoke test: sphere on level 1, mean drag within 0.03 of the uniform grid (`test_refined_ibm.cpp:253`). | "A 3D body near a real level interface has not been compared with a uniform grid" (`docs/refined-ibm-guide.md:483-484`). | experimental: only a smoke test in which the whole domain is one level |

### A.9 Parallel runs and devices

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 48 | MPI (slab decomposition) | U only; 2D, 3D; C++ only | none of its own. The physics is that of the one-device solver. | test: fields, populations, scalars and probes bit-identical to one device; VTK bytes identical (`test_mpi.cpp:105-116`), on 1, 2, 4 CPU ranks and 2 GPU ranks (`CMakeLists.txt:81-99`). script: `docs/mpi/mpi_checks.cpp`, `run_checks.sh`. Restart across rank counts is bit-identical (`docs/mpi-guide.md` §7.3). | Built and tested only with `LATTIFLOW_ENABLE_MPI`. Not with bodies, phase field, derived fields, reductions, averaging, device arrays, HRR, convective outflow (`docs/mpi-guide.md` §5.2; `src/mpi.cpp:415-416`). The tests miss NaN in field differences; a `set_geometry` error is thrown on some ranks only (`docs/mpi-guide.md` §10). Python has no MPI. | stable (validated scope only): the features listed in `docs/mpi-guide.md` §5.1, by bit-identity with one device |
| 49 | OpenMP (CPU) | all | Every test runs on the CPU. | — | none found | stable |
| 50 | CUDA (GPU) | all except where noted | Every C++ test and most Python tests add the GPU when `gpu_available()` is true. | CPU = GPU < 1e-10 (`test_taylor_green.cpp:116`; `test_collision.cpp:187`; `test_python.py::test_gpu_matches_cpu`). | On a build without CUDA the GPU checks are left out without a message (Part D). | stable |

### A.10 Output

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 51 | VTK `.vti` and `.pvd` | U, M; C++, Py | test: file read back value by value (`test_vtk.py::test_vti_roundtrip_matches_solver`); read by VTK's own reader (`::test_readable_by_vtk`, skipped without the VTK package); series (`::test_series_writes_pvd`). | MPI bytes identical (`test_mpi.cpp:116`). | Under MPI rank 0 writes one file; no parallel `.pvti` (`docs/mpi-guide.md:473-476`). | stable |
| 52 | VTK for refined grids (`.vtm` and one `.vti` per level) | R; C++, Py | test: `test_refined.py::test_vtk_output` (lines 150-192): owned cells equal the solver arrays, the levels tile the domain once; VTK's multiblock reader opens it when the VTK package is installed. | none | Extra derived fields are ignored (`include/lattiflow/vtk.hpp:49`). | stable |
| 53 | Restart in memory (`populations`, `set_populations`) | U, M; C++, Py | test: `test_python.py::test_populations_roundtrip_restores_state`. | Bit-identical across rank counts (`docs/mpi-guide.md` §7.3). | `set_populations` does not restore the step counter (`docs/mpi-guide.md` §5.5). `save_checkpoint` and `load_checkpoint` write and read a file and restore it (`test_checkpoint.py`, `tests/test_checkpoint.cpp`). | stable |

### A.11 Post-processing, statistics and probes

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 54 | Gradient operators (`grad`, `div`, `curl`, `laplacian`) and vorticity | U; not M (`docs/mpi-guide.md:428`); not R; C++, Py | test: exact on polynomials, < 1e-12 (`test_postprocess.cpp:146-180`). test: second order on Taylor–Green, 2 ± 0.1 (`:218-219`). | Against NumPy (`test_postprocess.py`). | none found | stable |
| 55 | Strain rate, dissipation, wall shear stress | U; C++, Py | test: Poiseuille wall shear stress against F·H/2, < 1e-5 in double (`test_postprocess.cpp:280`). test: dissipation against −dE/dt, < 1e-2 (`:364`). | Moments against finite differences < 1e-2 (`:373`). | With LES the wall shear stress is wrong (row 9). | stable |
| 56 | Vortex criteria (Q, lambda-2, Liutex, Omega, Liutex-Omega, Delta) | U; C++, Py | test: Liutex of solid rotation < 1e-6 (`test_postprocess.cpp:405-410`), zero in pure shear (`:418`), Lamb–Oseen vortex < 2e-2 (`:440`). | Criteria agree (`:463`). | `liutex_omega` has no Python test call (Part D). | stable |
| 57 | Stream function (2D) | U; Py | test: velocity recovered from the stream function, 1e-2 (`test_postprocess.py::test_stream_function_recovers_velocity`). | — | 2D only. | stable |
| 58 | Reductions (`integrate`, `mean`, `rms`, `norm`, `max`, `min`, `plane_average`, `surface_integral`, `flux_through`, `kinetic_energy`, `enstrophy`, `reynolds_number`) | U; not M (`docs/mpi-guide.md:429`); C++, Py | test: exact values (`test_postprocess.cpp:531-564`; `test_postprocess.py::test_reductions_exact`, `::test_flux_and_energy`). test: 2ν·enstrophy against dissipation < 1e-2 (`test_postprocess.cpp:377`). | none | none found | stable |
| 59 | Nusselt number (all forms), Sherwood number, buoyancy flux, thermal dissipation | U; C++, Py | test: conduction, every form equals 1 to 3e-4 (`test_postprocess.cpp:609`). test: Rayleigh–Bénard at Ra = 1e4, Nu within 2e-2 of 2.661, Clever & Busse (1974) (`:638`). | Forms agree < 1e-2 (`:637`). Buoyancy flux = mean dissipation < 2e-2 (`:642`). | `thermal_dissipation` has no Python test call (Part D). | stable |
| 60 | Force and torque on bodies (`boundary_force`) | U, R; not M; C++, Py | test: rows 29 and 31. | Force = body force < 1e-2 (`test_geometry.cpp:120`). Refined grids: `test_refined_force.cpp`. | Not correct on free-slip or partial-slip walls (`docs/boundaries/boundary-guide.md` §9). Refined grids: bounce-back walls of the `build()` geometry and IBM bodies; curved walls are staircases there. | stable |
| 61 | Time averages, RMS, Reynolds stress, covariance | U; not M (`docs/mpi-guide.md:430`); C++, Py | test: equal to explicit accumulation, bit-identical or < 1e-15 (`test_postprocess.cpp:671-686`). | — | none found | stable |
| 62 | Spectra, PDFs, skewness, flatness (`lattiflow.post`) | U; Py only | test: FFT peak and Parseval, spectrum slope −5/3 ± 0.15 on a synthetic field, PDF moments (`test_postprocess.py::test_fft_peak_and_parseval`, `::test_spectrum_slope_and_nonperiodic_axis`, `::test_pdf_and_moments`). | — | `wavenumbers` has no direct test call (Part D). | stable |
| 63 | Time series, dominant frequency, Strouhal number | U; Py only | test: frequency of a known signal, rel. 5e-3 (`test_postprocess.py::test_time_spectrum_and_strouhal`). script: cylinder Strouhal number against Williamson (1996) under blockage (`examples/cylinder.py`; `readme.md:1222`). | `::test_time_series_runs_remainder`. | `TimeSeries.save` has no test call (Part D). | stable |
| 64 | Probes (`probe`, `run_probes`) | U, R, M; C++, Py | Values equal the field getters (`test_device_arrays.py::test_probe_equals_fields`, `::test_run_probes_equals_stepwise_getters`; `test_refined.cpp:513-586`). | MPI probes bit-identical (`test_mpi.cpp:105`). | Cell values only, no interpolation (`python/lattiflow/__init__.py:991-998`). Not with a phase field. | stable |
| 65 | Zero-copy device arrays (DLPack) | U, R; not M; C++, Py | test: `test_device_arrays.py::test_device_arrays_equal_getters`. The CuPy and PyTorch tests are skipped when the package is missing. | — | The next call for the same quantity overwrites the array (`python/lattiflow/__init__.py:985`). | stable |

### A.12 Exact coherent structures (`lattiflow.ecs`)

All rows: uniform solver, one device, Python only.

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 66 | Newton–Krylov steady states, 2D | U; Py | test: conduction state found to 1e-12 (`test_ecs.py::test_newton_finds_conduction_state`). script: steady cylinder wake at Re = 100 against nekecs (another code): recirculation 6.35 D against 6.19 D (`examples/ecs_cylinder.py`; `docs/ecs-guide.md` §4.7). | script: convection rolls, Nu 1.474809 by Newton against 1.474807 by time stepping (`docs/ecs/newton_roll.py`; `docs/ecs-guide.md` §7). | Needs SciPy. | stable (validated scope only): 2D, physical references by script only |
| 67 | Arnoldi stability, 2D | U; Py | test: known eigenvalues to 1e-6 (`test_ecs.py`). script: Rayleigh–Bénard onset 1718.6 (H = 16) and 1710.7 (H = 32) against linear theory 1707.92 at k = π (`docs/ecs/onset_rbc.py`, `rbc_theory.py`; `docs/ecs-guide.md` §4.7). script: cylinder eigenvalue 0.1242 ± 0.7311i against nekecs 0.1270 ± 0.7407i (`examples/ecs_cylinder.py`). | Arnoldi against time stepping 8e-8 (`docs/ecs-guide.md` §4.7). | No restarts (`docs/ecs-guide.md` §10). The literature values for the Hopf point are "from memory, unverified" (`docs/ecs-guide.md:757-762`). | stable (validated scope only): 2D, by script only |
| 68 | Periodic orbits, 2D | U; Py | test: orbit of a model equation, period to 1e-6 (`test_ecs.py::test_newton_finds_periodic_orbit_and_floquet_multipliers`). script: vortex-shedding orbit at Re = 100, period 5.9995 against nekecs 5.9842 D/U (0.26 %) (`examples/ecs_cylinder_orbit.py`; `readme.md:1268`). | Relative periodic orbit of a lattice Boltzmann flow under a Galilean shift, period within 2e-3 (`test_ecs.py::test_newton_finds_relative_periodic_orbit_of_lb_flow`). | See row 69. | stable (validated scope only): 2D, orbit and period |
| 69 | Floquet multipliers of an orbit | U; Py | none for a flow. The model-equation test finds the multiplier to 1e-3 (`test_ecs.py::test_newton_finds_periodic_orbit_and_floquet_multipliers`). | none | "open: not yet matching nekecs" (`docs/ecs-guide.md:1076`); "Physical Floquet multipliers below the sound modes are not yet available" (`readme.md:1064`). | experimental: open issue |
| 70 | Travelling waves and symmetries (shift, reflection) | U; Py | test: wave speed in a moving frame, within 0.005 (`test_ecs.py::test_newton_finds_travelling_wave`). | Reflection commutes with the flow map on three lattices (`::test_reflection_commutes_with_flow_map`). | none found | stable (validated scope only): 2D |
| 71 | Continuation | U; Py | script: cylinder branch, Re_c = 45.74 and St_c = 0.1182 against nekecs 46.05 and 0.1191 (`docs/ecs/cylinder_branches.py`; `docs/ecs-guide.md` §7). | `test_ecs.py::test_continuation_of_travelling_wave`, `::test_continuation_keeps_symmetry`. script: `docs/ecs/continuation_rbc.py`. | Natural-parameter continuation only; folds stop the branch; bifurcations are not detected (`docs/ecs-guide.md` §10). | stable (validated scope only): 2D branches without folds, by script only |
| 72 | ECS in 3D | U; Py | none found | Reflection commutes with the flow map on D3Q19 and D3Q27 (`test_ecs.py::test_reflection_commutes_with_flow_map`). | The readme roadmap lists 3D validation as open. | experimental: no 3D result found |

### A.13 Adjoint and optimization

All rows: uniform solver, one device, BGK or TRT. A gradient has no external
reference value. The check that decides these rows is agreement with finite
differences of the forward solver. This is listed as consistency.

| # | Feature | Where | Validation evidence | Consistency only | Known limits | Proposed status |
|---|---|---|---|---|---|---|
| 73 | Steady adjoint (flow) | U; 2D, 3D; C++, Py | script: one step against an independent complex-step NumPy implementation, 3.8e-16 (`docs/adjoint/adjoint_step_check.py`; `readme.md:1270`). | Dot-product tests < 1e-10 (`test_adjoint.cpp:138-224`). Finite differences: 62 derivatives, worst 1.8e-7 (`docs/adjoint/gradient_check.py`); `test_adjoint.py` (line 99). | Phase field, bodies, porous zones, LES, MRT, HRR and convective outflow raise an error (`docs/adjoint-guide.md` §12). | stable |
| 74 | Unsteady adjoint, with optimal perturbations | U; 2D, 3D; C++, Py | none found | Dot-product tests < 1e-12 (`test_unsteady_adjoint.cpp:220-222`). Checkpointed = stored (`:253-255`). Finite differences on a shedding cylinder: 6 derivatives, worst 2.2e-9 (`docs/adjoint/unsteady_check.py`). `test_unsteady_adjoint.py::test_ecs_optimal_perturbation`. | No scalars (`docs/adjoint-guide.md` §14.6). | stable: gradient accuracy by finite differences and dot-product tests, accepted as validation by the owner ([decision 18](decisions.md)) |
| 75 | Scalar adjoint (heat, buoyancy) | U; 2D, 3D; C++, Py | none found | Dot-product tests < 1e-12 (`test_scalar_adjoint.cpp:213`). Finite differences: 140 derivatives, worst 6.2e-8 (`docs/adjoint/scalar_gradient_check.py`); `test_scalar_adjoint.py`. | Steady only. Flux and Robin walls rejected (`docs/adjoint-guide.md` §14.6). | stable: gradient accuracy by finite differences and dot-product tests, accepted as validation by the owner ([decision 18](decisions.md)) |
| 76 | Shape adjoint (marker positions, link fractions) | U; 2D, 3D; C++, Py | none found | Dot-product tests < 1e-11 (`test_shape_adjoint.cpp:171-186`). Finite differences: 72 derivatives (`docs/adjoint/shape_fd_check.py`; `readme.md:1277`); `test_shape.py::test_ibm_gradient_fd`, `::test_ibb_gradient_fd` (1e-6). | With interpolated bounce-back, three small pressure-drop components differ from finite differences by 1.1e-6 to 2.8e-6 (`docs/adjoint-guide.md:1070`). | stable: gradient accuracy by finite differences and dot-product tests, accepted as validation by the owner ([decision 18](decisions.md)) |
| 77 | Topology optimization (`lattiflow.optimize`) | U; Py | script: double pipe, objective 22.27 and 24.15 against 22.0956 and 23.5732 of Alexandersen (2023) (+0.8 %, +2.5 %) (`docs/adjoint/double_pipe.py`; `docs/adjoint-guide.md` §12). | none | No test imports `lattiflow.optimize` (Part D). The second run stopped at 150 iterations while single boundary cells still changed. The result is 13 % below the values of Borrvall & Petersson, which are quoted from Alexandersen (2023); the original paper was not read (`docs/adjoint-guide.md:523-532`). | stable (validated scope only): the 2D double pipe, by script only |
| 78 | Shape optimization (`lattiflow.shape`) | U; Py | none. The run "does not reproduce the 90° wedge and is not a quantitative benchmark" (`docs/adjoint-guide.md` §15.3). | `test_shape.py::test_fourier_jacobians`, `::test_step_transpose`. | The interpolated bounce-back run stalled and was stopped by hand (`docs/adjoint-guide.md` §15.3). | experimental: no benchmark reproduced |
| 79 | Heat-sink optimization (`lattiflow.heat`) | U; Py | none. "the optimization does not converge, so there is no benchmark result" (`docs/adjoint-guide.md` §14.5). | none | No test imports `lattiflow.heat`. The full design gradient through `heat.py` "has not been checked against finite differences" (`docs/adjoint-guide.md:941-944`). | experimental: does not converge |

`docs/compressible/` holds a design note and a prototype only. It is not a
library feature and has no row.

---

## Part B. Standard feature baseline (SF-1 to SF-8, tier 1)

Status: `have` = present and proved by a test or a guide; `partial` = some of
it exists; `missing` = nothing found.

2026-12-15: the table was brought up to date with the code. The current list
of features is [feature-status.md](feature-status.md).

| Task | Item | Status | Proof, or what is missing |
|---|---|---|---|
| SF-1 | Primitive: sphere | have | `lattiflow.sphere` (`python/lattiflow/__init__.py:115`); `test_ibm.py` |
| SF-1 | Primitive: circle | have | `lattiflow.circle` (`python/lattiflow/__init__.py:121`); `test_geometry.py::test_2d_body_and_force` |
| SF-1 | Primitive: polygon | have | `Polygon` in `include/lattiflow/geometry.hpp`; `circle` returns a polygon |
| SF-1 | Primitives: box, cylinder (3D), ellipse, extrusion | partial | `lattiflow.geometry.box` and `ellipse` give masks of cells (`test_geometry_module.py::test_rectangle_and_box_are_exact`, `::test_ellipse_area_and_orientation`). No 3D cylinder, no extrusion |
| SF-1 | Boolean operations (union, intersection, difference) | missing | No hit in the sources |
| SF-1 | Implicit function as geometry | partial | `RefinedSolver.build(geometry=callable)` paints cell ids (`test_refined.py:97`). No implicit-function body with interpolated walls. No expression strings |
| SF-1 | Signed-distance arrays | missing | none found |
| SF-1 | STL, binary | have | `load_stl`, `save_stl`; `test_geometry.py::test_stl_round_trip` |
| SF-1 | STL, ASCII | have | `test_geometry.py:15-18` reads an ASCII file |
| SF-1 | STL through a maintained library, optional extra, decision record | missing | Own reader in `src/geometry.cpp`. No `io` extra in `pyproject.toml`. `docs/decisions.md` exists but has no decision on an STL library |
| SF-1 | STL: scale, translate | have | `add_geometry(scale=, offset=)` (`test_geometry.py:41`) |
| SF-1 | STL: units | missing | Lattice units only |
| SF-1 | STL: rotate | missing | No rotation of the input shape in `geometry.hpp` |
| SF-1 | STL: watertightness report | missing | none found |
| SF-1 | Multiple bodies | partial | Each `add_geometry` returns a body id. A test with several bodies was not searched for |
| SF-1 | Region labels | partial | Cell ids from `add_boundary` and `add_porous` in the geometry array |
| SF-1 | Voxelization with measured accuracy | partial | Volume within 5 % (`test_geometry.py::test_3d_body_from_file`). `docs/algorithms/geometry.md` exists (not read) |
| SF-1 | Voxel arrays: NumPy | partial | The geometry array is a NumPy array of cell ids. No loader |
| SF-1 | Voxel arrays: raw binary, PNG/BMP, TIFF, HDF5, VTI | missing | No reader in the package |
| SF-1 | Boundary selection by face, box, region id, function | partial | By face: `Simulation.set_boundary(face, kind)` (`test_units.py`) and `lattiflow.geometry.channel` (`test_geometry_module.py::test_channel_ids`). Otherwise the user paints ids into the geometry array (`geometry.as_ids` turns a mask into ids), or passes a callable to `RefinedSolver.build`. No helper by region id or function |
| SF-1 | Boundary selection by STL patch name | missing | none found |
| SF-1 | Domain from geometry (bounding box with padding) | missing | none found |
| SF-2 | Initial fields: constants | have | `set_uniform`; `test_python.py` |
| SF-2 | Initial fields: arrays | have | `set_fields` (`python/lattiflow/__init__.py:391`); `test_velocity_output.py` |
| SF-2 | Initial fields: functions | partial | Through arrays; the user evaluates the function |
| SF-2 | Initial fields: previous result file, same grid | partial | `load_checkpoint` reads the full state of a checkpoint file (`test_checkpoint.py`). `runner.load_npz` reads the fields of a snapshot series as arrays (`test_runner.py::test_npz_series_fields_slices_and_functions`). `populations` and `set_populations` in memory. No reader of `.vti` files |
| SF-2 | Initial fields: interpolated from another grid | missing | none found |
| SF-2 | Restart from a checkpoint | have | `save_checkpoint`, `load_checkpoint` on `Solver` and `RefinedSolver`; the step counter is restored (`python/tests/test_checkpoint.py`, `tests/test_checkpoint.cpp`). With MPI: `docs/mpi-guide.md` §5.5, case `restart` of `tests/test_mpi.cpp` |
| SF-2 | Boundary values: constant | have | `add_boundary`, `update_boundary`; `test_python.py::test_update_boundary_changes_inflow` |
| SF-2 | Boundary values: parabolic profile | have | Array or callable profile; `test_boundaries.cpp:541-551`. No named helper |
| SF-2 | Boundary values: power-law profile | partial | Same mechanism; no test with a power law; no named helper |
| SF-2 | Boundary values: arrays | have | `test_boundary_types.py::test_profile_array_equals_callable` |
| SF-2 | Boundary values: time-dependent (ramp, sinusoid, pulsatile) | partial | `amplitude(t)` callable, tested with a sine (`test_boundary_types.py::test_time_varying_amplitude`). No named waveforms. `run_probes` does not apply it |
| SF-2 | Scalar boundary values: Dirichlet, adiabatic, fixed flux | have | Part A rows 23 to 25 |
| SF-3 | VTK `.vti` | have | `test_vtk.py::test_vti_roundtrip_matches_solver` |
| SF-3 | VTK `.pvd` | have | `test_vtk.py::test_series_writes_pvd` |
| SF-3 | `.vtp` surfaces for bodies and markers | missing | No hit in the sources |
| SF-3 | Refined grids that ParaView opens | have | `.vtm`; `test_refined.py:178-187` (needs the VTK package) |
| SF-3 | HDF5 with XDMF, attributes, compression | have | `runner.H5Series` (serial, uniform solver; needs `h5py`); `test_runner_h5.py::test_written_fields_are_the_getters_bit_for_bit`, `::test_attributes`, `::test_compression_gives_the_same_data`, `::test_xdmf_describes_what_is_stored`, `::test_pickup_appends_and_gives_the_snapshots_of_one_run`. Not under MPI, not for refined grids |
| SF-3 | Read-back API (`lattiflow.io`) | partial | `runner.load_npz` reads a snapshot series back (`test_runner.py::test_snapshot_files_hold_the_coordinates_and_plot_without_the_simulation`), and `runner.load_h5` gives the same dict from an HDF5 file (`test_runner_h5.py::test_load_h5_gives_what_load_npz_gives`). No `io` module. A `.vti` parser exists only inside `python/tests/test_vtk.py` |
| SF-3 | NumPy `.npz` | have | `runner.NpzSeries`, `runner.load_npz`; `test_runner.py::test_npz_series_fields_slices_and_functions` |
| SF-3 | CSV time series | partial | `TimeSeries.save` (`python/lattiflow/post.py:266-270`); no test calls it |
| SF-3 | JSON run summary | missing | none found |
| SF-3 | Output scheduler: every N steps | have | `runner.EverySteps` with `Runner.add_output`; `test_runner.py::test_schedules_fire_at_the_expected_steps`, `::test_vtk_series_on_a_schedule` |
| SF-3 | Output scheduler: physical time interval, list of times, final step | partial | `runner.EveryTime`, `AtTimes`, `AtSteps`, `EveryWallTime`; `test_runner.py::test_time_schedules_on_a_simulation_use_seconds`, `::test_wall_time_schedule`. No output of its own at the final step (`AtSteps` can name it; a checkpointer writes when a run ends) |
| SF-3 | Selectable fields | have | `test_vtk.py::test_single_precision_output_and_field_selection` |
| SF-3 | Lattice or physical units | partial | `write_vtk` takes spacing, origin and time (`python/lattiflow/__init__.py:1433-1434`). Field values stay in lattice units |
| SF-4 | Probes at points | partial | Nearest cell, no interpolation (`python/lattiflow/__init__.py:991-998`) |
| SF-4 | Probes on lines and planes, slices | partial | `plane_average`; arrays can be sliced; `runner.NpzSeries(index=)` stores a plane, a line or a point on a schedule (`test_runner.py::test_npz_series_fields_slices_and_functions`). No line or plane probe with interpolation |
| SF-4 | Kinetic energy, enstrophy | have | `test_postprocess.py::test_flux_and_energy`; `test_postprocess.cpp:377` |
| SF-4 | Mass flow rate through a plane | have | `flux_through`; `test_postprocess.py::test_flux_and_energy` |
| SF-4 | Pressure drop between planes | partial | Only as an adjoint objective (`python/lattiflow/adjoint.py:133`) |
| SF-4 | Drag and lift coefficients | partial | `boundary_force` gives the force. No coefficient helper |
| SF-4 | Nusselt number | have | `test_postprocess.cpp:609`, `:638` |
| SF-4 | Darcy velocity, porosity, permeability | missing | No diagnostic found |
| SF-4 | Vorticity, Q-criterion, strain rate, divergence | have | `test_postprocess.cpp:146-180`, `:405-463` |
| SF-4 | Time averages and RMS | have | `test_postprocess.cpp:671-686` |
| SF-4 | Error norms (L2, L-infinity) as a utility | partial | `norm` and `max` reductions. No error-against-reference helper |
| SF-4 | FFT helper for frequency and Strouhal number | have | `test_postprocess.py::test_time_spectrum_and_strouhal` |
| SF-4 | Lattice and physical units | have | `lattiflow.Units` and `lattiflow.Simulation` (`python/lattiflow/units.py`); `test_units.py::test_conversions_round_trip`, `::test_poiseuille_pressure_drop_in_pascal` |
| SF-4 | One documented module `lattiflow.post` | partial | The module holds spectra, PDFs and time series. Field diagnostics are `Solver` methods. Not on `RefinedSolver`, not with MPI |
| SF-5 | Stop: maximum steps | have | `run(steps)` |
| SF-5 | Stop: maximum physical time, wall-time limit | have | `runner.Runner(stop_time=, wall_time_limit=)`; `test_runner.py::test_stop_criteria`, `::test_wall_time_limit_stops_and_leaves_a_checkpoint` |
| SF-5 | Stop: steady-state tolerance | partial | `optimize.steady` (`python/lattiflow/optimize.py:158`); the tests define their own copy |
| SF-5 | Stop: divergence or NaN detection | have | `runner.Runner(check=)` checks that the total mass is finite and raises `FloatingPointError` that names the step; `test_runner.py::test_blow_up_is_caught_and_names_the_step` |
| SF-5 | Monitors (mass, energy, maximum speed, MLUPS) | partial | `mass`, `kinetic_energy`, `max`, `monitor`, `mlups` return values. `lattiflow.check` reports tau and the Mach number before a run (`test_preflight.py::test_tau`, `::test_mach_of_the_velocity_field`). No tau or Mach monitor during a run |
| SF-5 | Monitor thresholds, structured log | missing | none found |
| SF-5 | Log levels, progress, ETA | partial | `runner.Runner(progress=)` prints the step, per cent, MLUPS, time passed and time left (`test_runner.py::test_progress_lines`). No log levels |
| SF-5 | Convergence-history file | partial | `TimeSeries.save` writes CSV |
| SF-5 | Command line (`run`, `check`, `info`, `convert`) | missing | No `[project.scripts]` in `pyproject.toml`; no `__main__` |
| SF-5 | Parameter-sweep helper | missing | none found |
| SF-6 | Audit of the boundary catalogue | have | Part C of this file |
| SF-6 | `docs/boundaries/bc-reference.yaml` | missing | No YAML file is tracked |
| SF-6 | Candidate: Zou–He or regularized boundaries | missing | No hit in the sources |
| SF-6 | Candidate: non-equilibrium extrapolation | missing | No hit in the sources |
| SF-6 | Candidate: Navier slip | have | Part A row 22 |
| SF-6 | Candidate: Robin thermal boundary | have | Part A row 26 |
| SF-7 | Optional extras `io`, `viz`, `app` | partial | `pyproject.toml` has `test`, `examples` and `viz`. No `io`, no `app` |
| SF-7 | NumPy and DLPack interop documented | have | `python/lattiflow/__init__.py:966-967`; `test_device_arrays.py` |
| SF-7 | Type hints | partial | Signatures carry hints (e.g. `python/lattiflow/__init__.py:945`). Coverage not measured |
| SF-7 | `py.typed` | missing | Not tracked |
| SF-7 | Docstring examples run as tests | missing | No doctest setting in `pyproject.toml` or `CMakeLists.txt` |
| SF-7 | `lattiflow.build_info()` | missing | No hit. `gpu_available()` and `__version__` exist |
| SF-7 | `LICENSE` | have | Tracked |
| SF-7 | Third-party notices | missing | Not tracked |
| SF-7 | `CITATION.cff` | missing | Not tracked |
| SF-7 | `CODE_OF_CONDUCT.md` | missing | Not tracked |
| SF-7 | Supported-versions table (Python, NumPy) | missing | Only a "Python 3.9+" badge (`readme.md:11`) and `requires-python` in `pyproject.toml` |
| SF-7 | ParaView script or state helper | missing | No hit |
| SF-7 | Examples gallery in the docs | have | `docs/examples/index.md`, in the docs site (`docs/conf.py`) |
| SF-8 | Catalogue published in the docs site with status and tier | partial | The docs site (`docs/conf.py`) holds this file and `docs/feature-status.md`, which gives a status per feature. No tier |

---

## Part C. Boundary and physics catalogue (SF-6)

"Order" is given only where the files read state one. The numbers in the last
column refer to Part A.

| Boundary or physics | C++ name | Python name | Method | Stated order | Solvers | Test | Validation case (Part A row) |
|---|---|---|---|---|---|---|---|
| No-slip wall | `BoundaryType::Wall` | `add_boundary("wall")` | half-way bounce-back | none stated | U, R, M | `test_boundaries.cpp` `poiseuille`, `cavity` | 12 |
| Moving wall | `Wall` with a velocity | `add_boundary("wall", velocity=...)` | bounce-back with a momentum term that uses the local density (Ladd 1994) | none stated | U, R, M | `couette`, `couette_stratified` | 13 |
| Free slip or symmetry | `BoundaryType::FreeSlip` | `"free_slip"`, `"symmetry"`, `"stress_free"` | specular reflection | none stated | U, R, M | `free_slip` | 21 |
| Partial slip (Navier) | `BoundaryType::PartialSlip`, `slip_length` | `"partial_slip"`, `slip_length=` | mix of bounce-back and specular reflection (Succi 2002) | exact for TRT with Lambda = 3/16 (`docs/methods.md` §6) | U, R, M | `partial_slip` | 22 |
| Velocity inlet | `BoundaryType::Velocity` | `"velocity"` (also `"inlet"`) | bounce-back with a momentum correction | none stated | U, R, M | `channel` | 14 |
| Inlet profile and amplitude | `set_boundary_profile`, `Boundary::amplitude` | `velocity=` array or callable, `amplitude=` | same rule, value per cell and per step | none stated | U, R, M (amplitude: U) | `profile_inlet`, `varying_inlet` | 15, 16 |
| Pressure outlet | `BoundaryType::Pressure` | `"pressure"` (also `"outlet"`) | anti-bounce-back | none stated | U, R, M | `channel` | 17 |
| Pressure by extrapolation | `BoundaryType::PressureExtrapolated` | `"pressure_extrapolated"` | non-equilibrium extrapolation (Guo, Zheng & Shi 2002) | second order in the pressure-driven channel | U, R | `pressure_inlet`, `channel`, `outlet_low_tau` | – |
| Pressure inlet | `BoundaryType::Pressure` on an inflow face | `"pressure"` | anti-bounce-back | none stated | U | `pressure_inlet` | 18 |
| Zero-gradient outflow | `BoundaryType::ZeroGradient` | `"zero_gradient"` | copies the fluid neighbour along the normal | first order | U, R, M | `zero_gradient_outlet` | 20 |
| Convective outflow | `BoundaryType::Outflow` | `"outflow"` | convective condition (Yang 2013) | none stated | U, R | `outflow_pulse`, `channel` | 19 |
| Periodic | no type (default) | no call (default) | wrap-around streaming | exact | U, R, M | `test_taylor_green.cpp` | 11 |
| Body force | `set_body_force` | `body_force` | Guo forcing | none stated | U, R, M | `poiseuille` | 10 |
| Interpolated bounce-back | `WallMethod::Interpolated` (`Auto` for static bodies) | `add_geometry(method="interpolated")` | Bouzidi et al. (2001) | second order (`include/lattiflow/lattiflow.hpp:167-175`) | U | `test_geometry.cpp` | 29 |
| Staircase body | `WallMethod::Staircase` | `method="staircase"` | half-way bounce-back on the rasterised body | none stated | U | `test_geometry.cpp:132` (not asserted) | 30 |
| Immersed boundary | `WallMethod::IBM` | `method="ibm"` | direct forcing, Peskin 4-point delta | none stated | U, R | `test_ibm.cpp` | 31, 32 |
| Thermal Dirichlet | `ScalarBC::Value` | `scalar_bc="value"` | anti-bounce-back | none stated | U, R, M | `test_scalar.cpp:128` | 23 |
| Adiabatic | `ScalarBC::ZeroFlux` | `"zero_flux"` | bounce-back | none stated | U, R, M | `test_scalar.cpp:202` | 24 |
| Fixed flux | `ScalarBC::Flux` | `"flux"` | Neumann | none stated | U, R, M | `scalar_flux_robin` | 25 |
| Robin | `ScalarBC::Robin`, `scalar_transfer` | `"robin"`, `scalar_transfer=` | flux = transfer × (value − wall value) | none stated | U, R, M | `scalar_flux_robin` | 26 |
| Scalar outflow | `ScalarBC::Outflow` | `"outflow"` | zero normal gradient | first order (`readme.md:596-597`) | U, R, M | `test_scalar.cpp:168-169` | 27 |
| Scalar default | `ScalarBC::Auto` | `"auto"` | wall: zero flux; velocity: value; pressure: outflow | — | U, R, M | — | — |

Standard-list items the code does not have: none. Every item of the standard
list is present.

Other boundary methods that the code does not have: Zou–He or regularized
velocity and pressure boundaries; non-equilibrium extrapolation; slip on curved
walls; contact angles other than 90° for the phase field; characteristic
(non-reflecting) boundaries.

---

## Part D. Audit lists

### D.1 Tests that are skipped or left out

| Where | Condition | Reason in the code |
|---|---|---|
| Every C++ test `main` and the `DEVICES` list of the Python tests | `gpu_available()` is false | The GPU case is not added. No message is printed |
| `test_python.py:152` `test_gpu_matches_cpu` | `skipif` | "no GPU backend" |
| `test_device_arrays.py:69` | `pytest.skip` | "GPU only" |
| `test_postprocess.py:193`, `test_unsteady_adjoint.py:148` | `pytest.skip` | "no GPU" |
| `test_device_arrays.py:15`, `:70`, `:92`; `test_postprocess.py:186`, `:194`; `test_ecs.py:35` | `importorskip("cupy")` | CuPy not installed |
| `test_device_arrays.py:153` | `importorskip("torch")` | PyTorch not installed |
| `test_vtk.py:92` `test_readable_by_vtk` | `skipif` | "VTK Python package not installed" |
| `test_refined.py:178` | `if vtk is not None` | The multiblock reader check is left out without a message |
| `test_mpi.cpp:303-304` | GPU requested, none compiled in | "no GPU compiled in; skipped" |
| `CMakeLists.txt:81-99` | `LATTIFLOW_ENABLE_MPI` is off (the default) | `test_mpi` is not built. `mpi_gpu_2` only with CUDA |
| `CMakeLists.txt:115-116`, `:129-135` | Python or nanobind not found | The Python module and the `python` test are left out with a warning |
| `test_geometry.cpp:132` | tolerance 1.0 | Staircase case "reported for comparison only" |

No `xfail`, `GTEST_SKIP` or `DISABLED` was found.

### D.2 Readme claims with no test and no reproducing script found

| Claim | Where | What was found |
|---|---|---|
| Smagorinsky LES | `readme.md:124` | A stability test only (Part A row 9) |
| Spring-mounted bodies in 3D | `readme.md:681` | No 3D check found (row 34) |
| 3D convection | `readme.md:108-109` | An example with no reference value (row 38) |
| Staircase cylinder C_D = 5.6746 (+1.7 %) | `readme.md:599-632` | Printed by `test_geometry.cpp:132`, not asserted |
| Sphere-array drag drift with tau for BGK: −0.7, −1.7, −2.7 % at tau 0.6, 0.8, 1.0 | `readme.md:629-632` | The test runs tau = 0.6 only (`test_geometry.cpp:85`). No script found in `examples/` or `docs/` (searched for "Sangani", "sphere_array", "cubic array") |
| Rising bubble at ratio 100 and 10 "rise normally" | `readme.md:1263` | No reference comparison at ratio 100 found |
| Heated cavity, −0.05 % at 128² | `readme.md:1245` | The test uses 32² and 64² grids (`test_convection.cpp:228-232`). Whether `examples/rayleigh_benard.py` reproduces the 128² value was not checked |
| Added mass of a spring-mounted cylinder, C_A = 1.71 against 1.57 | `readme.md:669` | The test allows a difference of 0.25 (`test_ibm.cpp:295`); it does not pin 1.71 |

### D.3 Public Python names with no test call

Method: every public function, class and method in `python/lattiflow/*.py` was
listed with Python's `ast` module. Each name was searched in
`python/tests/*.py` as `name(` (functions, methods), `.name` (properties) or
the bare class name. This is a text search. It can miss indirect use, for
example `TimeSeries` through `Solver.monitor()`. "script" means the name is
used in `examples/` or `docs/`.

| Module | Public names | No test call |
|---|---|---|
| `__init__.py` | 152 | `finalize`, `Mesh`, `Solver.brinkman`, `Solver.gravity`, `Solver.geometry`, `Solver.body_force`, `Solver.liutex_omega` (script), `Solver.thermal_dissipation`, `Solver.buoyancy_flux` (script), `RefinedSolver.body_force`, `RefinedSolver.gravity` |
| `adjoint.py` | 13 | `mean_pressure`, `boundary_flux` (script) |
| `ecs.py` | 28 | `FlowMap.time_derivative`, `FlowMap.project` (script), `FlowMap.shift_derivative` (script), `OptimalPerturbation`, `hookstep`, `trust_region_step`, `NewtonResult`, `Stability` (script), `neutral_basis`, `BranchPoint` |
| `heat.py` | 4 | all four: `ramp_conductivity`, `steady_coupled`, `HeatResult`, `heat_topology_optimize` (script) |
| `optimize.py` | 10 | eight: `bp_interpolation`, `projection` (script), `DensityFilter`, `DensityFilter.apply`, `MMA` (script), `MMA.update` (script), `Result`, `topology_optimize` (script) |
| `post.py` | 17 | `wavenumbers`, `TimeSeries` (script), `TimeSeries.save` (script) |
| `shape.py` | 16 | `FourierShape.num_params`, `FourierShape.r0`, `FourierShape.radius`, `FourierShape.curve` (script) |

No test file imports `lattiflow.optimize` or `lattiflow.heat`.

### D.4 Statements in the repository that disagree with each other

| Statement | Disagrees with |
|---|---|
| Resolved on 2026-12-15: `docs/mpi-guide.md` §5.2 said LattiFlow "has BGK, TRT and MRT only"; it now says "`enum class Collision` has BGK, TRT, MRT and HRR" | `enum class Collision { BGK, TRT, MRT, HRR }` (`include/lattiflow/lattiflow.hpp:79`); `src/mpi.cpp:415-416` rejects HRR |
| `docs/adjoint-guide.md:889`: "LattiFlow has no scalar flux boundary" | `ScalarBC::Flux` and `Robin` exist (`include/lattiflow/lattiflow.hpp:142-149`) |
| `docs/adjoint-guide.md:536-538`: shape sensitivities "still open" | `docs/adjoint-guide.md` §15 describes them |

### D.5 What this audit did not check

- No test, build or example was run. Whether the suites pass today is not
  known from this audit.
- The GPU and MPI checks were read, not run.
- `python/src/bindings.cpp` (1069 lines) was searched, not read.
- Reference values were not compared with the cited papers.
- These guide sections were not read: `docs/gpu-guide.md`, `docs/lbm-guide.md`
  §9, `docs/post-guide.md`, `docs/scalar-porous-guide.md` §3 and §4,
  `docs/collision-guide.md` §6.6, `docs/methods.md` §7 to §12 and §14 to §19,
  `docs/multiphase/README.md`, and the files in `docs/algorithms/`.
- The scripts named as "script" evidence were checked to exist. Their code was
  not read line by line, and they were not run.
- "Where supported" for the refined solver and MPI was taken from the tests and
  from `docs/mpi-guide.md` §5.1. Where neither named a feature, the cell says
  "not checked".
