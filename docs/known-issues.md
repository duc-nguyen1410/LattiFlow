# Known issues and limits

Status of each issue found in the code reviews of December 2026. Three kinds of status:

- **fixed**: corrected, with a test that fails on the old code;
- **documented limit**: measured and described in a guide, not changed;
- **open**: not fixed yet.

Test names are files in `tests/` (C++) and `python/tests/` (pytest). Changes that alter results are
listed in the [changelog](../CHANGELOG.md).

## 1. Wrong results, hangs, silent errors

| No. | What the user sees | Status | Test or guide |
|---|---|---|---|
| 1 | MPI: `set_geometry` with a bad id threw on some ranks only, and the run hung. | fixed | `test_mpi.cpp`, case "error paths" |
| 2 | MPI: `make_refined_solver` ignored the communicator; every rank ran the whole grid. | fixed: more than one rank is refused with an error | `test_mpi.cpp`, case "error paths" |
| 3 | MPI test: the comparison dropped NaN values, so a run full of NaN would pass. | fixed | `test_mpi.cpp`, "max_diff turns a NaN into a failure" |
| 4 | `last_run_seconds` could be negative when the wall clock jumped; the reported speed was then 0. | fixed (steady clock) | `test_velocity_output.py::test_run_seconds_positive` |
| 5 | `refine_near` could put a curved wall on a refinement interface ("a boundary crosses a refinement interface"). | fixed (margin of two fine cells) | `test_refined.py::test_refine_near_keeps_walls_off_interfaces` |
| 6 | Convective outflow: in a channel the velocity profile is distorted in the last half channel height before the outlet. | documented limit. Use the pressure outlet where the outlet profile matters. | [outflow guide](boundaries/outflow-guide.md), "Known limitation"; `test_outflow.py::test_outflow_channel` pins the present value |
| 7 | With a body force, `set_uniform` / `set_fields` started half a step shifted: `velocity()` returned $u_0 - F/(2\rho)$. | fixed | `test_velocity_output.py::test_set_uniform_with_force_reports_u0`, `::test_set_fields_with_force_reports_u` |
| 8 | MRT: the strain rate from the moments used $1/\tau$ for the trace. | fixed | `test_postprocess.cpp`, "MRT strain rate (moments) vs FD with a trace" |
| 9 | Post-processing: 2D Delta criterion in the wrong units; spectra included wall cells; `TimeSeries.run` skipped the remaining steps without a message. | fixed | `test_postprocess.py::test_delta_2d_is_discriminant`, `::test_scalar_spectrum_excludes_walls`, `::test_time_series_runs_remainder` |
| 10 | `velocity()` used the force that is set now for the half-force correction: wrong after the force was changed (for example in a continuation). | fixed for the uniform, MPI and refined solvers. Also fixed: after `set_tau` or `set_brinkman` between runs, `velocity()` in cells with a porous or Brinkman drag used the new viscosity or drag for the last step | `test_velocity_output.py::test_velocity_uses_force_of_last_step`, `::test_refined_velocity_uses_force_of_last_step`, `::test_refined_velocity_uses_buoyancy_of_last_step`, `::test_velocity_uses_tau_and_brinkman_of_last_step` |
| 11 | `probe()` did not apply the Brinkman correction that `velocity()` applies. | fixed | `test_velocity_output.py::test_probe_matches_velocity_with_brinkman` |
| 12 | Moving walls: the mean velocity drifts by −0.106 % at $H = 16$ (−0.082 % at 32, −0.028 % at 64). | documented limit (discretisation error; it falls with resolution) | [outflow guide](boundaries/outflow-guide.md), section 6.4 |
| 13 | Refined solver, two levels: after the body force was changed during a run, the new force started earlier on a finer level than on level 0. Measured in a uniform periodic box, force changed from F to G after 5 steps: the velocity was too large by (G - F)/4, the same in every cell, from the next step on, and it stayed (a constant offset, not an error that grows or varies over the grid, as first reported). One level was exact. | fixed: the force changes at the same time on every level; the error is below 4e-13 of G after 50 steps. | `test_velocity_output.py::test_changed_force_starts_at_the_same_time_on_every_level` |
| 14 | Refined solver with more than one level: `set_scalar` / `set_scalar_uniform` after a run changed the flow and the other scalars. The cause was not the force: the call derived the records at the level interfaces again, for the flow and every scalar, from the stored populations, which gives them one step ahead. Measured on 64 x 32 cells with one half refined, after 50 steps: the velocity differed by 8.7e-4 after the next step (5.1e-5 after 20 steps), another scalar by 4.4e-5. | fixed: only the records of the scalar that is set are written. Also fixed, both solvers: the start of the scalar that is set used the force that is set now for its flux, not the force of the last step (with a force changed from 2e-5 to 1e-3 before the call, that scalar differed after one step by 4.8e-6 in the uniform solver and 4.5e-4 in the refined test). It now uses the velocity that `velocity()` gives. | `test_velocity_output.py::test_refined_set_scalar_keeps_the_flow`, `::test_set_scalar_uses_the_stored_velocity` |
| 15 | Porous and Brinkman cells: after `set_uniform` / `set_fields` the velocity read in these cells was $(u_0 - F/2\rho)/(1 - \alpha/2)$, not $u_0$, also without a body force. Measured with $u_0 = (0.01, 0.02)$, $F = (2, -1)\times 10^{-5}$, $\tau = 0.8$: error 1.2e-4 in a porous zone (porosity 0.6, permeability 5; 1.4e-4 with the Ergun term), 6.7e-3 (33 %) with a Brinkman field of 0.5. | fixed for the uniform and the refined solver (porous zones, Brinkman field): the error is below 1e-16 | `test_velocity_output.py::test_set_uniform_and_fields_report_u_in_porous_cells`, `::test_set_uniform_and_fields_report_u_in_brinkman_cells`, `::test_refined_set_uniform_reports_u0_in_porous_cells`, `::test_refined_set_uniform_and_fields_report_u_in_brinkman_cells` |
| 21 | HRR collision with a buoyant scalar on several CPU threads: two identical runs differed (up to 1.6e-8 in the populations after 3 steps on 8 threads), and the result depended on the number of threads. A data race: for the strain rate the kernel read the neighbours' stored scalar value while the same pass wrote it. | fixed: the neighbours' value comes from the scalar populations of the previous step. Results of HRR with a buoyant scalar change at the level of the old scatter; all other results are bit-identical. Not tested on a GPU. | `test_collision.py::test_hrr_with_buoyant_scalar_repeats_bit_for_bit` |
| 22 | A force that starts after the initial state (gravity set with a buoyant scalar, or a body force set after `set_uniform`): the velocity read after $N$ steps from rest is $a(N - 1/2)\Delta t$, half a step less than $aN\Delta t$ (an earlier version of this entry said half a step more). The velocity gained between two later times is exact. Measured with 32 steps: 31.5 instead of 32 (refined solver with two levels: 31.5, but 31.75 when a buoyant scalar is set after the initial state). | documented limit, kept on purpose: storing the half force of the new force in the initial state would make a steady force exact from the first step, but a force that oscillates and is set at every step would then leave a constant velocity of F/2, which the present start does not. Set a steady force before the initial state. A force given to `Simulation` as a function of time is not affected: the start is set again with the force at t = 0, so the order of the calls does not matter and nothing is left over (`test_units_functions.py`). | `test_units_scalar.py::test_buoyancy_accelerates_the_fluid_at_g_beta_delta_c` |
| 23 | Pressure outlet at a relaxation time close to 1/2: a cell-to-cell oscillation grows at the outlet and the run ends in NaN. Seen on the coarsest level (8 cells across the cylinder, τ = 0.512) of the double-diffusive wake at Re = 100, after 36 D/U; with TRT or MRT collision before 6 D/U. Also in the coarse cells of `examples/viv_cylinder.py` (8 cells across the cylinder, τ = 0.512 and 0.524). | It also happens on a uniform grid without scalars, with BGK. Fixed by a second pressure outlet, `"pressure_extrapolated"` (non-equilibrium extrapolation), which stays stable there; `"pressure"` keeps its meaning and still oscillates: the two hold the pressure half a cell apart, and the adjoint and `set_brinkman` need `"pressure"`. The readme, the guides and the examples use `"pressure_extrapolated"`, and `lattiflow.check(sim)` warns about `"pressure"` with τ below 0.53. The settled drag of a cylinder at Re = 15 and 30 differs by 0.02 % or less between the two. The convective outlet (`"outflow"`) is the other choice. The failure with TRT and MRT has another cause: it starts at the velocity inlet, with every outlet (issue 26). | `test_boundaries.cpp`, "Square cylinder at tau = 0.503"; `test_preflight.py::test_pressure_outlet_near_tau_half`; `examples/double_diffusive_wake.py` and `examples/viv_cylinder.py --refine` use the convective outlet |
| 24 | TRT and MRT on a refined grid with a relaxation time very close to 1/2: the run ends in NaN where a shear layer crosses a level edge. Seen at τ = 0.5014 with a tanh shear layer. TRT on a uniform grid and BGK on the same refined grid are stable. With TRT the odd relaxation time is 1/2 + Λ/(τ − 1/2), 139 in this case, and the exchange between levels rescales the odd part with it: Λ = 0.05 and 0.01 still grow, Λ = 0.001 is stable. | fixed: with more than one level Λ has an upper bound that depends on τ, so the odd relaxation time stays moderate; nothing changes for τ ≥ 0.6 at the default Λ. The factor for the odd part was not the cause: the run failed with every factor, also 0 ([level coupling](algorithms/level_coupling.md)) | `test_refined_stability.cpp` |
| 25 | Refined solver with a body force, a drag, a rotation or a scalar source. (a) The cells next to a level edge got a kick in the first step, 0.36 of the velocity that a uniform force gives in one step: the records that the levels exchange were taken one step of the force too late. (b) At every step an error at the level edge proportional to speed × force: the stress that a force adds was rescaled between the levels like the viscous stress (all collision models with a drag, rotation or sponge; BGK, TRT and MRT also with a body force). | fixed (0.3.0): in the same measurement 1.4 × 10⁻⁶ after 1 step and below 10⁻⁶ after 400. With a drag or rotation the interpolation in time between the levels remains, second order in the rate (1 to 2 × 10⁻⁴ of the velocity at a rate of 0.04 per step) | `python/tests/test_refined_start.py`; `test_source_sponge.py`, the drag and rotation tests on two levels |
| 26 | TRT and MRT with the default Λ = 3/16 on a uniform grid at a relaxation time close to 1/2: the odd relaxation time 1/2 + Λ/(τ − 1/2) was large (16 at τ = 0.512), and some flows ended in NaN. Seen with TRT at a velocity inlet (τ = 0.512, after about 25 D/U, also without a cylinder) and with MRT in a periodic tanh shear layer (τ = 0.505 and below), where TRT is stable. | fixed: `Solver` uses at most Λ = s (1/10 + 20 s), s = τ − 1/2, as refined grids do (issue 24). Nothing changes for τ ≥ 0.6 at the default Λ; below, bounce-back walls are no longer exactly half-way. With it both kinds of flow stayed finite with TRT and MRT at τ = 0.512, 0.505, 0.503 and 0.5014, except TRT with the default pressure outlet at τ = 0.503 (issue 23). Two-phase flow uses Λ as given | `test_collision.py::test_shear_layer_near_tau_half` |
| 27 | `write_vtk()` with MPI: only rank 0 writes the file, so an error there (a full disk, a missing folder) was raised on rank 0 only. A program that caught it and went on could wait forever at the next exchange between the ranks. | fixed: an error on rank 0 is raised on every rank, also for the `.pvd` file of `VtkSeries` | `test_mpi.cpp` |
| 28 | `scheme="weno5"` on a refined grid, salt fingers between walls at a diffusivity ratio of 100: in one run the Sherwood number came out about 10 % above the value of the uniform grid. The run was not kept, so the number is not confirmed. | open: cause unknown. Compare with a uniform grid where the wall transfer of a `"weno5"` scalar matters. | none yet |
| 29 | `scheme="weno5"` on a uniform grid with walls became slower when the scalar was changed to the exact mass flux of the lattice links: 9 s against 6 s for the same salt-finger case on the GPU. | open: cause not found. Results are not affected. | none |
| 30 | Porous zones on a refined grid have tests that they run and agree with the uniform grid in simple cases, but no accuracy test against a known solution on two levels. | open: test to be written. A zone must lie inside one level. | `test_porous.py`, `test_refined_api.py` |

## 2. Documentation and comments

| No. | Issue | Status |
|---|---|---|
| 16 | [Performance page](resources/performance.md): "On the CPU both precisions run at about the same speed (memory-bound)", and a speed table 7 to 10 % above later measurements. | text corrected (the CPU step is limited by computation, [GPU guide, section 7.1](gpu-guide.md)); the table now names its age, measuring it again is open |
| 17 | [Quick start](getting-started/quickstart.md#using-it-from-python): the description of field getters understated the copies made per call. | fixed: text compared with the code, cost of a call added |
| 18 | The default lattice differed between C++ (`Config`: D2Q9, also with `nz > 1`) and Python (D3Q19 in 3D). | fixed: `Config::lattice` defaults to `Lattice::Auto`, D2Q9 when `nz` is 1 and D3Q19 otherwise ([decision 13](decisions.md)); test in `test_taylor_green.cpp` |
| 19 | `boundary.hpp`: the header comment for the zero-gradient outlet did not match the code. | fixed (comment only) |
| 20 | Methods section 18 cited a script that does not exist; readme and multiphase guide wording for density ratio 1000. | fixed in the documentation |

## 3. Limits of the models (by design, documented)

These are properties of the methods as implemented. They are not errors in the code.

- **Single precision** stores the full populations. At low velocity the round-off error is larger
  than with shifted (deviation) storage.
- **Initial state**: populations are set to equilibrium; the non-equilibrium part is not set.
- **Scalars**: the advection-diffusion scheme has a diffusion error of order $(\tau_s - 1/2)U^2$
  that is not corrected; the buoyancy force lags the scalar by one step; scalar transport in porous
  cells has no porosity or heat-capacity factor.
- **Two-phase**: the forcing is first order; the surface tension of a static droplet is about 7 %
  low at interface width $W = 4$ and 1.8 % low at $W = 8$ (density ratio 1); the rising bubble at
  density ratio 1000 (Hysing case 2) is not reproduced. See the
  [multiphase guide](multiphase-guide.md).
- **ECS**: continuation is natural-parameter with a secant predictor. There is no pseudo-arclength
  step, so a branch stops at a fold. See the [ECS guide](ecs-guide.md).
- **Optimization**: the heat-sink example does not converge at conductivity ratios of $10^3$ and
  above; the minimum-drag wedge of Pironneau is not reproduced. See the
  [adjoint guide](adjoint-guide.md).

## 4. Performance (open, none affects results)

- Field getters allocate and fill a new array on each call.
- On a GPU, `compute_moments` writes with a strided layout and is about 3 times slower than it
  could be.
- IBM: three full-grid arrays are zeroed each step, and there are host-to-device copies per step.
- VTK output reorders the data in a serial loop on the host.
- `memory_bytes()` does not count the IBM arrays, nor the work arrays of a WENO5 scalar
  (`add_scalar(..., scheme="weno5")`, about 120 bytes per cell in 3D double precision). Adding a
  WENO5 scalar does not check the free GPU memory first, as `add_scalar` does for a lattice scalar.
- MPI: the halo exchange sends all populations (3 to 7 times the bytes needed); computation and
  communication do not overlap; one reduction per probe value.
