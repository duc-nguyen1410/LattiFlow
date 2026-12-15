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
| 10 | `velocity()` used the force that is set now for the half-force correction: wrong after the force was changed (for example in a continuation). | fixed for the uniform, MPI and refined solvers | `test_velocity_output.py::test_velocity_uses_force_of_last_step`, `::test_refined_velocity_uses_force_of_last_step`, `::test_refined_velocity_uses_buoyancy_of_last_step` |
| 11 | `probe()` did not apply the Brinkman correction that `velocity()` applies. | fixed | `test_velocity_output.py::test_probe_matches_velocity_with_brinkman` |
| 12 | Moving walls: the mean velocity drifts by −0.106 % at $H = 16$ (−0.082 % at 32, −0.028 % at 64). | documented limit (discretisation error; it falls with resolution) | [outflow guide](boundaries/outflow-guide.md), section 6.4 |
| 13 | Refined solver, two levels: in the step after the body force is changed, the velocity change is not uniform over the grid (it is uniform on one level). | open. Reported by a code review; not measured again. | none |
| 14 | Refined solver: `set_scalar` / `set_scalar_uniform` set the flow state again with the force that is set now. | open. From code reading; effect not measured. | none |
| 15 | Porous and Brinkman cells: after `set_uniform` with a body force, the velocity read in these cells is $(u_0 - F/2\rho)/(1 - \alpha/2)$, not $u_0$. | open | none |
| 21 | HRR collision with a buoyant scalar, on several CPU threads: two runs of the same script differ. In a 48 × 34 channel in double precision the populations differ by 1.5 × 10⁻⁹ after one step and by about 10⁻¹⁰ after 40 steps. With one thread the result is reproducible; without a scalar, and with the other collision operators, it is reproducible on any number of threads. | open. Likely cause, from code reading: the HRR kernel computes the velocity of the neighbour cells and for that reads their stored scalar value (for the buoyancy force), while the same pass writes the new value of those cells; which value a thread reads depends on the timing. To reproduce: `Solver((48, 34), tau=0.6, precision="double", collision="hrr")` on the CPU with 8 threads, walls at the bottom and top, `add_scalar(0.03, expansion=1.0, reference=0.5)`, `gravity = (0, -1e-4)`, a random initial scalar between 0.25 and 1 (fixed seed), `body_force = (1e-6, 0)`, `run(1)`; run the script twice and compare `populations()`. | none |

## 2. Documentation and comments

| No. | Issue | Status |
|---|---|---|
| 16 | [Performance page](resources/performance.md) (in the readme until 2026-12-14): "On the CPU both precisions run at about the same speed (memory-bound)". A code review found that the CPU run is limited by computation, and that the speed table is 7 to 10 % above its own measurements. Not measured again. | open |
| 17 | [Quick start](getting-started/quickstart.md#using-it-from-python) (in the readme until 2026-12-14): the description of field getters understates the copies made per call. | open |
| 18 | The default lattice differs between C++ (`Config`: D2Q9) and Python (D3Q19 in 3D). | open; decided: the default follows the grid dimension ([decision 13](decisions.md)) |
| 19 | `boundary.hpp`: the header comment for the zero-gradient outlet does not match the code. | open (comment only) |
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
- `memory_bytes()` does not count the IBM arrays.
- MPI: the halo exchange sends all populations (3 to 7 times the bytes needed); computation and
  communication do not overlap; one reduction per probe value.
