# Steady states and stability (exact coherent structures)

```{image} ../user-guide/ecs_map.png
:alt: First guess, steady state by Newton and stability by Arnoldi with the call of each step, and a diagram of stable and unstable states followed in a parameter
:width: 100%
:target: ../_images/ecs_map.png
```

*The order of the calls, and what each one finds. `sim` is a `Solver`, in lattice
units, on a uniform or a refined grid (`refine=`). For a case that is set up
with `lf.Simulation`, as in the examples below, take its solver: `sim.solver`.*

`lattiflow.ecs` finds steady states that time stepping cannot reach (unstable
ones included) and their linear stability. The flow map F^T runs T time steps
of the solver; a steady state solves x = F^T(x). Newton's method solves it with
GMRES, using one flow map per Krylov vector (Jacobian by finite differences)
and a hookstep trust region; Arnoldi on the same linearised flow map gives the
leading eigenvalues. The algorithms follow
[DECS](https://github.com/duc-nguyen1410/decs).
Guide with derivations, validations and pitfalls: [docs/ecs-guide.md](../ecs-guide.md).

```python
import numpy as np
import lattiflow as lf
from lattiflow import ecs

sim = ...                                  # a lf.Solver (also with refine=), lf.RefinedSolver, or the .solver of a lf.Simulation
steps = 501                                # flow-map time T: an odd number of steps
fmap = ecs.FlowMap(sim)                    # state = populations at the fluid cells
x0 = fmap.state()
eq = ecs.newton(fmap, x0, steps, tol=1e-10 * np.linalg.norm(x0))
st = ecs.stability(fmap, eq.x, steps, n=60) # n = most Arnoldi steps
print(st.growth_rate[:5])                  # per time step, most unstable first
```

`examples/ecs_onset.py` is a complete case: the onset of Rayleigh–Bénard
convection in a few seconds,

```bash
python examples/ecs_onset.py
```

```
Ra 1500: Newton converged (2 iterations), leading growth rate -1.715 kappa/H^2 -> stable
Ra 1900: Newton converged (2 iterations), leading growth rate +1.354 kappa/H^2 -> unstable
growth rate zero at Ra = 1724 (straight line through the two; 1708 for rolls of wavelength 2 H)
```

**Validation: the unstable cylinder wake at Re = 100.** Above Re ≈ 47 the
steady wake behind a cylinder is unstable and time stepping only shows vortex
shedding. `examples/ecs_cylinder.py --diameter 20 --modes 10` finds the steady
wake by Newton and its eigenvalues by Arnoldi, on the domain of the
[nekecs](https://github.com/duc-nguyen1410/nekecs) (Nektar++) reference case
(59 D × 49 D, D = 20 cells, 1180 × 980 cells; 7 min on a GPU with CuPy):

| | LattiFlow | nekecs | difference |
|---|---|---|---|
| recirculation length | 6.35 D | 6.19 D | +2.6 % |
| leading eigenvalue λ (U/D) | 0.1242 ± 0.7311i | 0.1270 ± 0.7407i | growth −2.2 %, frequency −1.3 % |
| Newton residual (relative) | 5·10⁻¹¹ | | |
| Ritz residual of the leading mode | 1.3·10⁻⁷ | | |

![Steady wake at Re = 100 found by Newton (vorticity, recirculation bubble outlined) and the real and imaginary parts of its leading eigenmode (vorticity)](../ecs_cylinder_mode.png)

`examples/ecs_cylinder_mode.py --D 20` draws this figure from the run's output.
The shedding cycle itself is a periodic orbit (`examples/ecs_cylinder_orbit.py`):
its period, 5.9995 D/U, is within 0.26 % of nekecs's 5.9842 D/U.

More examples (outputs go to a folder in the working directory; the validation
table below lists their results):

| Example | What it does | Run |
|---|---|---|
| `ecs_rbc_validation.py` | Rayleigh–Bénard onset (growth rates at several Ra, Ra_c) and the convection roll at Ra 2500 by Newton | `python examples/ecs_rbc_validation.py --H 16` (about a minute on a GPU) |
| `ecs_rbc_mode.py` | plots the unstable onset mode | `python examples/ecs_rbc_mode.py --H 16 --ra 1900` |
| `ecs_cylinder.py` | unstable steady wake of a cylinder at Re = 100 (Newton) and its leading eigenmodes (Arnoldi) | `python examples/ecs_cylinder.py` (20 cells across the diameter); add `--modes 10` for the validation run (about 7 min on a GPU) |
| `ecs_cylinder_mode.py`, `ecs_cylinder_modes.py` | plot the steady wake with its leading mode, and the 10 leading modes | `python examples/ecs_cylinder_mode.py --D 20` |
| `ecs_cylinder_orbit.py` | vortex-shedding periodic orbit (Newton with period search) and its Floquet multipliers | `python examples/ecs_cylinder_orbit.py --diameter 8 --re 60` (short test; at Re 100, D = 8 gives τ = 0.524 and time stepping blows up); `--diameter 20` (about 25 min on a GPU) |

Points to know:

- **Odd T.** The lattice Boltzmann method has odd-even modes that change sign
  every step. With an even T a period-2 oscillation also solves x = F^T(x).
  `stability()` leaves these modes out of its result (multiplier a negative
  real number); their number is in `Stability.odd_even`.
- **Mass.** In a closed domain (walls, periodic sides) the total mass is
  conserved and set by the initial state; Newton and Arnoldi then work on
  perturbations of zero total mass. With an inlet or outlet the boundaries set
  the mass and nothing is removed. `FlowMap(sim).closed` tells which case applies.
- **GPU.** The state holds every population of every fluid cell (9 per cell in
  D2Q9), and Newton keeps `krylov_dim + 1` such vectors. With
  [CuPy](https://cupy.dev) installed, these vectors stay on the GPU and the
  linear algebra runs there (4–6× faster for a 10-million-entry state);
  without it numpy on the CPU is used. Install CuPy into the environment with
  the CUDA version of the environment, e.g.
  `conda install -c conda-forge cupy cuda-version=12.4`.
- **Periodic orbits.** `ecs.newton(fmap, x0, T0, search_period=True)` solves for
  the state and the period (`result.period`, in time steps, not an integer):
  F^T for a non-integer T interpolates the states of the last few steps (cubic,
  every second step), and a phase condition fixes the point on the orbit.
  `ecs.stability(fmap, orbit.x, orbit.period)` gives the Floquet multipliers;
  one of them is 1 (the shift along the orbit); `project_neutral=True` removes
  it, as `projectNeutralDrift` in DECS (also the shift modes of travelling
  waves and of states that can slide along a periodic axis). Start from a time-stepped
  state and its period measured from a probe signal.
- **Acoustic modes.** The lattice Boltzmann method is weakly compressible, so
  the linearised flow map also has sound modes. For the cylinder orbit they
  have Floquet multipliers |μ| ≈ 0.87–0.9, at both U = 0.1 and 0.05, above the
  physical ones, and Arnoldi finds them first. `ecs.density_fraction(fmap, x,
  st.modes)` tells them apart: about 0.5 for sound, near 0 for vortical modes.
  A standing sound wave that shakes the wake can have a small value too; its
  frequency gives it away ([ECS guide](../ecs-guide.md), section 4.6).
  Physical Floquet multipliers below the sound modes are not yet available.
- **Travelling waves and symmetries.** Along a periodic axis with a uniform
  geometry, `ecs.newton(fmap, x0, T, search_shift=0, shift=a0)` solves
  x = S(a) F^T(x) for the state and the shift a in cells (`result.shift`;
  a = c T for a wave of speed c; FFT shift of the populations, see
  `fmap.shift`); add `search_period=True` for a relative periodic orbit, and
  pass `shift_axis=0, shift=result.shift` to `ecs.stability`. `fmap.reflect(x, axis)`
  mirrors a state (grid and lattice directions); `symmetry=R` in `newton` /
  `stability` keeps the search in R x = x (`-R`: R x = −x), and
  `ecs.parity(R, st.modes)` tells symmetric (+1) from antisymmetric (−1) modes:

  ```python
  R = lambda v: fmap.reflect(v, 0)          # mirror x about the box centre
  st = ecs.stability(fmap, eq.x, steps, symmetry=R)
  print(ecs.parity(R, st.modes))            # +1 for each mode
  ```

  `ecs.find_symmetries(fmap, eq.x)` lists the mirrors and shifts of a state, also
  of a pattern that does not sit in the middle; `symmetry=` takes one of them or
  a list. `ecs.symmetry_distance(fmap, x, y)` is about 0 if y is only a copy of x.
- `ecs.continuation()` follows a steady state, travelling wave or (relative)
  periodic orbit in a parameter (secant predictor, step-size control, as DECS):
  `search_period`, `search_shift`/`shift` and `symmetry` go to every Newton
  solve and the period and shift are predicted along the branch;
  `compute_stability=True, project_neutral=True` adds the stability of each
  point (`BranchPoint.stability`); `arclength=True` lets the parameter turn
  back, so the branch goes around a fold:

  ```python
  def set_ra(ra):                           # the parameter: Rayleigh number -> gravity
      sim.gravity = (0.0, -ra * nu * kappa / H**3)
  branch = ecs.continuation(fmap, set_ra, x0, 3000.0, 100.0, steps, n_points=10,
                            search_shift=0, shift=a0, compute_stability=True,
                            project_neutral=True)
  print([(p.mu, p.shift, abs(p.stability.multiplier[0])) for p in branch])
  ```
- `ecs.bifurcations(branch)` finds the folds, pitchforks, transcritical and Hopf
  bifurcations along such a branch, and `ecs.switch_branch` gives the first
  solution of the branch that begins there
  ([guide, section 5.2](../ecs-guide.md#52-detecting-bifurcations)):

  ```python
  for b in ecs.bifurcations(branch):
      print(b.kind, b.mu)
  first = ecs.switch_branch(fmap, set_ra, b)
  new = ecs.continuation(fmap, set_ra, first.x, first.mu, first.mu - b.mu, steps)
  ```
- **Moving walls and density.** A moving wall adds momentum with the
  boundary's `density` (default 1), not the density of the fluid next to it.
  Where buoyancy stratifies the density (a few % in a convection cell at
  tau 0.8), the wall acts as if it moved at U / rho: rolls carried by moving
  plates drift 1.6 % faster than U (H = 16, tau 0.8). Pass the fluid's density
  next to the wall (`add_boundary(..., density=)`) if that matters.
