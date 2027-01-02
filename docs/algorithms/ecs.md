# Exact coherent structures

Source: `python/lattiflow/ecs.py`

[← index](README.md) · details: [methods §17](../methods.md#17-exact-coherent-structures-newton-arnoldi-continuation) · examples: `examples/ecs_onset.py`, `examples/ecs_rbc_validation.py`, `examples/ecs_cylinder.py`, `examples/ecs_cylinder_orbit.py`

User guide with derivations and runnable validations: [ecs-guide.md](../ecs-guide.md).

Steady states (stable or not) by Newton–Krylov, their linear stability by
Arnoldi, and branches of steady states by continuation. Pure Python
(numpy, scipy; CuPy if installed) around `lattiflow.Solver.run()`.

## One Newton iteration

```{image} ../pictures/newton_step.png
:alt: A plane of states. A run of T steps from the state x ends at another point, and the gap between them is b. Small changes of x, each with its own run, show how the gap changes. The step goes to a new x closer to the steady state and is not longer than the radius r
:width: 100%
:target: ../_images/newton_step.png
```

*One iteration in the space of states. Click the picture to enlarge it.*

The same as operations:

```mermaid
flowchart TD
    A["b = project(x − F^T(x))"] --> B["Q₀ = −b / ‖b‖"]
    B --> C["v = project(DF^T Q_{k−1} − Q_{k−1})<br/>(one flow map, finite difference)"]
    C --> D["Gram–Schmidt twice: H[:, k−1], Q_k"]
    D --> E["hookstep: min ‖H w + β e₁‖, ‖w‖ ≤ r"]
    E --> F{"k = krylov_dim or<br/>linear residual small?"}
    F -- no --> C
    F -- yes --> G["dx = Σ w_j Q_j; trial x + dx"]
    G --> H{"‖b(x + dx)‖ < ‖b‖?"}
    H -- no --> I["r ← r / 2, hookstep again"] --> G
    H -- yes --> J["accept; next r from actual / predicted"]
```

## Functions

| Name | What it does |
|---|---|
| `FlowMap(solver, gpu_arrays=None, closed=None)` | state vector of a solver: `state()`, `set_state(x)`, `fmap(x, steps)` = F^steps(x), `project(v)`, `mass(x)`, `size()`; `closed`: mass conserved (no inlet / outlet); `xp`: numpy or cupy |
| `FlowMap.fractional(x, T, derivative)` | F^T(x) for a real T: cubic through the states after n0, n0 + 2, n0 + 4, n0 + 6 steps (n0 odd), and dF^T/dT |
| `FlowMap.time_derivative(x)` | dx/dt per step, (−3x + 4F²(x) − F⁴(x)) / 4 |
| `FlowMap.shift(x, a, axis)`, `shift_derivative(x, axis)` | S(a) x: x moved by −a cells along a periodic axis (FFT of every population; exact for integer a), and ∂x/∂s; the geometry must be uniform along the axis |
| `FlowMap.reflect(x, axis)` | R x: mirror about the centre plane of the axis, populations moved to the mirrored directions (flow and scalars); the geometry must be mirror-symmetric |
| `FlowMap` with a finite-volume scalar | state: its values now and one window ago; the window `fmap.fv_window` is fixed ([guide](../ecs-guide.md#22-the-flow-map)). `WindowTooLong`: the error for a flow that is too fast for this window |
| `FlowMap` of a refined grid | state: the populations of the cells that each level solves, then the interface records of each level, times 2^(−dim L/2); `shift` per level (a·2^L cells), `reflect` with the sign of each moment; both refuse a layout without the symmetry |
| `FlowMap.fine_odd_even(mode)` | refined grid: is the mode an odd–even mode of a level above 0 (the mean over 2^dim cells removes more than half of its momentum squared)? `stability` leaves these out |
| `parity(R, modes)` | Re⟨v, Rv⟩ / ⟨v, v⟩ per mode: +1 symmetric, −1 antisymmetric |
| `jacobian_vector(fmap, x, v, steps, fx, eps)` | DF^steps(x) v by a forward difference |
| `gmres_hookstep(matvec, b, kmax, radius, ...)` | Krylov basis (rows of `Q`), Hessenberg `H`, hookstep `w` |
| `hookstep(H, beta, k, radius)` | the trust-region subproblem (SLSQP on k unknowns, host) |
| `trust_region_step(...)` | take the step, shrink r until the residual falls, choose the next r |
| `newton(fmap, x0, steps, tol, ..., search_period=False, search_shift=None, shift=0.0, symmetry=None)` | equilibrium, or periodic orbit with its period (`search_period=True`, `steps` = initial period; phase condition ⟨ẋ, dx⟩ = 0), travelling wave x = S(a) F^T(x) (`search_shift=axis`, `shift` = initial a; phase condition ⟨∂ₛx, dx⟩ = 0; with `search_period` a relative periodic orbit); `symmetry=R` keeps the search in R x = x; returns `NewtonResult(x, success, residual, history, period, shift)` |
| `stability(fmap, x, steps, n, tol, nconv, nmodes, guess, ..., shift_axis=None, shift=0.0, symmetry=None, project_neutral=False)` | Arnoldi on DF^steps (D(S(shift) F^steps) for a travelling wave), restricted to R v = v with `symmetry=R`; returns `Stability(growth_rate, multiplier, residual, modes, odd_even)` |
| `neutral_basis(fmap, x, steps, project)` | orthonormal neutral directions of x (DECS `neutral_basis`): ∂x/∂s along each periodic axis with a uniform geometry, and dx/dt if `steps` is not an integer (an orbit's period); `stability(..., project_neutral=True)` runs Arnoldi on P DF P with P = I − U Uᵀ, which removes their multiplier-1 modes and leaves the other eigenvalues unchanged |
| `density_fraction(fmap, x, modes)` | share of each mode's energy in density, cs²\|δρ\|² / (cs²\|δρ\|² + \|δu\|²): ≈ 1/2 for acoustic (non-hydrodynamic) LB modes, O(Ma²) for vortical ones; labels `Stability.modes` |
| `continuation(fmap, set_param, x0, mu0, dmu, steps, ..., search_period=False, search_shift=None, shift=0.0, symmetry=None, compute_stability=False, project_neutral=False, stability_kw=None)` | branch of equilibria, travelling waves or (relative) periodic orbits in a parameter (DECS `Continuation`): the searched period and shift are predicted along the secant with x and mu; `symmetry` as in `newton`; `compute_stability` runs `stability()` at each point (full, no symmetry constraint, as DECS) with `project_neutral` and `stability_kw`; list of `BranchPoint(mu, x, residual, period, shift, stability)` |
| `bifurcations(branch, refine=True, tol=1e-4, max_iter=8)` | list of `Bifurcation` (`kind`, `mu`, `x`, `mode`, `growth_rate`, `bracket`, `period`) along a branch of `continuation` |
| `switch_branch(fmap, set_param, bifurcation, steps, amplitude=1e-3, change=0.01, search_shift)` | first `BranchPoint` of the branch that begins at a pitchfork, transcritical or Hopf bifurcation |
| `find_symmetries(fmap, x, tol=1e-6)` | list of `Symmetry` (mirrors and shifts) with R x = x, most exact first |
| `symmetry_distance(fmap, x, y)` | \|R y − x\| / \|x\| for the mirrors and shifts R that bring y closest to x: 0 for copies of one solution |

Parameter names and defaults (`krylov_dim`, `trust_radius`, …) follow DECS.

## Bifurcations

`bifurcations` goes through the points of a branch in two passes.

1. **Folds.** Where the parameter turns back, the three points around the turn give a parabola μ(s) in the
   distance s along the branch. Newton with the arclength condition adds a point at its lowest (highest) place, and the
   three nearest points give the next parabola, until μ changes by less than `tol`.
2. **Modes.** For each mode v of the point q, the growth rate at the point p before it is the mean over the modes w of
   p, weighted with \|⟨w, v⟩\|². So a mode is followed by its shape, also when its place in the list changes
   and when two equal modes turn in their plane. Where the real part changes its sign, a line gives μ; Newton and Arnoldi
   (started from v) at that μ give the next line. Rates below 10⁻⁶ per flow map do not count: shifts, and the phase of an
   orbit. A real mode next to a fold belongs to the fold.

A complex pair is a Hopf bifurcation with the period 2π / \|Im λ\|. A real mode is a pitchfork if it breaks one of the
symmetries of the state (`find_symmetries`; a state that is uniform along a periodic axis has all shifts), else a
transcritical bifurcation.

`switch_branch` starts from x_c + a \|x_c\| v, as `branch_guesses` of DECS. Newton runs with the arclength condition
⟨v, x − x_p⟩ = 0 and the parameter as an unknown: the distance to the old branch is kept, and the side to which the new
branch goes does not have to be known. Each next guess raises the change of the state by a factor of at most 2, and that
of μ by its square, as on a pitchfork, until μ has changed by `change`.

`find_symmetries` takes every combination of mirrors and finds the shift a along the mirrored periodic axes as the
largest value of Σ x(s) y(s + a): first on whole cells (FFT), then between them (Newton's method on the Fourier sum).

## Memory

A Krylov basis has `krylov_dim + 1` (Newton) or `n + 1` (Arnoldi) vectors of
the state size. Example: the D = 20 cylinder (1180 × 980 cells, D2Q9) has a
state of 10.4 M doubles (83 MB); Newton with `krylov_dim = 60` needs 5.1 GB,
Arnoldi with `n = 80` 6.7 GB. Only one basis exists at a time; CuPy's cache is
emptied after Newton and after Arnoldi.

## Checks

`python/tests/test_ecs_branches.py`: a pitchfork, a transcritical and a Hopf bifurcation of two-cell models at a
known μ, and the exact new branches on both sides of it; a fold; the onset of convection and the steady rolls
behind it, which time stepping keeps; the symmetries of a field with a known mirror plane.


`python/tests/test_ecs.py`: GMRES and hookstep on small linear systems (numpy
and CuPy), Arnoldi on maps with known eigenvalues (with and without odd-even
modes), the flow map's mass and determinism, Newton on the conduction state
(quadratic convergence, linear temperature), Newton on an open channel (no
drift), the fractional flow map and a periodic orbit with its period and
Floquet multipliers on a Stuart–Landau oscillator (exact flow as a stand-in
solver; with `project_neutral=True` only exp(−2μT) is left). Symmetries: the FFT shift by an integer equals `np.roll` of the
populations and a shift by a then −a returns the state; the reflection is an
involution and commutes with the flow map, R F(x) = F(R x) to round-off, for
D2Q9/D2Q5, D3Q19/D3Q7 and D3Q27/D3Q7 boxes (this checks the direction
mapping); Newton finds the travelling wave of convection rolls carried by
moving plates (shift ≈ U T, Floquet multiplier 1 of the shift, gone with
`project_neutral=True` while the next multiplier stays the same to 10⁻⁵) and a relative
periodic orbit (period and shift) of a stand-in with two drifting
Stuart–Landau Fourier modes; at Ra 1900 the conduction state's unstable rolls
are a symmetric and an antisymmetric mode with the same growth rate.
A relative periodic orbit of a lattice Boltzmann flow: the standing wave of
double-diffusive convection (unstable; found at rest in the mirror-symmetric
subspace) carried by moving plates, period and shift by Newton, closure to
10⁻¹¹, one unstable Floquet multiplier. Continuation: the moving-plate rolls
followed in Ra with the shift searched and stability at each point (shift mode
projected out), and steady rolls with the mirror symmetry imposed.
`density_fraction` gives 1/2 for a sound wave and 0 for a shear wave.
