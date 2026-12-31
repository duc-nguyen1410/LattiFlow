# Preflight checks

`lattiflow.check(sim)` looks at a simulation before a long run and returns a
list of findings, each with a suggested fix. It reads values the solver
already has: it changes nothing, runs no step and prints nothing unless
asked. It is never called automatically. A run makes only the checks `drag`,
`constant_force` and `reaction` itself, once for each formula, when it starts.

```python
import numpy as np
import lattiflow as lf

sim = lf.Solver((400, 100), tau=0.505, device="cpu")
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.08, 0.0))
outlet = sim.add_boundary("pressure")
ids = np.zeros(sim.shape, dtype=np.uint8)
ids[0], ids[-1] = inlet, outlet
ids[:, 0] = ids[:, -1] = wall
sim.geometry = ids

report = lf.check(sim, steps=20_000)
print(report)
```

```text
Preflight: 2 warning(s), 3 note(s)
  warning [tau] relaxation time tau = 0.505 is closer to 0.5 than 0.51: the run can become unstable
          fix: use more cells or a higher lattice velocity (both raise tau), or collision='hrr', or smagorinsky=0.17
  warning [outlet] a "pressure" boundary with tau = 0.505, below 0.53: a cell-to-cell oscillation can grow there until the run fails
          fix: use "pressure_extrapolated" or "outflow"; the adjoint and set_brinkman() need "pressure": raise tau (more cells or a higher lattice velocity)
  note    [mach] largest speed 0.08 (Mach 0.14) is above Mach 0.1: the compressibility error grows like the Mach number squared
          fix: lower the lattice velocity (0.05 is a good value): a smaller time step
  note    [memory] the solver holds 5800000 bytes (5.5 MiB) on the cpu (8 threads) (D2Q9, double precision, 0 scalar(s))
          fix: precision='single' halves it
  note    [updates] 20000 steps are 8.000e+08 cell updates (40000 per step)
```

`lattiflow.check(sim, show=True)` prints the same summary. The report is a
list, so a script can act on it:

```python
for f in report:
    print(f.level, f.check, f.value)
if any(f.level == "warning" for f in report):
    raise SystemExit("fix the set-up first")
```

Each finding has five fields:

| Field | Content |
|---|---|
| `level` | `"warning"` (the run is likely to fail or to be wrong) or `"note"` (worth knowing) |
| `check` | `"combination"`, `"tau"`, `"outlet"`, `"mach"`, `"scalar"`, `"force"`, `"drag"`, `"constant_force"`, `"reaction"`, `"contact_angle"`, `"memory"`, `"updates"` or `"grid"` |
| `value` | the number that was checked: tau, Mach number, lattice diffusivity, false stress over friction, part lost per time step, change of the density, bytes, cell updates, cells |
| `message` | what was found |
| `fix` | what to change; empty if there is nothing to change |

`sim` is a `Solver`, a `RefinedSolver` or a `Simulation`. A `Simulation` is
checked through its solver, so the numbers are in lattice units.

## When to call it

Call it after the geometry and the initial state are set (a `RefinedSolver`:
after `build()`). From then on the boundary cells of the velocity field hold
their boundary velocity, so inlets and moving walls enter the Mach number.
Before that, only the relaxation time (and for a `Solver` the memory and the
cell updates) can be checked.

## The checks and their thresholds

All values are in lattice units.

| Check | Value read | Warning | Note |
|---|---|---|---|
| `combination` | the features in use | two that [do not work together](combinations.md) | – |
| `tau` | relaxation time `sim.tau` | below 0.51 with plain BGK; above 2 | below 0.51 with another collision model or Smagorinsky LES; from 0.51 to 0.55 with plain BGK; above 1 |
| `outlet` | relaxation time with a `"pressure"` boundary ([known issue 23](../known-issues.md)) | below 0.53 | – |
| `mach` | largest speed of `sim.velocity()` divided by $c_s = 1/\sqrt{3}$ | above 0.3 (speed 0.173) | above 0.1 (speed 0.058) |
| `scalar` | for each scalar, the relaxation time $\tau_s = \tfrac12 + D / c_s^2$ of its lattice diffusivity D = `sim.scalar_diffusivity(i)` | $\tau_s$ below 0.51; above 1.75 | $\tau_s$ below 0.55; above 1.2 |
| `scalar` | for each scalar, the distance of its mean from its `reference`, and the spread of its values | distance above 20 times the spread: [give the constant part](scalars.md#give-a-large-constant-part-as-the-reference) as `reference=` | – |
| `force` | with buoyancy or a force per cell, `forcing="guo"` and tau above 1: the false stress over the friction, $3\nu U k$ | | above 0.001 |
| `drag` | the part of the velocity that a [force formula](own-terms.md#a-force-a-flow-that-swings-back-and-forth) takes away per time step, at rest and at the largest speed expected | above 0.33; above 0.2 with tau above 1.5; with BGK above 2 (tau − ½); with TRT and MRT above 0.2 + 40 (tau − ½) | – |
| `constant_force` | how much the mean of a [force formula](own-terms.md#a-buoyancy-water-that-is-heaviest-at-4-c) changes the density across the box, along an axis that is not periodic: $3Fn$ with the mean force $F$ and $n$ cells | above 0.05 (5 %) | – |
| `reaction` | the largest rate of the [reactions](own-terms.md) times the time step | above 1 | – |
| `contact_angle` | the [contact angle](two-phase.md#the-contact-angle-at-a-wall) of each wall | outside 30 to 150 degrees, the tested range; any but 90 degrees without two fluids, where it has no effect | – |
| `memory` | `sim.memory_bytes` | | always |
| `updates` | `steps * sim.num_cells` | | when `steps` is given |
| `grid` | number of planes with fluid cells across each non-periodic axis | | fewer than 8 |

```{image} ../pictures/check_ranges.png
:alt: Three bars with the ranges fine, note and warning: the relaxation time of the flow, the Mach number and the relaxation time of a scalar
:width: 100%
:target: ../_images/check_ranges.png
```

*The limits of the rows `tau`, `mach` and `scalar` as bars. Click the picture to enlarge it.*

- **Relaxation time.** Close to 0.5 the viscosity is small for the grid and
  BGK becomes unstable unless the flow is well resolved. The limits 0.51 and
  2 are those of the physical-units front end
  ([Physical units](../units-guide.md)). Above 1 the accuracy falls, and BGK
  bounce-back walls move with tau; `collision="trt"` keeps them in place
  ([Collision operators](../collision-guide.md)). "Plain BGK" means
  `collision="bgk"` without `smagorinsky`. On a refined grid tau differs
  between levels: the smallest (level 0) is checked against the lower limits
  and the largest (finest level) against the upper ones.
- **Mach number.** The compressibility error grows like the Mach number
  squared. Only the current velocity field is read: a speed that the flow
  reaches later (behind a body, in a jet) is not seen, and an inlet with
  `amplitude(t)` counts with its current value.
- **Scalars.** The lattice diffusivity of a scalar is
  $D = \kappa\,\Delta t / \Delta x^2$ and its relaxation time is
  $\tau_s = \tfrac12 + D / c_s^2$, with $c_s^2 = 1/3$ in 2D and $1/4$ in 3D
  ([scalar guide](../scalar-porous-guide.md)). The limits in D:

  | | warning below | note below | note above | warning above |
  |---|---|---|---|---|
  | $\tau_s$ | 0.51 | 0.55 | 1.2 | 1.75 |
  | D in 2D | 0.0033 | 0.0167 | 0.233 | 0.417 |
  | D in 3D | 0.0025 | 0.0125 | 0.175 | 0.3125 |

  The upper limits are measured. A sine wave of 32 cells at rest must decay
  at the rate $D k^2$; the table gives the error of the measured rate
  (negative: the wave diffuses too slowly). The note is where the error
  passes 1 % and the warning where it passes 5 %:

  | $\tau_s$ | 0.51 | 0.55 | 0.8 | 1.0 | 1.2 | 1.5 | 1.75 | 2.0 | 2.5 | 3.5 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | D in 2D | 0.0033 | 0.0167 | 0.1 | 0.167 | 0.233 | 0.333 | 0.417 | 0.5 | 0.667 | 1.0 |
  | error, 2D | +0.97 % | +0.96 % | +0.62 % | −0.0003 % | −0.91 % | −2.8 % | −4.9 % | −7.3 % | −13 % | −26 % |
  | D in 3D | 0.0025 | 0.0125 | 0.075 | 0.125 | 0.175 | 0.25 | 0.3125 | 0.375 | 0.5 | 0.75 |
  | error, 3D | +0.89 % | +0.88 % | +0.54 % | −0.08 % | −1.0 % | −2.9 % | −4.9 % | −7.3 % | −13 % | −25 % |

  The error falls four times when the wave has twice the cells at the same
  D, so a field with only a few cells per feature loses more than the table
  says. The lower limits are not about this error: close to $\tau_s = ½$
  sharp fronts over- and undershoot and grid-scale noise decays slowly
  ([scalar guide, section 7](../scalar-porous-guide.md)). To change D, change
  the grid or the time step: in `Simulation`, D = diffusivity ×
  `lattice_velocity` × `cells` / (`ref_velocity` × `ref_length`), so more cells or a
  higher lattice velocity raise it and a lower lattice velocity or fewer
  cells lower it. On a refined grid D doubles with each level: level 0 is
  checked against the lower limits and the finest level against the upper
  ones.
- **Force term.** In a steady or slowly changing flow the force term `"guo"`
  leaves a false stress where the force differs from place to place
  ([methods, section 5.1](../methods.md#51-steady-flow-and-the-time-step-forcingfirst_order)).
  Its size over the friction is estimated as $3\nu U k$, with $U$ the largest
  speed, $k^2 = \mathrm{rms}(\nabla^2\mathbf u)/\mathrm{rms}(\mathbf u)$ and
  $\nu = (\tau - ½)/3$, and as zero where the velocity does not change along
  the flow (a channel). It grows with the square of the time step, and
  `forcing="first_order"` with `collision="trt"` removes it. How much a result
  changes depends on the flow. Measured, with TRT:

  | Flow | tau | value | change of the result by the false stress |
  |---|---|---|---|
  | steady convection rolls, 128 cells across | 1.47 | 0.0065 | Nu: 0.07 % |
  | the same | 1.15 | 0.0029 | Nu: 0.03 % |
  | salt fingers at a diffusivity ratio of 0.01, 64 cells across | 2 | 0.0050 | Sh: 15 % |
  | the same, 128 cells across | 2 | 0.0013 | Sh: 4.5 % |

  The salt fingers respond so strongly because the flow returns to its cycle
  very slowly.

  Ignore the note if the force changes faster than friction acts (waves,
  a start from rest): `"guo"` is the better term there.
- **Constant part of a force formula.** Between two walls a constant force
  changes only the pressure, not the flow. But on the lattice pressure is
  density, $p = \rho/3$: across $n$ cells a force $F$ changes the density by
  $3Fn$. Subtract the mean in the formula. 5 % is about as much as in a flow at
  Mach 0.3. Measured in convection between two plates, with a constant part
  that changes the density by 15 %: a steady flow was 0.1 % faster, but while a
  flow developed, its speed was up to 9 % and its heat flux up to 15 % off.

  The mean can change during a run. In water of 10 °C that melts
  [a bar of ice](ice.md#fresh-water-is-heaviest-at-4-c) the change of the
  density grew from 0 to 11 % in 10 minutes, because the water cooled. The run
  saw nothing at its start; `lf.check(sim)` after it did. A `ref_velocity` as
  large as the fastest water brought it down to 4 %.
- **Memory.** The solver's own count: populations, cell ids and scalars. The
  arrays of immersed bodies are not counted. The free memory of a GPU cannot
  be read from Python, so the number is reported without a comparison.
- **Cell updates.** `steps` times the number of cells; on a refined grid a
  cell of level L counts `2**L` times per step. Divide by the speed of your
  machine (`sim.mlups` after a short run, in million updates per second) for
  the run time.
- **Grid.** Fewer than 8 fluid cells between two walls resolve a flow poorly.
  An axis is periodic when fluid cells face each other across the two ends of
  the domain; a thin periodic axis is not reported. A refined grid is
  checked on the uniform grid of its finest level, where every cell has the
  size it is solved with: a plane of that grid counts as `2**(L - finest)`
  cells, with L the finest level that owns a fluid cell in the plane. A gap
  of 6 level-0 cells is reported; the same gap refined to level 1 holds 12
  cells and is not. The cell ids come from the geometry function of
  `build()`, which is evaluated again.

For a `RefinedSolver` before `build()` only the relaxation time is checked.
