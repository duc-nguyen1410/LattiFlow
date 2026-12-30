# Pitfalls

What goes wrong most often, how it looks, why, and what to do. Start with

```python
print(sim)                     # cell size, time step, relaxation time, Mach number
print(lf.check(sim))           # what the preflight check finds
```

| What you see | Look at |
|---|---|
| `nan`, or a checkerboard that grows until the run fails | [1](#1-relaxation-time-close-to-one-half), [2](#2-mach-number-too-high), [5](#5-units) |
| Force or pressure oscillates at the start | [3](#3-sound-waves-at-the-start) |
| Pressure or mass drifts slowly | [4](#4-mass-and-pressure-in-closed-domains), [10](#10-single-precision) |
| Velocity too small by half a step | [6](#6-a-force-set-after-the-initial-state) |
| Drag or frequency changes when the domain gets longer | [7](#7-outlet-too-close) |
| Speckles that flip from cell to cell or step to step | [8](#8-odd-even-patterns) |
| Result changes with every refinement | [9](#9-too-few-cells-across-a-body) |
| A small grid on the CPU takes many times longer than usual, or seems to hang | [11](#11-more-threads-than-free-cores) |

```{image} ../pictures/pitfall_signs.png
:alt: Six small drawings of what goes wrong, each with its remedy: a chessboard that grows until the run fails, a force that swings at the start, a mean pressure that drifts, a velocity half a step too small, a shedding frequency that depends on the outlet, a drag that changes with the grid
:width: 100%
:target: ../_images/pitfall_signs.png
```

*Six of these signs, with the trouble in red and the better choice in green. The circles
name the sections below, and the values are those of their tables. Click the picture to
enlarge it.*

The numbers marked "measured for this page" are from short runs on a CPU with a
cylinder in a channel 5 diameters high and 20 long, the set-up of the first
simulation in the [quick start](../getting-started/quickstart.md#a-first-simulation-in-python). $D$ is the
diameter, $U$ the inflow speed.

## 1. Relaxation time close to one half

**Symptom.** Short waves from cell to cell grow, often near a body, an inlet or
an outlet, and the run ends in `nan`. `Simulation` warns at the start when
$\tau < 0.51$.

**Cause.** The viscosity in lattice units is $(\tau - \tfrac12)/3$. At a high
Reynolds number on a coarse grid it is nearly zero, and nothing damps the
waves that the grid cannot resolve.

**Remedy.** In this order:

1. More cells. $\tau - \tfrac12$ grows in proportion to the number of cells
   across the reference length, and the flow is better resolved.
2. A collision made for it: `collision="hrr"`, or the turbulence model
   `smagorinsky=0.17`, which adds viscosity where the shear is strong.
3. At a pressure outlet: `"pressure_extrapolated"` or `"outflow"` in place of
   `"pressure"` ([known issue 23](../known-issues.md)).

`collision="trt"` is not a general cure. It is there for the accuracy of walls
([collision guide, section 7.1](../collision-guide.md#71-how-close-to-τ--½)), and
at a velocity inlet with $\tau$ very close to ½ it can fail where BGK does not
([known issue 26](../known-issues.md)).

Measured for this page at $\mathrm{Re} = 1000$, 20 time units $D/U$:

| Cells across $D$ | $\tau$ | Collision | Outlet | Result |
|---|---|---|---|---|
| 10 | 0.5015 | BGK | `"pressure"` | fails within 2 $D/U$ |
| 10 | 0.5015 | BGK | `"outflow"` | fails within 15 $D/U$ |
| 10 | 0.5015 | TRT | either | fails within 1 $D/U$ |
| 10 | 0.5015 | HRR | `"outflow"` | runs |
| 20 | 0.5030 | BGK | `"outflow"` | runs |
| 40 | 0.5060 | BGK | `"outflow"` | runs |

At a pressure outlet it can happen sooner than you expect. At $\mathrm{Re} = 100$
with 8 cells across the cylinder ($\tau = 0.512$, no warning) the run fails
within 19 $D/U$ with `"pressure"`, and reaches 60 $D/U$ with
`"pressure_extrapolated"` and with `"outflow"`.

"Runs" does not mean "is right": ten cells across a cylinder are too few at this
Reynolds number ([section 9](#9-too-few-cells-across-a-body)).

## 2. Mach number too high

**Symptom.** The result is smooth, and wrong by a few per cent; or the run fails
as soon as the flow speeds up around a body.

**Cause.** The method solves a slightly compressible flow. The error grows like
the square of the Mach number, $\sqrt3$ times the largest speed in cells per
step. The reference velocity is not always the largest one: between a body and a
wall the flow is faster than at the inlet.

**Remedy.** Keep the default `lattice_velocity=0.05`, and give as `ref_velocity` the
largest speed you expect. `Simulation` warns above 0.1 and refuses values above
0.3. To see how large the error is in your case, halve `lattice_velocity` and
compare. The price is twice as many steps, and $\tau$ moves closer to ½.

Measured for this page: a lid-driven cavity at $\mathrm{Re} = 100$ with 32 cells,
largest change of the velocity on the vertical centre line against a run with
`lattice_velocity=0.0125`, in units of the lid speed:

| `lattice_velocity` | Change |
|---|---|
| 0.05 | 0.00015 |
| 0.1 | 0.00062 |
| 0.2 | 0.00250 |

Twice the speed, four times the error. In this smooth flow the error is small;
where the flow speeds up strongly it is larger.

## 3. Sound waves at the start

**Symptom.** Drag and pressure oscillate strongly in the first time units, with a
period that has nothing to do with the vortices.

**Cause.** Pressure travels as sound. An initial velocity that does not fit the
body, with a uniform pressure, is a small explosion. The waves then run between
inlet and outlet: a velocity inlet reflects them completely, the pressure outlet
to 62 % ([outflow guide, section 1.1](../boundaries/outflow-guide.md#11-the-pressure-outlet-reflects)).

**Remedy.**

- Leave the start out of every average.
- Use the outlet `"outflow"`, which reflects less (18 % in the same test,
  [section 6.1](../boundaries/outflow-guide.md#61-acoustic-pulse-outflow_checkpy-reflectionpy-test_boundariescpp)).
- Start the flow slowly, or set the start pressure if you know it
  ([an example](lbm-in-30-minutes.md#7-your-first-simulation)).

Measured for this page: range of the drag coefficient of the cylinder at
$\mathrm{Re} = 100$ with 10 cells across it. "At once" sets the inflow speed
everywhere at the start; "slowly" raises the inlet speed from 0 over 10 $D/U$.

| Time ($D/U$) | at once, `"pressure"` | at once, `"outflow"` | slowly, `"pressure"` |
|---|---|---|---|
| 0 to 5 | −2.9 to 28.1 | −2.9 to 28.1 | 0.0 to 1.4 |
| 5 to 10 | −1.1 to 4.5 | 1.5 to 2.6 | 1.4 to 2.2 |
| 20 to 25 | 1.4 to 2.7 | 2.0 to 2.1 | 2.0 to 2.1 |
| 40 to 45 | 2.0 to 2.2 | 2.0 to 2.1 | 2.0 to 2.0 |

The period of these oscillations is about 0.4 $D/U$; that of the vortices is
about 4.

## 4. Mass and pressure in closed domains

**Symptom.** In a closed box or a periodic channel the pressure is not the one
you expect, or its mean drifts.

**Cause.** Without an inlet or an outlet nothing fixes the level of the pressure:
only its differences have a meaning. The level follows the mass in the box, and
every gain or loss of mass shows up as a pressure, because $p = c_s^2\rho$.

**Remedy.**

- Compare pressure differences, or subtract the mean.
- Check the mass: `sim.mass()` before and after. Walls on cell faces and
  staircase bodies conserve it to round-off. A body with
  `method="interpolated"` does not exactly
  ([adjoint guide, limits](../adjoint-guide.md)).
- In an open channel give the flow one place where the pressure is fixed. With
  `"outflow"` and only walls around, very little holds the flow rate
  ([outflow guide, section 8](../boundaries/outflow-guide.md#8-limits-pitfalls-and-debugging)).

Measured for this page: relative change of the mass in a lid-driven cavity at
$\mathrm{Re} = 100$ with 32 cells after 25 600 steps (40 time units), with and
without a cylinder in the middle:

| | Double precision | Single precision |
|---|---|---|
| no cylinder, or `method="staircase"` | $-3\times10^{-12}$ | $+3\times10^{-4}$ |
| `method="interpolated"` | $-1\times10^{-3}$ | $-6\times10^{-4}$ |

One part in a thousand sounds harmless. It is not for the pressure: at
`lattice_velocity=0.05` it lowers the mean pressure by
$\tfrac13\times10^{-3}/0.05^2 = 0.13$ in units of $\rho U^2$. In a long run in a
closed box use `method="staircase"` with more cells, or subtract the mean.

## 5. Units

**Symptom.** A run in lattice units fails within a few hundred steps, or the
viscosity is far from what you wanted.

**Cause.** `Solver` counts in cells and time steps. A velocity of 1 there is one
cell per step, 1.7 times the speed of sound. Measured for this page: a periodic
vortex with speed 1 on 40 × 40 cells had reached a speed of 700 after 200 steps.
A second common mistake is to take $\tau$ for the viscosity; it is
$\tau - \tfrac12$ that counts.

**Remedy.** Use `Simulation`. It takes SI or dimensionless values and refuses
this case with a message. All inputs must belong to the same system: if the
diameter and the speed are 1, the viscosity is `1.0 / Re`. Pressures are
relative to the reference pressure. The conversions are in
[Physical units](../units-guide.md).

## 6. A force set after the initial state

**Symptom.** A fluid that starts from rest under a steady force is always a
little too slow.

**Cause.** Half of the force of one step belongs to the velocity
([LBM guide, section 7](../lbm-guide.md#7-forces-the-guo-scheme)). The initial
state contains this half only if the force is known when it is set.

**Remedy.** Set the force first, then the velocity:

```python
sim.set_body_force(acceleration=(1.0, 0.0))
sim.set_velocity((0.0, 0.0))
```

Measured for this page, velocity divided by the exact $a t$:

| Order | 1 step | 10 steps | 100 steps |
|---|---|---|---|
| force, then velocity | 1.0000 | 1.0000 | 1.0000 |
| velocity, then force | 0.5000 | 0.9500 | 0.9950 |

The difference is half a step, so it does not matter for a steady state. It does
in a convergence study in time ([known issue 22](../known-issues.md)).

## 7. Outlet too close

**Symptom.** Drag and shedding frequency change when you make the domain longer.
Very close to the body, the vortex shedding can stop.

**Cause.** The outlet imposes something that the flow there does not obey. The
pressure outlet holds the pressure constant along the face, also where a vortex
with low pressure wants to leave.

**Remedy.** Keep the outlet at least 10 diameters behind a body, then make the
domain longer once and compare. For the cylinder at $\mathrm{Re} = 100$
([outflow guide, section 6.3](../boundaries/outflow-guide.md#63-cylinder-wake-at-re--100-cylinder_outflowpy)):

| Outlet behind the cylinder | Change of the Strouhal number, `"pressure"` | `"outflow"` |
|---|---|---|
| 10 D | +0.13 % | +0.25 % |
| 6 D | −0.65 % | −0.46 % |
| 4 D | −1.94 % | −2.29 % |
| 3 D | no shedding | no shedding |

In a channel without a body use `"pressure"`: `"outflow"` distorts the velocity
profile close to the outlet ([known issue 6](../known-issues.md)).

## 8. Odd-even patterns

**Symptom.** A field looks like a chessboard, or a probe jumps up and down from
one step to the next.

**Cause.** A wave of one cell or one step in length belongs to the lattice, not to
the fluid. Some of these waves change sign at every step and never decay
([ECS guide, section 2.4](../ecs-guide.md#24-odd-t-and-oddeven-modes)); others
decay slowly when $\tau$ is close to ½, or grow.

**Remedy.** In a time-stepped flow: more cells, as in
[section 1](#1-relaxation-time-close-to-one-half). Notebook N07 shows faint
speckles on a coarse grid before the outlet that disappear with refinement.

The pattern matters more when you compute steady states or stability with
`lattiflow.ecs`. There the flow is advanced by a time $T$ and compared with
itself. With an even number of steps, a pattern that flips at every step looks
unchanged, as if it were steady.

- Use an odd number of steps. The examples write `steps = int(...) | 1`.
- Repeat a stability result with another $T$. The growth rate of the flow does not
  depend on $T$; the frequency of a lattice mode is $\pi/T$ and moves with it
  ([section 4.3](../ecs-guide.md#43-oddeven-modes-and-the-aliasing-check-near-πt)).

## 9. Too few cells across a body

**Symptom.** Everything looks right, and drag or frequency still changes with
every refinement.

**Cause.** The layer of slow fluid at the surface is thinner than the body: a few
cells across the body are one cell across the layer. On a coarse grid the shape
itself is wrong too, because a staircase of cells is not a circle.

**Remedy.** Repeat the run with twice the cells. That is the only proof. As a
starting point, from the notebooks:

| Case | Cells across the diameter | Error of the drag coefficient |
|---|---|---|
| N03, $\mathrm{Re} = 100$, against 40 cells | 10 | +2.0 % |
| | 16 | 0.0 % |
| N06, $\mathrm{Re} = 20$, staircase | 10 | +4.6 % |
| | 20 | +1.8 % |
| N06, $\mathrm{Re} = 20$, true wall position | 10 | +1.5 % |
| | 20 | +0.1 % |

`lattiflow.check` notes fewer than 8 cells between two walls. It does not look at
bodies. When only the body needs small cells, refine there: notebook N07 and
[grid refinement](../user-guide/grid-refinement.md).

## 10. Single precision

**Symptom.** A slow flow is noisy or off by per cents, while the same run in
double precision is right; the mass drifts in a long run.

**Cause.** Single precision keeps about 7 digits. The populations are of order
0.1, and a slow flow is a small difference between them. With a largest speed of
$10^{-5}$ cells per step a channel flow has an error of 6.5 % in single precision
and 0.13 % in double. At $10^{-2}$ both give the same
([LBM guide, section 8.2](../lbm-guide.md#82-precision)).

**Remedy.** Double precision is the default, so keep it while you learn. Use
`precision="single"` on a GPU for speeds of about 0.01 cells per step and more,
after one comparison with double. In a channel run of 25 000 steps
the mass changed by up to 0.02 % in single precision and by $2\times10^{-12}$ in
double
([methods, section 3](../methods.md#3-populations-and-precision)).

## 11. More threads than free cores

**Symptom.** A small grid on the CPU takes many times longer than usual, or seems
to hang, while other programs are busy: a video call, a browser, a second run.

**Cause.** The threads share the cells and wait for each other in every time
step. If one of them does not get a core at once, all others wait for it. With
two threads per core, as versions up to 0.4.0 start them on most processors, this
happens easily ([known issue 51](../known-issues.md)). The default after 0.4.0 is
one thread per core.

Time per step of the first example on the [home page](../index.md), 320 × 80
cells, in WSL2 on an Intel i9-14900 (16 cores there, with two hardware threads
each):

| Threads | Quiet computer | Six other programs busy |
|---|---|---|
| 32, two per core | 0.13 to 0.17 ms | 7.6 to 22 ms |
| 16, one per core | 0.18 ms | 0.3 ms |
| 6 | 0.3 ms | 0.65 ms |

**Remedy.** If a run is slow with the default, try fewer threads, so that some
cores stay free for the other programs. Give the number before the first
simulation:

```python
import lattiflow as lf

lf.initialize(num_threads=6)
```

or set the environment variable `LATTIFLOW_NUM_THREADS=6`. Too few threads cost
time as well: see the last row, and for a large grid the page
[Performance](../resources/performance-details.md).

## If none of this helps

Make the case smaller until it is right: first without the body, then without the
scalar, then with a flow that has an exact solution. The
[LBM guide, section 11](../lbm-guide.md#11-pitfalls-and-debugging) and
[Known issues](../known-issues.md) list more.
