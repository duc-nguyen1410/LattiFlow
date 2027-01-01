# Glossary

The words of the lattice Boltzmann method and of LattiFlow, in alphabetical
order. The links lead to the full treatment.

```{image} ../pictures/lattice_words.png
:alt: A row of cells above a wall with the words cell, populations, link, refinement level, periodic, bounce-back and wall at their places. Below, one time step: streaming, collision, and how far a population, sound and the flow move in it
:width: 100%
:target: ../_images/lattice_words.png
```

*The words that name a place on the grid or a part of the time step. Click the picture to enlarge it.*

**Acoustic scaling.** Refining the grid with the lattice velocity kept, so the
time step shrinks with the cell size. Cheap, but the Mach number error stays.
Compare *diffusive scaling*.
[LBM guide, section 6](../lbm-guide.md#6-units-lattice-and-physical).

**BGK.** The simplest collision: all populations relax to equilibrium with one
relaxation time. Named after Bhatnagar, Gross and Krook. The default.
[Collision operators, section 2](../collision-guide.md#2-bgk).

**Blockage.** The share of a channel's height that a body takes. It raises the
drag and the shedding frequency compared with an unbounded flow. Notebook N03.

**Bounce-back.** The wall rule: a population that would enter a wall returns
where it came from. The wall lies half-way between the fluid cell and the wall
cell. With `method="interpolated"` the true distance to a body is used.
[Bodies](../user-guide/bodies.md).

**Boussinesq approximation.** The density is constant except in the weight of
the fluid, where it depends linearly on a scalar such as the temperature.
Notebook N04, [scalar guide](../scalar-porous-guide.md).

**Cell.** One square (cube in 3D) of the grid. Values belong to its centre.

**Chapman–Enskog expansion.** The calculation that shows which equations the
populations obey on scales much larger than a cell, and that gives the
viscosity.
[LBM guide, section 5](../lbm-guide.md#5-chapmanenskog-where-the-navierstokes-equations-come-from).

**Collision.** The part of a time step that happens inside a cell: the
populations move towards equilibrium. It conserves mass and momentum.

**D2Q9, D3Q19, D3Q27.** Sets of velocities: the number after D is the number of
dimensions, the number after Q the number of populations per cell. D2Q9 is used
in 2D and D3Q19 by default in 3D.
[LBM guide, section 2](../lbm-guide.md#2-velocity-sets-d2q9-d3q19-d3q27).

**Darcy number.** Permeability divided by the square of a length of the flow.
Small: the porous medium decides; large: the walls decide. Notebook N05.

**Diffusive scaling.** Refining the grid with the relaxation time kept, so the
time step shrinks with the square of the cell size. The right choice for a
convergence study. Notebook N01.

**Double and single precision.** About 16 or 7 digits per number. Double is the
default. Single is faster on many GPUs and loses accuracy for slow flows.
[LBM guide, section 8](../lbm-guide.md#8-precision-and-memory).

**Equilibrium.** The populations that a cell would have after many collisions.
They depend on its density and velocity only.

**Guo forcing.** The way a body force enters the collision so that the result is
second order in time. Half of the force of one step belongs to the velocity.
[LBM guide, section 7](../lbm-guide.md#7-forces-the-guo-scheme).

**HRR.** Hybrid recursive regularized collision: more robust than BGK close to
$\tau = \tfrac12$. [Collision operators](../collision-guide.md).

**Immersed boundary method (IBM).** A body represented by points that push on
the fluid, used for moving bodies.
[Bodies](../user-guide/bodies.md#moving-bodies-immersed-boundary-method).

**Lattice units.** Units in which the cell size, the time step and the reference
density are 1. `Solver` uses them; `Simulation` converts from and to yours.
[Physical units](../units-guide.md).

**Lattice velocity.** A velocity counted in cells per time step. The argument
`lattice_velocity` is that of the reference velocity; default 0.05.

**LES, Smagorinsky.** A model for turbulence that the grid does not resolve: it
adds viscosity where the flow is strongly sheared. `smagorinsky=0.17`.
[Collision operators](../collision-guide.md).

**Link.** The line from a cell to a neighbour along one of the velocities
$\mathbf c_i$. Bounce-back works link by link.

**Mach number.** The speed of the flow divided by the speed of sound. In a
simulation it is a numerical parameter, usually far larger than that of the real
fluid. The error from compressibility grows like its square.

**MLUPS.** Million lattice updates per second: how many cells the code advances
by one step per second, in millions. The measure of speed.

**Momentum exchange.** The way the force on a body is computed: the sum of the
momentum that the populations hand over when they bounce back. No gradient at
the surface is needed. Notebook N06.

**MRT.** Multiple-relaxation-time collision: different quantities relax at
different rates. [Collision operators](../collision-guide.md).

**Nusselt number.** The heat that crosses a layer divided by what conduction
alone would carry. Notebook N04.

**Odd–even mode.** A disturbance that changes sign from one time step to the
next, or from one cell to the next. It comes from the lattice, not from the
fluid. [Pitfalls](pitfalls.md#8-odd-even-patterns).

**Outlet.** The face where the flow leaves. `"pressure_extrapolated"`
and `"pressure"` fix the pressure (the first is also stable for $\tau$ close to ½),
`"outflow"` lets things pass and reflects less sound.
[Outflow guide](../boundaries/outflow-guide.md).

**Periodic.** What leaves on one side enters on the other. Such an axis has no
boundary.

**Permeability.** How easily a porous medium lets fluid through; an area.
Notebook N05.

**Populations.** The numbers $f_i$ in each cell: the fluid that moves with the
velocity $\mathbf c_i$. Also called distribution functions.

**Preflight check.** `lattiflow.check(sim)`: looks at relaxation time, Mach
number, grid and memory before a run.
[Preflight checks](../user-guide/preflight.md).

**Reference velocity, reference length.** The values given as `ref_velocity` and
`ref_length`. They fix the units of the run. The velocity should be the largest
speed you expect.

**Refinement level.** Level 0 is the coarse grid; each further level has cells
and time steps of half the size. Notebook N07,
[grid refinement](../user-guide/grid-refinement.md).

**Relaxation time $\tau$.** How many time steps the populations need to approach
equilibrium. It sets the viscosity, $\nu = (\tau - \tfrac12)/3$ in lattice units,
and must be above ½.

**REV.** Representative elementary volume: a piece of a porous medium large
enough that its mean properties no longer depend on the sample. Notebook N05.

**Scalar.** A quantity that the flow carries and that diffuses: temperature,
concentration, dye. It has its own populations and its own relaxation time.

**Staircase.** A body made of whole cells. `method="staircase"`.

**Streaming.** The part of a time step in which each population moves to the
neighbouring cell it points to.

**Strouhal number.** A frequency made dimensionless with a length and a speed,
$f D/U$. Notebook N03.

**TRT.** Two-relaxation-time collision. With its default setting a straight
bounce-back wall stays half-way between the cells for every $\tau \ge 0.6$.
[Collision operators, section 3](../collision-guide.md#3-trt).

**Weakly compressible.** The density varies a little, so that pressure can
travel as sound. For small Mach numbers the flow is close to an incompressible
one.
