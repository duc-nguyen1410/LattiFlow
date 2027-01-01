# Functions of the user in every cell

Source: `include/lattiflow/detail/formula/`

A reaction, a viscosity, a force or a source can be a Python function
([write your own terms](../user-guide/own-terms.md)). This page explains how such a function
reaches the cells of a GPU without a compiler, and at which point of the time step it is used.

```{image} ../pictures/formula_steps.png
:alt: A Python function is called once with stand-ins and becomes a list of seven operations; a cell works through the list with a small stack; below, the time step with the points at which the source and the force, the viscosity and the reaction are evaluated
:width: 100%
:target: ../_images/formula_steps.png
```

*From a function to its value in a cell, and the place of each term in a time step.
Click the picture to enlarge it.*

## From a function to a list — `record()` (`python/lattiflow/reactions.py`)

`record()` calls the function once. Its arguments are not numbers but stand-ins that write
down each operation. The result is a list of operations and a list of values, the
`Formula` of the C++ interface:

| `0.2 * c * (1 - c)` | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| operation | Constant | Scalar | Multiply | Constant | Scalar | Subtract | Multiply |
| value | 0.2 | 0 (its number) | | 1 | 0 | | |

The names of the arguments decide what a stand-in is: `x`, `y`, `z`, `t`, `u`, `v`, `w`,
`shear_rate` or the name of a scalar. The conversion from your units to lattice units is part of
the list. An `if` would need the value of a stand-in, which does not exist yet: that is why a
formula takes `np.where`.

## One cell — `Program::eval()` (`formula.hpp`)

The cell goes through the list with a small stack. A constant, a position or a value of the cell
is put on top; an operation takes its arguments from the top and puts its result there. What is
left at the end is the result.

- A list has at most 64 operations (`kMaxFormulaOps`) and 8 waiting values
  (`kMaxFormulaStack`). They are part of the kernel, so no memory is allocated.
- A ready law (`lattiflow.reactions`: decay, logistic, Michaelis-Menten, second order) is one
  operation. Alone it is computed without the loop, which is why it costs less.
- The same kernel serves every function. Without a function, a run uses the kernels that it
  always had.

## The place in a time step

| Term | When | Values it reads | File |
|---|---|---|---|
| source, `set_scalar_source`, of a lattice scalar | before the step, into an array per cell | position and time of the new time level | `force_formula.hpp` |
| force, `set_body_force_field` | before the step, into an array per cell | position and time of the new time level; velocity and scalars extrapolated, see below | `force_formula.hpp` |
| viscosity, `set_viscosity` | before the step, into the relaxation rate of each cell | scalars, position, shear rate of the step before | `viscosity.hpp` |
| reaction, `set_reaction` | inside the collision of the scalar | the value of this step, [solved in the cell](scalar.md#reactions-reactions-real-detail-formula-formula-hpp) | `formula.hpp` |
| reaction of a finite-volume scalar | before each window of flow steps | the values at its start; gives the [mean rate of the window](weno_scalar.md#a-reaction-in-a-window) | `solver_fv_scalars.hpp` |

**Force.** The collision needs the force of the new time level $n + 1$, but the velocity of that
level is not known yet. With $G_n$ the formula evaluated with the last known values,

$$
\mathbf{F} = \mathbf{G}_n + \mathbf{G}_{n-1} - \mathbf{G}_{n-2}
$$

is second order in time. The first step from a new state uses $\mathbf{G}_n$. A force of position
and time alone is evaluated at $n + 1$ and needs no extrapolation.

The simpler $2\,\mathbf{G}_n - \mathbf{G}_{n-1}$ is second order too, but a drag makes it unstable. The
momentum of a lattice can change its sign every step, and viscosity does not damp that. A drag would
feed this momentum with three times its own rate; the sum above damps it. The price is two more arrays per
component.

Measured with noise in a periodic box of 16 × 16 cells: with BGK a drag is stable up to $2(\tau - 1/2)$
per time step, at most 0.33; with TRT up to 0.25 at $\tau = 0.501$ and 0.33 from $\tau = 0.505$ to 1.
`set_drag` solves for the velocity of the new level and is stable up to 2. The analysis is in the
[source and sponge guide](../source-sponge-guide.md#the-limit-of-a-drag-that-is-a-formula). A run warns above
the limit: `drag_rate()` (`reactions.py`) takes the slope of the function at rest and at the largest speed.
A second warning is about the mean of the force: `constant_force()` finds how much it changes the density between
two walls ([why](../user-guide/preflight.md#the-checks-and-their-thresholds)).

A finite-volume scalar has new values only at the ends of its window of $m$ steps. Its extrapolation goes to
the mean time of the forces in the window, $(m + 1)/2$ steps after its start, and one step less if the
function also reads the velocity (`fv_midpoint()`).

**Viscosity.** The formula gives $\nu$, which is kept between `lowest` and `highest`. The cell then
relaxes with its own rate $1/(3\nu + 1/2)$. The collision writes the shear rate for the next step
from the stress that it forms anyway:

$$
\dot\gamma = \sqrt{2\,S_{ab}S_{ab}} = \frac{3\sqrt2}{2\,\rho\,\tau}\,\lVert\Pi\rVert ,
$$

with $\Pi$ the second moment of $f - f^{eq}$, as in the
[Smagorinsky model](collision.md#trt-mrt-and-les-collisionmodel-real-both-solvers). So the
viscosity follows the shear rate one step later. A formula of the position alone is evaluated once.

**Refined grids** (`detail/refined/refined_formula.hpp`) evaluate the same lists in the cells of
every level, with the position of the cell and the time step of its level.

## Debugging tips

- *Error "at most 64 are possible"*: numbers and names count as operations. Compute constants
  before the function.
- *A result that differs from the function in Python*: call the function with NumPy arrays of the
  output (`f(sim.scalar("c"))`) and compare; in single precision the evaluation is single too.
- *A run that becomes unstable with a formula*: see
  [what to do](../user-guide/own-terms.md#when-the-run-becomes-unstable).
