# Shape of least drag

A body of fixed area stands in a channel at a Reynolds number of 40. Its
outline is a function of eight numbers. One adjoint solve gives the change of
the drag with each of them, and an optimizer uses it to change the outline:
the cylinder becomes a slender body, about five times as long as thick and
pointed at both ends, and the drag coefficient falls by 44 %.

![A cylinder in a channel changes into a streamlined body while its drag coefficient falls](../adjoint_shape.gif)

*The outline and the speed of the flow after each iteration, saved with
`--gif` (the second command under [Run it](#run-it)).*

```{note}
Shape optimization is an experimental feature: see the
[feature status](../feature-status.md). The shape adjoint of
`lattiflow.shape` that the script calls is a stable feature.
```

## Problem formulation

A channel of height $H$ and length $3\,H$ lies between two walls at rest.
The fluid enters with the uniform velocity $U$, and the pressure is fixed at
the outlet. A body of area $\pi D^2 / 4$ with $D = H / 3$ sits on the
centreline. With lengths in $D$, velocities in $U$ and the density of the
fluid as 1, the steady flow obeys

$$
\mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0,
  \qquad Re = \frac{U D}{\nu},
$$

with $\mathbf u = 0$ on the body and on the walls. The quantity to make small
is the drag coefficient

$$
C_D = \frac{F_x}{\rho\, U^2 D / 2},
$$

with $F_x$ the force of the flow on the body along the channel.

The outline of the body is a function of the position $s$ along it and of the
design variables $b_1, \dots, b_K$. With $x$ and $y$ measured from the centre of
the body it is the curve

$$
x + i\,y = \frac{D}{2} \Big( c\, e^{i s} + \sum_{k=1}^{K} b_k\, e^{-i k s} \Big),
\qquad 0 \le s \le 2 \pi, \qquad c^2 = 1 + \sum_{k=1}^{K} k\, b_k^2 .
$$

All $b_k = 0$ is the cylinder, the shape at the start. $b_1$ alone makes an
ellipse with the half axes $\tfrac{D}{2}(c + b_1)$ along the channel and
$\tfrac{D}{2}(c - b_1)$ across it, $b_2$ makes the front and the back different,
and the others change the outline in shorter waves. The choice of $c$ keeps the
area at $\pi D^2 / 4$. The $b_k$ are real numbers, so the body is symmetric about
the centreline.

In the script this curve is an ordinary function, and any other smooth closed
curve can take its place:

```{literalinclude} ../../examples/adjoint_shape.py
:language: python
:start-at: def outline(b, s)
:end-before: CD = units.factor
```

The script has two parts.

1. **Sensitivity.** One steady adjoint solve gives the derivative of the
   drag with respect to the position and the weight of every marker on the
   outline (`lattiflow.shape.adjoint`). `CurveShape.gradient` turns them into
   $dC_D / db_k$ for all $k$. The script compares $dC_D / db_1$ with a central
   finite difference of two more flow solutions, with a step of a thousandth
   of a cell.
2. **Optimization.** L-BFGS-B of SciPy changes $b_1, \dots, b_K$. Each
   evaluation is one steady flow, started from the last one, and one adjoint
   solve. The optimizer works with $b_k (k + 1)^{3/2} / \sqrt 2$. Its first step
   has the length 1 in these numbers, so it changes $b_1$ by 0.5 at most and a
   short wave of the outline by much less.

The result is the best body among the shapes that $K$ design variables can
describe. A body of another family of curves can have less drag.

| | |
|---|---|
| Domain | a channel of height $H = 3\,D$ and length $3\,H = 9\,D$ |
| Grid | 48 cells across $H$ (`--cells`): 144 × 48 cells, lattice D2Q9, collision TRT. The grid holds the boundary cells of the walls, the inlet and the outlet, which therefore lie one cell inside the box |
| Face `x-`, the inlet | given velocity: $\mathbf u = (U, 0)$ |
| Face `x+`, the outlet | given pressure (kind `"pressure"`, the kind that the adjoint takes) |
| Faces `y-`, `y+` | walls at rest |
| Body | centre on the centreline, $0.75\,H$ from the start of the box; $D$ is 16 cells; held by 192 immersed-boundary markers on the outline (`lattiflow.shape.CurveShape`) |
| Design variables | $K = 8$ (`--modes`) |
| Initial state | $\mathbf u = (U, 0)$ everywhere |
| Reynolds number | $Re = 40$ (`--reynolds`); the cylinder must have a steady flow |
| Viscosity | $\nu = U D / Re = 0.025$ |
| `ref_length`, `ref_velocity`, density | $H$, $U$ and 1 |
| Time step | $U$ is 0.05 cells per step (`lattice_velocity`), which gives a relaxation time of 0.56; at a low Reynolds number the step is smaller, so that the relaxation time is not above 0.8 |
| Length of the run | each flow runs until it is steady; 8 iterations of the optimization (`--iterations`) |

`lf.Simulation` builds the channel, the inlet and the outlet. The adjoint is
not wrapped by `Simulation` yet: the functions of `lattiflow.shape`
(`set_markers`, `objective`, `adjoint`) are called on `sim.solver` in
lattice units, so the outline of the body and its markers are in cells:

```{literalinclude} ../../examples/adjoint_shape.py
:language: python
:start-at: "# x and y: where the fluid lies"
:end-before: def outline(b, s)
```

One evaluation of the optimizer, the drag coefficient and its gradient, and
the call of the optimizer:

```{literalinclude} ../../examples/adjoint_shape.py
:language: python
:pyobject: fun
```

```{literalinclude} ../../examples/adjoint_shape.py
:language: python
:start-at: res = minimize(fun
:end-before: flow(best, 1e-9)
```

## Reference

For the sensitivity the reference is the finite difference that the script
computes itself.

For the optimized shape the repository holds no published value. The walls of
this channel are close to the body ($D = H / 3$), so its numbers are not those
of a body in a wide stream. For a body in a large box at Re = 0.48, optimized
by [docs/adjoint/shape_optimize.py](../adjoint/shape_optimize.py) with another
family of curves, the [validation list](../resources/validation.md) compares
the shape with Pironneau (1974), who finds a front wedge of 90°: the drag
coefficient falls by 7.6 % and the optimization converges to a body that is
symmetric fore and aft with rounded ends, so the wedge is not reproduced with
9 modes. The [adjoint guide](../adjoint-guide.md), section 15, has the method,
that comparison and the gradient checks of all objectives.

## Result

| Case | Cells across $H$ | LattiFlow | Reference | Difference | Number from |
|---|---|---|---|---|---|
| Part 1: $dC_D / db_1$ of the cylinder | 48 | −7.770510 by the adjoint | −7.770514 by the finite difference | $5.2 \cdot 10^{-7}$ | the default command, a run on a CPU made for this page |
| The same | 96 | −7.489604 by the adjoint | −7.489599 by the finite difference | $7.1 \cdot 10^{-7}$ | the second command under [Run it](#run-it), a run on a GPU made for this page; it made the animation and the picture |
| Part 2: $C_D$ of the cylinder and of the result | 48 | 4.7061 → 2.7211, 42.2 % lower | none in the repository | | the default command |
| The same | 96 | 4.5519 → 2.5512, 44.0 % lower | none in the repository | | the second command |
| Part 2: $b_1, \dots, b_8$ of the result | 48 | 0.882, 0.019, 0.030, −0.002, 0.007, −0.003, −0.004, −0.003 | none | | the default command |
| The same | 96 | 0.930, 0.013, 0.019, −0.005, 0.010, −0.002, 0.006, −0.000 | none | | the second command |
| Part 2: area of the body before and after, in cells squared | 96 | 804.2474 and 804.2474 | equal | 0 in the digits printed | the second command |
| Short run of the test (`--cells 24 --iterations 3`): $dC_D / db_1$, and $C_D$ before and after | 24 | −8.559727 by the adjoint; 5.2893 → 3.4214, 35.3 % lower | −8.559745 by the finite difference | $2.1 \cdot 10^{-6}$ | comments in `python/tests/test_examples.py`, `test_adjoint_shape` |

With 96 cells the first iteration takes $C_D$ from 4.55 to 2.79 and the third one
to 2.57; from the tenth on it stays at 2.5512. In a run with 20 iterations
allowed, the optimizer stopped by itself after 13, with the same $C_D$. The body
is $2.33\,D$ long and $0.45\,D$ thick, and thickest $0.07\,D$ ahead of its middle
(computed from the design variables). With 48 cells it is $2.25\,D$ long and
$0.48\,D$ thick.

![Speed of the flow around the cylinder with the sensitivity of the drag on its outline, the speed around the optimized body, and the drag coefficient against the iteration](../adjoint_shape.png)

*The picture of the run with 96 cells across the channel. Left: speed of the flow around the cylinder; the colour on its outline is
the change of $C_D$ for a larger radius there, so the drag falls when the
body becomes thinner across the flow and longer along it. Middle: the
optimized body, with the cylinder dashed. Right: $C_D$ against the
iteration.*

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Wall time | Number from |
|---|---|---|---|---|
| LattiFlow, `python examples/adjoint_shape.py` | 8 cores of a server (AMD EPYC 7H12), alone on the machine | 144 × 48, 8 iterations | 170 s | the run of the default command made for this page |
| LattiFlow, the command with 96 cells and the animation (see [Run it](#run-it)) | NVIDIA A30 GPU | 288 × 96, 12 iterations | 488 s | a run of that command alone on the GPU, made for this page |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The script needs SciPy;
the picture needs `matplotlib`, the animation Pillow.

```bash
python examples/adjoint_shape.py
```

With twice as many cells, for a GPU, and with the animation (one frame per
iteration):

```bash
python examples/adjoint_shape.py --cells 96 --iterations 12 --device gpu --gif adjoint_shape.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` (or `--n`) | `48` | cells across the channel height $H$ |
| `--reynolds` | `40` | $U D / \nu$; the flow must be steady |
| `--iterations` | `8` | iterations of the optimization |
| `--modes` | `8` | number $K$ of the design variables |
| `--gif PATH` | off | also save an animation of the optimization |

The script prints the grid and the body, $C_D$ of the cylinder with the
number of steps of the flow and of the adjoint solve, the two values of
$dC_D / db_1$, $C_D$ after every iteration, the design variables of the result
and one result line. This is the output of the default command in the run on a CPU
made for this page:

```text
channel 144 x 48 cells, D = 16.0, Re = 40, 192 markers, 8 design variables
cylinder: C_D = 4.70610; flow steady in 34560 steps, adjoint converged in 27300 steps
dC_D/db_1: adjoint -7.770510e+00, finite difference -7.770514e+00, relative difference 5.2e-07
  it   1  C_D = 2.92485
  it   2  C_D = 2.83133
  it   3  C_D = 2.75192
  it   4  C_D = 2.72478
  it   5  C_D = 2.72399
  it   6  C_D = 2.72290
  it   7  C_D = 2.72165
  it   8  C_D = 2.72108
b_k / (D/2): +0.882 +0.019 +0.030 -0.002 +0.007 -0.003 -0.004 -0.003
optimized: C_D 4.7061 -> 2.7211 (42.2 % lower), area 201.0618 -> 201.0619, 8 iterations (14 flow and adjoint solves)
saved adjoint_shape.png
```

It writes `adjoint_shape.png` in the current folder, and with `--gif` also
the animation.

## References

The entry is as listed in the [adjoint guide](../adjoint-guide.md), section
16, which notes that only the abstract of the paper was read.

Pironneau, O. (1974). On optimum design in fluid mechanics. *Journal of
Fluid Mechanics* **64**, 97–110.
[doi:10.1017/S0022112074002023](https://doi.org/10.1017/S0022112074002023)

## See also

- Guides: [adjoint optimization](../workflows/adjoint-usage.md); the
  [adjoint guide](../adjoint-guide.md), section 15, for shape sensitivities,
  their checks and the comparison with Pironneau; the
  [algorithm page of the adjoint](../algorithms/adjoint.md).
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:class}`lattiflow.shape.CurveShape`,
  {py:func}`lattiflow.shape.set_markers`,
  {py:func}`lattiflow.shape.objective`, {py:func}`lattiflow.shape.adjoint`.
- Related: [sensitivities and a pipe bend](adjoint_bend.md), the adjoint
  with respect to a field of solid.
- Source: [examples/adjoint_shape.py](../../examples/adjoint_shape.py)
