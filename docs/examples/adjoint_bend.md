# Sensitivities and a pipe bend

A square box has an inlet on its left wall and an outlet on its bottom wall.
Part of the box may be filled with solid. The script first computes, with
one adjoint solve, how the dissipated power changes when solid is added in
any cell, and checks one cell against a finite difference. It then finds the
layout with 25 % fluid that dissipates least: a pipe from the inlet to the
outlet.

![The layout of the pipe bend after each iteration of the optimization, next to the dissipation against the iteration](../adjoint_bend.gif)

*The layout (white: fluid, black: solid) after each of the 40 iterations of
the default case, next to the dissipation, saved with `--gif` (the second
command under [Run it](#run-it)). The dissipation jumps at iteration 30,
where the script changes a parameter of the optimization: see below.*

```{note}
Topology optimization is an experimental feature: see the
[feature status](../feature-status.md). The script prints that notice once.
The steady adjoint that it uses is a stable feature.
```

## Problem formulation

The solid is described by a field $\alpha(\mathbf x) \ge 0$ that brakes the
flow: $\alpha = 0$ in open fluid and $\alpha$ large in solid. With the side
$L$ of the box as the unit of length and the largest speed $U$ at the inlet
as the unit of velocity, the steady flow obeys

$$
\mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u - \alpha\, \mathbf u,
  \qquad \nabla \cdot \mathbf u = 0, \qquad Re = \frac{U L}{\nu} .
$$

The term $-\alpha\, \mathbf u$ is the Brinkman term. The quantity to make
small is the dissipated power,

$$
\phi = \frac12 \int \bigl( 2 \mu\, \mathsf S : \mathsf S + \alpha\, \mathbf u \cdot \mathbf u \bigr)\, dV ,
$$

with $\mathsf S$ the strain rate and $\mu$ the dynamic viscosity: the
dissipation by viscosity plus that of the drag in the solid. The script
prints $\phi$ in the units of Borrvall & Petersson (2003), $\mu U^2$.

The script has two parts.

1. **Sensitivity.** With $\alpha = 0.05\, \alpha_{\max}$ in every cell of
   the box, one steady adjoint solve gives $d\phi / d\alpha$ in every cell
   at once. The script compares the value in the cell at the centre of the
   box with a central finite difference, which takes two more flow
   solutions for this one cell.
2. **Optimization.** Each cell has a design variable between 0 (solid) and
   1 (fluid), from which $\alpha$ between $\alpha_{\max}$ and
   $\alpha_{\min}$ follows by the interpolation of Borrvall & Petersson
   with its parameter $q$. `lattiflow.optimize.topology_optimize` changes
   the design variables with the method of moving asymptotes so that $\phi$
   falls while the mean of the design variable, the fluid fraction, stays
   at 0.25. A density filter of radius 1.5 cells smooths the design. The
   parameter $q$ is 0.01 up to iteration 30 and 0.1 after. The same layout
   is then rated with the new $q$, so $\phi$ jumps at that iteration and
   falls again after.

| | |
|---|---|
| Domain | a square box of side $L = 1$ |
| Grid | 32 cells per side (`--cells`): 32 × 32 cells, lattice D2Q9, collision TRT |
| Walls | walls at rest on the four sides, but for the inlet and the outlet |
| Inlet | on the left wall from $y = 0.7$ on, a fifth of the side wide (6 of 32 cells): velocity along $x$ with a parabolic profile, largest speed $U$ |
| Outlet | on the bottom wall from $x = 0.7$ on, of the same width: velocity out of the box with the same parabolic profile |
| Initial state | fluid at rest |
| Reynolds number | $Re = 0.012 \times$ the number of cells per side: 0.384 for 32 cells, 0.576 for 48. This keeps the relaxation time at 1 for every `--cells` |
| Viscosity | $\nu = U L / Re$ |
| Largest and smallest $\alpha$ | $\alpha_{\max} = 2.5 \times 10^4\, \nu / L^2$ and $\alpha_{\min} = 10^{-8}\, \alpha_{\max}$ |
| Fluid fraction | 0.25 |
| `ref_length`, `ref_velocity` | 1, 1: the side $L$ and the speed $U$ |
| Time step | $U$ is 0.002 cells per time step (`lattice_velocity`) |
| Length of the run | each flow runs until it is steady; 40 iterations of the optimization (`--iterations`) |

The comment in the script says that the places of the inlet and the outlet
are those of the bend of Borrvall & Petersson as its author remembered them;
they were not checked in the paper.

`lf.Simulation` builds the box and its walls. The adjoint is not wrapped by
`Simulation` yet, so the rest is done on `sim.solver` in lattice units
(cells and time steps). The inlet and the outlet are a part of a face each,
and the adjoint takes no inlet profile, so every cell of them becomes a
boundary of `sim.solver` with its own velocity:

```{literalinclude} ../../examples/adjoint_bend.py
:language: python
:pyobject: bend
```

The objective and the two bounds of $\alpha$, per time step:

```{literalinclude} ../../examples/adjoint_bend.py
:language: python
:start-at: J = adj.dissipation
:end-before: "# ---- 1. sensitivity"
```

The sensitivity and its check, and the call of the optimization:

```{literalinclude} ../../examples/adjoint_bend.py
:language: python
:start-at: alpha = np.where(design
:end-before: grad = r["gradient"]
```

```{literalinclude} ../../examples/adjoint_bend.py
:language: python
:start-at: res = opt.topology_optimize
:end-before: print(f"optimized
```

## Reference

For the sensitivity the reference is the finite difference that the script
computes itself.

For the optimized bend the repository holds no published value of $\phi$,
and the script does not compare its layout with one. The benchmark of the
repository for `topology_optimize` is another case of the same paper, the
double pipe, in [docs/adjoint/double_pipe.py](../adjoint/double_pipe.py):
the [adjoint guide](../adjoint-guide.md), section 12, gives $\phi$ = 22.27
and 24.15 for the two lengths of that box against 22.0956 and 23.5732 of
Alexandersen (2023), a finite-element code, with the same layouts.

## Result

| Case | Cells per side | LattiFlow | Reference | Difference | Number from |
|---|---|---|---|---|---|
| Default, part 1: $d\phi / d\alpha$ in the cell (16, 16), per time step | 32 | 7.38805181 × 10⁻² by the adjoint | 7.38803734 × 10⁻² by the finite difference | 2.0 × 10⁻⁶ | a run of the default command on a CPU made for this page |
| Default, part 1: $\phi$ with $\alpha = 0.05\, \alpha_{\max}$ everywhere | 32 | 27.49138 | | | the same run |
| Default, part 2: $\phi$ at the iterations 0, 10, 20, 30 and of the result | 32 | 17.2074, 6.0296, 5.9950, 12.3936 and 9.4732 | none in the repository | | the same run |
| Default, part 2: fluid fraction of the result | 32 | 0.250 | 0.25, the constraint | | the same run |
| `--cells 48 --iterations 80`, part 1: $d\phi / d\alpha$ in the cell (24, 24) | 48 | 7.33539648 × 10⁻² by the adjoint | 7.33531307 × 10⁻² by the finite difference | 1.1 × 10⁻⁶ | a run of 2026-12-15 on a GPU, with the script before it used `Simulation` |
| The same run, part 2: $\phi$ and fluid fraction of the result | 48 | 9.3249 and 0.250, after 62 iterations | none in the repository | | the same run |
| Short run of the test (`--cells 16 --iterations 5`): $d\phi / d\alpha$, and the fluid fraction | 16 | 7.88813 × 10⁻² by the adjoint; 0.247 | 7.88812 × 10⁻² by the finite difference; 0.25 | | comments in `python/tests/test_examples.py`, `test_adjoint_bend` |

The differences of the adjoint from the finite difference are computed here
from the two columns. The last digits of the finite difference depend on the
build: two other runs of the default case printed 7.38801804 × 10⁻² and
7.38801796 × 10⁻², which is 4.6 × 10⁻⁶ from the adjoint. The adjoint value
was the same in all three.

In the default case $\phi$ falls from 17.21 to 6.00 in the first 20
iterations with $q = 0.01$. With $q = 0.1$ from iteration 30 on, the same
layout has a larger $\phi$, 12.39, which then falls to 9.47. The two parts
of the curve are therefore not on one scale. With 48 cells the optimizer
stopped by itself after 62 of the 80 iterations, at $\phi$ = 9.3249.

When the script was changed to build its case with `Simulation`, the old
and the new script printed the same numbers for the default case, and the
picture and the animation were the same.

![Sensitivity of the dissipation to the Brinkman field, and the optimized layout of the bend](../adjoint_bend.png)

*The picture that the default command saves. Left: $d\phi / d\alpha$ of part
1 in every cell: it is largest at the inlet and at the outlet. Right: the optimized layout with $\phi$ = 9.473, a pipe that
runs almost straight from the inlet to the outlet.*

![Speed and streamlines of the steady flow through the optimized bend](../adjoint_bend_flow.png)

*The steady flow through the optimized layout of the default case (32 × 32
cells, 40 iterations, $\phi$ = 9.473): the speed in units of the largest
inlet speed $U$, on a fixed range of 0 to 1, with streamlines. Black: the
edge of the pipe, where the layout is half fluid. The fluid enters on the
left and leaves at the bottom; the solid is almost at rest. Saved by
`python examples/adjoint_bend.py --snapshot adjoint_bend_flow.png` on a CPU.*

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Wall time | Number from |
|---|---|---|---|---|
| LattiFlow, `python examples/adjoint_bend.py` | 8 CPU threads | 32 × 32, 40 iterations | about 20 s | docstring of `examples/adjoint_bend.py`, card of the [examples page](index.md) |
| The same command | 8 CPU threads of a workstation that ran other jobs | the same | 70 s | the run made for this page |
| LattiFlow, `--device gpu --gif adjoint_bend.gif`, the script before it used `Simulation` | the workstation GPU | the same | 21 s | the run of 2026-12-15 for the animation |
| LattiFlow, `--cells 48 --iterations 80 --device gpu`, the script before it used `Simulation` | the workstation GPU | 48 × 48, 62 iterations | 19 s | a run of 2026-12-15 |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/adjoint_bend.py
```

The command that made the animation (one frame per iteration), and the finer
and longer case that the docstring names:

```bash
python examples/adjoint_bend.py --device gpu --gif adjoint_bend.gif
python examples/adjoint_bend.py --cells 48 --iterations 80 --device gpu
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` (or `--n`) | `32` | cells per side of the box |
| `--iterations` | `40` | iterations of the optimization |
| `--gif PATH` | off | also save an animation of the optimization |
| `--snapshot PATH` | off | also save a picture of the flow through the optimized layout |

The script prints $\phi$ of part 1 with the number of steps of the adjoint
solve, the two values of the sensitivity, $\phi$ at every tenth iteration of
the optimization, and one result line. This is the output of the default
command in the run on a CPU made for this page, without the notice about the
experimental feature:

```text
phi = 27.49138; adjoint converged in 1200 steps (mass mode projected: True)
dphi/dalpha at (16, 16): adjoint 7.38805181e-02, finite difference 7.38803734e-02
  it   0  phi 17.2074
  it  10  phi 6.0296
  it  20  phi 5.9950
  it  30  phi 12.3936
optimized: phi = 9.4732, fluid fraction 0.250, 40 iterations
saved adjoint_bend.png
```

It writes `adjoint_bend.png` in the current folder, and with `--gif` also
the animation.

## References

The entries are as listed in the [adjoint guide](../adjoint-guide.md),
section 16, with its notes on what was checked.

Alexandersen, J. (2023). A detailed introduction to density-based topology
optimisation of fluid flow problems with implementation in MATLAB.
*Structural and Multidisciplinary Optimization* (online 2022).
[doi:10.1007/s00158-022-03420-9](https://doi.org/10.1007/s00158-022-03420-9)

Borrvall, T. & Petersson, J. (2003). Topology optimization of fluids in
Stokes flow. *International Journal for Numerical Methods in Fluids* **41**,
77–107. [doi:10.1002/fld.426](https://doi.org/10.1002/fld.426) (volume and
pages from memory, as the guide notes).

## See also

- Guides: [adjoint optimization](../workflows/adjoint-usage.md); the
  [adjoint guide](../adjoint-guide.md), sections 8 and 9 for steady problems
  and topology optimization, section 12 for the calls and the double pipe;
  the [algorithm page of the adjoint](../algorithms/adjoint.md).
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`lattiflow.Solver.set_brinkman`,
  {py:meth}`lattiflow.Solver.adjoint`, {py:meth}`lattiflow.Solver.objective`,
  {py:func}`lattiflow.adjoint.dissipation`,
  {py:func}`lattiflow.optimize.topology_optimize`.
- Related: [shape of least drag](adjoint_shape.md), the adjoint with respect
  to the outline of a body.
- Source: [examples/adjoint_bend.py](../../examples/adjoint_bend.py)
