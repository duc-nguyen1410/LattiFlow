# Lid-driven cavity

A square box of fluid is driven by its sliding lid at Re = 100. The run goes on
until the flow is steady, and the velocity on the vertical centre line is
compared with the table of Ghia, Ghia & Shin (1982).

![Speed and streamlines in a lid-driven cavity at Re = 100, and the centre-line velocity against Ghia, Ghia and Shin](../cavity.png)

*The picture that the script saves. Left: speed and streamlines. Right: the
horizontal velocity on the vertical centre line (line) and the values of the
table (circles).*

## Problem formulation

A square box of side $L$ is filled with fluid. Three walls are at rest. The
lid, which is the top wall, slides to the right at the speed $U$. The one input
is the Reynolds number $Re = U L / \nu$. With lengths in $L$, velocities in $U$
and times in $L / U$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0 .
$$

So the script gives $1 / Re$ to `lf.Simulation` as the viscosity.

| | |
|---|---|
| Domain | the square $0 \le x \le 1$, $0 \le y \le 1$ |
| Grid | 64 × 64 cells (`--cells`), lattice D2Q9 |
| Face `y+`, the lid | wall that moves: $\mathbf u = (1, 0)$ |
| Faces `x-`, `x+`, `y-` | walls at rest: $\mathbf u = 0$ |
| Initial state | fluid at rest (the script sets none) |
| Reynolds number | $Re = U L / \nu = 100$ (`--reynolds`) |
| Viscosity | $\nu = 1 / Re = 0.01$, the coefficient in front of $\nabla^2 \mathbf u$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the side $L$, the lid speed $U$ and the density |
| End of the run | when $u$ on the centre line changes by less than $10^{-6}\,U$ in one time unit $L / U$, or after 40 $L / U$ (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/cavity.py
:language: python
:start-at: Re = args.reynolds
:end-before: print(sim)
```

The run manager stops the run when the flow is steady:

```{literalinclude} ../../examples/cavity.py
:language: python
:start-at: "def steady(run)"
:end-before: change = np.abs
```

## Reference

The reference is the table of Ghia, Ghia & Shin (1982), listed under
[References](#references): the horizontal velocity $u / U$ on the vertical
centre line $x = L / 2$ at 17 heights, for Re = 100, 400 and 1000.

The repository holds this table in
[examples/cavity.cpp](../../examples/cavity.cpp), the C++ version of this
example, which names it Table I of the paper. `cavity.py` reads the values from
that file. They were not compared with the paper again for this page.

## Result

The script interpolates its velocity linearly to the 17 heights of the table
and prints the largest difference.

| Grid | Lattiflow | Reference | Largest difference | Number from |
|---|---|---|---|---|
| 64 × 64, the default | $u / U$ at the 17 heights | table for Re = 100 | 0.0054 $U$ | docstring of `examples/cavity.py`, card of the [examples page](index.md) |
| 32 × 32 (`--cells 32`) | the same | the same | 0.0098 $U$ | comment in `python/tests/test_examples.py`, `test_cavity` |
| 128 × 128, C++ program `lattiflow_cavity` | the same | the same | 0.5 % of $U$ | [validation list](../resources/validation.md) |

The right panel of the picture at the top shows the profile of the default run
on the values of the table. The test `test_cavity` runs the 32 × 32 case and
passes if the difference is below 0.03 $U$.

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| Lattiflow, `python examples/cavity.py` | 8 CPU threads of a workstation that ran other jobs | 64 × 64 | until steady | about 5 s | docstring of `examples/cavity.py`, card of the [examples page](index.md) |

### Against Oceananigans on the same hardware

Both codes ran this case in one job on one node: an NVIDIA A30 GPU and 8 threads of an AMD EPYC 9534
processor. Each run ends when the velocity on the vertical centre line changes by less than 10⁻⁶ in one
time unit, which both codes reach at t = 23. The time is that of the time loop alone, in double precision,
without the start of the program and without compilation.

| Grid | Lattiflow 0.3.1, GPU | Oceananigans 0.117.2, GPU | Lattiflow, 8 CPU threads | Oceananigans, 8 CPU threads |
|---|---|---|---|---|
| 64 × 64 | 0.34 s | 4.49 s | 3.87 s | 8.88 s |
| 128 × 128 | 0.74 s | 18.62 s | 25.88 s | 54.51 s |
| 256 × 256 | 2.25 s | 92.27 s | not run | not run |

The largest deviation from the reference profile is 0.0054, 0.0052 and 0.0050 for Lattiflow and 0.0038,
0.0049 and 0.0050 for Oceananigans on the three grids. Oceananigans is a finite-volume code with an
FFT pressure solver, used here with its defaults (second-order centred advection, third-order
Runge-Kutta) and a time step limited by the viscous term. These grids are small for a GPU: the times
of the smallest grid say little about either code at the sizes it is made for.

Numbers from `docs/examples/reference/cavity_timing.csv`, written by
`cavity_timing_lattiflow.py` and `cavity_timing_oceananigans.jl` in the same folder.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/cavity.py
```

The docstring names no longer or finer run of this script. The C++ program of
the same case is built with the library
([installation](../getting-started/installation.md)); the validation list has
its result with 128 × 128 cells:

```bash
./build/release/lattiflow_cavity --re 100 --n 128 --device gpu
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--reynolds` | `100` | Reynolds number: 100, 400 or 1000, the three of the table |
| `--cells` | `64` | cells along a side of the cavity |
| `--time` | `40` | longest run in $L / U$ |

The script prints the set-up that `Simulation` chose, a progress line about
every two seconds, the time at which it stopped, the table next to its own
values, and the largest difference. This is the output of the default command
in a run on a CPU made for this page, without the progress lines and with most
rows of the table left out:

```text
lattiflow.Simulation(x=(0, 1), y=(0, 1) m, cells=(64, 64), Units(dx=0.015625 m, dt=0.00078125 s, rho0=1 kg/m^3, tau=0.596, lattice velocity=0.05 (Mach 0.0866), Re=100), device='cpu')
stopped at t = 23.0 L / U (steady): the centre-line velocity changed by 9.2e-07 U in the last time unit
     y      Ghia  Lattiflow
0.0000   0.00000    0.00000
0.0547  -0.03717   -0.03633
...
0.4531  -0.21090   -0.20768
...
0.9531   0.68717    0.69256
...
1.0000   1.00000    1.00000
largest deviation from Ghia, Ghia & Shin (1982) at Re = 100: max |u - u_Ghia| / U = 0.0054
saved cavity.png
```

It writes one file, `cavity.png`, in the current folder.

## References

Ghia, U., Ghia, K. N. & Shin, C. T. (1982). High-Re solutions for incompressible
flow using the Navier-Stokes equations and a multigrid method. *Journal of
Computational Physics* **48**(3), 387–411.
[doi:10.1016/0021-9991(82)90058-4](<https://doi.org/10.1016/0021-9991(82)90058-4>)

## See also

- Guides: [physical units](../units-guide.md) for `Simulation`,
  [equations and their terms](../user-guide/equations.md) for the boundary
  conditions, [running a simulation](../user-guide/running.md) for the run
  manager and its callbacks,
  [open outlets and moving walls](../boundaries/outflow-guide.md).
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:class}`lattiflow.runner.Runner`,
  {py:func}`lattiflow.viz.plot_speed`,
  {py:func}`lattiflow.viz.plot_streamlines`.
- Related: the notebook
  [N02, lid-driven cavity](../../notebooks/N02_lid_driven_cavity.ipynb) with the
  same comparison on two grids; the C++ program
  [examples/cavity.cpp](../../examples/cavity.cpp); the other cases of the
  [validation list](../resources/validation.md).
- Source: [examples/cavity.py](../../examples/cavity.py)
