# 3D body from an STL file

A body given as a list of triangles, the STL format of CAD programs, stands in
a stream at Re = 100. The script computes the drag in two ways that do not
share a formula, from the force on the surface and from the momentum that the
stream has lost, and prints both.

![Velocity around an ellipsoid at Re = 100, its triangles, and its drag coefficient in time](../stl_body.png)

*The picture that the script saves, here from the finer run with 20 cells
across the body (the second command under [Run it](#run-it)). Top: the
velocity $u / U$ in the plane $z = 0$ with streamlines. Bottom left: the
triangles of the STL file. Bottom right: the drag coefficient in time from the
force on the surface, and the value of the momentum balance at the end
(dashed).*

## Problem formulation

A body of thickness $D$ stands in a stream of speed $U$. The one input is the
Reynolds number $Re = U D / \nu$. With lengths in $D$, velocities in $U$ and
times in $D / U$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u
    - \sigma(x)\, (\mathbf u - \mathbf e_x), \qquad \nabla \cdot \mathbf u = 0 .
$$

The last term is a sponge layer in front of the outlet. It brings the fluid
back to the speed of the stream and damps the sound of the sudden start. Its
rate $\sigma$ is zero outside the layer.

| | |
|---|---|
| Domain | $-3 \le x \le 7$, $-2 \le y \le 2$, $-2 \le z \le 2$: 10 $D$ long, 4 $D$ wide and high, the centre of the body at the origin |
| Grid | 10 cells across the thickness $D$ (`--cells`): 100 × 40 × 40 cells, lattice D3Q19 |
| Face `x-`, the inlet | given velocity: $\mathbf u = (1, 0, 0)$ |
| Face `x+`, the outlet | given pressure: $p = 0$ (kind `"pressure_extrapolated"`) |
| Faces `y-`, `y+`, `z-`, `z+` | periodic: the body is one of many equal bodies side by side, 4 $D$ apart |
| Sponge layer | the last 3 $D$ in front of the outlet, $4 \le x \le 7$: $\sigma$ rises from zero to 20 $U / D$ at the outlet |
| Body | an ellipsoid 40 mm long and 20 mm thick, written by the script as `build/body.stl` in millimetres (5120 triangles). The file is scaled so that its height along $z$ is $D$, and its centre is moved to the origin. The wall is where the triangles are, not a staircase of cells |
| Initial state | $\mathbf u = (1, 0, 0)$ everywhere |
| Reynolds number | $Re = U D / \nu = 100$ (`--reynolds`) |
| Viscosity | $\nu = 1 / Re = 0.01$, the coefficient in front of $\nabla^2 \mathbf u$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the thickness $D$, the speed of the stream $U$ and the density |
| Length of the run | 15 $D / U$ (`--time`) |

The script writes the STL file and reads it back. With `--stl FILE` it reads
your file instead and scales it in the same way:

```{literalinclude} ../../examples/stl_body.py
:language: python
:start-at: "if args.stl is None:"
:end-before: nu = 1.0 / args.reynolds
```

The calls that set the flow up, and the area $A$ of the body seen from the
front, which the drag coefficient $C_D = 2 F / (\rho U^2 A)$ needs:

```{literalinclude} ../../examples/stl_body.py
:language: python
:start-at: nu = 1.0 / args.reynolds
:end-before: history = []
```

The drag is computed in two ways:

1. From the fluid that hits the surface: `sim.force(body)`, read every 0.1
   $D / U$ during the run.
2. From the momentum that the stream has lost between the plane $x = -2$ in
   front of the body and the plane $x = 3$ behind it. On each plane the script
   integrates $p + \rho u^2 - 2 \nu\, \partial u / \partial x$. The sides are
   periodic, so nothing leaves through them, and both planes lie outside the
   sponge layer.

```{literalinclude} ../../examples/stl_body.py
:language: python
:start-at: history = []
:end-before: print(f"drag coefficient
```

## Reference

There is no outside reference for this body: the repository holds no
published drag coefficient of an ellipsoid in such a row at Re = 100. The
check is a balance. Once the flow is steady, the force on the surface must
equal the momentum that the stream has lost, and the two are computed from
different data: the first from the cells next to the surface, the second from
the fields on two planes away from the body.

The balance shows that the force on the body and the flow around it belong
together. It does not show that the drag coefficient is that of the true
flow: an error of the grid that changes both in the same way stays hidden.
The runs below differ by 7 % between 8 and 20 cells across the body; they
also differ in length.

## Result

| Run | Grid | $C_D$ from the surface | $C_D$ from the momentum balance | Difference | Number from |
|---|---|---|---|---|---|
| Default | 100 × 40 × 40 | 1.341 | 1.350 | +0.7 % | [examples/README.md](../../examples/README.md); a run of the default command made for this page printed 1.3409 and 1.3502 |
| `--cells 20 --time 20`, the picture at the top | 200 × 80 × 80 | 1.304 | 1.306 | +0.2 % | card of the [examples page](index.md) |
| Short run of the test (`--cells 8 --time 12`) | 80 × 32 × 32 | 1.3961 | 1.3913 | −0.3 % | comments in `python/tests/test_examples.py`, `test_stl_body` |

The differences are computed here from the two columns; the script prints
them too (+0.69 % in the run for this page). The grids of the last two rows
follow from the domain and the number of cells across the body.

At the end of the default run the flow is not quite steady: the drag from the
surface still fell by 0.92 % over the last 2 $D / U$ (the run for this page).
The run with 20 cells across the body, and the picture at the top, date from
before the outlet of the script was changed from the kind `"pressure"` to
`"pressure_extrapolated"`. That run was not repeated for this page. The
default run gives the same numbers with either outlet, to the digits of the
table: those of `examples/README.md` are from before the change, those of the
run for this page from after it.

The test `test_stl_body` passes if the drag from the surface lies between 1.1
and 1.7 and the two values differ by less than 3 %.

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| Lattiflow, `python examples/stl_body.py` | 8 CPU threads of a workstation that ran other jobs | 100 × 40 × 40 | 15 $D / U$ | 75 s | card of the [examples page](index.md), [examples/README.md](../../examples/README.md) |
| Lattiflow, `--cells 20 --time 20 --device gpu` | a GPU (not named) | 200 × 80 × 80, 1.3 million cells | 20 $D / U$ | 1 min | card of the [examples page](index.md); the number of cells is in [examples/README.md](../../examples/README.md) |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/stl_body.py
```

The finer run that the docstring names, for a GPU, which made the picture at
the top; and the same with a file of your own:

```bash
python examples/stl_body.py --cells 20 --time 20 --device gpu
python examples/stl_body.py --stl FILE
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--stl FILE` | the ellipsoid | your own body instead of the ellipsoid |
| `--reynolds` | `100` | Reynolds number $U D / \nu$ |
| `--cells` | `10` | cells across the thickness $D$ |
| `--time` | `15` | length of the run in $D / U$ |

The script prints the STL file with its number of triangles and its size, the
set-up that `Simulation` chose, a progress line about every two seconds, and
the result line: both drag coefficients, their difference, and how much the
first one still changed over the last 2 $D / U$. This is the output of the
default command in a run on a CPU made for this page, without the progress
lines:

```text
build/body.stl: 5120 triangles, 40 x 20 x 20 in the file
lattiflow.Simulation(x=(-3, 7), y=(-2, 2), z=(-2, 2) m, cells=(100, 40, 40), Units(dx=0.1 m, dt=0.005 s, rho0=1 kg/m^3, tau=0.515, lattice velocity=0.05 (Mach 0.0866), Re=100), device='cpu')
drag coefficient 1.3409 from the surface, 1.3502 from the momentum balance (difference +0.69 %), change over the last 2 D/U -0.92 %
saved build/stl_body.png
```

It writes `build/body.stl` (without `--stl`) and `build/stl_body.png`, in the
folder `build` below the current folder.

## References

This page names no paper: the check is the momentum balance above.

## See also

- Guides: [bodies](../user-guide/bodies.md) for `add_geometry`, STL files and
  the wall at its exact position;
  [shapes on the grid](../geometry-guide.md), section 5, for bodies from STL
  files in lattice units;
  [sources and sponge layers](../source-sponge-guide.md) for the sponge layer;
  [physical units](../units-guide.md) for `Simulation`.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`sponge_ramp <lattiflow.units.Simulation.sponge_ramp>`,
  {py:meth}`set_sponge <lattiflow.units.Simulation.set_sponge>`,
  {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`force <lattiflow.units.Simulation.force>`,
  {py:func}`lattiflow.sphere`, {py:class}`lattiflow.Mesh`,
  {py:func}`lattiflow.save_stl`, {py:func}`lattiflow.load_stl`,
  {py:class}`lattiflow.runner.Runner`.
- Related: the notebook
  [N06, bodies of any shape](../../notebooks/N06_complex_geometry.ipynb), with
  a sphere from an STL file and a force tested by a balance;
  [flow past a cylinder](cylinder.md), a body in 2D.
- Source: [examples/stl_body.py](../../examples/stl_body.py)
