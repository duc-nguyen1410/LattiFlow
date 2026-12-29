# Oscillating cylinder

A cylinder moves back and forth in fluid at rest with a given velocity. The
script records the force of the fluid on it, splits the force into an added
mass and a friction part, and prints the two coefficients next to Stokes'
exact solution for a short path.

![Vorticity around a cylinder that moves back and forth in fluid at rest](../oscillating_cylinder.gif)

*Vorticity and the cylinder during the last period of a run with the long
path KC = 5 and 48 cells per diameter, saved with `--gif` (the third command
under [Run it](#run-it)). Here Stokes' solution no longer holds: the cylinder
moves through the vortices it has shed.*

## Problem formulation

A cylinder of diameter $D$ moves along $x$ in fluid at rest with the velocity

$$
V(t) = U \sin(2 \pi f t) .
$$

The inputs are two numbers:

$$
KC = \frac{U}{f D}, \qquad \beta = \frac{f D^2}{\nu}, \qquad Re = \frac{U D}{\nu} = KC\, \beta .
$$

$KC$ is the Keulegan–Carpenter number: the path of the cylinder from end to
end is $KC / \pi$ diameters long. $\beta$ is the frequency number. With
lengths in $D$, velocities in $U$ and times in $D / U$ the fluid obeys

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0,
$$

with $\mathbf u = (V, 0)$ on the surface of the cylinder. So the script gives
$1 / Re$ to `lf.Simulation` as the viscosity. The force of the
fluid on the cylinder along $x$, per unit length, is written as a part against
the acceleration of the cylinder (the fluid that must be moved along: the
added mass) and a part against its velocity (friction):

$$
F = -\rho\, \frac{\pi D^2}{4} \left( C_a \frac{\mathrm d V}{\mathrm d t} + C_v\, 2 \pi f\, V \right) .
$$

The script finds $C_a$ and $C_v$ by a least-squares fit of this form to the
force of the last two periods.

| | |
|---|---|
| Domain | a closed box 10 $D$ × 10 $D$; the path of the cylinder is centred in it |
| Grid | 24 cells across the diameter (`--cells`): 240 × 240 cells, lattice D2Q9 |
| All four faces | walls at rest |
| Cylinder | a circle as an immersed boundary (`method="ibm"`): points on its surface push the fluid to the velocity of the surface, and the body crosses the cells freely |
| Initial state | fluid at rest; the cylinder starts at the left end of its path with the velocity zero |
| Keulegan–Carpenter number | $KC = 0.5$ (`--kc`): a path of 0.16 $D$ from end to end |
| Frequency number | $\beta = 20$ (`--beta`) |
| Reynolds number | $Re = KC\, \beta = 10$ |
| Largest speed of the cylinder | $U$ = 0.005 cells per time step: 0.01 $KC$, at most 0.05 |
| Period | $1 / f$ = 2400 time steps |
| Viscosity | $1 / Re$ = 0.1 in units of $U D$ (relaxation time 0.536) |
| Length of the run | 4 periods (`--time`): 9600 time steps |

The velocity of the cylinder is a function of time in
`add_geometry(velocity=...)`, taken in the middle of every time step. 100 times
per period the script reads the force of the last step with `sim.force`.

## Reference

For a short path, $KC \ll 1$, the equations are linear and have an exact
solution. The docstring of the script gives it as the solution of Stokes of
1851:

$$
C_a - i\, C_v = 1 + \frac{4\, K_1(s)}{s\, K_0(s)}, \qquad
s = \frac{D}{2} \sqrt{\frac{2 \pi i f}{\nu}},
$$

with $K_0$ and $K_1$ the modified Bessel functions. $s$ depends on $\beta$
only: $s^2 = i \pi \beta / 2$. The script evaluates the two Bessel functions
by numerical integration and prints the values, $C_a$ = 1.506 and $C_v$ =
0.566 for $\beta = 20$. The solution is for a cylinder in fluid without
walls; the box of the example is 10 $D$ wide.

With a longer path vortices form at the cylinder and the force differs from
this solution. For $KC = 5$ the repository holds no reference for this
script.

## Result

| Case | Cells per diameter | $C_a$ | $C_v$ | From Stokes, 1.506 and 0.566 | Number from |
|---|---|---|---|---|---|
| Default: $KC = 0.5$, $\beta = 20$, 4 periods | 24 | 1.584 | 0.569 | +5.2 % and +0.5 % | own runs on the CPU and on the GPU: the same numbers |
| The same with `--cells 48` | 48 | 1.547 | 0.588 | +2.7 % and +3.9 % | own run on the GPU |
| Short run of the test (`--cells 12 --time 3`) | 12 | 1.752 | 0.528 | +16 % and −6.7 % | own run; the same numbers are comments in `python/tests/test_examples.py`, `test_oscillating_cylinder` |

The differences are computed here from the columns. The docstring names the
cause of the difference in $C_a$: the surface of an immersed body is about
two cells thick, so the difference falls with the cell size: 16 %, 5.2 % and
2.7 % with 12, 24 and 48 cells. The friction coefficient does not approach the exact value in
the same way over these three grids.

![Force on the cylinder in time against Stokes' solution, and the vorticity at the end, for the short path](../oscillating_cylinder_stokes.png)

*The picture that the script saves, for the short path $KC = 0.5$. Left: the
force of the fluid in time (blue) and the force of Stokes' solution in its
periodic state (dashed), with the velocity of the cylinder (grey). The force
is in units of $\rho\, (\pi D^2 / 4)\, 2 \pi f\, U$. The first period holds
the start from rest. Right: the vorticity at the end of the run.*

![The same picture for the long path](../oscillating_cylinder.png)

*The same for the long path $KC = 5$, $Re = 100$: the force no longer follows
Stokes' solution, and vortices lie next to the cylinder.*

## Run time

Times measured for this case, with the source of each.

| Run | Hardware | Wall time | Number from |
|---|---|---|---|
| Default | not stated | 20 s | card of the [examples page](index.md), `examples/README.md` |
| Default | CPU of the workstation, while other jobs ran | 734 s | own run |
| Default | the workstation GPU, while other jobs ran | 404 s | own run |

The two logs are from a machine that was busy, and they are far above the
time on the card. The script calls Python after every time step, to read the
force and to set the velocity.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/oscillating_cylinder.py
```

The finer run for the force, and the long path with the animation shown above
(40 frames of the last period):

```bash
python examples/oscillating_cylinder.py --cells 48 --device gpu
python examples/oscillating_cylinder.py --kc 5 --cells 48 --device gpu --gif oscillating_cylinder.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--kc` | `0.5` | Keulegan–Carpenter number $U / (f D)$ |
| `--beta` | `20` | frequency number $f D^2 / \nu$ |
| `--cells` | `24` | cells across the diameter |
| `--time` | `4` | length of the run in periods |
| `--gif PATH` | off | also save an animation of the vorticity |

The script prints the set-up that `Simulation` chose, the numbers of the
case, progress lines and the result line. This is the output of the default
command without the progress lines, from a run on the CPU:

```text
lattiflow.Simulation(x=(-4.95833, 4.95833), y=(-4.95833, 4.95833) m, cells=(238, 238), Units(dx=0.0416667 m, dt=0.000208333 s, rho0=1 kg/m^3, tau=0.536, lattice velocity=0.005 (Mach 0.00866), Re=10), device='cpu')
KC = 0.5, beta = 20, Re = 10: 2400 steps per period
added mass C_a = 1.584 (Stokes 1.506), friction C_v = 0.569 (Stokes 0.566)
saved build/oscillating_cylinder.png
```

It writes `build/oscillating_cylinder.png`, and with `--gif` also the
animation.

## References

The script names Stokes' solution of 1851 without a full citation, and the
repository holds none; the formula above is as written in the docstring of
`examples/oscillating_cylinder.py`.

## See also

- Guides: [bodies](../user-guide/bodies.md), section "Moving bodies: immersed
  boundary method", for `add_geometry` with `method="ibm"` and a given
  motion; the
  [guide to immersed bodies on refined grids](../refined-ibm-guide.md),
  section 5.3, for an oscillating cylinder at $KC = 5$ on a refined grid.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`force <lattiflow.units.Simulation.force>`,
  {py:func}`lattiflow.circle`, {py:class}`lattiflow.runner.Runner`,
  {py:meth}`add_callback <lattiflow.runner.Runner.add_callback>`.
- Related: [vortex-induced vibration](viv_cylinder.md), a cylinder on a
  spring that the fluid moves;
  [immersed cylinder on a refined grid](cylinder_refined_ibm.md).
- Source: [examples/oscillating_cylinder.py](../../examples/oscillating_cylinder.py)
