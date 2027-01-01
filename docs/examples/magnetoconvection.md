# Magnetoconvection

A layer of an electrically conducting fluid is heated from below in a strong
vertical magnetic field. The field acts as a drag on the velocity across it,
delays convection and makes the rolls narrow. The script measures the growth
rate of the rolls, which is compared with the exact one, and the Nusselt
number, which is compared with Bader & Zhu (2023).

![Temperature of narrow convection rolls that grow in a strong vertical magnetic field](../magnetoconvection.gif)

*Temperature over the whole run with 96 cells across the layer, saved with
`--gif` (the second command under [Run it](#run-it)). The still picture that
the script saves is [magnetoconvection.png](../magnetoconvection.png); the
Nusselt number in its title is the value at the end of the run, not the mean.*

## Problem formulation

A layer of height $H$ of a conducting fluid, a liquid metal for example, lies
between a hot bottom and a cold top, which differ in temperature by
$\Delta T$. It is periodic in $x$. A uniform magnetic field $B$ points along
$y$. The three numbers are

$$
Ra = \frac{g \beta\, \Delta T\, H^3}{\nu \kappa}, \qquad
Q = \frac{\sigma B^2 H^2}{\rho \nu}, \qquad
Pr = \frac{\nu}{\kappa},
$$

the Rayleigh number, the Chandrasekhar number, which is the strength of the
field, and the Prandtl number; $\sigma$ is the electrical conductivity. When
the flow does not change the imposed field (the quasi-static limit), the
magnetic force in two dimensions is a drag on the velocity across the field.
In free-fall units, lengths in $H$, velocities in
$U = \sqrt{g \beta\, \Delta T\, H}$, times in $H / U$ and temperatures in
$\Delta T$, the equations are

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \sqrt{\frac{Pr}{Ra}}\, \bigl(\nabla^2 \mathbf u - Q\, u_x\, \mathbf e_x\bigr)
     + T'\, \mathbf e_y, \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T'}{\partial t} + \mathbf u \cdot \nabla T'
  &= \frac{1}{\sqrt{Ra\, Pr}}\, \nabla^2 T' + u_y .
\end{aligned}
$$

$T'$ is the departure from the temperature without flow: $T = 1 - y + T'$.
The term $u_y$ is what the flow does to the profile $1 - y$; the buoyancy of
that profile is balanced by the pressure. The profile is
`background_gradient=(0, -1)` in `add_scalar`, and the drag is one call,
`sim.set_drag((Q * nu, 0))`. Written for $T'$, the run starts without pressure
waves ([source and sponge guide](../source-sponge-guide.md), section 2.5).

| | |
|---|---|
| Domain | $0 \le x \le 3.5$, $0 \le y \le 1$: a layer of length $3.5\,H$ (`--length`) |
| Grid | 64 cells across the height (`--cells`): 224 × 64 cells, lattice D2Q9 for the flow |
| Faces `x-`, `x+` | periodic |
| Face `y-`, the bottom | free slip (no flow through, no friction), $T' = 0$: the hot wall $T = 1$ |
| Face `y+`, the top | free slip, $T' = 0$: the cold wall $T = 0$ |
| Initial state | fluid at rest and 18 pairs of weak rolls (`--rolls`): $T' = 10^{-5} \sin(\pi y) \cos(k x)$ with $k = 2 \pi \cdot 18 / 3.5$ |
| Rayleigh number | $Ra = 1.5 \cdot 10^7$ (`--rayleigh`) |
| Chandrasekhar number | $Q = 10^6$ (`--chandrasekhar`; 0 for no field) |
| Prandtl number | $Pr = 1$ (`--prandtl`) |
| Viscosity | $\nu = \sqrt{Pr / Ra}$, the coefficient in front of $\nabla^2 \mathbf u$ |
| Diffusivity | $\kappa = 1 / \sqrt{Ra\, Pr}$, the coefficient in front of $\nabla^2 T'$ |
| Drag | `set_drag((Q * nu, 0))`: the rate $Q \nu$ on $u_x$, none on $u_y$ |
| Buoyancy | `buoyancy=(0, 1)`: the term $T'\, \mathbf e_y$ |
| Background | `background_gradient=(0, -1)`: the profile $-y$ of $T = 1 - y + T'$ |
| `ref_length`, `ref_velocity`, density | 1, 0.2, 1: the height $H$, the speed that fixes the time step (`--velocity`, in free-fall speeds) and the density |
| Length of the run | 600 free-fall times $H / U$ (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/magnetoconvection.py
:language: python
:start-at: Ra, Q, Pr = args.rayleigh
:end-before: print(sim)
```

```{literalinclude} ../../examples/magnetoconvection.py
:language: python
:start-at: "# Start: weak rolls."
:end-before: "def temperature():"
```

The script reads three numbers 300 times during the run: the root mean square
of $u_y$, the Nusselt number $Nu = 1 + \langle u_y\, T' \rangle / \kappa$ and
the Reynolds number, the root mean square of the velocity over $\nu$. The
averages are over all cells.

```{literalinclude} ../../examples/magnetoconvection.py
:language: python
:pyobject: record
```

The growth rate is the slope of the logarithm of the root mean square of
$u_y$ while the rolls are small. $Nu$ and the Reynolds number are means over
the last quarter of the run, where the rolls settle in a slow oscillation.

```{literalinclude} ../../examples/magnetoconvection.py
:language: python
:start-at: exact = growth_rate(k)
:end-before: "try:"
```

## Reference

**The growth rate** is compared with the exact one of linear theory. On
free-slip walls with $T' = 0$, small rolls
$u_y,\, T' \propto e^{s t} \sin(\pi y) \cos(k x)$ solve the linearised
equations when

$$
(s + a)(s + b) = \frac{k^2}{K^2}, \qquad
a = \nu K^2 + \frac{Q \nu\, \pi^2}{K^2}, \qquad
b = \kappa K^2, \qquad K^2 = \pi^2 + k^2 .
$$

The script holds the larger root as the function `growth_rate`, and the
Rayleigh number of zero growth as the function `onset`:

```{literalinclude} ../../examples/magnetoconvection.py
:language: python
:start-at: "def onset(k):"
:end-before: "critical = onset("
```

The smallest value of `onset` over $k$ is the critical Rayleigh number:
$1.028 \cdot 10^7$ for $Q = 10^6$, and 657.5 without a field (docstring). The
default is 1.46 times the critical value. For the 18 pairs of rolls of the
start, $k = 32.3$ and the exact growth rate is 0.0849 per free-fall time
(card of the [examples page](index.md)). The formulas were evaluated again for
this page and give these numbers.

**The Nusselt number** is compared with Bader & Zhu (2023), listed under
[References](#references): $Nu = 1.78$. The card and `examples/README.md`
quote this value. It was checked for this page in Table 2 of the arXiv
version of the paper (arXiv:2310.08000v1), in the row $Q = 10^6$, aspect ratio
3.5, $Ra = 1.5 \cdot 10^7$: a two-dimensional simulation at $Pr = 1$ with
stress-free plates at fixed temperatures and periodic sides, on a grid of
64 × 512 points, with a Reynolds number of 30.57. The published version was
not opened. The Reynolds number is not in the repository; it is read from that
table.

## Result

| Case | Grid | LattiFlow | Reference | Difference | Number from |
|---|---|---|---|---|---|
| Default: growth rate of the rolls, per free-fall time | 224 × 64 | 0.0720 | 0.0849, exact | −15 % | card of the [examples page](index.md), `examples/README.md` |
| The same with `--cells 96` | 336 × 96 | 0.0798 | 0.0849, exact | −6.0 % | the same |
| Default: mean Nusselt number | 224 × 64 | 1.64 | 1.78, Bader & Zhu (2023) | −7.9 % | the same |
| The same with `--cells 96` | 336 × 96 | 1.71 | 1.78 | −3.9 % | the same |
| The short run of the test ($Ra = 5000$, $Q = 100$, one pair of rolls in a layer of length $2\,H$): growth rate | 48 × 24 | 0.15772 | 0.15786, exact | −0.09 % | comment in `python/tests/test_examples.py`, `test_magnetoconvection` |
| The same run: Nusselt number | 48 × 24; 96 × 48 | 2.0393; 2.0404 | none in the repository | | the same |
| Default: Reynolds number of the flow, mean over the last quarter of the run | 224 × 64 | 30.17 | 30.57, the same row of the table of Bader & Zhu (2023) | −1.3 % | a run on a CPU made for this page; the reference is not in the repository (see [Reference](#reference)) |

The differences are computed here from the two columns. The run for this page
printed the growth rate and the Nusselt number of the card again: 0.07199 and
1.6405 (the output is under [Run it](#run-it)).

The Nusselt number of the default run is a mean over an oscillation: in the
run for this page it moved between 1.53 and 1.80 during the last quarter. So
the mean depends on the length of the run, and the difference to 1.78 is not
only an error of the grid. The definition of the Reynolds number in the paper
was not compared with the one of the script in detail.

Both errors of the default case fall when the grid gets finer: by 2.5 for the
growth rate and by 2.0 for the Nusselt number, for cells 1.5 times smaller. A
scheme of second order would give 2.25. Two things are coarse in the default
run, and the repository has no run that separates them:

- **The rolls are narrow.** One roll is $3.5 / 36 = 0.097\,H$ wide: 6 cells
  with the default grid and 9 with `--cells 96`.
- **The drag is strong for the time step.** The rate $Q \nu$ is 1.01 per time
  step with the default grid and 0.67 with `--cells 96` (computed from the
  set-up for this page). The drag is integrated with the Crank–Nicolson rule,
  which makes a rate $r$ per time step act as $r\, (1 + r^2 / 12)$
  ([source and sponge guide](../source-sponge-guide.md), section 2.4): 8 % and
  4 % too strong here. A larger `--velocity` makes the time step shorter.

In the short run of the test neither is coarse: one roll is 24 cells wide and
the drag rate is 0.015 per time step (both computed from its options), and the
growth rate is within 0.1 % of the exact one.

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/magnetoconvection.py` | 8 CPU threads of a workstation that ran other jobs | 224 × 64 | 600 free-fall times | 65 s | card of the [examples page](index.md), `examples/README.md` |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/magnetoconvection.py
```

The docstring names no finer run. The card has one, with an animation of the
temperature (50 frames):

```bash
python examples/magnetoconvection.py --cells 96 --gif magnetoconvection.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--rayleigh` | `1.5e7` | Rayleigh number |
| `--chandrasekhar` | `1e6` | Chandrasekhar number; 0: no magnetic field |
| `--prandtl` | `1` | Prandtl number |
| `--rolls` | `18` | pairs of rolls at the start |
| `--length` | `3.5` | length of the layer in heights |
| `--cells` | `64` | cells across the layer height |
| `--velocity` | `0.2` | speed that fixes the time step, in free-fall speeds; the drag rate times the time step must stay below 2 |
| `--time` | `600` | length of the run in free-fall times |
| `--gif PATH` | off | also save an animation of the temperature |

The script prints the set-up that `Simulation` chose, the distance from the
onset, a progress line about every two seconds, the number of steps with the
speed, and the results. These are the lines of the default command in a run on
a CPU made for this page, without the progress lines and the line of the
speed:

```text
lattiflow.Simulation(x=(0, 3.5), y=(0, 1) m, cells=(224, 64), Units(dx=0.015625 m, dt=0.00390625 s, rho0=1 kg/m^3, tau=0.512394, lattice velocity=0.05 (Mach 0.0866), Re=774.597), device='cpu')
  scalar T: the perturbation about a background with gradient (0.0, -1.0) per m
Magnetoconvection, Ra = 1.5e+07, Q = 1e+06, Pr = 1: Ra / Ra_c = 1.459 (Ra_c = 1.028e+07), drag rate 258.2 per free-fall time
growth rate of the rolls +0.07199 per free-fall time, exact +0.08487
last quarter of the run: Nusselt number Nu = 1.6405 (between 1.53 and 1.80), Reynolds number Re = 30.17
saved magnetoconvection.png
```

`Simulation` labels lengths with m and times with s; here they are $H$ and
$H / U$. The `Re` in its first line is `ref_velocity` times `ref_length` over
the viscosity, not the Reynolds number of the flow in the last line.

It writes `magnetoconvection.png` ($T'$ and $T$) in the current folder, and
with `--gif` also the animation.

## References

Bader, S. H. & Zhu, X. (2023). Scaling relations in quasi-static
magnetoconvection with a strong vertical magnetic field. *Journal of Fluid
Mechanics* **976**, A4.
[doi:10.1017/jfm.2023.902](https://doi.org/10.1017/jfm.2023.902)

## See also

- Guides: the [source and sponge guide](../source-sponge-guide.md): section
  2.5 for `set_drag` and the magnetic force, section 2.4 for how a drag is
  computed and the limit on its rate, section 1.2 for a scalar about a
  background gradient; [equations and their terms](../user-guide/equations.md)
  for the terms of the momentum equation;
  [physical units](../units-guide.md), section 4;
  [heat, salt and other scalars](../user-guide/scalars.md).
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`set_drag <lattiflow.units.Simulation.set_drag>`,
  {py:meth}`set_scalar <lattiflow.units.Simulation.set_scalar>`,
  {py:meth}`scalar <lattiflow.units.Simulation.scalar>`,
  {py:meth}`velocity <lattiflow.units.Simulation.velocity>`,
  {py:class}`lattiflow.runner.Runner`.
- Related: [Rayleigh–Bénard convection](rayleigh_benard.md), the layer
  without a field and with rigid walls;
  [onset of convection by Newton and Arnoldi](ecs_onset.md);
  [salt fingers in uniform gradients](salt_fingers_gradient.md), another
  growth rate against linear theory.
- Source: [examples/magnetoconvection.py](../../examples/magnetoconvection.py)
