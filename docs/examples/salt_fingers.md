# Salt fingers

Warm salty water lies over cold fresh water. The water on top is lighter, yet
the layer convects in thin fingers, because heat diffuses faster than salt.
The script measures the Nusselt number of the heat, the Sherwood number of the
salt and the ratio of the two fluxes.

![Salinity in a layer of warm salty water over cold fresh water](../salt_fingers.gif)

*Salinity over the whole run with 512 × 128 cells, saved with `--gif` (the
second command under [Run it](#run-it)). The still picture that the script
saves is [salt_fingers.png](../salt_fingers.png).*

## Problem formulation

A layer of height $H$ lies between two walls and is periodic in $x$. The top
wall is warm and salty, the bottom wall is cold and fresh. They differ by
$\Delta T$ in temperature and by $\Delta S$ in salinity. Temperature makes the
layer stable and salt makes it unstable. The temperature wins, so the water on
top is lighter. A parcel that sinks loses its heat to its neighbours but keeps
its salt, and goes on sinking. The four inputs are

$$
Ra = \frac{g \beta_T\, \Delta T\, H^3}{\nu \kappa_T}, \qquad
Pr = \frac{\nu}{\kappa_T}, \qquad
Le = \frac{\kappa_T}{\kappa_S}, \qquad
R = \frac{\beta_T\, \Delta T}{\beta_S\, \Delta S},
$$

the Rayleigh number of the temperature, the Prandtl number, the Lewis number
and the density ratio. The equations are solved in free-fall units of the
temperature: lengths in $H$, velocities in $U = \sqrt{g \beta_T\, \Delta T\, H}$,
times in $H / U$, $T$ in $\Delta T$ and $S$ in $\Delta S$:

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \sqrt{\frac{Pr}{Ra}}\, \nabla^2 \mathbf u \\
  &\quad {} + \Bigl[\Bigl(T - \tfrac12\Bigr) - \frac{1}{R} \Bigl(S - \tfrac12\Bigr)\Bigr]\, \mathbf e_y, \\
\nabla \cdot \mathbf u &= 0, \\
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T
  &= \frac{1}{\sqrt{Ra\, Pr}}\, \nabla^2 T, \\
\frac{\partial S}{\partial t} + \mathbf u \cdot \nabla S
  &= \frac{1}{Le \sqrt{Ra\, Pr}}\, \nabla^2 S .
\end{aligned}
$$

The script computes the viscosity, the two diffusivities and the two buoyancy
coefficients from the four numbers and gives them to `lf.Simulation`.

| | |
|---|---|
| Domain | $0 \le x \le 4$, $0 \le y \le 1$: a layer of length $4\,H$ (`--length`) |
| Grid | 64 cells across the height (`--cells`): 256 × 64 cells, lattice D2Q9 for the flow |
| Faces `x-`, `x+` | periodic |
| Face `y-`, the bottom | wall at rest, $\mathbf u = 0$, $T = 0$ and $S = 0$: cold and fresh |
| Face `y+`, the top | wall at rest, $\mathbf u = 0$, $T = 1$ and $S = 1$: warm and salty |
| Initial state | fluid at rest with the diffusion profiles $T = S = y$, plus noise on $T$ and $S$ of size $10^{-3}$ so that the fingers can begin |
| Rayleigh number | $Ra = 10^5$ (`--rayleigh`) |
| Prandtl number | $Pr = 1$ (`--prandtl`) |
| Lewis number | $Le = 4$ (`--lewis`): heat diffuses 4 times faster than salt |
| Density ratio | $R = 2$ (`--density-ratio`); above 1 the water on top is lighter |
| Rayleigh number of the salt | $g \beta_S\, \Delta S\, H^3 / (\nu \kappa_S) = Ra\, Le / R = 2 \cdot 10^5$ |
| Viscosity | $\nu = \sqrt{Pr / Ra}$, the coefficient in front of $\nabla^2 \mathbf u$ |
| Diffusivities | $\kappa_T = 1 / \sqrt{Ra\, Pr}$ and $\kappa_S = \kappa_T / Le$, in front of $\nabla^2 T$ and $\nabla^2 S$ |
| Buoyancy | `buoyancy=(0, 1)` for $T$ and `buoyancy=(0, -1 / R)` for $S$, both with `reference=0.5` |
| `ref_length`, `ref_velocity`, density | 1, 0.4, 1: the height $H$, the largest speed expected and the density. The fingers move at 0.03 $U$ in the default run, so 0.4 $U$ is enough; it makes the time step 2.5 times longer than 1 $U$ would |
| Length of the run | 145 free-fall times $H / U$ (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/salt_fingers.py
:language: python
:start-at: Ra, Pr, Le, R = args.rayleigh
:end-before: print(sim)
```

```{literalinclude} ../../examples/salt_fingers.py
:language: python
:start-at: "# Start: the diffusion profiles"
:end-before: t, nusselt, sherwood
```

The Nusselt number $Nu$ of the heat and the Sherwood number $Sh$ of the salt
are the flux through the layer over the flux by diffusion alone. Both fluxes
point down, so with $v$ the vertical velocity and the average over all fluid
cells $Nu = 1 - \langle v\, T \rangle / \kappa_T$ and
$Sh = 1 - \langle v\, S \rangle / \kappa_S$. The script reads both once per
free-fall time:

```{literalinclude} ../../examples/salt_fingers.py
:language: python
:pyobject: record
```

The flux ratio is

$$
\gamma = \frac{R\, \langle v\, T \rangle}{\langle v\, S \rangle}
       = \frac{R\, Le\, (Nu - 1)}{Sh - 1} ,
$$

the potential energy that the heat carried by the fingers takes up over the
potential energy that their salt releases. Fingers can only last with
$\gamma < 1$: the difference drives the flow against friction. The script
prints the means over the second half of the run:

```{literalinclude} ../../examples/salt_fingers.py
:language: python
:start-at: late = slice(
:end-before: "else:"
```

## Reference

The repository holds no reference value for the Nusselt number, the Sherwood
number and the flux ratio of this layer. The docstring of the script and the
card say so: the three numbers are measured values. The one check that the
result itself allows is $\gamma < 1$.

What the repository compares with theory is the onset of the fingers in the
same layer, with both scalars fixed at the walls, $Le = 4$ and $R = 2$. The C++
test [tests/test_convection.cpp](../../tests/test_convection.cpp) uses linear
theory for the mode that does not oscillate: the layer becomes unstable when

$$
Ra_S - Ra = 1707.76, \qquad Ra_S = \frac{Ra\, Le}{R},
$$

with $Ra_S$ the Rayleigh number of the salt. For $Le = 4$ and $R = 2$ this is
$Ra_S = 3415.5$. The number 1707.76 is the critical Rayleigh number of a layer
between rigid walls that is heated from below; the guides give Reid & Harris
(1958) and Chandrasekhar (1961) for it, listed under
[References](#references). It was not read in them again for this page. The
test also checks that the layer is stable when the two diffusivities are equal.

The default case has $Ra_S - Ra = 10^5$, which is 59 times the value at the
onset (computed here from the numbers of the table). It is far above the
onset, where linear theory gives no value for the fluxes.

## Result

| Case | Grid | LattiFlow | Reference | Difference | Number from |
|---|---|---|---|---|---|
| Default: $Nu$, $Sh$ and $\gamma$, means over the second half of the run | 256 × 64 | 1.15, 2.53 and 0.79 | none in the repository; $\gamma < 1$ holds | | docstring of `examples/salt_fingers.py` |
| The short run of the test (`--cells 32 --length 2 --time 80`): $Nu$, $Sh$ and $\gamma$ | 64 × 32 | 1.001, 1.006 and 0.829 | none; the test asks for $Sh > Nu > 1$ and $0 < \gamma < 1$ | | comment in `python/tests/test_examples.py`, `test_salt_fingers` |
| Onset of the fingers, $Le = 4$, $R = 2$: $Ra_S$ of zero growth, C++ test | 32 cells across the layer | 3436.3 | 3415.5 | +0.6 % | [validation list](../resources/validation.md) |

A run of the default command on a CPU, made for this page, printed
$Nu = 1.149$, $Sh = 2.520$ and $\gamma = 0.787$ (the output is under
[Run it](#run-it)): the numbers of the docstring within 0.01.

The fluxes of the default run still change in time at its end: the docstring
says so, and the run for this page ended with $Nu = 1.121$ and $Sh = 2.253$,
below its means. So the three numbers depend on the length of the run. In the
short run of the test the fingers have only begun: $Nu$ and $Sh$ are still
close to 1.

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/salt_fingers.py` | 8 CPU threads | 256 × 64 | 145 free-fall times | about 40 s | docstring of `examples/salt_fingers.py`, card of the [examples page](index.md) |
| LattiFlow, `python examples/salt_fingers.py --cells 128` | a CPU (threads not stated) | 512 × 128 | 145 free-fall times | about 6 min | docstring of `examples/salt_fingers.py` |
| LattiFlow, an earlier version of the script with `--cells 128`, single precision | a GPU (not named) | 512 × 128 | 150 000 steps | 9 to 13 s: one range for this run and the Rayleigh–Bénard run | caption in [heat, salt and other scalars](../user-guide/scalars.md) |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/salt_fingers.py
```

The finer run with an animation (50 frames) that the docstring names, for a
GPU:

```bash
python examples/salt_fingers.py --cells 128 --device gpu --gif salt_fingers.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--rayleigh` | `1e5` | Rayleigh number of the temperature |
| `--prandtl` | `1` | Prandtl number |
| `--lewis` | `4` | Lewis number |
| `--density-ratio` | `2` | density ratio |
| `--cells` | `64` | cells across the layer height |
| `--length` | `4` | length of the layer in heights |
| `--time` | `145` | length of the run in free-fall times |
| `--gif PATH` | off | also save an animation of the salinity |

The script prints the set-up that `Simulation` chose, the coefficients, a
progress line about every two seconds, the number of steps with the speed,
and the results. These are the lines of the default command in a run on a CPU
made for this page, without the progress lines and the line of the speed:

```text
lattiflow.Simulation(x=(0, 4), y=(0, 1) m, cells=(256, 64), Units(dx=0.015625 m, dt=0.00195312 s, rho0=1 kg/m^3, tau=0.575895, lattice velocity=0.05 (Mach 0.0866), Re=126.491), device='cpu')
Salt fingers, Ra = 100000, Pr = 1, Le = 4, density ratio 2 (Rayleigh number of the salt 200000): viscosity 0.0031623, diffusivities 0.0031623 and 0.00079057
second half of the run: Nusselt number Nu = 1.149, Sherwood number Sh = 2.520 (at the end 1.121 and 2.253)
flux ratio gamma = R Le (Nu - 1) / (Sh - 1) = 0.787  (fingers need gamma < 1)
largest speed 0.032 free-fall speeds
saved salt_fingers.png
```

`Simulation` labels lengths with m and times with s; here they are $H$ and
$H / U$.

It writes `salt_fingers.png` in the current folder, and with `--gif` also the
animation.

## References

Chandrasekhar, S. (1961). *Hydrodynamic and Hydromagnetic Stability.* Oxford:
Clarendon Press. A book without a DOI.

Reid, W. H. & Harris, D. L. (1958). Some further results on the Bénard
problem. *The Physics of Fluids* **1**(2), 102–110.
[doi:10.1063/1.1705871](https://doi.org/10.1063/1.1705871)

## See also

- Guides: [heat, salt and other scalars](../user-guide/scalars.md) for `add_scalar`
  and two buoyant scalars; [physical units](../units-guide.md), section 4, for
  equations made dimensionless;
  [equations and their terms](../user-guide/equations.md); the
  [scalar guide](../scalar-porous-guide.md), section 4.5, for the onset test;
  [running a simulation](../user-guide/running.md) for the run manager and its
  callbacks.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`set_scalar <lattiflow.units.Simulation.set_scalar>`,
  {py:meth}`add_noise <lattiflow.units.Simulation.add_noise>`,
  {py:class}`lattiflow.runner.Runner`,
  {py:class}`lattiflow.runner.EveryTime`.
- Related: [salt fingers in uniform gradients](salt_fingers_gradient.md), the
  same instability without walls, with a growth rate from linear theory;
  [Rayleigh–Bénard convection](rayleigh_benard.md), one scalar in the same
  layer; the
  [double-diffusive wake on a refined grid](double_diffusive_wake.md).
- Source: [examples/salt_fingers.py](../../examples/salt_fingers.py)
