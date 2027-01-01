# Salt fingers in uniform gradients

Salt fingers without layers and walls: temperature and salinity both rise
linearly with height, and only their perturbations are computed, in a box that
is periodic in every direction. This is the setting of the linear theory of
salt fingers. The script measures the growth rate of the fingers and the ratio
of their fluxes, and both are compared with that theory.

![Salinity perturbation of salt fingers in a doubly periodic box](../salt_fingers_gradient.gif)

*The salinity perturbation $S'$ over the whole run, saved with `--gif` (the
second command under [Run it](#run-it)). The still picture that the script
saves is [salt_fingers_gradient.png](../salt_fingers_gradient.png).*

## Problem formulation

Temperature and salinity rise with height, warm and salty on top, with the
uniform gradients $\Gamma_T$ and $\Gamma_S$: $T = \Gamma_T\, y + T'$ and
$S = \Gamma_S\, y + S'$. There is no layer and no wall, so $H$ is only the
unit of length. The four inputs are

$$
Ra = \frac{g \beta_T\, \Gamma_T\, H^4}{\nu \kappa_T}, \qquad
Pr = \frac{\nu}{\kappa_T}, \qquad
Le = \frac{\kappa_T}{\kappa_S}, \qquad
R = \frac{\beta_T\, \Gamma_T}{\beta_S\, \Gamma_S},
$$

the Rayleigh number of the temperature gradient, the Prandtl number, the Lewis
number and the density ratio. Fingers grow for $1 < R < Le$. With lengths in
$H$, velocities in $U = \sqrt{g \beta_T\, \Gamma_T\, H^2}$, times in $H / U$,
$T'$ in $\Gamma_T H$ and $S'$ in $\Gamma_S H$ the equations of the
perturbations are

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \sqrt{\frac{Pr}{Ra}}\, \nabla^2 \mathbf u
     + \Bigl(T' - \frac{S'}{R}\Bigr)\, \mathbf e_y,
     \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T'}{\partial t} + \mathbf u \cdot \nabla T'
  &= \frac{1}{\sqrt{Ra\, Pr}}\, \nabla^2 T' - v, \\
\frac{\partial S'}{\partial t} + \mathbf u \cdot \nabla S'
  &= \frac{1}{Le \sqrt{Ra\, Pr}}\, \nabla^2 S' - v ,
\end{aligned}
$$

with $v$ the vertical velocity. The terms $-v$ are what the background
gradients leave in the equations of the perturbations. They are not written
in the script: each scalar is added with `background_gradient=(0, 1)`, and
`add_scalar` puts the term there.

| | |
|---|---|
| Domain | $0 \le x \le 2$, $0 \le y \le 2$: a box of $2\,H \times 2\,H$ |
| Grid | 64 cells per length $H$ (`--cells`): 128 × 128 cells, lattice D2Q9 for the flow |
| All four faces | periodic |
| Initial state | fluid at rest and $T' = S' = 0$, plus noise on $T'$ and $S'$ of size $10^{-3}$ |
| Rayleigh number | $Ra = 10^5$ (`--rayleigh`) |
| Prandtl number | $Pr = 1$ (`--prandtl`) |
| Lewis number | $Le = 4$ (`--lewis`) |
| Density ratio | $R = 2$ (`--density-ratio`) |
| Viscosity | $\nu = \sqrt{Pr / Ra}$, the coefficient in front of $\nabla^2 \mathbf u$ |
| Diffusivities | $\kappa_T = 1 / \sqrt{Ra\, Pr}$ and $\kappa_S = \kappa_T / Le$, in front of $\nabla^2 T'$ and $\nabla^2 S'$ |
| Buoyancy | `buoyancy=(0, 1)` for $T'$ and `buoyancy=(0, -1 / R)` for $S'$ |
| Backgrounds | `background_gradient=(0, 1)` for both scalars: the gradient 1 along $y$ in these units |
| `ref_length`, `ref_velocity`, density | 1, 0.4, 1: the length $H$, the largest speed expected (it fixes the time step; the fingers stay well below $U$) and the density |
| Length of the run | 150 $H / U$ (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/salt_fingers_gradient.py
:language: python
:start-at: Ra, Pr, Le, R = args.rayleigh
:end-before: print(sim)
```

`sim["S"]` is the perturbation $S'$. The whole field, background plus
perturbation, is `sim.scalar("S", total=True)`.

Every 5 $H / U$ the script reads the root mean square of $v$ and the flux
ratio $\gamma = R\, \langle v\, T' \rangle / \langle v\, S' \rangle$, with the
average over the box. As in the [layer between walls](salt_fingers.md),
$\gamma$ is the potential energy that the heat carried by the fingers takes
up over the potential energy that their salt releases, and fingers need
$\gamma < 1$.

```{literalinclude} ../../examples/salt_fingers_gradient.py
:language: python
:pyobject: record
```

The growth rate is the slope of the logarithm of the root mean square of $v$
while it lies between $10^{-4}$ and $10^{-2}\,U$:

```{literalinclude} ../../examples/salt_fingers_gradient.py
:language: python
:start-at: grow = (rms > 1e-4)
:end-before: "else:"
```

## Reference

The reference is linear theory. Fingers that do not change with height,
$v,\, T',\, S' \propto e^{s t} \cos(k x)$, solve the linearised equations above
when the growth rate $s$ is a root of

$$
\bigl(s + \nu k^2\bigr) \bigl(s + \kappa_T k^2\bigr) \bigl(s + \kappa_S k^2\bigr)
  + \bigl(s + \kappa_S k^2\bigr) - \frac{s + \kappa_T k^2}{R} = 0 ,
$$

and their flux ratio is
$\gamma = R\, (s + \kappa_S k^2) / (s + \kappa_T k^2)$. The box of length
$2\,H$ holds a whole number $n$ of pairs of fingers, so $k = \pi n / H$.

| Linear theory, default numbers | Growth rate | Flux ratio $\gamma$ | Stored in |
|---|---|---|---|
| four pairs of fingers across the box, the fastest that fit | 0.0947 $U / H$ | 0.739 | docstring of `examples/salt_fingers_gradient.py` |
| three pairs | 0.0942 $U / H$ | 0.877 | the same |

The repository holds these four numbers in the docstring of the script; it has
no script that computes them. The cubic was solved again for this page at
$k = 4 \pi / H$ and $3 \pi / H$ and gives the same four numbers. The repository
names no paper for this theory.

## Result

| Case | Grid | LattiFlow | Linear theory | Difference | Number from |
|---|---|---|---|---|---|
| Default: growth rate of the fingers | 128 × 128 | 0.0871 $U / H$ | 0.0947 (four pairs), 0.0942 (three pairs) | −8.0 % and −7.5 % | docstring of `examples/salt_fingers_gradient.py`, card of the [examples page](index.md) |
| Default: flux ratio while the fingers grow | 128 × 128 | 0.823 | 0.739 (four pairs), 0.877 (three pairs) | between the two | docstring of `examples/salt_fingers_gradient.py` |
| The short run of the test (`--cells 32 --time 110`): growth rate and flux ratio | 64 × 64 | 0.0889 $U / H$ and 0.788 | the same | −6.1 % and −5.6 %; between the two | comment in `python/tests/test_examples.py`, `test_salt_fingers_gradient` |

The differences are computed here from the two columns. A run of the default
command on a CPU, made for this page, printed the two numbers of the docstring
again, 0.0871 and 0.823 (the output is under [Run it](#run-it)).

The run starts from noise, so fingers of several widths grow together; the
docstring says that it starts with a mixture of three and of four pairs. The
flux ratio lies between the values of the two. The growth rate is below both
values of the theory, on the coarse grid of the test as on the default grid.
A sum of waves that grow at different rates grows, in its root mean square,
at a weighted mean of these rates, so a rate below the fastest is to be
expected from such a start.

The grid makes little of the 8 %. Runs of the same equations that start from
one wave only, with the grids and the time steps of the two rows above, give

| Start | 32 cells per $H$ | 64 cells per $H$ (the default) |
|---|---|---|
| four pairs | −2.6 % | −0.66 % |
| three pairs | −0.25 % | −0.07 % |

against the growth rate of linear theory for that number of pairs. The rest of
the 8 % is the mixture at the start and the window of the fit.

Salt that diffuses 100 and 2230 times more slowly than heat, on uniform and
refined grids and with three time steps, is compared with linear theory on the page of the
[finite-volume scalars](../algorithms/weno_scalar.md#validation).

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/salt_fingers_gradient.py` | 8 CPU threads | 128 × 128 | 150 $H / U$ | about 45 s | docstring of `examples/salt_fingers_gradient.py`, card of the [examples page](index.md) |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/salt_fingers_gradient.py
```

The docstring names no finer run. The card has the same case for a GPU, with
the animation of $S'$ (50 frames):

```bash
python examples/salt_fingers_gradient.py --device gpu --gif salt_fingers_gradient.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--rayleigh` | `1e5` | Rayleigh number of the temperature gradient |
| `--prandtl` | `1` | Prandtl number |
| `--lewis` | `4` | Lewis number |
| `--density-ratio` | `2` | density ratio |
| `--cells` | `64` | cells per length $H$ |
| `--time` | `150` | length of the run in $H / U$ |
| `--gif PATH` | off | also save an animation of $S'$ |

The script prints the set-up that `Simulation` chose, the coefficients, a
progress line about every two seconds, the number of steps with the speed,
and the result. These are the lines of the default command in a run on a CPU
made for this page, without the progress lines and the line of the speed:

```text
lattiflow.Simulation(x=(0, 2), y=(0, 2) m, cells=(128, 128), Units(dx=0.015625 m, dt=0.00195312 s, rho0=1 kg/m^3, tau=0.575895, lattice velocity=0.05 (Mach 0.0866), Re=126.491), device='cpu')
  scalar T: the perturbation about a background with gradient (0.0, 1.0) per m
  scalar S: the perturbation about a background with gradient (0.0, 1.0) per m
Salt fingers in uniform gradients, Ra = 100000, Pr = 1, Le = 4, density ratio 2: viscosity 0.0031623, diffusivities 0.0031623 and 0.00079057
growth rate of the fingers 0.0871 U / H, flux ratio gamma = 0.823 while they grow (fingers need gamma < 1), rms v = 6.705e-02 U at the end
saved salt_fingers_gradient.png
```

`Simulation` labels lengths with m and times with s; here they are $H$ and
$H / U$.

It writes `salt_fingers_gradient.png` (the perturbation $S'$ and the whole
salinity) in the current folder, and with `--gif` also the animation.

## References

The repository names no paper for this example. The reference is the linear
theory written out under [Reference](#reference).

## See also

- Guides: the [source and sponge guide](../source-sponge-guide.md), sections
  1.2 and 1.4, for a scalar about a background gradient;
  [heat, salt and other scalars](../user-guide/scalars.md);
  [physical units](../units-guide.md), section 4, for `add_scalar` and
  equations made dimensionless;
  [equations and their terms](../user-guide/equations.md).
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:meth}`scalar <lattiflow.units.Simulation.scalar>`,
  {py:meth}`add_noise <lattiflow.units.Simulation.add_noise>`,
  {py:class}`lattiflow.runner.Runner`,
  {py:class}`lattiflow.runner.EveryTime`.
- Related: [unbounded salt fingers at $\tau = 0.01$](salt_fingers_unbounded.md);
  [salt fingers](salt_fingers.md), the layer between walls with the
  whole fields; the
  [double-diffusive wake on a refined grid](double_diffusive_wake.md), with
  background gradients of heat and salt; [lee waves behind a cylinder](lee_waves.md),
  one scalar about a background gradient.
- Source: [examples/salt_fingers_gradient.py](../../examples/salt_fingers_gradient.py)
