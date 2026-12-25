# Kelvin-Helmholtz billow in a stratified shear layer

Two streams slide over each other, light fluid above heavy fluid. The shear
rolls the layer between them up into a billow, and the stratification works
against it. The shear layer is given once, as a background flow, and the grid
is refined in a band around it. The script measures the growth rate of the
first wave and the largest kinetic energy of the billow.

![Buoyancy and vorticity of a Kelvin-Helmholtz billow that rolls up](../kelvin_helmholtz.gif)

*Buoyancy (left) and vorticity (right) over the whole run with 18 cells per
unit length, saved with `--gif` (the second command under
[Run it](#run-it)). The still picture that the script saves is
[kelvin_helmholtz.png](../kelvin_helmholtz.png).*

This page is the default case, one billow. The same script with four
wavelengths, a higher Reynolds number and a weaker stratification is on the
page [Chaotic stratified shear layer](kelvin_helmholtz_chaotic.md).

## Problem formulation

The background is the velocity profile $\tanh(z)$ along $x$ and a buoyancy
that grows linearly with the height $z$. Here $d$ is half the depth of the
shear layer, $U$ half the velocity difference and $N$ the buoyancy frequency.
The inputs are

$$
Re = \frac{U d}{\nu}, \qquad Pr = \frac{\nu}{\kappa}, \qquad
Ri = \frac{N^2 d^2}{U^2},
$$

the Reynolds number, the Prandtl number and the Richardson number. Without
viscosity the layer is stable everywhere for $Ri > 1/4$. With lengths in $d$,
velocities in $U$, times in $d / U$ and the buoyancy in $N^2 d$ the equations
are

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \frac{1}{Re}\, \nabla^2 \mathbf u + Ri\, b\, \mathbf e_z
     + f(z)\, \mathbf e_x, \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial b}{\partial t} + \mathbf u \cdot \nabla b
  &= \frac{1}{Re\, Pr}\, \nabla^2 b - w .
\end{aligned}
$$

$\mathbf u = (u, w)$ is the full velocity, and $b$ is the perturbation of the
buoyancy about its background $z$. The term $-w$ is what the background
gradient leaves in the equation of $b$. The force

$$
f(z) = -\frac{1}{Re}\, \frac{d^2}{dz^2} \tanh(z)
$$

balances the viscosity, so that the background stays as it is and only the
billow changes.

Neither $f$ nor $-w$ is written in the script. The profile is given once, as
`background_velocity`: the simulation starts from it and finds the force that
holds it, and `velocity(total=False)` gives the velocity without it, which is
the billow. The term $-w$ comes from `background_gradient=(0, 1)`. In the
script $z$ is the second axis of the grid, so its faces are `y-` and `y+`.

| | |
|---|---|
| Domain | $0 \le x \le 8.889$, $-10 \le z \le 10$. The length is $2 \sqrt 2\, \pi = 8.886$, one wavelength of the wave number 0.71 (`--waves`), rounded to whole blocks of 16 cells |
| Grid | 9 cells per unit length (`--cells`): 80 × 180 cells. Twice as many, 18 per unit length, in the band $\lvert z \rvert < 3$ (`--band`), which is widened to whole blocks of 16 cells. Two levels, 30 720 cells in all (see the output under [Run it](#run-it)). Lattice D2Q9 for the flow |
| Faces `x-`, `x+` | periodic |
| Faces `y-`, `y+`, at $z = \mp 10$ | free slip; no value is given for $b$, so there is no flux of $b$ through them |
| Initial state | the background, plus a small wave with the stream function $0.01\, e^{-z^2 / 2} \cos(k x)$, $k = 2 \pi / 8.889 = 0.707$, and $b = 0$ |
| Reynolds number | $Re = 1000$ (`--reynolds`) |
| Prandtl number | $Pr = 1$ (`--prandtl`) |
| Richardson number | $Ri = 0.1$ (`--richardson`) |
| Viscosity | $\nu = 1 / Re$, the coefficient in front of $\nabla^2 \mathbf u$ |
| Diffusivity | $\kappa = \nu / Pr$, the coefficient in front of $\nabla^2 b$ |
| Buoyancy | `buoyancy=(0, Ri)`: the term $Ri\, b\, \mathbf e_z$ |
| Backgrounds | `background_velocity`: $(\tanh z, 0)$; `background_gradient=(0, 1)` for $b$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the half depth $d$, the speed $U$ and the density |
| Length of the run | 100 $d / U$ (`--time`) |

The calls that set this up. The list `refine` holds one box per number after
`--band`, each one level finer than the one before:

```{literalinclude} ../../examples/kelvin_helmholtz.py
:language: python
:start-at: nu = 1.0 / args.reynolds
:end-before: k = 2.0 * math.pi / length
```

The wave of the start is set on top of the background with `total=False`.
With one wavelength in the domain, `modes` holds one wave:

```{literalinclude} ../../examples/kelvin_helmholtz.py
:language: python
:start-at: "# Waves of the start"
:end-before: print(sim)
```

Every 0.5 $d / U$ the script reads the kinetic energy of the perturbation,
$\tfrac12 \langle u'^2 + w'^2 \rangle$ with the mean over the domain and
$\mathbf u'$ the velocity without the background:

```{literalinclude} ../../examples/kelvin_helmholtz.py
:language: python
:pyobject: energy
```

While the wave is small its energy grows as $e^{2 s t}$. The growth rate $s$
is half the slope of the logarithm of the energy while it lies between
$10^{-5}$ and $10^{-4}\, U^2$:

```{literalinclude} ../../examples/kelvin_helmholtz.py
:language: python
:start-at: "# Growth rate: while the wave is small"
:end-before: "try:"
```

## Reference

The repository has no reference for this case: no growth rate from linear
theory, no paper and no result of another code. The docstring of the script
and the card give measured values only.

What the repository does show is how the two printed numbers change when
every cell is half as large (`--cells 18`). That is a check of the grid, not
of the equations. The limit $Ri > 1/4$ of the docstring says only when the
layer is stable without viscosity; it gives no growth rate.

## Result

| Quantity | Grid | LattiFlow | Reference | Difference | Number from |
|---|---|---|---|---|---|
| Default: growth rate of the first wave | 9 cells per unit length, 18 in the band | 0.0857 $U / d$ | none in the repository | | docstring of `examples/kelvin_helmholtz.py`, card of the [examples page](index.md) |
| The same with `--cells 18` | 18 cells per unit length, 36 in the band | 0.0858 $U / d$ | the default grid | +0.1 % | card of the [examples page](index.md) |
| Default: largest kinetic energy of the perturbation | the default grid | $5.557 \cdot 10^{-3}\, U^2$ at $t = 62$ | none in the repository | | docstring of `examples/kelvin_helmholtz.py` |
| The same with `--cells 18` | the finer grid | $5.60 \cdot 10^{-3}\, U^2$ | the default grid | +0.8 % | card of the [examples page](index.md) |
| The short run of the test (`--time 40`): growth rate | the default grid | 0.0857 $U / d$ | | | comment in `python/tests/test_examples.py`, `test_kelvin_helmholtz` |

The two differences are computed here from the rows of the two grids: the
growth rate and the largest energy change by less than 1 % when every cell is
half as large.

A run of the default command on a CPU, made for this page, printed a growth
rate of 0.0858 $U / d$ and a largest energy of $5.566 \cdot 10^{-3}\, U^2$ at
$t = 62$ (the output is under [Run it](#run-it)). The last digit of each
differs from the docstring: by 0.1 % and 0.2 %, as much as the two grids
differ in the growth rate. The repository does not record on which device and
with which version the numbers of the docstring were measured.

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/kelvin_helmholtz.py` | 8 CPU threads | 9 cells per unit length, 18 in the band | 100 $d / U$ | about 80 s | docstring of `examples/kelvin_helmholtz.py`, card of the [examples page](index.md) |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/kelvin_helmholtz.py
```

The finer case that the docstring names, made for a GPU, here with the
animation (50 frames):

```bash
python examples/kelvin_helmholtz.py --cells 18 --device gpu --gif kelvin_helmholtz.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--reynolds` | `1000` | Reynolds number $U d / \nu$ |
| `--prandtl` | `1` | Prandtl number $\nu / \kappa$ |
| `--richardson` | `0.1` | Richardson number |
| `--cells` | `9` | cells per unit length outside the band |
| `--band` | `3` | half the height of the refined band; more numbers add finer bands inside it |
| `--waves` | `1` | wavelengths in the domain |
| `--time` | `100` | length of the run in $d / U$ |
| `--gif PATH` | off | also save an animation of the billow |

The script prints the set-up that `Simulation` chose, with the levels of the
grid, then a progress line about every two seconds and the two results. These
are the lines of the default command in a run on a CPU made for this page,
without the progress lines:

```text
lattiflow.Simulation(x=(0, 8.88889), y=(-10, 10) m, cells=(80, 180) on level 0, levels=2, Units(dx=0.111111 m, dt=0.00555556 s, rho0=1 kg/m^3, tau=0.50135, lattice velocity=0.05 (Mach 0.0866), Re=1000), device='cpu')
  scalar b: the perturbation about a background with gradient (0.0, 1.0) per m
  refined grid: 2 level(s), 120 blocks of 16 x 16 cells, 30720 cells (the uniform grid of level 1 would have 61440)
  level 0: cell size 0.111111 m (9 cells across ref_length), time step 0.00555556 s, tau 0.50135, 10240 cells
  level 1: cell size 0.0555556 m (18 cells across ref_length), time step 0.00277778 s, tau 0.5027, 20480 cells within x=(0, 8.88889), y=(-3.55556, 3.55556) m
  boundary layers added outside the domain to fill whole blocks (level-0 cells; they hold no fluid): y: 5 below, 5 above
Kelvin-Helmholtz billow, Re = 1000, Pr = 1, Ri = 0.1: 18 cells per unit length in the shear layer
growth rate 0.0858 U / d
largest kinetic energy of the perturbation 5.566e-03 U^2 at t = 62
saved kelvin_helmholtz.png
```

`Simulation` labels lengths with m and times with s; here they are $d$ and
$d / U$. A refined grid is made of blocks of 16 × 16 cells, so the band is
widened from $\lvert z \rvert < 3$ to whole blocks, $\lvert z \rvert < 3.56$.
Before these lines the script prints one warning: the relaxation time of the
coarse level, 0.50135, is close to 1/2. The run goes through.

It writes `kelvin_helmholtz.png` (buoyancy and vorticity at the end) in the
current folder, and with `--gif` also the animation.

## References

The repository names no paper for this example.

## See also

- Guides: [physical units](../units-guide.md), section 4, for
  `background_velocity` and `velocity(total=False)`;
  [grid refinement](../user-guide/grid-refinement.md) for `refine=`; the
  [source and sponge guide](../source-sponge-guide.md), section 1.2, for a
  scalar about a background gradient;
  [equations and their terms](../user-guide/equations.md).
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`set_velocity <lattiflow.units.Simulation.set_velocity>`,
  {py:meth}`velocity <lattiflow.units.Simulation.velocity>`,
  {py:meth}`scalar <lattiflow.units.Simulation.scalar>`,
  {py:meth}`cell_size <lattiflow.units.Simulation.cell_size>`,
  {py:class}`lattiflow.runner.Runner`.
- Related: [chaotic stratified shear layer](kelvin_helmholtz_chaotic.md), the
  same script with four wavelengths on three grid levels;
  [lee waves behind a cylinder](lee_waves.md), another stratified flow about a
  background gradient; the
  [double-diffusive wake on a refined grid](double_diffusive_wake.md).
- Source: [examples/kelvin_helmholtz.py](../../examples/kelvin_helmholtz.py)
