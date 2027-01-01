# Lee waves behind a cylinder

A stream passes a cylinder in a fluid whose temperature rises linearly with
height. The cylinder lifts the fluid, which then oscillates while it is
carried downstream: a train of lee waves. The script measures their wavelength
behind the cylinder and prints it next to a linear estimate.

![Lee waves behind a cylinder in a stratified stream](../lee_waves.gif)

*The temperature perturbation $T'$ over the whole run with 32 cells across the
diameter, saved with `--gif` (the second command under [Run it](#run-it)).
The still picture of the default run is under [Result](#result).*

## Problem formulation

A stream of speed $U$ passes a cylinder of diameter $D$. The temperature of
the fluid rises linearly with height, $T = \Gamma\, y + T'$, and only the
perturbation $T'$ is computed. With $\alpha$ the expansion coefficient, the
buoyancy frequency is $N = \sqrt{g \alpha \Gamma}$. The inputs are

$$
Re = \frac{U D}{\nu}, \qquad Fr = \frac{U}{N D}, \qquad Pr = \frac{\nu}{\kappa},
$$

the Reynolds number, the Froude number and the Prandtl number. With lengths in
$D$, velocities in $U$, times in $D / U$ and $T'$ in $\Gamma D$ the equations
are

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \frac{1}{Re}\, \nabla^2 \mathbf u + \frac{1}{Fr^2}\, T'\, \mathbf e_y,
     \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T'}{\partial t} + \mathbf u \cdot \nabla T'
  &= \frac{1}{Re\, Pr}\, \nabla^2 T' - v ,
\end{aligned}
$$

with $v$ the vertical velocity. In these units $T'$ is the height by which the
fluid has been lifted, in diameters. The term $-v$ is what the background
gradient leaves in the equation of $T'$. It is not written in the script:
`add_scalar` puts it there when it is given `background_gradient=(0, 1)`.

Sponge layers at the top, at the bottom and in front of the outlet pull the
flow back to $(U, 0)$ and $T'$ to 0, so that the waves leave without
reflection. The top and bottom faces themselves are periodic.

| | |
|---|---|
| Domain | $-6 \le x \le 18$, $-6 \le y \le 6$: 24 $D$ long and 12 $D$ high; the centre of the cylinder is the origin |
| Grid | 16 cells across the diameter (`--cells`): 384 × 192 cells, lattice D2Q9 for the flow |
| Face `x-`, the inlet | given velocity $\mathbf u = (1, 0)$, $T' = 0$ |
| Face `x+`, the outlet | given pressure $p = 0$ (kind `"pressure_extrapolated"`) |
| Faces `y-`, `y+` | periodic |
| Cylinder | a circle of radius 0.5 with a wall at rest |
| Sponge layers | 4 $D$ thick in front of `x+`, 2 $D$ thick at `y-` and `y+`. The rate is zero at the inner edge and rises quadratically to 6.4 $U / D$ at the face. Targets: $\mathbf u = (1, 0)$ and $T' = 0$ |
| Initial state | $\mathbf u = (1, 0)$ and $T' = 0$ everywhere |
| Reynolds number | $Re = 100$ (`--reynolds`) |
| Froude number | $Fr = 0.4$ (`--froude`) |
| Prandtl number | $Pr = 1$, fixed in the script |
| Viscosity | $\nu = 1 / Re = 0.01$, the coefficient in front of $\nabla^2 \mathbf u$ |
| Diffusivity | $\kappa = 1 / (Re\, Pr) = 0.01$, the coefficient in front of $\nabla^2 T'$ |
| Buoyancy | `buoyancy=(0, 1 / Fr**2)`: the coefficient 6.25 in front of $T'\, \mathbf e_y$ |
| Background | `background_gradient=(0, 1)`: the gradient 1 along $y$ in these units |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the diameter $D$, the inflow speed $U$ and the density |
| Length of the run | 30 $D / U$ (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/lee_waves.py
:language: python
:start-at: Re, Fr, Pr = args.reynolds
:end-before: print(sim)
```

The peak rate of the sponge, 6.4 $U / D$, is 0.02 per time step on the default
grid ([source and sponge guide](../source-sponge-guide.md), section 4).

The wavelength is measured at the end of the run on the line $y = 1\,D$, from
2 $D$ behind the cylinder to the sponge in front of the outlet: twice the mean
distance between the zero crossings of $v$. On the centre line itself $v$ is
zero, because the flow is symmetric about it.

```{literalinclude} ../../examples/lee_waves.py
:language: python
:start-at: "# Wavelength from the zero crossings"
:end-before: "else:"
```

## Reference

The reference is a linear estimate, not an exact solution. A parcel of fluid
that the cylinder has lifted oscillates at the buoyancy frequency $N$ while
the stream carries it at the speed $U$. One period $2 \pi / N$ later it is
$2 \pi U / N$ further downstream, so the wavelength is

$$
\lambda = \frac{2 \pi U}{N} = 2 \pi\, Fr\, D = 2.51\, D \quad \text{for } Fr = 0.4 .
$$

The script computes this value and prints it next to the measured one. Its
docstring says that the wake is not a linear wave, so the two agree only
roughly; the [source and sponge guide](../source-sponge-guide.md) expects
agreement in the order of magnitude only. The repository names no paper and
holds no result of another code for this flow.

What the repository compares with an exact result is the frequency of an
internal wave in a periodic box, with the same two terms (the background
gradient and the buoyancy): $\omega = N k_x / \lvert \mathbf k \rvert$, in
[tests/test_source_sponge.cpp](../../tests/test_source_sponge.cpp). It is the
last row of the table below.

## Result

| Case | Grid | LattiFlow | Reference | Difference | Number from |
|---|---|---|---|---|---|
| Default: wavelength behind the cylinder on the line $y = 1\,D$ | 384 × 192 | 2.91 $D$ | 2.51 $D$, linear estimate | +16 % | docstring of `examples/lee_waves.py`, card of the [examples page](index.md), caption in the [source and sponge guide](../source-sponge-guide.md) |
| The same with `--cells 32` | 768 × 384 | 2.904 $D$ | 2.51 $D$ | +16 % | `CHANGELOG.md`, entry on `background_gradient` |
| The short run of the test (`--cells 8 --time 20`): wavelength over $2 \pi\, Fr\, D$ | 192 × 96 | 1.162 | 1 | +16 % | comment in `python/tests/test_examples.py`, `test_lee_waves` |
| Internal wave in a periodic box, C++ test: error of the frequency | 16, 32 and 64 cells per wavelength along each axis | $2.6 \cdot 10^{-2}$, $6.6 \cdot 10^{-3}$, $1.7 \cdot 10^{-3}$ | exact $\omega = N k_x / \lvert \mathbf k \rvert$ | falls by 3.9 per doubling | [source and sponge guide](../source-sponge-guide.md), section 5 |

The differences of the first two rows are computed here from the two columns.

The wavelength is the same within 0.2 % with 16 and with 32 cells across the
diameter, and the coarse run of the test gives the same ratio. So the 16 % are
not an error of the grid: the waves in the wake of the cylinder are longer
than the linear estimate.

A run of the default command on a CPU, made for this page, printed 2.910 $D$
and the ratio 1.158 (the output is under [Run it](#run-it)).

The sponge layers do their work: in that run the largest vertical velocity
left in the last cells before the top was $1.6 \cdot 10^{-3}\, U$, and
$6.3 \cdot 10^{-4}\, U$ before the outlet. For comparison, the colour range of
the picture below is $\pm 0.5\, U$. The caption of the picture in the guide
gives $5 \cdot 10^{-4}\, U$ for the top; the run for this page did not print
that value.

![Temperature perturbation and vertical velocity around a cylinder in a stratified stream, with the inner edges of the sponge layers](../lee_waves.png)

*From the [source and sponge guide](../source-sponge-guide.md), made by the
default command of [examples/lee_waves.py](../../examples/lee_waves.py):
384 × 192 cells, 30 $D / U$ (9 600 steps). Top: $T'$ in $\Gamma D$. Bottom:
the vertical velocity in $U$. Dashed: the inner edges of the sponge layers.*

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/lee_waves.py` | 8 CPU threads | 384 × 192 | 30 $D / U$ (9 600 steps) | about 20 s | docstring of `examples/lee_waves.py`, card of the [examples page](index.md); the steps are in the caption of the [source and sponge guide](../source-sponge-guide.md) |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/lee_waves.py
```

The finer run with an animation of $T'$ (40 frames) that the docstring names,
for a GPU:

```bash
python examples/lee_waves.py --cells 32 --device gpu --gif lee_waves.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--reynolds` | `100` | Reynolds number $U D / \nu$ |
| `--froude` | `0.4` | Froude number $U / (N D)$ |
| `--cells` | `16` | cells across the cylinder diameter |
| `--time` | `30` | length of the run in $D / U$ |
| `--gif PATH` | off | also save an animation of $T'$ |

The script prints the set-up that `Simulation` chose, the coefficients, a
progress line about every two seconds, the number of steps with the speed,
the wavelength, and the largest vertical velocity that is left in the last
cells before the top and before the outlet. These are the lines of the default
command in a run on a CPU made for this page, without the progress lines and
the line of the speed:

```text
lattiflow.Simulation(x=(-6, 18), y=(-6, 6) m, cells=(384, 192), Units(dx=0.0625 m, dt=0.003125 s, rho0=1 kg/m^3, tau=0.524, lattice velocity=0.05 (Mach 0.0866), Re=100), device='cpu')
  scalar T: the perturbation about a background with gradient (0.0, 1.0) per m
Lee waves, Re = 100, Fr = 0.4: viscosity 0.01, diffusivity 0.01, buoyancy coefficient 6.25, wavelength 2 pi Fr = 2.513 D
wavelength behind the cylinder at y = 1 D: 2.910 D  (2 pi Fr = 2.513 D, ratio 1.158)
largest |v| / U in the last cells before the top and the outlet: 1.6e-03, 6.3e-04
saved lee_waves.png
```

`Simulation` labels lengths with m and times with s; here they are $D$ and
$D / U$.

It writes `lee_waves.png` in the current folder, and with `--gif` also the
animation.

## References

The repository names no paper for this example. The reference is the linear
estimate under [Reference](#reference).

## See also

- Guides: the [source and sponge guide](../source-sponge-guide.md): section
  1.2 for a scalar about a background gradient, section 2 for sponge layers,
  section 4 for this example, section 5 for the tests of both;
  [heat, salt and other scalars](../user-guide/scalars.md);
  [physical units](../units-guide.md), section 4, for the same calls with
  `Simulation`; [bodies](../user-guide/bodies.md) for `add_geometry`.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`sponge_ramp <lattiflow.units.Simulation.sponge_ramp>`,
  {py:meth}`set_sponge <lattiflow.units.Simulation.set_sponge>`,
  {py:meth}`set_velocity <lattiflow.units.Simulation.set_velocity>`,
  {py:func}`lattiflow.circle`, {py:class}`lattiflow.runner.Runner`.
- Related: [flow past a cylinder](cylinder.md), the same body without
  stratification; the
  [double-diffusive wake on a refined grid](double_diffusive_wake.md), with
  two background gradients and sponge layers;
  [salt fingers in uniform gradients](salt_fingers_gradient.md).
- Source: [examples/lee_waves.py](../../examples/lee_waves.py)
