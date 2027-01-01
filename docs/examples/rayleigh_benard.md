# Rayleigh–Bénard convection

A layer of fluid is heated from below and cooled from above. The inputs are
the Rayleigh and Prandtl numbers. The script measures the Nusselt number in
two ways; at Ra = 10⁴ it is compared with a spectral solution (Dedalus) and
with Clever & Busse (1974).

![Temperature in a layer heated from below at Ra = 1e5](../rayleigh_benard.gif)

*Temperature at Ra = 10⁵, Pr = 0.71 over the whole run, saved with `--gif`
(the second command under [Run it](#run-it)). The still picture of the same
run is [rayleigh_benard.png](../rayleigh_benard.png).*

## Problem formulation

A layer of height $H$ lies between a hot bottom wall and a cold top wall,
which differ in temperature by $\Delta T$. It is periodic in $x$. The two
inputs are

$$
Ra = \frac{g \beta\, \Delta T\, H^3}{\nu \kappa}, \qquad Pr = \frac{\nu}{\kappa},
$$

the Rayleigh number and the Prandtl number. The equations are solved in
free-fall units: lengths in $H$, temperatures in $\Delta T$, velocities in the
free-fall speed $U = \sqrt{g \beta\, \Delta T\, H}$ and times in $H / U$:

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \sqrt{\frac{Pr}{Ra}}\, \nabla^2 \mathbf u
     + \Bigl(T - \tfrac12\Bigr)\, \mathbf e_y, \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T
  &= \frac{1}{\sqrt{Ra\, Pr}}\, \nabla^2 T .
\end{aligned}
$$

The script computes the two coefficients from $Ra$ and $Pr$ and gives them to
`lf.Simulation` as the viscosity and the diffusivity. The buoyancy coefficient
is 1.

| | |
|---|---|
| Domain | $0 \le x \le 4$, $0 \le y \le 1$: a layer of length $4\,H$ (`--length`) |
| Grid | 64 cells across the height (`--cells`): 256 × 64 cells, lattice D2Q9 for the flow |
| Faces `x-`, `x+` | periodic |
| Face `y-`, the bottom | wall at rest, $\mathbf u = 0$, $T = 1$ |
| Face `y+`, the top | wall at rest, $\mathbf u = 0$, $T = 0$ |
| Initial state | fluid at rest with the conduction profile $T = 1 - y$, plus noise on $T$ of size $10^{-3}$ so that convection can begin |
| Rayleigh number | $Ra = 10^5$ (`--rayleigh`) |
| Prandtl number | $Pr = 0.71$ (`--prandtl`) |
| Viscosity | $\nu = \sqrt{Pr / Ra}$, the coefficient in front of $\nabla^2 \mathbf u$ |
| Diffusivity | $\kappa = 1 / \sqrt{Ra\, Pr}$, the coefficient in front of $\nabla^2 T$ |
| Buoyancy | `buoyancy=(0, 1)` with `reference=0.5`: the term $(T - 1/2)\, \mathbf e_y$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the height $H$, the free-fall speed $U$ and the density |
| Length of the run | 60 free-fall times $H / U$ (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/rayleigh_benard.py
:language: python
:start-at: Ra, Pr = args.rayleigh, args.prandtl
:end-before: print(sim)
```

```{literalinclude} ../../examples/rayleigh_benard.py
:language: python
:start-at: "# Start: the conduction profile"
:end-before: "def nusselt():"
```

The Nusselt number $Nu$ is the heat flux through the layer over the flux by
conduction alone. The script prints it in two ways that agree when the flow is
steady: from the volume average, $Nu = 1 + \langle v\, T \rangle / \kappa$ with
$v$ the vertical velocity, and from the temperature gradient at the two walls.

```{literalinclude} ../../examples/rayleigh_benard.py
:language: python
:pyobject: nusselt
```

## Reference

The reference is the Nusselt number of steady two-dimensional rolls at
Ra = 10⁴ and Pr = 0.71 with the wavenumber $\pi / H$, which a layer of length
$2\,H$ holds as one pair of rolls. There are two values for it.

**Spectral solution, $Nu = 2.65513$.** The same problem solved with Dedalus
(Burns et al. 2020), a spectral code: Fourier modes along the layer, Chebyshev
polynomials across it, the same equations, walls and layer length as the
example. The script is
[docs/examples/reference/rayleigh_benard_dedalus.py](reference/rayleigh_benard_dedalus.py)
and its results are in
[rayleigh_benard_dedalus.csv](reference/rayleigh_benard_dedalus.csv). Run to
400 free-fall times the flow is steady ($Nu$ changes by less than 10⁻¹³ over
the second half of the run), and 64 × 32 and 128 × 64 modes give the same
value to all nine digits written, 2.65513131, both for the volume average and
at the wall.

**Clever & Busse (1974), $Nu = 2.661$**, listed under
[References](#references). It lies 0.22 % above the spectral solution.

The repository holds the value of Clever & Busse in `tests/test_postprocess.cpp`, in
[docs/post/nusselt.py](../post/nusselt.py) (`NU_CB`) and in the
[post-processing guide](../post-guide.md), section 5.4. The guide states that
the value is as quoted in the repository and was not read in the paper again.
That holds for this page too.

For the default case, Ra = 10⁵ in a layer of length $4\,H$, the repository has
no reference.

## Result

| Case | Grid | LattiFlow | From the spectral solution, 2.65513 | From Clever & Busse, 2.661 | Number from |
|---|---|---|---|---|---|
| $Nu$ from the volume average, Ra = 10⁴, Pr = 0.71, length $2\,H$: the third command under [Run it](#run-it) | 64 × 32 | 2.6462 | −0.34 % | −0.56 % | docstring of `examples/rayleigh_benard.py`; the [units guide](../units-guide.md), section 4, prints the same number for this case with its own script |
| The same case, short run of the test (`--cells 16 --time 40`), volume average and at the walls | 32 × 16 | 2.6000 and 2.6314 | −2.1 % and −0.89 % | −2.3 % and −1.1 % | comment in `python/tests/test_examples.py`, `test_rayleigh_benard` |
| The same case with [docs/post/nusselt.py](../post/nusselt.py) (`Solver`, lattice units), volume average | 32 × 16, 64 × 32, 128 × 64 | 2.6132, 2.6484, 2.6541 | −1.6 %, −0.25 %, −0.04 % | −1.8 %, −0.47 %, −0.26 % | [post-processing guide](../post-guide.md), section 5.4 |
| Default: Ra = 10⁵, length $4\,H$, mean of $Nu$ over the second half of the run | 256 × 64 | 5.2 | no reference in the repository | | docstring of `examples/rayleigh_benard.py` |

The differences are computed here from the LattiFlow value and each reference;
the last one of the third row is also in the guide. With finer grids the
LattiFlow values approach the spectral solution, not the value of Clever &
Busse: the difference falls from 1.6 % to 0.25 % to 0.04 % each time the cell
size is halved.

At Ra = 10⁵ the flow in this box does not become steady: $Nu$ changes in time.
The docstring gives a mean of 4.6 to 5.2 with other noise at the start.

![The four forms of the Nusselt number during the onset of the rolls, and their steady values against the grid spacing with the value of Clever and Busse](../post/nusselt.png)

*From the post-processing guide (its Figure 4), made by
[docs/post/nusselt.py](../post/nusselt.py) for the same case at Ra = 10⁴,
Pr = 0.71. (a) Four forms of $Nu$ while the rolls grow, with 32 cells across
the layer. (b) Steady values against $1 / H$ in cells; dotted: Clever & Busse
(1974).*

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/rayleigh_benard.py` | 8 CPU threads of a workstation that ran other jobs | 256 × 64 | 60 free-fall times | about 30 s | docstring of `examples/rayleigh_benard.py`, card of the [examples page](index.md) |
| LattiFlow, an earlier version of the script with `--cells 128`, single precision | a GPU (not named) | 512 × 128 | 150 000 steps | 9 to 13 s: one range for this run and the salt-finger run | caption in [heat, salt and other scalars](../user-guide/scalars.md) |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/rayleigh_benard.py
```

The finer run with an animation (50 frames) that the docstring names, for a
GPU, and the check with a known number:

```bash
python examples/rayleigh_benard.py --cells 128 --device gpu --gif rayleigh_benard.gif
python examples/rayleigh_benard.py --rayleigh 1e4 --cells 32 --length 2 --precision double
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--rayleigh` | `1e5` | Rayleigh number |
| `--prandtl` | `0.71` | Prandtl number |
| `--cells` | `64` | cells across the layer height |
| `--length` | `4` | length of the layer in heights |
| `--time` | `60` | length of the run in free-fall times |
| `--gif PATH` | off | also save an animation of the temperature |

The script prints the set-up that `Simulation` chose, the two coefficients, a
progress line about every two seconds, the number of steps with the speed, and
the results. These are the result lines of the third command in a run on a CPU
made for this page:

```text
Rayleigh-Benard, Ra = 10000, Pr = 0.71: viscosity 0.0084261, diffusivity 0.011868
Nusselt number Nu = 2.6462 (volume average), 2.6510 (at the walls); second half of the run: mean 2.6482, changes by 4.7e-02
largest speed 0.364 free-fall speeds
saved rayleigh_benard.png
```

In the same way the default command printed a mean of 5.2284 over the second
half of the run.

It writes `rayleigh_benard.png` in the current folder, and with `--gif` also
the animation.

## References

Burns, K. J., Vasil, G. M., Oishi, J. S., Lecoanet, D. & Brown, B. P. (2020).
Dedalus: A flexible framework for numerical simulations with spectral methods.
*Physical Review Research* **2**, 023068.
[doi:10.1103/PhysRevResearch.2.023068](https://doi.org/10.1103/PhysRevResearch.2.023068)

Clever, R. M. & Busse, F. H. (1974). Transition to time-dependent convection.
*Journal of Fluid Mechanics* **65**(4), 625–645.
[doi:10.1017/S0022112074001571](https://doi.org/10.1017/S0022112074001571)

## See also

- Guides: [physical units](../units-guide.md), section 4, for equations made
  dimensionless and the two scalings of this problem;
  [heat, salt and other scalars](../user-guide/scalars.md) for `add_scalar`;
  [equations and their terms](../user-guide/equations.md);
  the [post-processing guide](../post-guide.md), section 5, for the forms of the
  Nusselt number; the
  [scalar guide](../scalar-porous-guide.md) for the method and the onset of
  convection.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`set_scalar <lattiflow.units.Simulation.set_scalar>`,
  {py:meth}`add_noise <lattiflow.units.Simulation.add_noise>`,
  {py:meth}`lattiflow.Solver.nusselt`, {py:class}`lattiflow.runner.Runner`.
- Related: [onset of convection by Newton and Arnoldi](ecs_onset.md), the same
  layer near its critical Rayleigh number; the notebook
  [N04, scalars and convection](../../notebooks/N04_scalars_convection.ipynb);
  on the [examples page](index.md), salt fingers and magnetoconvection.
- Source: [examples/rayleigh_benard.py](../../examples/rayleigh_benard.py)
