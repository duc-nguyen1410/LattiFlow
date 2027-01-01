# Warm cylinder in a cool stream

A cylinder stands across a cool stream, like a warm pipe in the wind. The flow carries its heat away and sheds it in
vortices. The script measures how much heat that is, as the Nusselt number, and the page compares it with published
values.

![Temperature behind a warm cylinder: the heat leaves in vortices, one from each side in turn](../heated_cylinder.gif)

*The temperature during the last 12 $D / U$ of a run with 48 cells across the cylinder, at Re = 100. Black is as cool as
the stream. Saved with `--gif` (the second command under [Run it](#run-it)).*

## Problem formulation

Lengths are in diameters $D$ of the cylinder, velocities in the speed $U$ of the stream, times in $D / U$. The temperature
$T$ is 0 in the stream and 1 on the cylinder. It does not act on the flow:

$$
\begin{aligned}
\nabla \cdot \mathbf u &= 0, \\
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \\
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T &= \frac{1}{Re\, Pr} \nabla^2 T .
\end{aligned}
$$

The Nusselt number compares the heat $q$ that leaves the cylinder, per unit of time and length, with the heat that
conduction alone would carry through a layer of fluid as thick as the cylinder:

$$
Nu = \frac{q}{\pi \kappa\, (T_\mathrm{cylinder} - T_\mathrm{stream})} ,
$$

with the diffusivity $\kappa = 1 / (Re\, Pr)$ of the heat.

A pipe 1 cm thick in air that moves at 15 cm/s has Re = 100. When it is 10 K warmer than the air, it loses about 4 W per
metre of its length.

```{image} ../pictures/warm_cylinder.png
:alt: Left, the box of the simulation, 60 by 44 diameters, with smaller and smaller cells towards the cylinder. Right, a quarter of the edge of the cylinder in the smallest cells: the flow meets the circle itself, the temperature meets the faces of the cells, a stepped line
:width: 100%
:target: ../_images/warm_cylinder.png
```

*Left: the box of the default run, to scale. It is this wide so that its sides do not matter. Right: a quarter of the
cylinder's edge. Click the picture to enlarge it.*

| | |
|---|---|
| Domain | $-20 \le x \le 40$, $-22 \le y \le 22$, the centre of the cylinder at the origin |
| Grid | 32 cells across the cylinder (`--cells`), three levels of refinement: 122 880 cells |
| Face `x-` | the stream: $\mathbf u = (1, 0)$, $T = 0$ |
| Face `x+` | given pressure; the heat leaves with the flow |
| Faces `y-`, `y+` | free slip, no heat passes |
| Cylinder | wall at rest, $T = 1$ |
| Start | $\mathbf u = (1, 0.05)$, $T = 0$; the small cross-flow starts the vortices |
| Reynolds number, Prandtl number | $Re$ = 100 (`--re`), $Pr$ = 0.7 (`--prandtl`), as for air |
| Length of the run | 60 $D / U$ (`--time`) |

The calls that set this up. The warm cylinder is `add_geometry` with `scalar=`:

```{literalinclude} ../../examples/heated_cylinder.py
:language: python
:start-at: sim = lf.Simulation(
:end-at: cylinder = sim.add_geometry(
```

`scalar_flux` gives the heat that leaves it:

```{literalinclude} ../../examples/heated_cylinder.py
:language: python
:pyobject: record
```

## Reference

The published values are for a cylinder in an unbounded stream with $Pr$ = 0.7:

- Deka and Sen (2024), tables 8 and 9: 2.463 at Re = 20, 3.278 at Re = 40 and 5.02 at Re = 100.
- Golani and Dhiman (2014), table 3: 5.09 at Re = 100.

At Re = 100 the published values are not all the same. Deka and Sen list 5.07, 5.12 and 5.26 from other authors.

## Result

![The temperature around and behind the cylinder at the end of the run](../heated_cylinder.png)

*The temperature at the end of the run of the film.*

| Re | 16 cells | 32 cells | 48 cells | 64 cells | Published |
|---|---|---|---|---|---|
| 20 | 2.520 | 2.476 | 2.454 | 2.462 | 2.463 |
| 40 | 3.394 | 3.312 | 3.271 | 3.285 | 3.278 |
| 100 | stops | 5.256 | 5.151 | 5.183 | 5.02, 5.09 |

These are the Nusselt numbers that the script prints with `--re` and `--cells`. At Re = 100 it is the mean over whole periods
of the lift; the longer run of the picture gives 5.155. At Re = 20 and 40 no vortices form, and it is the value at the end of
a run with `--time 90`. With 16 cells at Re = 100 the flow blows up and the run stops: the cells far from the cylinder are
then too large.

- **Re = 20 and 40**: within 0.4 % of the published values with 48 and 64 cells, and 0.5 and 1.0 % above them with 32.
- **Re = 100**: the script stays above both values, by 3 to 5 % with 32 cells and by 1 to 3 % with
  48 and 64. The reason is not proven. It may be the stepped edge that the temperature meets (picture above): the error
  falls slowly, and not evenly, with the cell size.
- **The flow** is inside the range that Deka and Sen list for Re = 100. Its drag coefficient is 1.35 (1.32 to 1.39) and its
  Strouhal number 0.166 (0.160 to 0.172), with 48 cells over 160 $D / U$.
- **The box** is wide enough: one twice as large changes the Nusselt number at Re = 100 by 0.3 % (32 cells).

## Run it

From the repository root, after the [installation](../getting-started/installation.md). The picture needs `matplotlib`,
the animation Pillow.

```bash
python examples/heated_cylinder.py
# the run of the film and the picture, better on a GPU
python examples/heated_cylinder.py --cells 48 --time 100 --gif heat.gif
# without vortices
python examples/heated_cylinder.py --re 40 --cells 48 --time 90
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--re` | `100` | Reynolds number $U D / \nu$ |
| `--prandtl` | `0.7` | Prandtl number $\nu / \kappa$ |
| `--cells` | `32` | cells across the cylinder |
| `--time` | `60` | length of the run in $D / U$ |
| `--gif PATH` | off | also save an animation of the temperature |

The default run takes a few minutes on a CPU. After the set-up and its progress lines it prints:

```text
Re = 100, Pr = 0.7: Nusselt number 5.256 (mean over 4 periods of the lift)
saved heated_cylinder.png
```

The run starts with a warning: `tau`, the relaxation time of the largest cells, is close to 1/2. With 32 cells or more the
runs at Re = 100 were stable; a higher Reynolds number needs more cells. The script writes `heated_cylinder.png` in the
current folder.

## References

- Deka, D. and Sen, S. (2024). A new transient higher order compact scheme for computation of flow and heat transfer in
  nonuniform polar grids. [arXiv:2403.02293](https://arxiv.org/abs/2403.02293)
- Golani, R. and Dhiman, A. K. (2014). Fluid flow and heat transfer across a circular cylinder in the unsteady flow regime.
  *The International Journal of Engineering and Science* **3**(3), 8–19.
  [Copy of the journal](https://www.slideshare.net/theijes/b0334008019)

## See also

- Guides: [a shape that is warm or gives heat](../user-guide/scalars.md#a-shape-that-is-warm-or-gives-heat), also with a
  given heat flux; [grid refinement](../user-guide/grid-refinement.md) for `refine=`;
  [physical units](../units-guide.md) for the same set-up in SI units.
- API: {py:meth}`add_geometry <lattiflow.units.Simulation.add_geometry>`,
  {py:meth}`scalar_flux <lattiflow.units.Simulation.scalar_flux>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`.
- Related: [flow past a cylinder](cylinder.md) without heat; [air between hot plates](heated_channel.md);
  [double-diffusive wake](double_diffusive_wake.md), a cylinder in water with heat and salt.
- Source: [examples/heated_cylinder.py](../../examples/heated_cylinder.py)
