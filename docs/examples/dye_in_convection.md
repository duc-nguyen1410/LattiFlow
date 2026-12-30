# Dye in convection rolls

Two drops of dye are put into a layer of fluid that is heated from below. Each drop is 20 000 particles that move with
the flow. The rolls of the convection draw the drops out into thin spirals, and no particle ever changes from one roll
to the other. In a steady flow each particle must stay on its streamline, so the script can measure how exactly it does.

![Two drops of dye are drawn out into spirals by two convection rolls](../dye_in_convection.gif)

*The dye over 40 free-fall times. Red is warm, blue is cold. Saved with `--gif` (the second command under
[Run it](#run-it)).*

## Problem formulation

The flow is that of [Rayleigh–Bénard convection](rayleigh_benard.md): a layer of height $H$ between a hot wall below and
a cold wall above, in units of $H$, the temperature difference and the free-fall speed $U$:

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \sqrt{\frac{Pr}{Ra}}\, \nabla^2 \mathbf u
     + \Bigl(T - \tfrac12\Bigr)\, \mathbf e_y, \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T
  &= \frac{1}{\sqrt{Ra\, Pr}}\, \nabla^2 T .
\end{aligned}
$$

At $Ra = 10^4$ two rolls form and become steady. Then the dye goes in. A particle at $\mathbf x_p$ has no weight and
does not act on the flow:

$$
\frac{d \mathbf x_p}{dt} = \mathbf u(\mathbf x_p, t) .
$$

| | |
|---|---|
| Domain | $0 \le x \le 2$, $0 \le y \le 1$, periodic in $x$ |
| Grid | 64 cells across the height (`--cells`): 128 × 64 cells |
| Faces `y-`, `y+` | walls at rest, $T = 1$ below and $T = 0$ above |
| Numbers | $Ra = 10^4$ (`--rayleigh`), $Pr = 0.71$ (`--prandtl`) |
| Before the dye | 80 free-fall times (`--spin-up`), until the rolls are steady |
| Dye | two drops of radius 0.12 around $(0.5, 0.25)$ and $(1.5, 0.25)$, 20 000 particles each (`--particles`) |
| Length of the run with the dye | 40 free-fall times (`--time`) |

`add_particles` takes the start points and returns the particles. `positions()` gives their places at any time:

```{literalinclude} ../../examples/dye_in_convection.py
:language: python
:start-at: "# The dye: two drops"
:end-before: def stream_function
```

A particle that leaves through a periodic side goes on outside, so that its way is not cut. The function `inside()`
brings the places back into the box.

## Reference

In a steady flow a particle moves along a line of the stream function $\psi$, with $u = \partial\psi/\partial y$ and
$v = -\partial\psi/\partial x$. So $\psi$ at the particle must not change. The script takes the difference of $\psi$
between the start and the end, divided by the largest $|\psi|$ in the layer.

## Result

![The two drops of dye at the start, after 7 and after 40 free-fall times](../dye_in_convection.png)

*The dye at three times, over the temperature.*

| Cells across the height | Mean distance from the streamline | Largest |
|---|---|---|
| 32 | 7.7 · 10⁻⁴ | 2.9 · 10⁻³ |
| 64 | 2.0 · 10⁻⁴ | 9.0 · 10⁻⁴ |
| 128 | 1.4 · 10⁻⁴ | 4.2 · 10⁻⁴ |

*Runs with 5000 particles in each drop. With the default of 20 000 the mean is the same, 2.0 · 10⁻⁴.*

No particle crossed into the other roll in any of these runs. While the dye was in it, the flow changed by less than
10⁻¹¹ of its largest speed, so it was steady.

## Run it

From the repository root, after the [installation](../getting-started/installation.md). The picture needs `matplotlib`,
the animation Pillow.

```bash
python examples/dye_in_convection.py
python examples/dye_in_convection.py --gif dye_in_convection.gif     # with the animation above
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--rayleigh` | `1e4` | Rayleigh number |
| `--prandtl` | `0.71` | Prandtl number |
| `--cells` | `64` | cells across the layer height |
| `--spin-up` | `80` | time before the dye, in free-fall times |
| `--time` | `40` | time with the dye, in free-fall times |
| `--particles` | `20000` | particles in each drop |
| `--gif PATH` | off | also save an animation of the dye |

The default run prints the set-up, a progress line about every two seconds and these results:

```text
change of the flow while the dye is in it: 8.5e-12 of the largest speed 0.366
particles off their streamline: mean 1.97e-04, largest 8.49e-04 of the largest psi
particles that crossed into the other roll: 0 of 40000
saved dye_in_convection.png
```

It writes `dye_in_convection.png` in the current folder. The check with the streamlines holds only for a steady flow. At
a larger Rayleigh number the flow may change in time, and the dye then leaves the streamlines of any one moment.

## See also

- Guides: [dye and grains](../user-guide/particles.md) for `add_particles`; [particles in the flow](../algorithms/particles.md)
  for the method.
- API: {py:meth}`add_particles <lattiflow.units.Simulation.add_particles>`,
  {py:class}`Particles <lattiflow.particles.Particles>`.
- Related: [sand and silt in convection rolls](settling_grains.md), particles with a weight;
  [Rayleigh–Bénard convection](rayleigh_benard.md); [micro mixer](micro_mixer.md), mixing without particles.
- Source: [examples/dye_in_convection.py](../../examples/dye_in_convection.py)
