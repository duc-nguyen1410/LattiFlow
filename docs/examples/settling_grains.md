# Sand and silt in convection rolls

Quartz grains of three sizes are spread evenly over a thin layer of water that is a little warmer at the bottom. The
sand is on the floor within seconds. The silt sinks in still water too, but here a part of it never comes down: the slow
rolls of the convection keep it up. How much stays up follows from a simple argument of Stommel (1949), and the script
prints both numbers.

![Grains of three sizes in two convection rolls: the sand falls at once, a part of the silt goes round with the water](../settling_grains.gif)

*The grains over 400 s: sand in brown, silt in purple, fine silt in blue. Pale red is warm water, pale blue is cold. Saved
with `--gif` (the second command under [Run it](#run-it)).*

## Problem formulation

A layer of water, $H$ = 1 cm high and 2 cm long, is 0.7 K warmer at the floor than at the top. With $T$ the temperature
above that of the top, in SI units:

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\frac{1}{\rho} \nabla p + \nu \nabla^2 \mathbf u - \beta\, (T - 0.35\ \mathrm K)\, \mathbf g,
     \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T &= \kappa \nabla^2 T .
\end{aligned}
$$

The Rayleigh number $g \beta\, \Delta T H^3 / (\nu \kappa)$ is $10^4$, and two steady rolls form. Then the grains go
in. A grain of diameter $d$ and mass $m$, with $m_f$ the mass of the water in its place, has the velocity $\mathbf V$:

$$
\begin{aligned}
m \frac{d\mathbf V}{dt} &= 3 \pi \rho \nu d\, \bigl(1 + 0.15\, Re^{0.687}\bigr) (\mathbf u - \mathbf V)
  + (m - m_f)\, \mathbf g \\
  &\quad + m_f \frac{D\mathbf u}{Dt}
  + \frac{m_f}{2} \Bigl( \frac{D\mathbf u}{Dt} - \frac{d\mathbf V}{dt} \Bigr), \\
Re &= \frac{|\mathbf u - \mathbf V|\, d}{\nu} .
\end{aligned}
$$

These are the drag, the weight less that of the water in its place, and the force of water that speeds up or slows
down, with the added mass ([the method](../algorithms/particles.md)). The water does not feel the grains, and the grains
do not feel each other.

| | |
|---|---|
| Domain | 2 cm × 1 cm, periodic in $x$ |
| Grid | 48 cells across the height (`--cells`): 96 × 48 cells |
| Faces `y-`, `y+` | walls at rest, 0.7 K below and 0 K above |
| Water | $\rho$ = 1000 kg/m³, $\nu$ = 10⁻⁶ m²/s, $\kappa$ = 1.43 · 10⁻⁷ m²/s, $\beta$ = 2.1 · 10⁻⁴ 1/K, $\mathbf g$ = (0, −9.81) m/s² |
| Grains | quartz, 2650 kg/m³, 64 × 32 of each size (`--grains`) |
| Before the grains | 400 s (`--spin-up`), until the rolls are steady |
| Length of the run with the grains | 400 s (`--time`) |

The three sizes, with the speed at which they sink in still water:

| | Diameter | Speed in still water |
|---|---|---|
| fine silt | 0.006 mm | 0.032 mm/s |
| silt | 0.012 mm | 0.13 mm/s |
| sand | 0.06 mm | 3.1 mm/s |

The rolls are slow: the water rises by at most 0.5 mm/s.

The grains are one call for each size. It needs the density of the water, which is given to `Simulation`, and
`set_gravity`:

```{literalinclude} ../../examples/settling_grains.py
:language: python
:start-at: n = args.grains
:end-at: "grains = {"
```

## Reference

Take a grain so small that it moves with the water and sinks through it with a fixed speed $W$. With the stream
function $\psi$ of the rolls ($u = \partial\psi/\partial y$, $v = -\partial\psi/\partial x$) its velocity is
$(u,\ v - W)$. It then moves along a line of

$$
\psi + W x .
$$

In still water these lines go straight down. In a roll some of them are closed around a point beside its centre, where
the water rises as fast as the grain sinks. A grain on a closed line goes round for good, and all others reach the floor
(Stommel 1949). The grains start evenly spread, so the share that stays up is the share of the water inside the closed
lines. The script finds the largest closed line of each roll and prints this share.

## Result

![The grains after 7, 67 and 400 s, over the temperature](../settling_grains.png)

*The grains at three times. After 7 s all the sand is on the floor.*

| Cells across the height | Silt still up | inside closed lines | Fine silt still up | inside closed lines |
|---|---|---|---|---|
| 24 | 43.8 % | 41.9 % | 73.2 % | 70.7 % |
| 48 | 43.8 % | 42.9 % | 73.2 % | 71.9 % |
| 96 | 43.8 % | 43.3 % | 73.2 % | 72.5 % |

The share of the grains is the same on all three grids. The share inside the closed lines, which the script finds on the
grid, comes closer to it with smaller cells. Of the sand nothing stays up, because it sinks six times faster than the
water rises.

A grain that touches the floor stays there. No model lifts it up again, as a strong current would.

## Run it

From the repository root, after the [installation](../getting-started/installation.md). The picture needs `matplotlib`,
the animation Pillow.

```bash
python examples/settling_grains.py
# with the animation above
python examples/settling_grains.py --gif settling_grains.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--cells` | `48` | cells across the layer height |
| `--spin-up` | `400` | time before the grains (s) |
| `--time` | `400` | time with the grains (s) |
| `--grains` | `32` | grains of each size over the height, twice as many along $x$ |
| `--gif PATH` | off | also save an animation of the grains |

The default run prints the set-up, a progress line about every two seconds and these results:

```text
the water rises by up to 0.497 mm/s
fine silt, 0.006 mm, sinks at 0.032 mm/s: 73.2 % still up after 400 s, closed lines hold 71.9 %
silt, 0.012 mm, sinks at 0.129 mm/s: 43.8 % still up after 400 s, closed lines hold 42.9 %
sand, 0.06 mm, sinks at 3.237 mm/s: 0.0 % still up after 400 s, closed lines hold 0.0 %
saved settling_grains.png
```

The speeds in these lines are those of Stokes. For the sand the drag at its Reynolds number makes it 5 % slower, as in the
table above. The script writes `settling_grains.png` in the current folder.

## References

Stommel, H. (1949). Trajectories of small bodies sinking slowly through convection cells. *Journal of Marine Research*
**8**, 24–29. [Yale repository](https://elischolar.library.yale.edu/journal_of_marine_research/701)

## See also

- Guides: [dye and grains](../user-guide/particles.md) for `add_particles`, its range and its limits;
  [particles in the flow](../algorithms/particles.md) for the forces that are kept and left out, with references;
  [heat, salt and other scalars](../user-guide/scalars.md) for the convection.
- API: {py:meth}`add_particles <lattiflow.units.Simulation.add_particles>`,
  {py:meth}`set_gravity <lattiflow.units.Simulation.set_gravity>`,
  {py:class}`Particles <lattiflow.particles.Particles>`.
- Related: [dye in convection rolls](dye_in_convection.md), particles without a weight;
  [Rayleigh–Bénard convection](rayleigh_benard.md); [plankton bloom](plankton_bloom.md).
- Source: [examples/settling_grains.py](../../examples/settling_grains.py)
