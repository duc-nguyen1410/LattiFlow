# Dam break

A column of water stands in the corner of a tank. At time 0 nothing holds it any more: it falls, and a thin tongue of
water runs along the floor. The script computes the water and the air as two fluids and compares the front of the water
with the measurements of Martin & Moyce (1952), in 2D or, with `--width`, in 3D between two side walls.

![A column of water falls and runs along the floor of a tank as a thin tongue](../dam_break.gif)

*The water at a Reynolds number of 4000, with 128 cells across the width of the column. Only the cells around the surface
are that small. Saved with `--gif` (the second command under [Run it](#run-it)).*

```{note}
Two-phase flow with a moving interface is an experimental feature: see the
[feature status](../feature-status.md).
```

## Problem formulation

The column has the width $a$ = 57.15 mm (2¼ inches) and the height $2a$. It stands at the left wall of a tank that is
$8a$ long and $3a$ high, with air above it and beside it. The front of the water is at the distance $z$ from the left
wall. As in the measurements, the results are

$$
Z = \frac{z}{a}, \qquad T = t\, \sqrt{\frac{2 g}{a}}, \qquad Re = \frac{U a}{\nu}, \qquad U = \sqrt{2 g a},
$$

with the kinematic viscosity $\nu$ of the water. $U$ is 1.06 m/s, and $T = 1$ is 0.054 s.

The equations are those of the [rising bubble](rising_bubble.md#problem-formulation): the Navier–Stokes equations with
the density and the viscosity of the fluid at each point, the surface tension and the weight of both fluids, and the
conservative Allen–Cahn equation for the phase field, which is 1 in the water and 0 in the air.

| | |
|---|---|
| Domain | $8a \times 3a$ = 457 mm × 171 mm |
| Grid | 32 cells across $a$ (`--cells`): 256 × 96 cells, double precision |
| Faces | walls at rest (no slip) on all four sides |
| Densities | air 1.2 kg/m³, water 1000 kg/m³ |
| Viscosity of the water | $\nu = U a / Re$, with $Re$ = 500 (`--reynolds`) |
| Viscosity of the air | 100 $\nu$ (kinematic) |
| Surface tension | 0.072 N/m |
| Gravity | 9.81 m/s² |
| Interface | 4 cells wide, moved by finite volumes (`scheme="weno5"`) |
| Time step | $U$ is 0.02 cells per time step |
| Length of the run | $T$ = 4 (`--time`), which is 0.22 s |

**This is not real water.** Real water has a Reynolds number of about 61 000 in this tank. There the run breaks up, and the
script stops with a message. So it takes the Reynolds number from you and makes the water more viscous. More cells allow a larger one. These
runs reached the end:

| Cells across $a$ | Largest Reynolds number that ran |
|---|---|
| 32 | 1500 |
| 64 | 2000 |
| 128 | 4000 |

The kinematic viscosity of real air is about 15 times that of water. The script takes 100 times, which keeps the surface
smooth.

The set-up in the script:

```{literalinclude} ../../examples/dam_break.py
:language: python
:start-at: sim = lf.Simulation(
:end-at: sim.set_phase(
```

`set_phase` gets the distance to the surface of the column, positive in the water.

## Reference

Martin & Moyce (1952) measured how columns of water of several sizes collapse on a floor. The script holds 16 points from
their table 2, for a column of this width that is twice as high as wide. The measurements could not see the start of the
motion. The authors set $T = 1.19$ at the point where $Z = 1.44$, and the script shifts its own times in the same way.

The front of a run is the largest $x$ with a phase of 1/2 in the lowest $0.4\,a$ of the tank, found between two cells; in 3D
in the plane in the middle of the channel.

## Result

![The water at three times, and the position of its front beside the measured points](../dam_break.png)

*The default run. Left: the water at three times. Right: the front against the measurements.*

| Reynolds number | Cells across $a$ | Front against the measurements: on average | at most |
|---|---|---|---|
| 500 | 32 | −4.9 % | −7.9 % |
| 500 | 64 | −5.1 % | −8.1 % |
| 1500 | 32 | −4.0 % | −6.4 % |
| 2000 | 64 | −3.9 % | −6.2 % |
| 4000 | 128 at the surface (`--adaptive`) | −3.5 % | −5.9 % |
| 500, in 3D | 32 | −6.8 % | −10.9 % |

*Up to $Z = 5$. A minus means that the computed front is behind.*

- **Smaller cells alone change little:** at $Re$ = 500 the average difference goes from −4.9 to −5.1 % with twice as many
  cells.
- **A larger Reynolds number brings the front closer** to the measurements, but it stays behind.
- **No water is lost:** its amount is the same at the end, to round-off.

Some air stays under the tongue, in small light spots at the floor.

### In three dimensions

With `--width 1` the tank is a channel as wide as the column, $a$, with a wall at rest on each side.

![Water in a narrow channel at three times, and the position of its front in 2D and in 3D beside the measured points](../pictures/dam_break_3d.png)

*The water at three times, seen from the right and from above: $Re$ = 500, 32 cells across $a$. Bottom right: the front in the
middle of the channel, the front of the 2D run, and the measurements.*

The side walls hold the water back. At $T$ = 4 the front is at $Z$ = 4.75 in the middle of the channel and at 4.1 at the walls;
in 2D it is at 5.00. So the 3D run is further behind the measurements: 6.8 % on average, 10.9 % at most. The width is our
choice, not that of the channel of the measurements.

## Run it

From the repository root, after the [installation](../getting-started/installation.md). The picture needs `matplotlib`,
the animation Pillow.

```bash
python examples/dam_break.py
```

The finest run of the table, for a GPU, with the animation at the top of this page. `--adaptive` puts the small cells only
around the surface, in blocks that follow it:

```bash
python examples/dam_break.py --reynolds 4000 --cells 128 --adaptive \
    --device gpu --gif dam_break.gif
```

It takes 32 s on a workstation GPU, the default run 20 s on 8 CPU threads.

The run in 3D, with 0.8 million cells. It took about three minutes on a workstation GPU that other programs used too. The
picture that it saves shows the plane in the middle of the channel.

```bash
python examples/dam_break.py --width 1 --device gpu
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--reynolds` | `500` | Reynolds number $\sqrt{2 g a}\, a / \nu$ of the water |
| `--cells` | `32` | cells across the width of the column; with `--adaptive` those at the surface |
| `--time` | `4` | length of the run in $T$ |
| `--width` | off | run in 3D, in a channel of this width (in units of $a$) between two side walls |
| `--adaptive` | off | adaptive refinement: small cells only around the surface |
| `--max-level` | `2` | with `--adaptive`: how often the cell size is halved up to the surface |
| `--gif PATH` | off | also save an animation |

The default run prints a warning that the relaxation time is close to 0.5. It belongs to this case, whose viscosity is as
small as these cells allow. Then come the set-up, a progress line about every two seconds and these results:

```text
front at T = 4.00: Z = 5.002; the amount of water changed by +0.0e+00 %
front against Martin & Moyce, up to Z = 5.00: -4.9 % on average, -7.9 % at most
saved build/dam_break.png
```

## References

Martin, J. C. & Moyce, W. J. (1952). Part IV. An experimental study of the collapse of liquid columns on a rigid
horizontal plane. *Philosophical Transactions of the Royal Society of London A* **244**, 312–324.
[doi:10.1098/rsta.1952.0006](https://doi.org/10.1098/rsta.1952.0006)

## See also

- Guides: [two-phase flow](../user-guide/two-phase.md) for `add_phase_field`; the
  [multiphase guide](../multiphase-guide.md) for the model;
  [small cells only around the interface](../user-guide/two-phase.md#small-cells-only-around-the-interface).
- API: {py:meth}`add_phase_field <lattiflow.units.Simulation.add_phase_field>`,
  {py:meth}`set_gravity <lattiflow.units.Simulation.set_gravity>`,
  {py:meth}`set_phase <lattiflow.units.Simulation.set_phase>`,
  {py:meth}`set_adaptive_refinement <lattiflow.units.Simulation.set_adaptive_refinement>`.
- Related: [rising bubble](rising_bubble.md), [a drop on a wall](drop_on_a_wall.md),
  [Rayleigh–Taylor instability](rayleigh_taylor.md).
- Source: [examples/dam_break.py](../../examples/dam_break.py)
