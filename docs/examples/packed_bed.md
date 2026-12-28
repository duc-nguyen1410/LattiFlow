# A reactor filled with grains

Water with a dissolved substance flows through a bed of grains, and the substance reacts there. The grains
are not resolved: the script takes the resistance of the bed from the diameter of the grains. It compares the
pressure and the concentration with exact values.

```{image} ../packed_bed.png
:alt: Pressure and concentration along a box with a bed of grains: the pressure falls along the bed and the substance is used up
:width: 100%
```

*Pressure and concentration along the box. Grey: the bed. Circle: the exact concentration behind it.*

## Problem formulation

In the bed the flow feels the drag of the grains, and the substance $c$ reacts with the rate $k c$. The flow is
the same at every height, so only the direction $x$ matters:

$$
\begin{gathered}
-\frac{\partial p}{\partial x} = \frac{\mu}{K}\,u + \frac{F \rho}{\sqrt K}\,u^2, \\
u\,\frac{\partial c}{\partial x} = D\,\frac{\partial^2 c}{\partial x^2} - k\,c .
\end{gathered}
$$

Permeability $K$ and drag factor $F$ come from the diameter of the grains by the equation of Ergun (1952).

| | |
|---|---|
| Box | 50 cm long, the bed from 15 cm to 35 cm |
| Grid | 100 cells along the box (`--cells`) |
| Grains | 2 cm (`--grain`), porosity 0.4 (`--porosity`): $K$ = 4.741 × 10⁻⁷ m² |
| Flow | water at 20 °C, 2 cm/s per area (`--speed`); the Reynolds number of a grain is 399 |
| Reaction | $k$ = 0.1 1/s (`--rate`), only in the bed |
| Spreading | $D$ = 10⁻⁴ m²/s |

The pressure drop is some hundred times $\rho u^2$. A small time step (`lattice_velocity=0.005`) keeps the
density constant.

The calls that set this up:

```{literalinclude} ../../examples/packed_bed.py
:language: python
:start-at: water = materials.water(293.15)
:end-before: runner.Runner(sim
```

## Reference

The slope of the pressure is the first equation above. The concentration behind a bed of the length $L$ is

$$
\begin{gathered}
\frac{c}{c_{\text{in}}} = \frac{4 a\, e^{P/2}}{(1 + a)^2\, e^{a P / 2} - (1 - a)^2\, e^{-a P / 2}}, \\
P = \frac{u L}{D}, \qquad a = \sqrt{1 + \frac{4 k D}{u^2}} .
\end{gathered}
$$

## Result

| | LattiFlow | Exact |
|---|---|---|
| slope of the pressure in the bed | 368.99 Pa/m | 369.79 Pa/m |
| concentration behind the bed | 0.3765 | 0.3765 |

```{warning}
The steps of the pressure at both ends of the bed are not physical. The total pressure drop between the inlet
and the outlet comes out too small by the factor of the porosity ([known issue 48](../known-issues.md)). Use the
slope inside the bed, as the script does.
```

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/packed_bed.py
```

A faster reaction:

```bash
python examples/packed_bed.py --rate 0.3
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `100` | cells along the box |
| `--grain` | `0.02` | diameter of the grains (m) |
| `--porosity` | `0.4` | volume of the pores over the whole volume |
| `--speed` | `0.02` | flow rate per area (m/s) |
| `--rate` | `0.1` | rate constant k (1/s) |
| `--time` | `4` | length of the run, in the time that the flow needs for the box |

The default command prints, after its progress lines:

```text
permeability 4.741e-07 m2, Reynolds number of a grain 399
slope of the pressure in the bed 368.989 Pa/m (exact 369.790)
c behind the bed 0.3765 (exact 0.3765)
saved build/packed_bed.png
```

It takes about 10 s on 8 threads of a CPU.

The script also warns that the relaxation time is close to 0.5. That comes from the small time step; the flow
here is uniform and stays stable.

## References

- S. Ergun, Fluid flow through packed columns, Chemical Engineering Progress 48, 89 (1952).

## See also

- [Ready formulas](../user-guide/ready-formulas.md#filters-and-packed-beds-porous): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [channel with a porous bed](porous_channel.md).
- Source: [examples/packed_bed.py](../../examples/packed_bed.py)
