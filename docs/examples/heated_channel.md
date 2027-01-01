# Air between hot plates

Cold air flows between two hot plates and warms up. The script computes how well the plates heat the air, as
the Nusselt number along the channel, and checks the heat balance.

```{image} ../heated_channel.png
:alt: Temperature of air that warms up along a channel with hot walls, and the Nusselt number that falls to the exact value 7.541
:width: 100%
```

*Temperature along the channel, and the Nusselt number with the exact value far from the inlet (dashed).*

## Problem formulation

The flow is laminar and enters with its parabolic profile. The temperature does not act back on it:

$$
\begin{gathered}
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T = \kappa \nabla^2 T, \\
Nu(x) = \frac{2 H\, q(x)}{\lambda\,(T_w - T_b(x))},
\end{gathered}
$$

with the mean heat flux $q$ of the two walls, the conductivity $\lambda$ of air and the bulk temperature $T_b$, the
mean of $T$ weighted with the velocity.

| | |
|---|---|
| Domain | 10 cm × 1 cm |
| Grid | 24 cells across the channel (`--cells`) |
| Air | `materials.air` at the mean of the two temperatures: Prandtl number 0.708 |
| Reynolds number | 50 with the mean speed and $2H$ (`--reynolds`): 0.0388 m/s |
| Inlet | parabolic profile, 293 K |
| Walls | at rest, 303 K |
| Scalar | $T$ − 293 K, not the temperature itself |

The calls that set this up:

```{literalinclude} ../../examples/heated_channel.py
:language: python
:start-at: air = materials.air(
:end-before: runner.Runner(sim
```

## Reference

Far from the inlet the Nusselt number of a channel with walls at one temperature is 7.541 (Shah and
London 1978).

## Result

| | LattiFlow | Reference | Difference |
|---|---|---|---|
| Nusselt number one height before the outlet | 7.576 | 7.541 | 0.5 % |
| heat that the air takes up | 2.690 W per m | 2.749 W per m given by the walls | 2.2 % |

With 48 cells (the second command below) the Nusselt number is 7.556, 0.2 % from the reference.

The two amounts of heat are from the same run: one from the temperature of the air, one from the flux at the
walls, both between one height behind the inlet and one height before the outlet.

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/heated_channel.py
```

Twice as many cells:

```bash
python examples/heated_channel.py --cells 48
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `24` | cells across the channel |
| `--reynolds` | `50` | mean speed times twice the height over nu |
| `--time` | `4` | length of the run, in the time that the mean flow needs for the channel |

The default command prints, after its progress lines:

```text
mean speed 0.0388 m/s, Pr = 0.708
Nu = 7.5756 near the outlet (exact 7.541)
heat taken up by the air 2.690 W per m, heat from the walls 2.749 W per m
saved build/heated_channel.png
```

It takes about 5 s on 8 threads of a CPU.

## References

- R. K. Shah and A. L. London, Laminar Flow Forced Convection in Ducts, Academic Press (1978).

## See also

- [Ready formulas](../user-guide/ready-formulas.md#heating-and-cooling-energy): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [warm cylinder in a cool stream](heated_cylinder.md); [water between two plates](channel_physical.md).
- Source: [examples/heated_channel.py](../../examples/heated_channel.py)
