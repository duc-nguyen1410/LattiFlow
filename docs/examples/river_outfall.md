# Waste water in a river

A pipe at the bank of a river releases a substance. The river carries it along and mixes it, an island parts
the stream, and bacteria remove the substance on the way. The river is seen from above, with one velocity for
the whole depth.

```{image} ../river_outfall.png
:alt: A river from above: the substance from a pipe at the bank spreads downstream past an island
:width: 100%
```

*The substance in the river, on a logarithmic scale. The flow goes from left to right; the triangle marks the
pipe, the brown ellipse is the island.*

## Problem formulation

The equations of the flow with the substance $c$, which the pipe releases ($q$) and the bacteria remove
($k\,c$):

$$
\frac{\partial c}{\partial t} + \mathbf u \cdot \nabla c = \nu_t \nabla^2 c - k\, c + q(\mathbf x) .
$$

| | |
|---|---|
| Domain | 240 m of a river that is 24 m wide and 2 m deep |
| Grid | 48 cells over the width (`--cells`) |
| Inlet | parabolic profile with the mean speed 0.5 m/s (`--speed`), $c = 0$ |
| Outlet, banks | `pressure_extrapolated`, walls at rest |
| Island | an ellipse of 24 m × 6 m, 70 m behind the inlet |
| Pipe | 10 g/s (`--release`), a round cloud of the radius 1 m, 2 m from the bank |
| Bacteria | $k$ = 10⁻³ per second (`--decay`) |
| Mixing | $\nu_t$ = 0.05 m²/s for momentum and substance. It stands for the turbulence of the river: an assumption to change for a real one |
| Length of the run | 3 times the 8 minutes that the river needs for the 240 m (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/river_outfall.py
:language: python
:start-at: sim = lf.Simulation((length, width)
:end-before: sim.set_velocity(lambda x, y
```

## Reference

In a steady state the balance must close:

$$
\text{released} = \text{removed in the river} + \text{carried out at the end} .
$$

There is no reference for the shape of the cloud.

## Result

| Released | Removed by the bacteria | Carried out at the end | Difference |
|---|---|---|---|
| 9.981 g/s | 4.502 g/s | 5.492 g/s | 0.13 % |

The released amount is a little below 10 g/s because the edge of the cloud at the pipe reaches over the bank.
At the end of the 240 m the substance is still on one side of the river: the largest value at the other bank is
0.0041 g/m³.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/river_outfall.py
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `48` | cells over the width of the river |
| `--speed` | `0.5` | mean speed (m/s) |
| `--decay` | `1e-3` | rate $k$ (1/s) |
| `--release` | `10` | what the pipe releases (g/s) |
| `--time` | `3` | length of the run, in the time that the river needs for the 240 m |

The default command prints, after its progress lines:

```text
released 9.981 g/s = removed 4.502 + carried out 5.492 g/s, difference 0.13 %
largest value at the other bank 0.0041 g/m3, all mixed it would be 0.4167 g/m3 without the bacteria
saved build/river_outfall.png
```

It takes about 11 s on 16 threads of a CPU.

## See also

- [Ready formulas](../user-guide/ready-formulas.md#chemistry-chemistry): `chemistry.decay` and other reactions, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [air in a room](room_air.md), [plankton](plankton_bloom.md).
- Source: [examples/river_outfall.py](../../examples/river_outfall.py)
