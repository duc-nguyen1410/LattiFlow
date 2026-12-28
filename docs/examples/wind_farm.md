# Wind turbines in a row

A wind turbine takes energy out of the wind, so the next one behind it stands in slower air. Here three
turbines stand in a row, 5 diameters apart. Each one is a disc that brakes the wind, not a set of turning
blades. The run is 2D, a cut at the height of the hub: the wakes recover more slowly than in 3D.

```{image} ../wind_farm.png
:alt: Wind speed around three turbines in a row, slower behind each one
:width: 100%
```

*Speed of the wind, which blows from left to right. The white lines are the three turbines.*

## Problem formulation

The equations of the flow with the force of the discs. $C$ is their thrust coefficient, $D$ their diameter:

$$
\mathbf f = -\frac{C}{2}\, |u|\, u\; \delta(x - x_i)\, \mathbf e_x \quad \text{for } |y| < D / 2 .
$$

The force depends on the speed of the wind at the disc. The script gives it as a Python function that the
solver evaluates in every cell; the disc is spread over a few cells along the wind.

| | |
|---|---|
| Domain | 28 × 20 diameters; the first turbine stands 10 diameters behind the inlet (`--upstream`) |
| Grid | 16 cells per diameter (`--cells`) |
| Turbines | 3 (`--turbines`), $D$ = 100 m, 5 diameters apart (`--distance`), $C$ = 4/3 (`--thrust`) |
| Wind | 10 m/s, density 1.2 kg/m³ |
| Outlet, sides | `pressure_extrapolated`, periodic |
| Mixing | viscosity 2.5 m²/s. It stands for the turbulence of the wind: an assumption to change for a real site |
| Length of the run | 2 times the time that the wind needs for the box (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/wind_farm.py
:language: python
:start-at: sim = lf.Simulation(x=(0.0, length)
:end-before: sim.set_velocity((wind
```

## Reference

For one disc in a wide flow without friction the momentum theory gives (Burton et al. 2011)

$$
\frac{u_{\text{disc}}}{u_{\text{wind}}} = \frac{1}{1 + C/4}, \qquad
\frac{\text{power}}{\text{power in the wind}} = \frac{C}{(1 + C/4)^3} .
$$

The largest power, 16/27 of that in the wind, is reached with $C$ = 2: the limit of Betz. There is no reference
for the second and the third turbine.

## Result

| Turbine | Speed at the disc over that of the wind | Power over that in the wind | Theory |
|---|---|---|---|
| 1 | 0.765 | 0.597 | 0.750 and 0.563 |
| 2 | 0.446 | 0.119 | |
| 3 | 0.301 | 0.037 | |

The first turbine is 2 % above the theory because the box is not wide enough. In a box that is three times as
wide, with three times the distance in front of the turbine (`--upstream 30`), it is 0.751.

The second turbine gets a fifth of the power of the first one, the third one a sixteenth. In 3D the wakes
recover faster, so a real row loses less.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/wind_farm.py
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `16` | cells per diameter |
| `--distance` | `5` | between the turbines, in diameters |
| `--turbines` | `3` | number of turbines |
| `--thrust` | `1.3333` | $C$, with the speed at the disc |
| `--upstream` | `10` | diameters from the inlet to the first turbine; the box is twice as wide |
| `--time` | `2` | length of the run, in the time that the wind needs for the box |

The default command prints, after its progress lines:

```text
turbine 1: speed at the disc 0.765 of the wind, power 0.597 of that in the wind (theory 0.750 and 0.563)
turbine 2: speed at the disc 0.446 of the wind, power 0.119 of that in the wind
turbine 3: speed at the disc 0.301 of the wind, power 0.037 of that in the wind
saved build/wind_farm.png
```

It takes about 28 s on 16 threads of a CPU.

## References

- T. Burton, N. Jenkins, D. Sharpe and E. Bossanyi, *Wind Energy Handbook*, 2nd edition, Wiley (2011),
  [doi:10.1002/9781119992714](https://doi.org/10.1002/9781119992714)

## See also

- [Write your own terms](../user-guide/own-terms.md#force-and-source-with-or-without-lfformula): forces as Python functions,
  with `lf.formula`.
- Related: [smoke behind a building](smoke_plume.md).
- Source: [examples/wind_farm.py](../../examples/wind_farm.py)
