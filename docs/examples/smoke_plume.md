# Smoke behind a building

The wind near the ground is slower than higher up. Here it meets a building, and a source above the roof
releases smoke. The run is 2D and uses a larger viscosity than that of air: it shows the wake, it is not a
forecast.

```{image} ../smoke_plume.png
:alt: Smoke from a source above a building, carried away by the wind and rolled up in the wake
:width: 100%
```

*Smoke after 40 s. The building is 8 m high; the wind comes from the left.*

## Problem formulation

The equations of the flow with the smoke $s$ and its source $q$:

$$
\frac{\partial s}{\partial t} + \mathbf u \cdot \nabla s = \nu \nabla^2 s + q(\mathbf x) .
$$

| | |
|---|---|
| Domain | 120 m × 40 m |
| Grid | 48 cells over the height (`--cells`) |
| Inlet | logarithmic wind, 5 m/s at 10 m over grass (roughness 0.03 m) |
| Outlet, top, ground | `pressure_extrapolated`, free slip, wall at rest |
| Building | 10 m wide and 8 m high, 30 m behind the inlet |
| Source | 1 m²/s of smoke, a round cloud of the radius 1.5 m, 5 m above the roof |
| Viscosity | 0.1 m²/s for air and smoke, and the Smagorinsky model |
| Length of the run | 40 s (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/smoke_plume.py
:language: python
:start-at: wind = atmosphere.log_wind
:end-before: frames, amount
```

## Reference

Before the first smoke reaches the outlet, after about 15 s, all of it must be in the box: 1 m²/s times
the time. There is no reference for the shape of the plume.

## Result

| Time | Smoke in the box over the released amount |
|---|---|
| 9 s | 99.92 % |
| 40 s | 79.84 %, the rest has left through the outlet |

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/smoke_plume.py
```

With an animation:

```bash
python examples/smoke_plume.py --gif build/smoke_plume.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `48` | cells over the height of the box |
| `--time` | `40` | length of the run (s) |
| `--gif PATH` | off | also save an animation of the smoke |

The default command prints, after its progress lines:

```text
t = 9.0 s: 99.92 % of the released smoke is in the box
t = 40.0 s: 79.84 %
saved build/smoke_plume.png
```

It takes about 4 s on 8 threads of a CPU.

The script also warns that the relaxation time is close to 0.5 (the Smagorinsky model keeps this run stable)
and that the Smagorinsky model is experimental.

## See also

- [Ready formulas](../user-guide/ready-formulas.md#wind-and-smoke-atmosphere): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [flow around a cylinder](cylinder.md).
- Source: [examples/smoke_plume.py](../../examples/smoke_plume.py)
