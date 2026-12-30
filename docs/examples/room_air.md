# Air in a room with two people

Fresh air enters a room through a slot under the ceiling and leaves through a slot in the other wall. Two
people breathe out CO2. The script computes how much of it the leaving air carries, and how much is in the
air that the people breathe. The run is 2D: a cut along a room that is 2 m deep. The air has one temperature,
so the rise of warm breath is left out.

```{image} ../room_air.png
:alt: CO2 in a room with two people, highest around their mouths and in the swirl on the left, with the paths of the air
:width: 100%
```

*CO2 above that of the fresh air, in parts per million (ppm), and the paths of the air. The blue dots are the
mouths of the two people. The air enters at the top left and leaves at the bottom right.*

## Problem formulation

The equations of the flow with the CO2 $c$, as a fraction of the volume above that of the fresh air, and its
source $q$ at the two mouths:

$$
\frac{\partial c}{\partial t} + \mathbf u \cdot \nabla c = \nu_t \nabla^2 c + q(\mathbf x) .
$$

| | |
|---|---|
| Domain | room of 5 m × 2.5 m, 2 m deep; the side walls are solid blocks with a slot |
| Grid | 64 cells over the height (`--cells`) |
| Inlet | slot of 0.31 m just under the ceiling, 0.05 m/s (`--speed`), $c = 0$ |
| Outlet | slot of the same size near the floor, or under the ceiling with `--outlet high`; `pressure_extrapolated` |
| People | two round spots 1.2 m above the floor; each releases 5·10⁻⁶ m³/s of CO2 (0.3 litres per minute, a person at rest) |
| Mixing | $\nu_t$ = 10⁻³ m²/s for momentum and CO2. It stands for the turbulence, which the grid does not resolve: an assumption to change for a real room |
| Length of the run | 12 times the 13 minutes that the fresh air needs to fill the room (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/room_air.py
:language: python
:start-at: sim = lf.Simulation(x=(-wall
:end-before: fill = length * height
```

## Reference

In a steady state the air that leaves carries away all that the people breathe out:

$$
c_{\text{outlet}} = \frac{\text{CO2 that the people breathe out}}{\text{flow rate of the air}} .
$$

This holds for every position of the slots. There is no reference for the CO2 inside the room.

## Result

| Outlet | CO2 in the outlet | Exact | Mean between 1.0 and 1.8 m above the floor |
|---|---|---|---|
| near the floor (default) | 333.9 ppm | 336.3 ppm | 273 ppm |
| under the ceiling (`--outlet high`) | 334.0 ppm | 336.3 ppm | 369 ppm |

All values are above that of the fresh air. The outlet carries the same CO2 in both cases, as it must. What the
people breathe depends on the position of the slots.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/room_air.py
```

With the outlet under the ceiling:

```bash
python examples/room_air.py --outlet high
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `64` | cells over the height of the room, a multiple of 16 |
| `--speed` | `0.05` | speed in the slot (m/s) |
| `--outlet` | `low` | `low` or `high` |
| `--time` | `12` | length of the run, in the time that the fresh air needs to fill the room |

The default command prints, after its progress lines:

```text
fresh air for each person 16 litres per second, the room is filled once in 13 minutes
CO2 above the fresh air: in the outlet 333.9 ppm (exact 336.3), mean between 1.0 and 1.8 m 273 ppm
saved build/room_air.png
```

It takes about 11 s on 16 threads of a CPU.

## See also

- [Write your own terms](../user-guide/own-terms.md): sources and reactions as Python functions.
- Related: [smoke behind a building](smoke_plume.md), [a river](river_outfall.md).
- Source: [examples/room_air.py](../../examples/room_air.py)
