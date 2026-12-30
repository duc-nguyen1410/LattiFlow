# Two streams in a micro channel

In a channel as thin as a hair the flow has no vortices. Two streams side by side mix only by diffusion, and
that needs a long channel. The script computes how well they are mixed at the end.

```{image} ../micro_mixer.png
:alt: Two streams in a channel of 100 micrometres that mix slowly by diffusion, and the mixing index along the channel for walls with and without friction
:width: 100%
```

*The two streams with real walls, and the mixing index along the channel for both runs.*

## Problem formulation

$$
\frac{\partial c}{\partial t} + \mathbf u \cdot \nabla c = D \nabla^2 c, \qquad
Pe = \frac{U H}{D} .
$$

| | |
|---|---|
| Domain | 600 µm × 100 µm |
| Grid | 48 cells across the channel (`--cells`) |
| Flow | water, mean speed 1 cm/s: Reynolds number 1 |
| Péclet number | 50 (`--peclet`) |
| Walls | first run: no friction, so the speed is the same everywhere. Second run: real walls with the parabolic profile |
| The two streams | $c = 1$ below and $c = 0$ above; they meet 25 µm behind the inlet |

Before the streams meet, a fast reaction holds $c$ at 1 and 0: a use of `set_reaction` that has nothing to do
with chemistry.

The setup of one run:

```{literalinclude} ../../examples/micro_mixer.py
:language: python
:start-at:     sim = lf.Simulation((L, H)
:end-before:     runner.Runner(sim
:dedent:
```

## Reference

Without friction at the walls the steady solution is known. `microfluidics.two_streams` computes it, with
diffusion along the channel.

## Result

| | |
|---|---|
| Largest error without friction | 0.0069 (the scalar goes from 0 to 1) |
| Mixing index at the end, no friction | 0.650 |
| Mixing index at the end, real walls | 0.717 |

The index is 0 for separate streams and 1 for a mixed fluid. With weaker diffusion (the second command below) it is
0.289 without friction and 0.273 with real walls: that channel is too short.

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/micro_mixer.py
```

Weaker diffusion on a coarser grid:

```bash
python examples/micro_mixer.py --peclet 200 --cells 32
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `48` | cells across the channel |
| `--peclet` | `50` | Péclet number $U H / D$ |
| `--time` | `4` | length of a run, in the time that the flow needs for the channel |

The default command prints, after its progress lines:

```text
no friction: largest error 0.0069
mixing index at the end: 0.650 without friction, 0.717 with real walls
pressure drop of 1 cm of a square channel at this speed: 284.5 Pa
saved build/micro_mixer.png
```

It takes about 33 s on 8 threads of a CPU.

The script also warns that the relaxation time is above 2, because the Reynolds number is only 1. A smaller
`lattice_velocity` removes the warning and makes the run longer.

## See also

- [Ready formulas](../user-guide/ready-formulas.md#small-channels-microfluidics): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [a reactor filled with grains](packed_bed.md).
- Source: [examples/micro_mixer.py](../../examples/micro_mixer.py)
