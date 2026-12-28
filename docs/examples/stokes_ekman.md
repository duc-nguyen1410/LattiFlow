# Wind-driven layer with the Stokes drift of the waves

The wind pushes the surface of the sea, and the rotation of the Earth turns the current away from the wind. Waves
add a drift of their own, the Stokes drift. The script computes the steady current without and with the waves
and compares both with exact profiles.

```{image} ../stokes_ekman.png
:alt: Profiles of the mean current of a wind-driven layer without and with the Stokes drift, next to the exact ones
:width: 100%
```

*The mean current over the depth, without and with the drift of the waves, next to the exact profiles.*

## Problem formulation

Lengths are in the depth $H$, velocities in $U = \tau / (\rho \sqrt{\nu f})$, the speed that this wind gives the
surface of a deep layer. $\mathbf u$ is the mean current plus the Stokes drift $\mathbf u_s$ (Craik-Leibovich equations):

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u = -\nabla p - \mathbf f_{\text{eff}} \times \mathbf u
+ \nu \nabla^2 \mathbf u - \nu \frac{d^2 \mathbf u_s}{dz^2}, \qquad \mathbf f_{\text{eff}} = \left(0, -\frac{du_s}{dz}, f\right) .
$$

| | |
|---|---|
| Domain | a layer of the depth 1; the flow depends on the height alone, so the box is 4 cells wide and periodic |
| Grid | 32 cells over the depth (`--cells`) |
| Surface | flat, with the wind stress along $x$ |
| Bottom | wall at rest |
| Reynolds number | $U H / \nu$ = 4 (`--reynolds`) |
| Ekman number | $\nu / (f H^2)$ = 1/18 (`--ekman`) |
| Stokes drift | $u_s = \exp(4 (z - 1))$: 1 at the surface (`--drift`), wavenumber 2 (`--wavenumber`) |
| Length of the run | 20 $H / U$ for each case (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/stokes_ekman.py
:language: python
:dedent:
:start-at: sim = lf.Simulation((4 * d, 4 * d, 1.0)
:end-before: print(sim)
```

## Reference

The steady mean current has an exact solution: the Ekman layer, plus a part that the drift adds. The function
`exact()` of the script holds both; the [guide](../source-sponge-guide.md#83-example-the-ekman-layer-with-waves) derives them.

## Result

| Case | Current at the surface, along and across the wind | Exact | Largest error over the depth |
|---|---|---|---|
| Wind alone | 0.6381, -0.7032 | 0.6380, -0.7032 | 0.040 % |
| With the drift of the waves | 0.1195, -0.9049 | 0.1189, -0.9051 | 0.079 % |

"At the surface" is the middle of the uppermost cell. The errors are in per cent of the largest speed.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/stokes_ekman.py
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `32` | cells over the depth |
| `--time` | `20` | length of each run in $H / U$ |
| `--reynolds` | `4` | $U H / \nu$ |
| `--ekman` | `1/18` | $\nu / (f H^2)$ |
| `--drift` | `1` | Stokes drift at the surface, $U_s / U$ |
| `--wavenumber` | `2` | $k H$ of the waves |

The default command prints, after its progress lines:

```text
Re = 4, E = 0.05556: viscosity 0.25, Coriolis parameter 4.5, wind stress 1.0607, Ekman depth 0.3333 H
surface current wind alone: (0.6381, -0.7032) U at z = 0.9844 H, exact (0.6380, -0.7032)
surface current with the drift: (0.1195, -0.9049) U at z = 0.9844 H, exact (0.1189, -0.9051)
largest error of the Eulerian mean, of its largest speed: wind alone 3.99e-04, with the drift 7.85e-04
saved stokes_ekman.png
```

It takes about 20 s on one thread of a CPU.

## See also

- [Wind and waves on a flat surface](../source-sponge-guide.md#8-wind-and-waves-on-a-flat-surface): the calls, the method
  and its validation.
- Related: [the top of the sea](ocean_surface.md), [Langmuir turbulence](langmuir_turbulence.md).
- Source: [examples/stokes_ekman.py](../../examples/stokes_ekman.py)
