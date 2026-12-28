# Convection inside a planet

The outer core of the Earth is a liquid layer between the hot inner core and the colder mantle. Gravity points
to the centre, so hot fluid rises in every direction. The script computes such a layer in the plane of the
equator. It leaves out the rotation and the magnetic field, which are important in a real core.

```{image} ../planet_core.gif
:alt: Hot plumes that rise from a hot core to a cold shell in every direction
:width: 100%
```

*Temperature in the layer, from the start to $t = 60$. Bright is hot, dark is cold.*

## Problem formulation

Lengths are in the gap between core and shell, velocities in the free-fall speed. $r_o$ is the radius of the
shell, $\mathbf e_r$ points away from the centre:

$$
\frac{D \mathbf u}{D t} = -\nabla p + \sqrt{\frac{Pr}{Ra}}\, \nabla^2 \mathbf u + \frac{r}{r_o}\, T\, \mathbf e_r, \qquad
\frac{D T}{D t} = \frac{1}{\sqrt{Ra\, Pr}}\, \nabla^2 T .
$$

| | |
|---|---|
| Domain | ring in 2D; the radius of the core is 0.35 of that of the shell |
| Grid | 32 cells over the gap (`--cells`); the walls follow the cells, in steps |
| Core and shell | walls at rest with $T = 1$ and $T = 0$ |
| Gravity | towards the centre, stronger with the radius as inside a uniform ball (`geo.radial_buoyancy`) |
| Rayleigh and Prandtl number | 10⁵ (`--rayleigh`) and 1 |
| Start | the state without flow, with a small wave that repeats five times around the centre |
| Length of the run | 60 free-fall times (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/planet_core.py
:language: python
:dedent:
:start-at: nu, kappa = (Pr / Ra)
:end-before: rest = np.log(ro
```

## Reference

The Nusselt number is the heat through the layer over that of conduction alone. Two checks are exact:

- At $Ra$ = 100 nothing moves, and $Nu$ = 1.
- In the mean over a long time as much heat passes the inner half of the layer as the outer half.

## Result

| $Ra$ | $Nu$, inner half | $Nu$, outer half | Exact |
|---|---|---|---|
| 100 | 1.0082 | 1.0062 | 1 |
| 10⁵ | 4.024 | 4.016 | both the same |

There is no reference for the value 4.02 at $Ra$ = 10⁵.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/planet_core.py
```

With the animation at the top of this page:

```bash
python examples/planet_core.py --gif planet_core.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `32` | cells over the gap |
| `--rayleigh` | `1e5` | Rayleigh number |
| `--time` | `60` | length of the run in free-fall times |
| `--gif PATH` | off | also save an animation of $T$ |

The default command prints, after its progress lines:

```text
Ra = 100: Nu = 1.0082 in the inner half, 1.0062 in the outer half (exact 1)
Ra = 100000: Nu = 4.024 in the inner half, 4.016 in the outer half (mean of the second half of the run)
saved build/planet_core.png
```

It takes about 5 s on 16 threads of a CPU.

## See also

- [Ready formulas](../user-guide/ready-formulas.md#the-earths-mantle-geo): the add-on `geo`.
- [Domains](../user-guide/domains.md): rings, bends and pipes, also with walls that are not in steps.
- Related: [convection in the Earth's mantle](mantle_convection.md), [Rayleigh-Bénard convection](rayleigh_benard.md).
- Source: [examples/planet_core.py](../../examples/planet_core.py)
