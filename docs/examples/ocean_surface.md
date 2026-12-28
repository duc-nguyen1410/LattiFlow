# The top of the sea: wind, waves and cooling

A box of 40 m under the surface of the sea, in 3D. The wind pushes the water, the waves add their Stokes
drift, and the surface loses heat, so cold water sinks. The script takes all three from numbers that an
oceanographer has: wind speed, wave height and length, heat flux.

```{image} ../ocean_surface.png
:alt: Left: vertical velocity just below the surface, streaks of rising and sinking water. Right: mean current and Stokes drift against the depth
:width: 100%
```

*Left: vertical velocity just below the surface after 20 minutes. Right: mean current and
Stokes drift against the depth.*

## Problem formulation

The equations of a layer with waves (Craik and Leibovich) are in the
[guide for wind and waves](../source-sponge-guide.md#8-wind-and-waves-on-a-flat-surface).

| | |
|---|---|
| Domain | 40 m × 40 m × 40 m, periodic along the surface |
| Grid | 32 cells along each side (`--cells`) |
| Wind | 10 m/s at 10 m (`--wind`): the stress is 0.1464 Pa (Large and Pond 1981) |
| Waves | 0.8 m amplitude, 60 m length, along the wind |
| Heat flux | 400 W/m² out of the water |
| Expansion | that of seawater at 15 °C |
| Faces `z-`, `z+` | free slip; the wind stress and the heat flux act on `z+` |
| Small eddies | Smagorinsky model, viscosity 5 × 10⁻³ m²/s |
| Rotation of the Earth | none |
| Length of the run | 1200 s (`--time`) |

The scalar is the difference to 15 °C, not the temperature itself.

The calls that set this up:

```{literalinclude} ../../examples/ocean_surface.py
:language: python
:start-at: stress, flux = ocean.wind_stress
:end-before: drift = sim.stokes_drift()[0]
```

## Reference

Without rotation two totals are exact. The wind stress $\tau$ gives the water its momentum, and the heat
flux $Q$ its loss of temperature, in a layer of the depth $H$:

$$
\langle u \rangle = \frac{\tau\, t}{\rho H}, \qquad \langle T \rangle = \frac{Q\, t}{H} .
$$

They check the inputs, not the turbulence. For that see [Langmuir turbulence](langmuir_turbulence.md).

## Result

| After 1200 s | LattiFlow | Exact |
|---|---|---|
| mean current | 0.004281 m/s | 0.004281 m/s |
| cooling of the water | 0.002930 K | 0.002930 K |

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/ocean_surface.py
```

A stronger wind:

```bash
python examples/ocean_surface.py --wind 15
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `32` | cells along each side |
| `--time` | `1200` | length of the run (s) |
| `--wind` | `10` | wind speed 10 m above the sea (m/s) |

The default command prints, after its progress lines:

```text
wind stress 0.1464 Pa, Stokes drift at the surface 0.0596 m/s
mean current 0.004281 m/s (exact 0.004281)
cooling 0.002930 K (exact 0.002930)
saved build/ocean_surface.png
```

It takes about 14 s on 8 threads of a CPU.

The script also warns that the relaxation time is close to 0.5 (the Smagorinsky model keeps this run stable)
and that the Smagorinsky model and convection in 3D are experimental.

## References

- W. G. Large and S. Pond, Open ocean momentum flux measurements in moderate to strong winds, Journal of Physical Oceanography 11, 324 (1981).

## See also

- [Ready formulas](../user-guide/ready-formulas.md#the-sea-surface-ocean): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [Langmuir turbulence](langmuir_turbulence.md).
- Source: [examples/ocean_surface.py](../../examples/ocean_surface.py)
