# A layer of water heated from below

One centimetre of water lies between a warm and a cold plate. Warm water rises and cold water
sinks. The script takes viscosity, diffusivity, density and expansion of the fluid from its temperature,
so you give only the fluid and the Rayleigh number.

```{image} ../water_layer.png
:alt: Temperature and velocity arrows in a layer of water of one centimetre: warm water rises in the middle and cold water sinks at the sides
:width: 100%
```

*Temperature in kelvin, and the velocity as arrows, in water at Ra = 2 × 10⁴.*

## Problem formulation

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\frac{\nabla p}{\rho} + \nu \nabla^2 \mathbf u + g \beta\, (T - T_0)\, \mathbf e_y, \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T &= \kappa \nabla^2 T .
\end{aligned}
$$

$T$ is the temperature in kelvin and $T_0$ = 300 K. The script gives $T_0$ as `reference=` of `add_scalar`, so the
flow carries only $T - T_0$. Without it, small changes of the density would act on the whole 300 K and hide the
difference of one kelvin ([known issue 49](../known-issues.md)).

| | |
|---|---|
| Domain | 2 cm × 1 cm, periodic along the layer |
| Grid | 32 cells across the layer (`--cells`) |
| Plates | at rest; the lower one warmer by $\Delta T$ |
| Temperature difference | from the Rayleigh number, $\Delta T = Ra\, \nu \kappa / (g \beta H^3)$: 0.930 K for water at $Ra = 2 \times 10^4$ |
| Fluid | `materials.water(300)`: $\nu$ = 8.567 × 10⁻⁷ m²/s, $\kappa$ = 1.463 × 10⁻⁷ m²/s, Prandtl number 5.86 |
| Length of the run | 60 $H / U$ with $U = \sqrt{g \beta\, \Delta T\, H}$ (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/water_layer.py
:language: python
:start-at: T0, H, g = 300.0
:end-before: runner.Runner(sim
```

## Reference

The page has no value from another code for this case. The check is the heat balance: in a
steady flow the Nusselt number in the volume equals the one at the plates. For a comparison with a spectral
solution see [Rayleigh–Bénard convection](rayleigh_benard.md).

## Result

| Nusselt number | Value |
|---|---|
| in the volume | 3.0865 |
| at the plates | 3.0229 |

The two differ by 2 % with 32 cells. The heat flux through the layer is 171 W/m².

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/water_layer.py
```

The same layer filled with air:

```bash
python examples/water_layer.py --fluid air
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--fluid` | `water` | `water`, `air` or `glycerine`. Conductivity and heat capacity of glycerine are round values in the script |
| `--rayleigh` | `20000` | Rayleigh number; it sets the temperature difference |
| `--cells` | `32` | cells across the layer |
| `--time` | `60` | length of the run in H / U |

The default command prints, after its progress lines:

```text
water at 300 K: nu = 8.567e-07 m2/s, kappa = 1.463e-07 m2/s, Pr = 5.86; temperature difference 0.930 K
Nu = 3.0865 (volume average), 3.0229 (at the walls); heat flux 171.29 W/m2
saved build/water_layer.png
```

It takes about 5 s on 8 threads of a CPU.

## See also

- [Ready formulas](../user-guide/ready-formulas.md#water-air-glycerine-and-oil-materials): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [Rayleigh–Bénard convection](rayleigh_benard.md).
- Source: [examples/water_layer.py](../../examples/water_layer.py)
