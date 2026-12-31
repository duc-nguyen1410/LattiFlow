# Ready formulas for your field

Blood, mud, plankton, the sea: each field has its well-known laws. LattiFlow brings the
common ones as ready functions, in SI units.

```{image} ../pictures/ready_formulas.png
:alt: Twelve fields with a small sketch each, the name of the module and the terms it gives: blood, paint and mud, water and air, chemistry, populations, patterns, the sea surface, the mantle, wind and smoke, heating, packed beds, small channels
:width: 100%
:target: ../_images/ready_formulas.png
```

*The twelve fields. The coloured words say which term of the equations a module gives, in
the colours of [the picture of the terms](own-terms.md). Click the picture to enlarge it.*

- Each function returns a value or a formula that you pass to a call such as
  `sim.set_viscosity` or `sim.set_reaction`. The last column of each table says which.
- The code below shows the lines that matter. Each picture comes from a complete script
  that you can run.
- Your law is missing? [Write it yourself](own-terms.md): these modules do the same, in
  plain Python.

## Blood: `bio`

The viscosity of blood falls when it is sheared, and the heart pushes it in beats. The
walls of the vessels are rigid.

```python
from lattiflow import bio

sim.set_viscosity(bio.carreau())
heart = bio.pulse(mean=(0.1, 0.0), period=0.9)
sim.set_boundary("x-", "velocity", velocity=heart)
```

| Function | Gives | For |
|---|---|---|
| `carreau()`, `casson()` | viscosity of blood by two laws | `set_viscosity` |
| `pulse(mean, period)` | a flow that beats, also from a measured curve | `velocity=` of an inlet |
| `womersley(radius, period, viscosity)` | the Womersley number: below about 1 the flow follows the pressure at once |  |

```{image} ../blood_vessel.png
:alt: Left: steady profiles of three laws, on the exact lines
:width: 100%
```

*Left: steady profiles of three laws, on the exact lines. Middle: the speed over one
beat. Right: the viscosity in a vessel of 2 mm with a narrow part; it is high where the
blood is hardly sheared.
Script: [blood_vessel.py](../examples/blood_vessel.md).*

Constants: Y. I. Cho, K. R. Kensey, Biorheology 28, 241 (1991) for `carreau`; one healthy
donor of Farrington et al., Rheologica Acta (2023),
[doi 10.1007/s00397-023-01402-2](https://doi.org/10.1007/s00397-023-01402-2) for `casson`.
Blood differs from person to person: give your own values. For research and teaching,
not for medical decisions.

## Paint, mud and polymers: `rheology`

Fluids whose viscosity depends on the shear rate. The constants belong to one material:
take them from a measurement.

```python
from lattiflow import rheology

mud = rheology.bingham(yield_stress=2.0, viscosity=0.02, density=1200.0,
                       smoothing=1.0)
sim.set_viscosity(mud)

y, u = rheology.channel_flow(mud, height=0.1, acceleration=1.0)   # exact
```

| Function | Gives | For |
|---|---|---|
| `power_law(...)` | thinner (n < 1) or thicker (n > 1) when sheared | `set_viscosity` |
| `cross(...)`, `carreau(...)` | from `mu_zero` at rest to `mu_inf` at a high shear rate | `set_viscosity` |
| `bingham(...)`, `herschel_bulkley(...)`, `casson(...)` | flows only above a yield stress | `set_viscosity` |
| `channel_flow(law, height, acceleration)` | the exact steady profile between two plates, for each of these laws |  |

```{image} ../yield_stress_channel.png
:alt: Channel flow of four fluids
:width: 60%
```

*Channel flow of four fluids. The circles of the run lie on the exact lines (largest
error 0.29 %). With a yield stress the middle moves as a plug.
Script: [yield_stress_channel.py](../examples/yield_stress_channel.md).*

The solid part below the yield stress is replaced by a very viscous fluid
(T. C. Papanastasiou, J. Rheol. 31, 385, 1987). A larger `smoothing` is closer to a solid.

## Water, air, glycerine and oil: `materials`

Density, viscosity and the other properties at your temperature.

```python
import lattiflow as lf
from lattiflow import materials

water = materials.water(293.15)                  # 20 °C, in kelvin
sim = lf.Simulation((0.1, 0.02), ref_length=0.02, cells=64, ref_velocity=0.01,
                    viscosity=water.viscosity, density=water.density)
sim.add_scalar(water.diffusivity, name="T", expansion=water.expansion)
```

| Function | Gives | For |
|---|---|---|
| `water(temperature)` | liquid water, 273 to 372 K | `Simulation`, `add_scalar` |
| `air(temperature, pressure)` | dry air, 200 to 600 K | the same |
| `glycerine(temperature)` | density and viscosity of pure glycerine, 273 to 373 K | the same |
| `oil(temperature, viscosity_40, viscosity_100, density)` | an oil from the two viscosities on its data sheet | the same |

```{image} ../water_layer.png
:alt: A layer of water, 1 cm high and heated from below: two rolls carry the heat
:width: 75%
```

*A layer of water, 1 cm high and heated from below: two rolls carry the heat.
Script: [water_layer.py](../examples/water_layer.md).*

For a temperature in kelvin, give this temperature as the
[reference](scalars.md#give-a-large-constant-part-as-the-reference) of the scalar,
`add_scalar(..., reference=293.15)`. Otherwise let the scalar be the difference to it.

Sources: water, IAPWS SR6-08 (2011); air, ideal gas with Sutherland's law; glycerine,
N.-S. Cheng, Ind. Eng. Chem. Res. 47, 3285 (2008) and A. Volk, C. J. Kähler, Exp. Fluids
59, 75 (2018); oil, Walther's equation as in ASTM D341.

## Chemistry: `chemistry`

Substances that react where the flow brings them together.

```python
from lattiflow import chemistry

rates = chemistry.combine(k=5.0, a="a", b="b")      # a + b -> product
for name, rate in rates.items():
    sim.set_reaction(name, rate)
```

| Function | Gives | For |
|---|---|---|
| `combine(k, a, b)` | a + b → product: the rate of every scalar | `set_reaction` |
| `arrhenius(factor, activation_energy, reactants)` | a rate that grows with the temperature, in kelvin | `set_reaction` |
| `decay`, `second_order`, `michaelis_menten` | the ready laws of `lf.reactions`, the fastest on a GPU | `set_reaction` |

```{image} ../stirred_reaction.png
:alt: Left: a, stirred
:width: 100%
```

*Left: a, stirred. Middle: the product, stirred. Right: the product at rest. Stirring makes
3.28 times as much of it.
Script: [stirred_reaction.py](../examples/stirred_reaction.md).*

## Populations and plankton: `ecology`

Populations that grow, eat and drift with the flow. Every population is a scalar.

```python
from lattiflow import ecology

rates = ecology.predator_prey(growth=1.0, capacity=1.0, attack=2.0,
                              half_saturation=0.4, conversion=0.5, mortality=0.4)
for name, rate in rates.items():
    sim.set_reaction(name, rate)
```

| Function | Gives | For |
|---|---|---|
| `logistic(r, capacity)` | growth up to a capacity | `set_reaction` |
| `predator_prey(...)` | prey that grows and predators that get full | `set_reaction` |
| `plankton(...)` | plankton, its nutrient, and light that fades with the depth | `set_reaction` |

```{image} ../plankton_bloom.png
:alt: Plankton in still water (left) and with slow rolls (right), which bring new nutrient into the light
:width: 100%
```

*Plankton in still water (left) and with slow rolls (right), which bring new nutrient into
the light.
Script: [plankton_bloom.py](../examples/plankton_bloom.md).*

The constants belong to one species: take them from a measurement.

## Patterns and fronts: `patterns`

Reactions that make spots, stripes, swinging colours and fronts.

```python
from lattiflow import patterns

for name, rate in patterns.gray_scott(feed=0.02, kill=0.059).items():
    sim.set_reaction(name, rate)
```

| Function | Gives | For |
|---|---|---|
| `gray_scott(feed, kill)` | spots and stripes | `set_reaction` |
| `brusselator(a, b)` | a chemical clock; it swings by itself for b > 1 + a² | `set_reaction` |
| `fisher(r)` | a front that spreads | `set_reaction` |
| `fisher_speed(r, diffusivity)` | its speed after a long time, 2 √(r D) |  |

```{image} ../gray_scott.png
:alt: Spots that divide: the Gray-Scott reaction, started from one square
:width: 60%
```

*Spots that divide: the Gray-Scott reaction, started from one square.
Script: [gray_scott.py](../examples/gray_scott.md).*

Gray-Scott: J. E. Pearson, Science 261, 189 (1993).

## The sea surface: `ocean`

Wind, waves and cooling at the top of the sea, and the density of seawater and fresh water.

```python
from lattiflow import ocean

sim.set_boundary("z+", "free_slip", stress=(ocean.wind_stress(10.0), 0.0))
sim.set_stokes_drift(ocean.stokes_drift(amplitude=0.8, wavelength=60.0,
                                        surface=40.0))   # z of the water surface
```

| Function | Gives | For |
|---|---|---|
| `wind_stress(speed)` | stress of the wind on the water, 4 to 25 m/s | `stress=` of a boundary |
| `stokes_drift(amplitude, wavelength)` | drift of a wave on deep water | `set_stokes_drift` |
| `surface_flux(heat_flux)` | cooling or heating of the surface, from W/m² | `scalar=` with `scalar_bc="flux"` |
| `seawater_density(...)`, `seawater_expansion(...)` | density of seawater, and how it changes with heat and salt | `expansion=` of a scalar |
| `buoyancy(gravity, temperature, salinity)` | the weight of the water from its real density, below | `acceleration=` of `set_body_force_field` |
| `freshwater_density(temperature)` | density of fresh water from 0 to 10 °C, largest at 4 °C | plots and checks |
| `density_ratio(...)`, `turner_angle(...)`, `flux_ratio(...)` | the numbers of double diffusion from differences or fluxes of heat and salt | your results |

Ice on the sea: [flat ice that melts slowly](ice.md#flat-ice-that-melts-slowly). Ice in a lake: [fresh water is heaviest at 4
°C](ice.md#fresh-water-is-heaviest-at-4-c).

```{image} ../ocean_surface.png
:alt: Left: vertical speed near the surface, in bands along the wind
:width: 100%
```

*Left: vertical speed near the surface, in bands along the wind. Right: the mean current and
the Stokes drift over the depth.
Script: [ocean_surface.py](../examples/ocean_surface.md).*

**Water as it is.** `expansion=` makes the density a straight line in temperature and salinity. That is enough for
small differences, but not near 4 °C, where fresh water is heaviest, or in polar seas. `ocean.buoyancy` puts
the density itself into the force:

```python
# temperature in °C and salt in g/kg, both without expansion=
sim.add_scalar(1.4e-7, name="T", reference=2.0)
sim.add_scalar(1.0e-9, name="S", reference=34.0, scheme="weno5")
# temperature=, salinity=: water of about the mean density, without buoyancy
sim.set_body_force_field(acceleration=ocean.buoyancy(
    (0.0, -9.81), temperature=2.0, salinity=34.0))
```

Without `salinity=` it is fresh water, and only the temperature is read. Between 0 and 8 °C take `temperature=6.0`: at 4 °C,
the mean temperature, water is heaviest, and the force would have a [large constant part](own-terms.md#a-buoyancy-water-that-is-heaviest-at-4-c).

```{image} ../cold_water.png
:alt: Temperature in a box with 0 degrees above and 8 below: warm water convects in the lower part, a cold layer lies calmly at the top
:width: 60%
```

*Fresh water between 0 °C above and 8 °C below. The black line is at 4 °C.
Script: [cold_water.py](../examples/cold_water.md).*

Sources: wind stress, W. G. Large, S. Pond, J. Phys. Oceanogr. 11, 324 (1981); density of seawater,
F. Roquet et al., J. Phys. Oceanogr. 45, 2564 (2015); density of fresh water, B. Gebhart, J. C. Mollendorf, Deep-Sea
Res. 24, 831 (1977), with the constants of Q. Wang et al., J. Fluid Mech. 870, 718 (2019).

## The Earth's mantle: `geo`

Slow flow of rock: hot rock flows more easily, and gravity can point to a centre.

```python
from lattiflow import geo

sim.add_scalar(kappa, name="T", buoyancy=geo.radial_buoyancy(1.0, centre=(0.5, 0.5)))
sim.set_viscosity(geo.viscosity(nu, contrast=100.0, cold=0.0, hot=1.0))
```

| Function | Gives | For |
|---|---|---|
| `viscosity(viscosity, contrast, cold, hot)` | viscosity that is `contrast` times smaller in hot than in cold rock | `set_viscosity` |
| `radial_buoyancy(strength, centre)` | gravity towards a centre, for a disc, a ring or a ball | `buoyancy=` of a scalar |

```{image} ../mantle_convection.png
:alt: Temperature in a square of rock, hot below and cold above
:width: 100%
```

*Temperature in a square of rock, hot below and cold above. This run has one viscosity
everywhere (right); `--contrast 10` lets it fall with the temperature.
Script: [mantle_convection.py](../examples/mantle_convection.md).*

The Nusselt number is 4.897, against 4.884 in the benchmark of B. Blankenbach et al.,
Geophys. J. Int. 98, 23 (1989).

## Wind and smoke: `atmosphere`

Air near the ground: slow at the ground, faster above.

```python
from lattiflow import atmosphere

wind = atmosphere.log_wind(5.0, height=10.0, roughness=0.03, dim=2)
sim.set_boundary("x-", "velocity", velocity=wind)
smoke = atmosphere.smoke_source(1.0, centre=(20.0, 5.0), radius=1.0)
sim.set_scalar_source("smoke", field=smoke)
```

| Function | Gives | For |
|---|---|---|
| `log_wind(speed, height, roughness)` | wind profile over ground of a given roughness | `velocity=` of an inlet |
| `power_wind(speed, height, exponent)` | the same as a power of the height, 1/7 over open flat land | `velocity=` of an inlet |
| `smoke_source(rate, centre, radius)` | a round source that releases an amount per second | `field=` of `set_scalar_source` |

```{image} ../smoke_plume.png
:alt: Smoke from a source above a building of 8 m, 40 s after the start
:width: 100%
```

*Smoke from a source above a building of 8 m, 40 s after the start. The run shows the
wake; it is not a forecast.
Script: [smoke_plume.py](../examples/smoke_plume.md).*

## Heating and cooling: `energy`

Heat in watts instead of degrees per second.

```python
from lattiflow import energy, materials

water = materials.water(300.0)
hot = energy.wall_flux(500.0, water)                       # W/m²
sim.set_boundary("y-", "wall", scalar=hot, scalar_bc="flux")
sim.set_scalar_source("T", rate=energy.heating(2e4, water))   # W/m³
```

| Function | Gives | For |
|---|---|---|
| `wall_flux(heat_flux, fluid)` | a heated wall, from W/m² | `scalar=` with `scalar_bc="flux"` |
| `heating(power, fluid)` | heat released in the fluid, from W/m³ | `rate=` of `set_scalar_source` |
| `channel_nusselt(...)` | the Nusselt number along a channel; `NUSSELT_CHANNEL` holds the exact values far from the inlet |  |

```{image} ../heated_channel.png
:alt: Air between two hot plates: the temperature, and the Nusselt number along the channel
:width: 100%
```

*Air between two hot plates: the temperature, and the Nusselt number along the channel. Near
the outlet it is 7.576, exact 7.541.
Script: [heated_channel.py](../examples/heated_channel.md).*

## Filters and packed beds: `porous`

A bed of grains, from the size of the grains. The single grains are not resolved.

```python
import numpy as np
from lattiflow import porous

# the corners of the bed, in metres
bed = np.array([(0.15, 0.0), (0.35, 0.0), (0.35, 0.1), (0.15, 0.1)])
sim.add_geometry(bed, **porous.ergun(porosity=0.4, diameter=0.02))
sim.set_reaction("c", porous.in_bed(lambda c: -0.1 * c, x=(0.15, 0.35)))
```

| Function | Gives | For |
|---|---|---|
| `ergun(porosity, diameter)` | resistance of a bed of spheres | `add_geometry`, `add_porous` |
| `kozeny_carman(porosity, diameter)` | the same for slow flow | `add_geometry`, `add_porous` |
| `in_bed(rate, x, y, z)` | a reaction inside a box only | `set_reaction` |

```{image} ../packed_bed.png
:alt: Pressure (left) and concentration (right) along a reactor; grey is the bed
:width: 100%
```

*Pressure (left) and concentration (right) along a reactor; grey is the bed. The pressure
falls by 73.8 Pa, exact 74.0 Pa.
Script: [packed_bed.py](../examples/packed_bed.md).*

Source: S. Ergun, Chem. Eng. Prog. 48, 89 (1952).

## Small channels: `microfluidics`

Channels of some micrometres: slip at the wall, resistance and mixing.

```python
from lattiflow import microfluidics

slip = microfluidics.slip_length(68e-9)      # mean free path of the gas
sim.set_boundary("y-", "partial_slip", slip_length=slip)
```

| Function | Gives | For |
|---|---|---|
| `slip_length(mean_free_path)` | slip of a gas at a wall | `slip_length=` with `"partial_slip"` |
| `pressure_drop(flow_rate, width, height, length, viscosity)` | pressure drop of a channel with a rectangular cross section |  |
| `mixing_index(scalar)` | 0 for two separate streams, 1 for one mixed stream |  |
| `two_streams(...)` | exact solution for two streams that mix by diffusion |  |

```{image} ../micro_mixer.png
:alt: Two streams in a channel 100 µm high, and how well they are mixed along it
:width: 100%
```

*Two streams in a channel 100 µm high, and how well they are mixed along it.
Script: [micro_mixer.py](../examples/micro_mixer.md).*
