# Ice that melts and freezes

Put ice into the water with one call, `add_ice`. It melts where heat arrives, and water freezes where heat is taken away.
The water flows around the ice as it is at each moment. So you give the ice at the start, and its shape later is a
result of the run. Ice that melts very slowly can also [stay flat](#flat-ice-that-melts-slowly).

```{image} ../pictures/ice.png
:alt: Three panels. The temperature of a cell against its heat: it rises in the ice, stays at the melting point while the ice melts, and rises again in the water. A row of cells from ice to water with the share of water in each; the flow sees cells below one half as a wall. The melting point falls with the salt, freezing leaves the salt in the water and melting makes it fresher
:width: 100%
:target: ../_images/ice.png
```

*How ice melts and freezes in the cells. Click the picture to enlarge it.*

## A ball of ice in warm water

The water is at 1, the ice at its melting point 0. Cold water is heavier and sinks:

```python
import lattiflow as lf
import numpy as np

Ra, Pr = 1e5, 7.0                # Rayleigh number, Prandtl number of water
nu = (Pr / Ra)**0.5              # viscosity
kappa = (Ra * Pr)**-0.5          # diffusivity of heat

def ball(x, y):                  # where the ice is at the start
    return (x - 0.5)**2 + (y - 0.6)**2 < 0.25**2

sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=96, ref_velocity=1.0,
                    viscosity=nu, density=1.0, periodic=(True, False))
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall")
sim.add_scalar(kappa, name="T", buoyancy=(0.0, 1.0))     # warm water rises
sim.set_scalar(lambda x, y: np.where(ball(x, y), 0.0, 1.0), "T")

sim.add_ice(ball, temperature="T", latent_heat=1.0)      # your ice

start = (1 - sim.liquid_fraction()).sum()
for _ in range(4):
    sim.run(time=5.0)
    left = (1 - sim.liquid_fraction()).sum() / start
    print(f"time {sim.time:4.1f}: {100 * left:3.0f} % of the ice is left")
```

It prints

```text
time  5.0:  55 % of the ice is left
time 10.0:  32 % of the ice is left
time 15.0:  14 % of the ice is left
time 20.0:   3 % of the ice is left
```

The water beside the ice gets cold and runs down along it. It leaves the ball at the bottom, so the ice ends as a drop
with its tip down (upper row):

```{image} ../pictures/ice_ball.png
:alt: Two rows of three pictures at the times 5, 10 and 15. Top, fresh water, coloured by temperature: cold water sinks from the ball, which becomes a drop with the tip down. Bottom, salt water, coloured by salinity: the fresh meltwater rises to the top, and the ball becomes a drop with the tip up
:width: 100%
```

*Top: fresh water, blue is cold. Bottom: the same ball in [salt water](#ice-in-salt-water), dark is fresh. The ice is white.*

`sim.liquid_fraction()` is the share of water in each cell: 1 in water, 0 in ice, between them where it melts.

## What the call needs

| Argument | What it is | Ice in fresh water, 0 °C |
|---|---|---|
| first one | where the ice is at the start: a function that is true in the ice, or gives the share of ice from 0 to 1. For [flat ice](#flat-ice-that-melts-slowly) the name of a face, such as `"y+"` | |
| `temperature` | the scalar that is the temperature. Its diffusivity is that of the water | |
| `latent_heat` | heat that melts the ice, over the heat capacity of the water: a temperature | 80 K |
| `melting_point` | temperature at which ice melts and water freezes; default 0 | 0 °C |
| `conductivity` | of the ice, over that of the water; default 1 | 4.0 |
| `heat_capacity` | the same for the heat capacity per volume; default 1 | 0.45 |

The last column has rounded values.

## Ice on a lake in one cold night

The same call in metres, seconds and degrees. The water is at 0 °C, cold air keeps its surface at −10 °C, and nothing flows:

```python
import lattiflow as lf

hours, air = 12, -10.0           # hours of the night, air in deg C

sim = lf.Simulation((0.01, 0.15), ref_length=0.15, cells=60, ref_velocity=1e-4,
                    viscosity=1.8e-6, density=1000.0, periodic=(True, False))
sim.add_scalar(1.32e-7, name="T")                        # heat in water (m2/s)
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall", scalar={"T": air})

sim.add_ice(lambda x, y: 0 * x,                          # no ice at first
            temperature="T", latent_heat=80.0,           # K
            conductivity=4.0, heat_capacity=0.45)        # ice over water

sim.run(time=3600.0 * hours)
ice = 0.15 * (1 - sim.liquid_fraction()).mean()
print(f"after {hours} hours the ice is {100 * ice:.1f} cm thick")
```

It prints `after 12 hours the ice is 7.4 cm thick`. Without a flow `ref_velocity` only sets the time step.

```{image} ../pictures/ice_lake.png
:alt: The thickness of the ice over 24 hours for a surface at minus 5, minus 10 and minus 20 degrees. The dots of the runs lie on the exact curves, which rise steeply at first and then more slowly
:width: 100%
```

*The ice grows fast at first and slowly later, because the heat must go through the ice. Lines: the exact solution. The
dots of the runs lie 1.1 mm below, less than half a cell.*

## Fresh water is heaviest at 4 °C

Water that gets colder than 4 °C gets lighter again. So in a cold lake the water at the ice rises, and in a warmer one it
sinks. `buoyancy=` and `expansion=` make the density a straight line and miss this. Use the density of the water itself, with
[`ocean.buoyancy`](ready-formulas.md#the-sea-surface-ocean). Here a round bar of ice, 2 cm thick, lies in 8 cm of water:

```python
import lattiflow as lf
import numpy as np
from lattiflow import ocean

H, water = 0.08, 10.0            # height (m) and temperature (deg C)

def bar(x, y):
    return (x - H / 2)**2 + (y - H / 2)**2 < 0.01**2

sim = lf.Simulation((H, H), ref_length=H, cells=96, ref_velocity=0.005,
                    viscosity=1.57e-6, density=1000.0, periodic=(True, False))
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall")
sim.add_scalar(1.36e-7, name="T")              # without expansion=
sim.set_scalar(lambda x, y: np.where(bar(x, y), 0.0, water), "T")
sim.set_body_force_field(acceleration=ocean.buoyancy(
    (0.0, -9.81), temperature=water))          # fresh water as it is
sim.add_ice(bar, temperature="T", latent_heat=80.0)

start = (1 - sim.liquid_fraction()).sum()
sim.run(time=600.0)                            # 10 minutes
left = (1 - sim.liquid_fraction()).sum() / start
print(f"{100 * left:.0f} % of the ice is left")
```

It prints `36 % of the ice is left`. With `water = 6.0` it is 72 %, and with `water = 4.0` it is 76 %.

```{image} ../pictures/ice_heaviest.png
:alt: The same round ice after 10 minutes in water of 4, 6 and 10 degrees. In water of 4 degrees the cold water rises from the ice, in water of 10 degrees it sinks, in water of 6 degrees it does both
:width: 100%
```

*The same ice after 10 minutes in three waters. The black line is at 4 °C, where the water is heaviest. In water of 6 °C the
coldest water rises close to the ice, and water near 4 °C sinks around it. On larger ice, currents in both directions carve waves
into the surface between 5 and 7 °C ([Weady et al. 2022](https://doi.org/10.1103/PhysRevLett.128.044502)).*

- **`temperature=`** in `ocean.buoyancy`: water like this feels no buoyancy. Its density should be about the mean density of
  your water. If not, the force has a large constant part, which [changes the density on the lattice](own-terms.md#a-buoyancy-water-that-is-heaviest-at-4-c).
- **In salt water** add `salinity=` to `ocean.buoyancy`. Another law for the density: [write your own
  buoyancy](own-terms.md#a-buoyancy-water-that-is-heaviest-at-4-c).
- **On which grids**: ice of a region takes such a force on a regular grid only, [flat ice](#flat-ice-that-melts-slowly) on every
  grid.

## Ice in salt water

Salt lowers the melting point. When water freezes, its salt stays in the water beside the ice, and meltwater is fresh.
Give the salinity as a second scalar with [finite volumes](scalars.md#finite-volumes-for-a-sharp-scalar). In the script
of the ball, add these lines after those of the temperature,

```python
sim.add_scalar(kappa / 10, name="S", scheme="weno5",
               buoyancy=(0.0, -3.0))                     # salt sinks
sim.set_scalar(1.0, "S")
```

and give the salt to the ice:

```python
sim.add_ice(ball, temperature="T", salt="S", latent_heat=1.0,
            melting_point=lambda S: -0.05 * S)
```

Now 35 % of the ice is left at time 10. The fresh meltwater is light and rises, so the tip of the ice points up (lower
row of the picture above).

The melting point is a straight line that falls. For sea water in °C, with the salinity in g/kg, take
`lambda S: -0.057 * S`.

In water, salt spreads about 100 times more slowly than heat, and its layers can be thinner than your cells. Then add
`finer=2` to the call that adds the salt: only the salt gets [smaller cells](scalars.md#finer-cells-for-the-salt-alone).
In a test with ice above a warm plate the mean speed of the water was 19 % too low with 64 cells for everything, and 6 %
too low with `finer=2`, compared with 256 cells for everything. The amount of melted ice was right to 1.5 % in both runs
([all numbers](../algorithms/fine_scalar.md#accuracy)).

## Small cells only at the ice

The finest cells can follow the surface of the ice, in fresh and in salt water. In the script of the ball change the grid:

```python
sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0,
                    viscosity=nu, density=1.0, periodic=(True, False),
                    refine="adaptive")
```

`cells=32` are now the large cells, and those at the ice are four times smaller. It prints the same numbers, with 9,216
cells at the end in place of the 16,384 of a grid that is fine everywhere. A grid this small does not run faster that way.
With the lines for [salt water](#ice-in-salt-water) 35 % of the ice is left at time 10, as on the regular grid:

```{image} ../pictures/ice_blocks.png
:alt: Three pictures of the salinity around the ball of ice at the times 0.1, 5 and 10 with the outlines of the blocks. The small blocks lie around the ice, and there are fewer of them when the ice is smaller
:width: 100%
```

*The ball in salt water. Each square is a block of 16 × 16 cells, and the ice is white. The small blocks stay around the ice
while it melts.*

The fresh water that rises from the ice gets larger cells. To keep small cells at its thin edges too, name the salt:
`sim.set_adaptive_refinement(scalars={"S": 0.1})` ([how it works](grid-refinement.md#small-cells-where-a-scalar-changes-quickly)).

With boxes in `refine`, cover the whole region where ice may melt or grow: the run stops when the surface reaches larger
cells. More on the grids: [grid refinement](grid-refinement.md).

## Flat ice that melts slowly

A sheet of ice on the sea often melts so slowly that its surface moves less than one cell in the whole run. Then it need not
move at all. Name a face of the box in place of the region, and this wall is the surface of the ice:

```{image} ../pictures/ice_flat.png
:alt: Three panels. A ball of ice in the water gets smaller, and you read the share of water. Flat ice on top of the box: heat goes up to it, fresh meltwater comes down, its surface stays, and you read how fast it melts. Next to flat ice in salt water the temperature and the salinity are lower than below, and the layer of the salt is much thinner than that of the heat
:width: 100%
:target: ../_images/ice_flat.png
```

*Which ice to take, and what to read. Click the picture to enlarge it.*

Ten centimetres of sea water under ice, 1 K above its melting point:

```python
import lattiflow as lf
import numpy as np
from lattiflow import ocean

H, warm, salty = 0.10, -1.0, 35.0              # m, deg C, g/kg
a, b = ocean.seawater_expansion(warm, salty)

sim = lf.Simulation((H, H), ref_length=H, cells=64, ref_velocity=0.002,
                    viscosity=1.8e-6, density=1027.0, periodic=(True, False))
sim.set_gravity((0.0, -9.81))
sim.set_boundary("y-", "wall")
sim.add_scalar(1.3e-7, name="T", expansion=a, reference=warm)
sim.add_scalar(7e-10, name="S", expansion=b, reference=salty,
               scheme="weno5", finer=4)        # small cells for the salt
noise = np.random.default_rng(1).standard_normal
sim.set_scalar(lambda x, y: warm + 0.01 * noise(x.shape), "T")
sim.set_scalar(salty, "S")

sim.add_ice("y+", temperature="T", salt="S",   # the top is ice
            latent_heat=80.0, melting_point=lambda S: -0.057 * S)

for _ in range(4):
    sim.run(time=300.0)                        # 5 minutes
    rate = sim.melting_rate("y+").mean()       # m/s
    print(f"{sim.time / 60:2.0f} min: {rate * 86.4e6:4.1f} mm of ice per day")
```

It prints

```text
 5 min: 15.2 mm of ice per day
10 min: 11.6 mm of ice per day
15 min:  9.6 mm of ice per day
20 min:  8.3 mm of ice per day
```

In these 20 minutes 0.19 mm of ice melt. That is an eighth of a cell, so the surface can stay where it is.

The water at the ice gets cold and fresh. Fresh water is light, so it stays there as a thin layer. Heat passes this layer
faster than salt does. So the salty water below it gets cold and heavy, and sinks in plumes. Warm water takes its place, and
after 20 minutes the ice melts 1.7 times as fast as it would in water at rest:

```{image} ../pictures/ice_sea.png
:alt: Three columns for the times 2, 5 and 20 minutes. Above, the melting rate along the ice: even at first, then with deep dips, then lower. Below, the temperature of the water: a cold layer under the ice at first, then cold plumes that sink from it. Each dip of the melting rate is above a plume
:width: 100%
```

*How fast the ice melts along its surface, with the mean dashed, and the temperature of the water below it. Above a plume the
ice melts more slowly.*

- **How fast it melts**: `sim.melting_rate("y+")` has one value for each cell along the ice, in m/s. It is the mean over the
  last steps, and below 0 where water freezes. Near an inlet take the mean of two neighbouring cells, because single cells
  [jump up and down](../ice/ice_current.md#result) there.
- **The temperature and the salinity on the ice** are results. In every cell the surface is at its melting point, the heat
  from the water melts the ice, and the meltwater has no salt.
- **Heat**: `sim.scalar_flux(wall, "T")` is the heat that the ice gives to the water, so it is below 0 while the ice melts. Get
  `wall` from `wall = sim.set_boundary("y+", "wall")` before `add_ice`.
- **In fresh water** leave out `salt` and give the melting point as a number, or take the default 0.
- **Every face** can be ice, in 2D and 3D, also on [refined grids](grid-refinement.md).
- **In a current** the ice melts fastest where the water arrives: [script and check](../ice/ice_current.md).
- **The fresh layer is thin.** Take `finer=4` or a finer grid, and compare two grids. Here 128 cells melt 2 % more ice in the
  20 minutes, and the same amount in an hour.

**Up to about 1 K above the melting point.** The surface stays, and the volume of the meltwater is not added. So the ice
melts a little too fast. For water at rest the exact solutions give this error:

| Water above its melting point | 0.1 K | 1 K | 5 K |
|---|---|---|---|
| Sea water | 0.3 % | 2.3 % | 8 % |
| Fresh water | 0.1 % | 0.8 % | 4 % |

In warmer water give a region.

## Accuracy

| Check | Result |
|---|---|
| Front that melts or freezes, against the exact solution, 16 cells | 0.03 to 0.05 cells off on average |
| The same with the conductivity and heat capacity of real ice | 0.2 cells (melting) and 0.4 cells (freezing), the same part of a cell on every grid |
| The same in salt water | up to 0.06 cells |
| Heat of water and ice together | kept to round-off on a regular grid |
| Heat that convecting water brings to the ice, against a [published simulation](../examples/melting_ice.md#against-two-papers) | 2.5 % lower with 160 cells across the box, 1.1 % with 320 |
| How fast flat ice melts, against the exact solution for water at rest, 64 cells | 0.05 % off in salt water, 0.01 % in fresh water; 0.15 % when water freezes |
| How fast flat ice melts in a [current of warm salty water](../ice/ice_current.md), against a separate solution, 128 cells across the water | 0.11 % off on average, as the mean of two neighbouring cells |
| All salt | kept to round-off on a regular grid. On a refined grid it changes with the mass of the water where cells of two sizes meet, by 0.0001 % to 0.01 % in the tests |

Details and the method: [ice that melts and freezes](../algorithms/ice.md). There is no comparison with an experiment
yet.

## Limits

- **Fast freezing of salt water** makes needles of ice that are one cell thin. The grid does not resolve them; the run
  warns, and only averages over them are useful.
- **The ice does not move**, and it has the density of the water. New ice is pure: real sea ice keeps some brine.
- **For the flow a cell is ice or water**, so the wall that it sees is known to about half a cell. A flat surface at rest
  stands on an edge between two cells, so it can be half a cell off too.
- **Slow and steady runs** need double precision, the default. In single precision 1.5 % of the heat was missing between
  two plates.
- **A run with salt** cannot be saved and restarted on a regular grid. On a refined grid it can.
- **Ice of a region on a refined grid** does not work with `finer=` for the salt, a sponge layer, a drag, a rotation, and a force
  or a buoyancy that differs from cell to cell, such as the force of [water that is heaviest at
  4 °C](#fresh-water-is-heaviest-at-4-c).
- **Ice of a region** does not work in one run with other scalars, two fluids, bodies with interpolated walls (take `method="staircase"`), bodies
  that move, porous zones, particles, a source of the temperature, the adjoint and `lattiflow.ecs`. All pairs:
  [what works together](combinations.md).
- **Flat ice** has fewer limits. It does not work with two fluids, `turbulent_prandtl`, the adjoint, or ice of a region in
  the same run. No heat goes into it, so leave out `conductivity` and `heat_capacity`.

## See also

- Examples: [melting ice](../examples/melting_ice.md) above warm water, fresh or salty, and [ice in a
  current](../ice/ice_current.md).
- [Scalars and buoyancy](scalars.md) for the temperature and the salinity, and
  [ready formulas for the sea](ready-formulas.md#the-sea-surface-ocean).
- API: {py:meth}`add_ice <lattiflow.units.Simulation.add_ice>`,
  {py:meth}`liquid_fraction <lattiflow.units.Simulation.liquid_fraction>`,
  {py:meth}`melting_rate <lattiflow.units.Simulation.melting_rate>`.
