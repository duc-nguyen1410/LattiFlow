# Ice in a current

Warm salty water flows over ice. The water at the ice gets cold and fresh, and this layer gets thicker along the way. So the
ice melts fast where the water arrives, and more slowly further on. This page compares the melting along the ice with a
separate solution of the same equations: with 128 cells across the water it is right to 0.1 % on average.

![Two pictures of the water above the ice, coloured by temperature and by salinity: a cold and a fresh layer at the ice get thicker along the current, and the fresh one is thinner. A chart of the melting rate along the ice: it falls with the distance, and the dots of LattiFlow lie on the line of the separate solution](ice_current.png)

*(a), (b) The water above the ice; the white arrows are the current. Salt spreads more slowly than heat, so its layer is
thinner. (c) How fast the ice melts along its surface.*

## Problem formulation

The water fills the gap of height $H$ between flat ice below and a lid above. The lid moves with the speed $U$. Between
them the speed of the water is a straight line, a linear shear: $u = U y / H$. The water comes in on the left with the
temperature $T_w$ and the salinity $S_w$. There is no gravity in this case. When nothing changes in time any more, the
temperature obeys

$$
U\,\frac{y}{H}\,\frac{\partial T}{\partial x} = \kappa\,\nabla^2 T ,
$$

and the salinity $S$ the same equation with its own diffusivity $\kappa_S$. Three conditions on the ice give its temperature
$T_i$, the salinity $S_i$ of the water on it, and the melting rate $m$:

- $T_i = -0.057\, S_i$: the surface is at its melting point, which falls with the salt.
- $L\, m = \kappa\, \partial T / \partial y$: the heat that arrives there melts the ice.
- $S_i\, m = \kappa_S\, \partial S / \partial y$: the salt that arrives there brings the fresh meltwater to the salinity $S_i$.

The surface stays where it is, and the volume of the meltwater is left out. So this is a check of the numerics: real ice in
sea water of 2 °C melts some per cent more slowly ([table](../user-guide/ice.md#flat-ice-that-melts-slowly)).

| | |
|---|---|
| Péclet number | $U H / \kappa$ = 500 |
| Heat and salt | heat spreads $\kappa / \kappa_S$ = 10 times as fast as salt (in sea water about 190 times) |
| Water that comes in | $T_w$ = 2 °C, $S_w$ = 35 g/kg |
| Latent heat | $L$ = 80 K, that of ice over the heat capacity of water |
| Viscosity | $\nu$ = 0.02 $U H$; it does not matter here, because a linear shear keeps its shape |
| Box | $2H$ long; the water comes in at $x = 0$ and goes out at $x = 2H$ |
| Grid | 64 cells across the height (`--cells`); the salinity by finite volumes (`weno5`) |
| Length of the run | 60 $H / U$ (`--time`) |

These lines of the script set it up. `add_ice` with the name of a face makes [flat
ice](../user-guide/ice.md#flat-ice-that-melts-slowly), whose surface stays where it is:

```{literalinclude} ice_current.py
:language: python
:start-at: sim = lf.Simulation(
:end-at: melting_point=lambda S
:dedent: 4
```

After the run `sim.melting_rate("y-")` has one value for each cell along the ice.

## Reference

**A separate solution.** The script [ice_current_reference.py](ice_current_reference.py) solves the equations above with
finite volumes on 560 × 280 cells that get smaller towards the ice and the inlet. It uses SciPy and no part of LattiFlow. With
half as many cells in each direction the melting rate changes by less than 0.01 %.

**A formula.** While the layers are thin, they grow with the cube root of the distance (Lévêque 1928), and the melting rate
is

$$
m(x) = \frac{\kappa\,(T_w - T_i)}{\Gamma(4/3)\; L} \left( \frac{U}{9\,\kappa\,H\,x} \right)^{1/3} .
$$

Here $T_i$ is −1.65 °C all along the ice; it follows from the three conditions above. Eight times as far from the inlet the ice
melts half as fast, and a current twice as fast melts 26 % more ice. The formula leaves out that heat also spreads along the
current. In this case it gives 6 % too little at $x = 0.25\,H$ and 1 % too little at $1.5\,H$.

## Result

Melting rate compared with the separate solution, for $0.25\,H < x < 1.75\,H$:

| Cells across the height | 64 | 128 | 256 |
|---|---|---|---|
| Difference on average | +0.30 % | +0.11 % | +0.04 % |
| Largest difference | 1.7 % | 0.4 % | 0.2 % |

In the water that comes in, with 35 g/kg, ice would melt at −2.0 °C. But the meltwater makes the water on the ice fresher, 28.3
to 28.8 g/kg in the reference. So the surface of the ice has −1.6 °C.

**Take the mean of two neighbouring cells**, as the table does. Close to the inlet the values of single cells jump up and
down around it. With 64 cells they are up to 7.5 % off in the range of the table, with 128 cells 0.4 %. The jumps come from the
lattice scheme of the temperature: when the diffusivity is small, it hardly damps [patterns from cell to
cell](../scalar-porous-guide.md#7-pitfalls-and-debugging). They fade with the number of cells from the inlet. The script takes
`lattice_velocity=0.1`, which makes them smaller: with the default 0.05 single cells were up to 42 % off with 64 cells.

## Run it

From the repository root, after the [installation](../getting-started/installation.md). The picture needs `matplotlib`.

```bash
python docs/ice/ice_current.py
# the numbers and the picture of this page
python docs/ice/ice_current.py --device gpu --cells 64 128 256
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `64` | cells across the height; several numbers for several runs |
| `--time` | `60` | length of a run in $H / U$ |

The default command prints

```text
64 cells: melting rate 3.960e-04 at x = 1, 48 s
  off the reference: +0.30% on average, -0.08% to +1.66%
  single cells: -4.4% to +7.5%
formula for thin layers: -1.65 degrees and 28.89 g/kg on the ice
  at x = 0.25 it gives 0.936 of the reference
  at x = 0.50 it gives 0.970 of the reference
  at x = 1.00 it gives 0.986 of the reference
  at x = 1.50 it gives 0.991 of the reference
saved ice_current.png
```

This took 48 s on 8 threads of a CPU. The reference is stored beside the script. To make it again (30 s, needs SciPy):

```bash
python docs/ice/ice_current_reference.py
```

## References

- A. Lévêque, Les lois de la transmission de chaleur par convection, *Annales des Mines* **13**, 201-299, 305-362,
  381-415 (1928).

## See also

- [Flat ice that melts slowly](../user-guide/ice.md#flat-ice-that-melts-slowly): sea water under ice in SI units, with plumes.
- [Melting ice](../examples/melting_ice.md): ice whose surface moves, against two papers.
- [The method](../algorithms/ice.md#flat-ice).
- API: {py:meth}`add_ice <lattiflow.units.Simulation.add_ice>`,
  {py:meth}`melting_rate <lattiflow.units.Simulation.melting_rate>`.
- Source: [docs/ice/ice_current.py](ice_current.py)
