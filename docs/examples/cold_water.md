# Cold water under ice

Water is heaviest at 4 °C. Below that it gets lighter again, which is why a lake freezes from the top. This example
holds the top of a box at 0 °C, as ice does, and the bottom at 8 °C. The warm lower part convects, and a calm layer
of cold, light water stays on top of it.

![Temperature in a box of 8 cm: warm plumes rise from the bottom and run into a cold layer at the top that stays calm. A black line marks 4 degrees](../cold_water.gif)

*1.8 hours in the box, with 128 cells along each side. The black line is at 4 °C, where the water is heaviest.*

## Problem formulation

The box is closed, with walls at rest, and its side walls let no heat through. The weight of the water follows from
its temperature $T$:

$$
\frac{D\mathbf u}{Dt} = -\nabla p + \nu \nabla^2 \mathbf u + \mathbf g\,\frac{\rho(T) - \rho_4}{\rho_4} , \qquad
\frac{DT}{Dt} = \kappa \nabla^2 T ,
$$

$$
\rho(T) = \rho_4 \left(1 - a\,|T - 4|^{q}\right) ,
$$

with $T$ in °C, $a$ = 9.30 · 10⁻⁶ and $q$ = 1.895. Water at 0 °C and at 8 °C weighs the same.

| | |
|---|---|
| Rayleigh number | $g\,a\,\Delta T^q H^3 / (\nu\kappa)$ = 10⁷ (`--rayleigh`); it sets the size $H$ of the box, 7.7 cm |
| Temperatures | 0 °C at the top, 8 °C at the bottom (`--bottom`), so $\Delta T$ = 8 K |
| Water at 4 °C | $\nu$ = 1.57 · 10⁻⁶ m²/s, Prandtl number $\nu/\kappa$ = 11.57 |
| Grid | 64 × 64 cells (`--cells`); the temperature is a sharp scalar (`scheme="weno5"`) |
| Length of the run | 1600 free-fall times (`--time`), 1.8 hours. The means are taken over the second half |

A straight line for the density, `expansion=`, has no heaviest temperature. So the example gives the density of the
water itself to the force, with `ocean.buoyancy`:

```{literalinclude} ../../examples/cold_water.py
:language: python
:start-at: sim = lf.Simulation((H, H)
:end-at: sim.set_scalar(
```

`temperature=` is the water that feels no force. The script takes 6 °C (`4.0 + dT / 4`), not 4 °C as in the equation. This adds
a constant weight, which changes only the pressure in a closed box. But on the lattice pressure is density: with 4 °C the
density would change by 7 % over the height at the start, with 6 °C it changes by 1.6 %
([why this matters](../user-guide/own-terms.md#a-buoyancy-water-that-is-heaviest-at-4-c)).

## Reference

Q. Wang et al. (2019) computed this box by finite differences, with 128 × 128 points that lie closer together at the walls,
and took the means over 6000 free-fall times. Their Table 2 gives the Nusselt number at the bottom (the heat flux as a multiple
of that in water at rest), the Reynolds number and the temperature at the centre of the box.

## Result

| | 64 cells (default) | 128 cells | Published |
|---|---|---|---|
| Nusselt number at the bottom | 6.96 | 7.10 | 7.05 |
| at the top | 6.88 | 7.10 | |
| mean over the box | 6.83 | 7.13 | |
| Reynolds number, from the rms speed and $H$ | 27.3 | 28.1 | 27.1 |
| Temperature at the centre, as a part of $\Delta T$ | 0.654 | 0.647 | 0.649 |

The heat that enters at the bottom must leave at the top. The three Nusselt numbers of a run agree within 2 %, so it is
long enough.

The centre of the box has 5.2 °C. With a density that is a straight line it would have 4 °C, the mean of both plates.
Here the convecting water fills most of the box, and most of the water below 4 °C lies in the thin layer at the top.

With the bottom at 10 °C (`--bottom 10`) the box is 6.7 cm wide and more heat passes through it. 64 cells give a Nusselt
number of 9.02 at the bottom, a Reynolds number of 34.5 and 0.586 $\Delta T$ at the centre. Published are 9.21, 34.8 and 0.588.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/cold_water.py
# finer cells, and the film of this page
python examples/cold_water.py --cells 128 --device gpu --gif cold_water.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `64` | cells along each side |
| `--rayleigh` | `1e7` | Rayleigh number; it sets the size of the box |
| `--bottom` | `8` | temperature of the bottom in °C; the top has 0 °C |
| `--time` | `1600` | length of the run in free-fall times, about 4 s each |
| `--gif` | | also save an animation under this name |

The default command prints, after its progress lines:

```text
box of 7.7 cm, 8 degrees below and 0 above, largest density at 0.500 dT
Nu = 6.96 (bottom), 6.88 (top), 6.83 (volume average), Re = 27.3, middle at 0.654 dT; published: Nu = 7.05, Re = 27.1, 0.649 dT
saved build/cold_water.png
```

These numbers are from a GPU. The flow is chaotic, so the last digits differ from computer to computer: a CPU gave
Nu = 6.93, 6.87 and 6.81 with Re = 27.5. The default takes about 20 s on a CPU and 12 s on a GPU (NVIDIA RTX 2000 Ada),
the run with 128 cells 35 s on that GPU.

## References

- Q. Wang, Q. Zhou, Z.-H. Wan and D.-J. Sun, Penetrative turbulent Rayleigh–Bénard convection in two and three
  dimensions, *J. Fluid Mech.* **870**, 718-734 (2019),
  [doi:10.1017/jfm.2019.286](https://doi.org/10.1017/jfm.2019.286).
- B. Gebhart and J. C. Mollendorf, A new density relation for pure and saline water, *Deep-Sea Res.* **24**, 831 (1977),
  [doi:10.1016/0146-6291(77)90475-1](https://doi.org/10.1016/0146-6291%2877%2990475-1): the form of the density law.

## See also

- [Ice that melts in water of 4, 6 and 10 °C](../user-guide/ice.md#fresh-water-is-heaviest-at-4-c), with the same density.
- [Ready formulas](../user-guide/ready-formulas.md#the-sea-surface-ocean): the density of fresh water and of seawater, and
  the numbers of double diffusion.
- [A buoyancy of your own](../user-guide/own-terms.md#a-buoyancy-water-that-is-heaviest-at-4-c): any other density law as a function in Python.
- API: {py:func}`ocean.buoyancy <lattiflow.ocean.buoyancy>`,
  {py:func}`ocean.freshwater_density <lattiflow.ocean.freshwater_density>`,
  {py:meth}`set_body_force_field <lattiflow.units.Simulation.set_body_force_field>`.
- Related: [melting ice](melting_ice.md), [Rayleigh–Bénard convection](rayleigh_benard.md), [the top of the sea](ocean_surface.md),
  [salt fingers](salt_fingers.md).
- Source: [examples/cold_water.py](../../examples/cold_water.py)
