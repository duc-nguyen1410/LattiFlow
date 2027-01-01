# Melting ice

Ice lies on warm water. The water that it cools gets heavy and sinks in plumes, and warm water rises in its place and
melts more ice. The shape of the ice is not given: it follows from the heat that arrives. The page ends with the same
calls against two published papers.

![Ice above warm water: cold plumes sink from the ice, warm water rises between them, and the surface of the ice becomes wavy](../melting_ice.gif)

*Ice above warm water. Cold plumes sink from the ice, warm water rises between them, and the surface becomes wavy (black
line). Blue is cold, red is warm. Saved with `--gif` (the second command under [Run it](#run-it)).*

## Problem formulation

A box of height $H$ and length $2 H$ holds water at the temperature 1 and, above $0.6\,H$, ice at its melting
point 0. No heat goes through the walls. Lengths are in units of $H$, and speeds in units of the free-fall speed
$U = \sqrt{g \beta\, \Delta T\, H}$ ($\beta$: thermal expansion of water), about that of cold water that
sinks through the box without friction:

$$
\frac{D\mathbf u}{Dt} = -\nabla p + \sqrt{\frac{Pr}{Ra}}\; \nabla^2 \mathbf u + (T - R\,S)\, \mathbf e_y ,
$$

$$
\frac{DT}{Dt} = \kappa \nabla^2 T, \qquad \kappa = \frac{1}{\sqrt{Ra\,Pr}} .
$$

At the surface of the ice the water is at rest and at the melting point, and the heat that arrives melts the ice. With
the speed $V$ at which the surface moves into the ice, and $n$ the direction from the water into the ice:

$$
\mathbf u = 0, \qquad T = T_m, \qquad L\, V = -\kappa \frac{\partial T}{\partial n} .
$$

| | |
|---|---|
| Rayleigh number | $Ra$ = 10⁶ (`--rayleigh`) |
| Prandtl number | $Pr$ = 7 (`--prandtl`), that of water |
| Latent heat | $L$ = 4 (`--latent-heat`), divided by the heat capacity and the temperature difference: 80 K / 20 K for water of 20 °C |
| Faces | walls below and above, without heat through them; periodic in $x$ |
| Surface of the ice at the start | $0.6\,H$, with waves of about 1 % of $H$ |
| Grid | 128 × 64 cells (`--cells`, across the height) |
| Length of the run | 60 free-fall times $H / U$ (`--time`) |
| Salt | none ($R$ = 0, `--salinity`) |

The density is a straight line in the temperature here. Real fresh water is heaviest at 4 °C: see [a bar of ice in such
water](../user-guide/ice.md#fresh-water-is-heaviest-at-4-c) and the example [cold water under ice](cold_water.md).

The script says with a function where the ice is at the start, and sets the temperature with it:

```{literalinclude} ../../examples/melting_ice.py
:language: python
:start-at: def ice(x, y)
:end-at: sim.set_scalar(lambda x, y
```

Then one call makes that region ice, which melts and freezes from now on:

```python
sim.add_ice(ice, temperature="T", latent_heat=args.latent_heat)
```

## Result

![The temperature at the start, after 15 and after 60 free-fall times. The black line is the surface of the ice](../melting_ice.png)

*The temperature at three times.*

| Cells across the height | 64 (default) | 96 | 128 |
|---|---|---|---|
| Ice that melted in 60 $H / U$ | 17.50 % | 17.05 % | 17.74 % |

The three grids agree within 4 %, but the values do not come closer to each other step by step. The waves at the start
are only about one cell high, so every grid starts with a slightly different ice, and the plumes form at other places.

Two checks hold on every grid. The heat of water and ice together, with the latent heat, changes by about 10⁻¹² of its
value. And the ice took the heat that the water lost: the script prints 1.0000 for their ratio.

## With salt

`--salinity R` puts salt into the water: $S$ = 1 at the start, and salt spreads ten times more slowly than heat. $R$ is
the density that the salt adds over the density that the heat takes away. The ice melts at $T_m = -0.1\,S$. It holds no
salt, so its melt water is fresh.

![Three boxes after 60 free-fall times: in fresh water and with R = 0.5 cold plumes sink from the ice; with R = 2 cold fresh water lies as a layer under the ice. Below, the salinity of the two salty boxes and the ice that melted over time](../pictures/melting_ice_salt.png)

*After 60 $H / U$, with 96 cells across the height: temperature above, salinity below. The ice is white.*

| Ice that melted in 60 $H / U$ | $R$ = 0 | $R$ = 0.5 | $R$ = 2 |
|---|---|---|---|
| 64 cells across the height | 17.50 % | 18.16 % | 15.37 % |
| 96 cells | 17.05 % | 17.89 % | 15.33 % |
| 128 cells | 17.74 % | 18.72 % | 15.25 % |

Cold makes the melt water heavy, and the missing salt makes it light. The two are equal at $R$ = 1. With $R$ = 0.5 the
cold wins: the melt water sinks as in fresh water, and a little more ice melts. With $R$ = 2 the salt wins: the melt
water stays under the ice and keeps the warm water away, so less ice melts.

Plumes sink with $R$ = 2 too, but the flow is weaker: its largest speed at the end is 0.07 $U$, against 0.17 $U$ in
fresh water. Heat spreads faster than salt, so the water below the melt water gets cold and keeps its salt. That makes
it heavy: it sinks and takes some melt water with it.

## Against two papers

The example itself has no published twin. The same calls were checked with two papers, both with a warm plate below, a
cold plate above, a Rayleigh number of 10⁶ and a Prandtl number of 1. There the melting ends by itself, when the ice
hands on to the cold plate all the heat that it gets from the water.

![Three long boxes with rolls in the water and a wavy surface of the ice above them, and two charts: the height of the water rises and stays near the line of the paper; from melting and from freezing it ends at nearly the same height](../ice/ice_two_papers.png)

*(a) to (c) The temperature at the end. The black line is the surface of the ice. (d), (e) The mean height of the water
over time, in units of length² / diffusivity. Dashed: the height that follows from the Rayleigh number at the end in the
first paper, and from the formula of the second.*

**Toppaladoddi (2021)** computed case (a) with 1200 × 300 cells, also with a lattice Boltzmann method:

| | 640 × 160 cells | 1280 × 320 cells | Paper |
|---|---|---|---|
| Nusselt number at the end | 15.87 (−2.5 %) | 16.09 (−1.1 %) | 16.27 |
| Rayleigh number of the water at the end | 6.31 · 10⁶ | 6.31 · 10⁶ | about 6.5 · 10⁶ |

The Rayleigh number of the water is formed with its mean height. It grows from 10⁶ because the water gets deeper as the
ice melts.

**Purseed et al. (2020)** put the melting point in the middle between the two plates. In their runs melting and freezing
end at nearly the same height of the water, and here too:

| Mean height of the water | Start | End, 720 × 80 cells | End, 1440 × 160 cells |
|---|---|---|---|
| (b) ice melts | 0.1 | 0.866 | 0.867 |
| (c) water freezes | 0.9 | 0.849 | 0.849 |
| Formula (17) of the paper | | 0.866 | 0.866 |

The paper names a reason for such a small difference between melting and freezing: the number of rolls is not the same in
every run. Here 7 pairs of rolls remain in (b) and 5 in (c).

That (b) is so close to the formula is partly luck. The formula takes the ice as flat and the Nusselt number as
$0.27\, Ra^{1/4}$, with the Rayleigh number of the water. In the runs the water brings about 15 % (b) and 7 % (c) more
heat than that, which makes the ice thinner. But the ice is wavy and lets about 14 % (b) and 21 % (c) more heat through
than flat ice, which makes it thicker. In (b) the two nearly cancel, in (c) the second wins.

The script [docs/ice/two_papers.py](../ice/two_papers.py) runs the three cases, prints the numbers and draws the
picture. Each case has 640,000 steps, so use a GPU. It runs in single precision; double precision raises the Nusselt
number of (a) by 0.2 %.

```bash
python docs/ice/two_papers.py --device gpu
```

## Run it

From the repository root, after the [installation](../getting-started/installation.md). The picture needs `matplotlib`,
the animation Pillow.

```bash
python examples/melting_ice.py
# with the animation above
python examples/melting_ice.py --gif melting_ice.gif
# salty water, on a GPU
python examples/melting_ice.py --salinity 2 --cells 96 --device gpu
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--rayleigh` | `1e6` | Rayleigh number $Ra$ |
| `--prandtl` | `7` | Prandtl number $Pr$ |
| `--latent-heat` | `4` | latent heat $L$ |
| `--salinity` | `0` | $R$, the density added by the salt over that lost by the heat |
| `--cells` | `64` | cells across the height |
| `--time` | `60` | length of the run in $H / U$ |
| `--gif PATH` | off | also save an animation |

The default command prints, after its progress lines:

```text
ice melted: 17.50 % (largest speed 0.193)
heat for the melting over heat lost by the water: 1.0000
total heat: changed by 8.3e-13 of its value
saved melting_ice.png
```

It takes about a minute on four threads of a CPU that other programs used too.

## References

- S. Toppaladoddi, Nonlinear interactions between an unstably stratified shear flow and a phase boundary,
  *J. Fluid Mech.* **919**, A28 (2021), [doi:10.1017/jfm.2021.396](https://doi.org/10.1017/jfm.2021.396),
  [arXiv:2008.10043](https://arxiv.org/abs/2008.10043).
- J. Purseed, B. Favier, L. Duchemin and E. W. Hester, Bistability in Rayleigh–Bénard convection with a melting
  boundary, *Phys. Rev. Fluids* **5**, 023501 (2020),
  [doi:10.1103/PhysRevFluids.5.023501](https://doi.org/10.1103/PhysRevFluids.5.023501),
  [arXiv:2002.03710](https://arxiv.org/abs/2002.03710).

## See also

- [Ice that melts and freezes](../user-guide/ice.md): all arguments, ice on a lake in SI units, small cells only at the
  ice.
- [The method](../algorithms/ice.md).
- API: {py:meth}`add_ice <lattiflow.units.Simulation.add_ice>`, {py:meth}`liquid_fraction
  <lattiflow.units.Simulation.liquid_fraction>`, {py:meth}`scalar_flux <lattiflow.units.Simulation.scalar_flux>`.
- Related: [cold water under ice](cold_water.md), [Rayleigh–Bénard convection](rayleigh_benard.md), [salt
  fingers](salt_fingers.md).
- Source: [examples/melting_ice.py](../../examples/melting_ice.py)
