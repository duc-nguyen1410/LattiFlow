# A drop on a wall

The same drop of water, in oil, on three plates. How far it spreads depends on the material of the plate. This enters
as one number for each wall, the contact angle.

![A half disc of water on three plates: on the first it spreads, on the second it stays, on the third it draws together](../drop_on_a_wall.gif)

*From the half disc at the start to the drop at rest, for contact angles of 60°, 90° and 120°.*

## Problem formulation

A half disc of water with the radius $R$ lies on a plate at rest, in 2D. The phase field $\phi$ is 1 in the water and
0 in the oil, and the equations are those of the [rising bubble](rising_bubble.md#problem-formulation) without gravity.
At the plate the interface has a slope that belongs to the angle $\theta$, measured in the water:

$$
\frac{\partial \phi}{\partial n} = -\frac{4}{W} \cos\theta \; \phi\,(1 - \phi) ,
$$

with $n$ into the fluid and the width $W$ of the interface.

| | |
|---|---|
| Radius | $R$ = 0.1 mm |
| Oil | density 900 kg/m³, kinematic viscosity 10⁻⁵ m²/s |
| Water | density 1000 kg/m³, kinematic viscosity 10⁻⁶ m²/s |
| Surface tension | $\sigma$ = 0.03 N/m |
| Contact angle | 60°, 90° and 120° (`--angles`), one run for each |
| Domain | $6R \times 2R$, walls below and above, periodic to the sides |
| Grid | 24 cells across $R$ (`--cells`), 144 × 48 cells |
| Length of a run | 6 ms (`--time`), which is 33 times $\sqrt{\rho R^3 / \sigma}$, the time in which surface tension moves the drop |

Gravity can be left out: for a drop this small it is 3000 times weaker than the surface tension
($(\rho_w - \rho_o)\, g R^2 / \sigma$ = 3.3 · 10⁻⁴).

The set-up in the script:

```{literalinclude} ../../examples/drop_on_a_wall.py
:language: python
:start-at: sim = lf.Simulation(
:end-at: sim.set_phase(
:dedent: 4
```

## Reference

At rest the pressure jump is the same everywhere on the interface, and so is the curvature. The drop is then a part of
a circle. Its area is still that of the half disc, $\pi R^2 / 2$, so the angle alone fixes the radius $r$ of the circle:

$$
r = R \sqrt{\frac{\pi/2}{\theta - \sin\theta \cos\theta}} .
$$

The drop is then $r\,(1 - \cos\theta)$ high and $2 r \sin\theta$ wide on the wall.

| Contact angle | Radius $r$ | Height | Width on the wall |
|---|---|---|---|
| 60° | 1.599 $R$ | 0.800 $R$ | 2.770 $R$ |
| 90° | $R$ | $R$ | 2 $R$ |
| 120° | 0.788 $R$ | 1.183 $R$ | 1.365 $R$ |

## Result

![The three drops at rest](../drop_on_a_wall.png)

*The drops at the end of the runs.*

The script takes the height and the area of the water and computes the angle of the circle that has both:

| Contact angle | 12 cells across $R$ | 24 cells (default) | 48 cells | Exact |
|---|---|---|---|---|
| 60° | 58.1°, 0.795 $R$ high | 59.0°, 0.795 $R$ | 59.3°, 0.795 $R$ | 60°, 0.800 $R$ |
| 90° | 88.1°, 0.999 $R$ | 89.5°, 1.000 $R$ | 89.9°, 1.000 $R$ | 90°, 1.000 $R$ |
| 120° | 116.6°, 1.176 $R$ | 119.3°, 1.182 $R$ | 120.2°, 1.184 $R$ | 120°, 1.183 $R$ |

With 12 cells the angle is up to 3.4° too small, with 24 cells and more it is right within 1°. The interface is 4 cells
wide on every grid, so with 12 cells it is a third of the radius.

A thin drop needs more time. With `--angles 30` it is still spreading after 6 ms. At rest, after 24 ms
(`--time 0.024`), it has 28.1°. With `--angles 150` the drop at rest has 148.0°, and 150.1° with 48 cells. More angles
are in the [multiphase guide](../multiphase-guide.md#26-walls-the-contact-angle).

One angle for each wall is a simple model. On many real surfaces the edge of a drop moves only when its angle has
left a range of angles; the drop here always goes to the one angle that was given.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/drop_on_a_wall.py
# the film of this page
python examples/drop_on_a_wall.py --gif drop_on_a_wall.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `24` | cells across the radius $R$ |
| `--angles` | `60 90 120` | contact angles in degrees, one run for each |
| `--time` | `0.006` | length of each run (s) |
| `--gif` | | also save an animation under this name |

The default command prints, besides its progress lines:

```text
contact angle 60 degrees: the drop at rest has 59.0 degrees and is 0.795 R high
contact angle 90 degrees: the drop at rest has 89.5 degrees and is 1.000 R high
contact angle 120 degrees: the drop at rest has 119.3 degrees and is 1.182 R high
saved drop_on_a_wall.png
```

It takes about 14 s on 8 threads of a CPU and 6 s on a GPU (NVIDIA RTX 2000 Ada).

## References

- A. Fakhari and D. Bolster, Diffuse interface modeling of three-phase contact line dynamics on curved boundaries: A
  lattice Boltzmann model for large density and viscosity ratios, *J. Comput. Phys.* **334**, 620-638 (2017),
  [doi:10.1016/j.jcp.2017.01.025](https://doi.org/10.1016/j.jcp.2017.01.025): the condition at the wall.
- H. Liang, H. Liu, Z. Chai and B. Shi, Lattice Boltzmann method for contact-line motion of binary fluids with high
  density ratio, *Phys. Rev. E* **99**, 063306 (2019),
  [doi:10.1103/PhysRevE.99.063306](https://doi.org/10.1103/PhysRevE.99.063306).

## See also

- [The contact angle at a wall](../user-guide/two-phase.md#the-contact-angle-at-a-wall) in the user guide: which walls
  take it, how to change it during a run. The rule for the cells beside the wall:
  [multiphase guide](../multiphase-guide.md#26-walls-the-contact-angle).
- API: {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`add_phase_field <lattiflow.units.Simulation.add_phase_field>`,
  {py:meth}`set_phase <lattiflow.units.Simulation.set_phase>`.
- Related: [rising bubble](rising_bubble.md), [Rayleigh–Taylor instability](rayleigh_taylor.md).
- Source: [examples/drop_on_a_wall.py](../../examples/drop_on_a_wall.py)
