# Examples

The examples are scripts in the repository's [`examples/`](../../examples/)
folder, one for each feature of LattiFlow. Run them from the repository root
after the [installation](../getting-started/installation.md) (the Python
examples need the Python package, and `matplotlib` for the pictures). Nothing
is run when this site is built: the images below are the ones committed in
`docs/`.

Most scripts take `--device cpu` or `--device gpu`, a size option and a time
or steps option; `--help` lists the options of each. While it runs, a script
prints a progress line about every two seconds: the step, the speed in MLUPS
(million lattice updates per second), the time passed and the time left. At
the end it prints a result and saves a picture in the current folder or in
its subfolder `build/`.

The run times below are for the default settings on 8 CPU threads of a
workstation that was running other jobs at the same time. The docstring of
each script states the equations it solves and names a longer or finer run.

Some examples have a page of their own, with the problem as it is solved, the
reference it is compared with, the result, the run time and the options. Click
the picture or the title of such a card, or **Details** at its foot.

**How the inputs are given.** The scripts set the flow up with
`lattiflow.Simulation` ([units guide](../units-guide.md)): they give lengths,
speeds, the viscosity and the diffusivities, in SI units or in the units of
equations made dimensionless, and `Simulation` chooses the cell size and the
time step. A script for dimensionless equations computes the coefficient in
front of each term from the dimensionless numbers in its first lines:

```python
Ra, Pr = 1e5, 0.71
nu = (Pr / Ra) ** 0.5            # viscosity: the coefficient in front of lap u
kappa = (Ra * Pr) ** -0.5        # diffusivity: the coefficient in front of lap T
sim = lf.Simulation((4.0, 1.0), ref_length=1.0, cells=64, ref_velocity=1.0,
                    viscosity=nu, density=1.0, periodic=(True, False))
sim.add_scalar(kappa, buoyancy=(0.0, 1.0), reference=0.5, name="T")
```

**Animations.** The scripts whose flow changes in time take `--gif PATH` and
then also save an animated GIF (needs Pillow, `pip install pillow`);
`adjoint_bend.py` and `adjoint_shape.py` animate the optimization, one frame per iteration. The
animations on this page were made that way, on a GPU; the command is under
each one. The still picture of each run is next to its animation in `docs/`
(`rayleigh_benard.png` next to `rayleigh_benard.gif`).

The scripts for the adjoint and for exact coherent structures build their case
with `Simulation` and reach the feature itself through `sim.solver`, because
`Simulation` has no method for it yet.

## Flow basics and boundaries

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Lid-driven cavity
:link: cavity
:link-type: doc
:img-top: ../cavity.png
:img-alt: Speed and streamlines in a lid-driven cavity at Re = 100, and the centre-line velocity against Ghia, Ghia and Shin

A square box whose lid slides at Re = 100, run until the flow is steady.
Prints the velocity on the vertical centre line next to the table of Ghia,
Ghia & Shin (1982): the largest deviation is 0.0054 U with 64 × 64 cells.
`Simulation`, dimensionless. Run time: 5 s.

```bash
python examples/cavity.py
```
:::{card-footer}
[Details](cavity.md) · Source: [examples/cavity.py](../../examples/cavity.py)
:::
::::

::::{grid-item-card} Water between two plates, in SI units
:link: channel_physical
:link-type: doc
:img-top: ../channel_physical.png
:img-alt: Velocity of water between two plates after 3 s

Water driven by a pressure gradient between two plates 1 mm apart, given in
metres, seconds and pascals. Prints the velocity, the flow rate and the wall
shear stress next to the exact values. `Simulation`, SI units. Run time: 1 s.

```bash
python examples/channel_physical.py
```
:::{card-footer}
[Details](channel_physical.md) · Source: [examples/channel_physical.py](../../examples/channel_physical.py)
:::
::::

:::::

## Examples by field

One example for each set of [ready formulas](../user-guide/ready-formulas.md), from blood to the sea.

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Blood in a narrowed vessel
:link: blood_vessel
:link-type: doc
:img-top: ../blood_vessel.png
:img-alt: Three pictures: steady velocity profiles of three viscosity laws on their exact lines, the largest speed during one beat, and the viscosity of blood in the narrowed vessel

Blood is thinner where it is sheared. Steady profiles of three viscosity laws against the exact ones (within 0.21 %), then a beating flow through a vessel that is 40 % closed, with a drug that breaks down. SI units.
Run time: 56 s.

```bash
python examples/blood_vessel.py
```
:::{card-footer}
[Details](blood_vessel.md) · Source: [examples/blood_vessel.py](../../examples/blood_vessel.py)
:::
::::

::::{grid-item-card} Paint, polymer and mud in a channel
:link: yield_stress_channel
:link-type: doc
:img-top: ../yield_stress_channel.png
:img-alt: Velocity profiles of four fluids between two plates, symbols on the exact lines; the Bingham fluid moves as a plug in the middle

Four fluids whose viscosity depends on the shear rate: power law, Cross, Bingham and Herschel-Bulkley. Profiles between two plates within 0.29 % of the exact ones.
Run time: 10 s.

```bash
python examples/yield_stress_channel.py
```
:::{card-footer}
[Details](yield_stress_channel.md) · Source: [examples/yield_stress_channel.py](../../examples/yield_stress_channel.py)
:::
::::

::::{grid-item-card} A layer of water heated from below
:link: water_layer
:link-type: doc
:img-top: ../water_layer.png
:img-alt: Temperature and velocity arrows in a layer of water of one centimetre: warm water rises in the middle and cold water sinks at the sides

One centimetre of water, air or glycerine between a warm and a cold plate. The viscosity, the diffusivity and the expansion come from the temperature. Prints the heat flux in W/m². SI units.
Run time: 5 s.

```bash
python examples/water_layer.py
```
:::{card-footer}
[Details](water_layer.md) · Source: [examples/water_layer.py](../../examples/water_layer.py)
:::
::::

::::{grid-item-card} A reaction in stirred water
:link: stirred_reaction
:link-type: doc
:img-top: ../stirred_reaction.png
:img-alt: Three pictures: the chemical a folded by vortices, the product along the folded border, and the thin straight layers of product without stirring

Two chemicals react where they meet: a + b → product. Vortices stretch the border between them, and 3.28 times as much product forms. The total stays constant to 8e-13.
Run time: 13 s.

```bash
python examples/stirred_reaction.py
```
:::{card-footer}
[Details](stirred_reaction.md) · Source: [examples/stirred_reaction.py](../../examples/stirred_reaction.py)
:::
::::

::::{grid-item-card} Plankton that grows in the light
:link: plankton_bloom
:link-type: doc
:img-top: ../plankton_bloom.png
:img-alt: Plankton in still water as a thin layer under the surface, and in stirred water spread by rolls through the depth

Plankton eats a nutrient where there is light, near the surface. In still water it soon has no food left; slow rolls bring new nutrient up. Two scalars that react with each other.
Run time: 9 s.

```bash
python examples/plankton_bloom.py
```
:::{card-footer}
[Details](plankton_bloom.md) · Source: [examples/plankton_bloom.py](../../examples/plankton_bloom.py)
:::
::::

::::{grid-item-card} Spots that divide: Gray-Scott patterns
:link: gray_scott
:link-type: doc
:img-top: ../gray_scott.png
:img-alt: Bright spots of the chemical V on a dark ground after 3000 time units

Two chemicals in water at rest form spots that grow and divide, as in Pearson (1993). `--check` compares the run with finite differences; `--gif` saves the animation.
Run time: 22 s.

```bash
python examples/gray_scott.py
```
:::{card-footer}
[Details](gray_scott.md) · Source: [examples/gray_scott.py](../../examples/gray_scott.py)
:::
::::

::::{grid-item-card} The top of the sea: wind, waves and cooling
:link: ocean_surface
:link-type: doc
:img-top: ../ocean_surface.png
:img-alt: Left: vertical velocity just below the surface, streaks of rising and sinking water. Right: mean current and Stokes drift against the depth

A 3D box of 40 m under the surface of the sea. The wind stress comes from the wind speed, the Stokes drift from the waves, the cooling from a heat flux. Mean current and cooling equal the exact totals. SI units.
Run time: 14 s.

```bash
python examples/ocean_surface.py
```
:::{card-footer}
[Details](ocean_surface.md) · Source: [examples/ocean_surface.py](../../examples/ocean_surface.py)
:::
::::

::::{grid-item-card} Convection in the Earth's mantle
:link: mantle_convection
:link-type: doc
:img-top: ../mantle_convection.png
:img-alt: Temperature and viscosity in a square of rock with one convection cell: a hot stream rises at one side and a cold one sinks at the other

Slow convection of rock, hot below and cold above. The Nusselt number is 4.897, the benchmark of Blankenbach et al. (1989) 4.884. With `--contrast` hot rock is less viscous than cold rock.
Run time: 7 s.

```bash
python examples/mantle_convection.py
```
:::{card-footer}
[Details](mantle_convection.md) · Source: [examples/mantle_convection.py](../../examples/mantle_convection.py)
:::
::::

::::{grid-item-card} Smoke behind a building
:link: smoke_plume
:link-type: doc
:img-top: ../smoke_plume.png
:img-alt: Smoke from a source above a building, carried away by the wind and rolled up in the wake

Wind with the logarithmic profile of the ground meets a building, and a source above the roof releases smoke. The smoke in the box equals the released amount to 0.1 % until it reaches the outlet. SI units.
Run time: 4 s.

```bash
python examples/smoke_plume.py
```
:::{card-footer}
[Details](smoke_plume.md) · Source: [examples/smoke_plume.py](../../examples/smoke_plume.py)
:::
::::

::::{grid-item-card} Air between hot plates
:link: heated_channel
:link-type: doc
:img-top: ../heated_channel.png
:img-alt: Temperature of air that warms up along a channel with hot walls, and the Nusselt number that falls to the exact value 7.541

Air at 293 K flows between two plates at 303 K. The Nusselt number falls along the channel to 7.576; the exact value far from the inlet is 7.541. SI units.
Run time: 5 s.

```bash
python examples/heated_channel.py
```
:::{card-footer}
[Details](heated_channel.md) · Source: [examples/heated_channel.py](../../examples/heated_channel.py)
:::
::::

::::{grid-item-card} A reactor filled with grains
:link: packed_bed
:link-type: doc
:img-top: ../packed_bed.png
:img-alt: Pressure and concentration along a box with a bed of grains: the pressure falls along the bed and the substance is used up

Water with a dissolved substance flows through 20 cm of grains, where the substance reacts. The pressure falls by 73.80 Pa over the bed, exact 73.96 Pa; the concentration behind the bed equals the exact 0.3765. SI units.
Run time: 10 s.

```bash
python examples/packed_bed.py
```
:::{card-footer}
[Details](packed_bed.md) · Source: [examples/packed_bed.py](../../examples/packed_bed.py)
:::
::::

::::{grid-item-card} Two streams in a micro channel
:link: micro_mixer
:link-type: doc
:img-top: ../micro_mixer.png
:img-alt: Two streams in a channel of 100 micrometres that mix slowly by diffusion, and the mixing index along the channel for walls with and without friction

Two streams side by side in a channel of 100 micrometres mix only by diffusion. Without friction at the walls the largest error is 0.0069. Prints how well the channel mixes. SI units.
Run time: 33 s.

```bash
python examples/micro_mixer.py
```
:::{card-footer}
[Details](micro_mixer.md) · Source: [examples/micro_mixer.py](../../examples/micro_mixer.py)
:::
::::

:::::

## Bodies and forces

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Flow past a cylinder
:link: cylinder
:link-type: doc
:img-top: ../cylinder.gif
:img-alt: Vorticity behind a cylinder at Re = 100

Von Kármán vortex street at Re = 100 between an inlet and a pressure outlet
(the animation shows the vorticity).
The cylinder is a body with an interpolated wall. Prints the drag
coefficient and the vortex-shedding Strouhal number; `--vtk` writes a time
series for ParaView. `Simulation`, dimensionless. Run time: 4 min.

```bash
python examples/cylinder.py
python examples/cylinder.py --gif cylinder.gif              # the animation: the last 12 D/U
```
:::{card-footer}
[Details](cylinder.md) · Source: [examples/cylinder.py](../../examples/cylinder.py)
:::
::::

::::{grid-item-card} Vortex-induced vibration
:link: viv_cylinder
:link-type: doc
:img-top: ../viv/viv_cylinder.gif
:img-alt: Vorticity behind a spring-mounted cylinder that moves across the stream

A spring-mounted cylinder (immersed boundary method) that the vortices it
sheds push across the stream. Prints the amplitude A/D and the frequency
ratio f/f_n: 0.43 and 0.95 for the default (12 cells per diameter, 60 D/U).
The third command is the finer and longer run; the fourth is the same run on a
refined grid, with these cells around the cylinder only. A sweep over the reduced
velocity is in [docs/viv](../viv/README.md). `Simulation`, dimensionless. Run time: 30 s.

```bash
python examples/viv_cylinder.py
python examples/viv_cylinder.py --cells 24 --time 150 --device gpu --gif viv_cylinder.gif   # the animation shown (5 min on a GPU)
python examples/viv_cylinder.py --cells 24 --time 150 --device gpu
python examples/viv_cylinder.py --cells 24 --time 150 --device gpu --refine
```
:::{card-footer}
[Details](viv_cylinder.md) · Source: [examples/viv_cylinder.py](../../examples/viv_cylinder.py)
:::
::::

::::{grid-item-card} Oscillating cylinder
:link: oscillating_cylinder
:link-type: doc
:img-top: ../oscillating_cylinder.gif
:img-alt: Vorticity around a cylinder that moves back and forth in fluid at rest

A cylinder moves back and forth in fluid at rest with a given velocity
(immersed boundary method). Prints the added mass and the friction coefficient
of the force next to Stokes' exact solution for a short path: 1.58 and 0.569
against 1.506 and 0.566 with the default 24 cells per diameter, 1.55 and 0.588
with 48 ([force in time](../oscillating_cylinder_stokes.png)). The animation
has a path ten times as long (KC = 5), where Stokes' solution no longer holds:
the cylinder moves through the vortices it has shed. `Simulation`,
dimensionless. Run time: 20 s.

```bash
python examples/oscillating_cylinder.py
python examples/oscillating_cylinder.py --cells 48 --device gpu                # finer, for the force
python examples/oscillating_cylinder.py --kc 5 --cells 48 --device gpu --gif oscillating_cylinder.gif   # the animation shown
```
:::{card-footer}
[Details](oscillating_cylinder.md) · Source: [examples/oscillating_cylinder.py](../../examples/oscillating_cylinder.py)
:::
::::

::::{grid-item-card} 3D body from an STL file
:link: stl_body
:link-type: doc
:img-top: ../stl_body.png
:img-alt: Velocity around an ellipsoid at Re = 100, its triangles, and its drag coefficient in time

The script writes an ellipsoid as an STL file in millimetres, reads it back
and puts it in a stream at Re = 100; `--stl FILE` takes your own body. Prints
the drag coefficient from the force on the surface and from the momentum the
stream has lost: 1.304 and 1.306 for the picture (20 cells across the body).
`Simulation`, dimensionless. Run time: 75 s.

```bash
python examples/stl_body.py
python examples/stl_body.py --cells 20 --time 20 --device gpu      # the picture shown (1 min on a GPU)
```
:::{card-footer}
[Details](stl_body.md) · Source: [examples/stl_body.py](../../examples/stl_body.py)
:::
::::

:::::

## Scalars and buoyancy

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Rayleigh–Bénard convection
:link: rayleigh_benard
:link-type: doc
:img-top: ../rayleigh_benard.gif
:img-alt: Temperature in a layer heated from below at Ra = 1e5

A layer heated from below, given by the Rayleigh and Prandtl numbers
(default Ra = 10⁵, Pr = 0.71) in free-fall units. Prints the Nusselt number
from the volume average and from the walls. With `--rayleigh 1e4 --cells 32
--length 2 --precision double` it prints Nu = 2.6462, the value of the
[units guide](../units-guide.md). `Simulation`, dimensionless. Run time: 30 s.

```bash
python examples/rayleigh_benard.py
python examples/rayleigh_benard.py --cells 128 --device gpu --gif rayleigh_benard.gif    # the animation shown
```
:::{card-footer}
[Details](rayleigh_benard.md) · Source: [examples/rayleigh_benard.py](../../examples/rayleigh_benard.py)
:::
::::

::::{grid-item-card} Salt fingers
:link: salt_fingers
:link-type: doc
:img-top: ../salt_fingers.gif
:img-alt: Salinity in a layer of warm salty water over cold fresh water

Warm salty water over cold fresh water: two scalars, stably stratified
overall (density ratio 2), yet convecting in fingers because heat diffuses 4
times faster than salt. Prints the Nusselt and Sherwood numbers and the flux
ratio (measured values; the repository holds no reference for them).
`Simulation`, dimensionless. Run time: 40 s.

```bash
python examples/salt_fingers.py
python examples/salt_fingers.py --cells 128 --device gpu --gif salt_fingers.gif    # the animation shown
```
:::{card-footer}
[Details](salt_fingers.md) · Source: [examples/salt_fingers.py](../../examples/salt_fingers.py)
:::
::::

::::{grid-item-card} Salt fingers in uniform gradients
:link: salt_fingers_gradient
:link-type: doc
:img-top: ../salt_fingers_gradient.gif
:img-alt: Salinity perturbation of salt fingers in a doubly periodic box

The same instability without layers and walls: temperature and salinity are
perturbations about linear backgrounds, given by `background_gradient` in
`add_scalar`, in a box that is periodic in every direction. Prints the
growth rate of the fingers (0.0871 U / H; linear theory gives 0.0947 for the
fastest ones) and the flux ratio while they grow (0.82).
`Simulation`, dimensionless. Run time: 45 s.

```bash
python examples/salt_fingers_gradient.py
python examples/salt_fingers_gradient.py --device gpu --gif salt_fingers_gradient.gif    # the animation shown
```
:::{card-footer}
[Details](salt_fingers_gradient.md) · Source: [examples/salt_fingers_gradient.py](../../examples/salt_fingers_gradient.py)
:::
::::

::::{grid-item-card} Unbounded salt fingers, τ = 0.01
:link: salt_fingers_unbounded
:link-type: doc
:img-top: ../salt_fingers_unbounded.gif
:img-alt: Salinity perturbation of unbounded salt fingers on a relative periodic orbit

Salt fingers in uniform gradients at the diffusivity ratio of heat and salt
in water, compared with a relative periodic orbit computed by the spectral
code DECS. The salt is carried by `weno5`. Prints the period (0.07378; DECS
0.07380) and the averages Nu = 1.2861 (1.2864) and Sh = 2303 (2304).
`Simulation`, dimensionless. Run time: 5 s on a GPU.

```bash
python examples/salt_fingers_unbounded.py --device gpu
python examples/salt_fingers_unbounded.py --device gpu --gif salt_fingers_unbounded.gif    # the animation shown
```
:::{card-footer}
[Details](salt_fingers_unbounded.md) · Source: [examples/salt_fingers_unbounded.py](../../examples/salt_fingers_unbounded.py)
:::
::::

:::::

## Source terms and sponge layers

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Lee waves behind a cylinder
:link: lee_waves
:link-type: doc
:img-top: ../lee_waves.gif
:img-alt: Lee waves behind a cylinder in a stratified stream

A linearly stratified stream past a cylinder at Re = 100 and Froude number
0.4, in perturbation form: `background_gradient` in `add_scalar` stands for
the stratification, and sponge layers absorb the waves. Prints the wavelength behind
the cylinder (2.91 D) next to the linear estimate 2π Fr (2.51 D).
`Simulation`, dimensionless. Run time: 20 s.

```bash
python examples/lee_waves.py
python examples/lee_waves.py --cells 32 --device gpu --gif lee_waves.gif    # the animation shown
```
:::{card-footer}
[Details](lee_waves.md) · Source: [examples/lee_waves.py](../../examples/lee_waves.py)
:::
::::

::::{grid-item-card} Double-diffusive wake on a refined grid
:link: double_diffusive_wake
:link-type: doc
:img-top: ../double_diffusive_wake.gif
:img-alt: Salinity perturbation in the vortex street behind a cylinder in a double-diffusive background

A stream at Re = 100 past a cylinder in water with background gradients of
heat and salt (Ri = 0.1, density ratio 2), in perturbation form on a refined
grid. The flow starts smoothly from rest, which keeps sound waves out of the
forces. Prints the mean drag coefficient, the rms lift coefficient and the
Strouhal number (1.117, 0.150 and 0.1502; 1.063, 0.157 and 0.1456 with the
second command). `Simulation`, dimensionless. Run time: 2 min.

```bash
python examples/double_diffusive_wake.py
python examples/double_diffusive_wake.py --levels 3 --time 250 --device gpu --gif double_diffusive_wake.gif    # the animation shown
```
:::{card-footer}
[Details](double_diffusive_wake.md) · Source: [examples/double_diffusive_wake.py](../../examples/double_diffusive_wake.py)
:::
::::

::::{grid-item-card} Magnetoconvection
:link: magnetoconvection
:link-type: doc
:img-top: ../magnetoconvection.gif
:img-alt: Temperature of narrow convection rolls that grow in a strong vertical magnetic field

A layer of conducting fluid heated from below in a strong vertical magnetic
field (Ra = 1.5·10⁷, Q = 10⁶, Pr = 1). The field acts as a drag on the velocity
across it, given with one `set_drag` call, and makes the rolls narrow. The
scalar is the departure from the conduction profile (`background_gradient`).
Prints the growth rate of the rolls (0.0720 per free-fall time with 64 cells
across the layer, 0.0798 with 96, exact 0.0849) and the mean Nusselt number (1.64
with 64 cells, 1.71 with 96; 1.78 in
[Bader & Zhu 2023](https://doi.org/10.1017/jfm.2023.902)).
`Simulation`, dimensionless. Run time: 65 s.

```bash
python examples/magnetoconvection.py
python examples/magnetoconvection.py --cells 96 --gif magnetoconvection.gif    # the animation shown
```
:::{card-footer}
[Details](magnetoconvection.md) · Source: [examples/magnetoconvection.py](../../examples/magnetoconvection.py)
:::
::::

::::{grid-item-card} Wind-driven layer with the Stokes drift of the waves
:img-top: ../stokes_ekman.png
:img-alt: Profiles of the Eulerian mean current of a wind-driven layer without and with the Stokes drift, next to the exact ones

A layer of water on a rotating Earth under a wind stress
(`set_boundary("z+", "free_slip", stress=...)`), without and with the Stokes
drift of the surface waves (`set_stokes_drift`, Craik-Leibovich equations) at
Ekman number 1/18. Compares the Eulerian mean current,
`velocity() - stokes_drift()`, with the exact profiles: largest error
4.0·10⁻⁴ of the largest speed without the drift and 7.9·10⁻⁴ with it, 32 cells
over the depth. `Simulation`, dimensionless. Run time: 20 s on one thread.

```bash
python examples/stokes_ekman.py
```
:::{card-footer}
Source: [examples/stokes_ekman.py](../../examples/stokes_ekman.py)
:::
::::

::::{grid-item-card} Kelvin-Helmholtz billow in a stratified shear layer
:link: kelvin_helmholtz
:link-type: doc
:img-top: ../kelvin_helmholtz.gif
:img-alt: Buoyancy and vorticity of a Kelvin-Helmholtz billow that rolls up

Two streams with light fluid above heavy fluid (Re = 1000, Ri = 0.1). The shear
layer is given once as `background_velocity`, and the grid is refined in a band
around it. Prints the growth rate of the first wave and the largest kinetic
energy of the billow (0.0857 U/d and 5.56·10⁻³ U² at t = 62; 0.0858 and
5.60·10⁻³ with the second command).
`Simulation`, dimensionless. Run time: 80 s.

```bash
python examples/kelvin_helmholtz.py
python examples/kelvin_helmholtz.py --cells 18 --device gpu --gif kelvin_helmholtz.gif    # the animation shown
```
:::{card-footer}
[Details](kelvin_helmholtz.md) · Source: [examples/kelvin_helmholtz.py](../../examples/kelvin_helmholtz.py)
:::
::::

::::{grid-item-card} Chaotic stratified shear layer
:link: kelvin_helmholtz_chaotic
:link-type: doc
:img-top: ../kelvin_helmholtz_chaotic.gif
:img-alt: Buoyancy and vorticity of a row of billows that pair and break down into many small vortices

The same script with four wavelengths, a higher Reynolds number and a weaker
stratification (Re = 4000, Ri = 0.05), on three grid levels. The billows pair
and the flow becomes chaotic. It is two-dimensional, so this is not
turbulence. `Simulation`, dimensionless. For a GPU: 1.8 million cells, 22 min
on the GPU of a workstation.

```bash
python examples/kelvin_helmholtz.py --waves 4 --reynolds 4000 --richardson 0.05 --cells 18 --band 6 4 --time 160 --device gpu --gif kelvin_helmholtz_chaotic.gif    # the animation shown
```
:::{card-footer}
[Details](kelvin_helmholtz_chaotic.md) · Source: [examples/kelvin_helmholtz.py](../../examples/kelvin_helmholtz.py)
:::
::::

:::::

## Porous media

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Channel with a porous bed
:link: porous_channel
:link-type: doc
:img-top: ../porous_channel.png
:img-alt: Velocity profiles over and through a porous bed for three Darcy numbers, on the exact solution

Flow over and through a bed of grains on the floor of a channel, for three
Darcy numbers K/H². Prints the velocity deep in the bed, the flow rate and the
largest error against the exact solution of the Brinkman equation: 0.04 % to
0.44 % of the largest velocity with 64 cells across the channel. `Simulation`.
Run time: 7 s.

```bash
python examples/porous_channel.py
```
:::{card-footer}
[Details](porous_channel.md) · Source: [examples/porous_channel.py](../../examples/porous_channel.py)
:::
::::

:::::

## Two-phase flow

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Rayleigh–Taylor instability
:link: rayleigh_taylor
:link-type: doc
:img-top: ../rayleigh_taylor.gif
:img-alt: Phase field of a heavy fluid falling through a light fluid at three times

Heavy fluid on top of light fluid (density ratio 3, Re = 256) with the
phase-field model. Prints the positions of the rising bubble and the falling
spike at each time unit. The animation shows four periods of the 1 : 4
domain side by side. `Simulation`. Run time: 5 s.

```bash
python examples/rayleigh_taylor.py
python examples/rayleigh_taylor.py --width 128 --time 4 --device gpu --gif rayleigh_taylor.gif    # the animation shown
```
:::{card-footer}
[Details](rayleigh_taylor.md) · Source: [examples/rayleigh_taylor.py](../../examples/rayleigh_taylor.py)
:::
::::

::::{grid-item-card} Rising bubble
:link: rising_bubble
:link-type: doc
:img-top: ../rising_bubble.gif
:img-alt: Phase field of a bubble rising in a box, next to its height, rise velocity and circularity in time

A bubble rising in a heavier fluid with surface tension: the two test cases
of the benchmark of Hysing et al. (2009), density ratio 10 and 1000. Prints
the rise velocity, the height of the centre of mass and the circularity next
to the reference ranges. With `--adaptive` the small cells lie only around the
interface and move with it. `Simulation`. Run time: 22 s.

```bash
python examples/rising_bubble.py
python examples/rising_bubble.py --case 2    # density ratio 1000, thin tails
python examples/rising_bubble.py --cells 128 --adaptive --device gpu    # small cells only around the interface
python examples/rising_bubble.py --cells 128 --device gpu --gif rising_bubble.gif    # the animation shown
```
:::{card-footer}
[Details](rising_bubble.md) · Source: [examples/rising_bubble.py](../../examples/rising_bubble.py)
:::
::::

:::::

## Refined grids

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Cylinder on a refined grid
:link: cylinder_refined
:link-type: doc
:img-top: ../cylinder_refined.gif
:img-alt: Vorticity on a refined grid

The cylinder at Re = 100 with block-structured refinement, compared
with a uniform fine grid: wake velocity, cell counts and solver time. The
default is a short run with 2 levels (10 s) in which the wake does not shed
yet. The second command made the animation (30 s): the wake sheds and both
grids print the Strouhal number 0.184. The third, with 4 levels (128 cells
per diameter on the cylinder), is made for a GPU. With `--adaptive` (adaptive
refinement) the finer blocks move with the vortices. `Simulation`, dimensionless.

```bash
python examples/cylinder_refined.py
python examples/cylinder_refined.py --steps 16000 --gif cylinder_refined.gif
python examples/cylinder_refined.py --levels 4 --steps 30000 --device gpu
python examples/cylinder_refined.py --adaptive --levels 3 --steps 16000 --device gpu
```
:::{card-footer}
[Details](cylinder_refined.md) · Source: [examples/cylinder_refined.py](../../examples/cylinder_refined.py)
:::
::::

::::{grid-item-card} Immersed cylinder on a refined grid
:link: cylinder_refined_ibm
:link-type: doc
:img-top: ../cylinder_refined_ibm.png
:img-alt: Vorticity of the wake of an immersed cylinder with the outlines of the grid blocks

The cylinder as an immersed (IBM) body whose markers live on the fine level
of a refined grid; with `--moving` it is towed through fluid at rest. Prints
the drag coefficient, the lift amplitude and the Strouhal number.
`Simulation`, dimensionless. Run time: 55 s.

```bash
python examples/cylinder_refined_ibm.py
```
:::{card-footer}
[Details](cylinder_refined_ibm.md) · Source: [examples/cylinder_refined_ibm.py](../../examples/cylinder_refined_ibm.py)
:::
::::

::::{grid-item-card} Refined grid in your own units
:link: cylinder_refined_si
:link-type: doc
:img-top: ../cylinder_refined_si.png
:img-alt: Vorticity behind a cylinder on three refinement levels with the block outlines

The cylinder at Re = 100 set up like any `Simulation`, with one more
argument: `refine=`, a list of boxes in the coordinates of the domain. The
default has 10 cells per diameter on the coarsest level and 20 around the
cylinder and the wake; it prints the drag coefficient (2.058) and the
Strouhal number (0.239). The second command made the picture: a second box
with 40 cells per diameter on the cylinder. `Simulation`, dimensionless.
Run time: 5 s.

```bash
python examples/cylinder_refined_si.py
python examples/cylinder_refined_si.py --levels 3 --time 150 --device gpu
```
:::{card-footer}
[Details](cylinder_refined_si.md) · Source: [examples/cylinder_refined_si.py](../../examples/cylinder_refined_si.py)
:::
::::

:::::

## Turbulence and collision models

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Turbulence on a coarse grid: four collision models
:link: taylor_green_turbulence
:link-type: doc
:img-top: ../taylor_green_turbulence.gif
:img-alt: Vorticity of the Taylor-Green vortex with four collision models; one of them stops

The 3D Taylor–Green vortex at Re = 19 200 on a grid far too coarse for its
smallest vortices. With BGK the energy rises above the start, which
is impossible, and the script stops it (at t = 6.7). MRT, BGK with an eddy
viscosity (LES) and HRR run to the end. That makes them stable, not exact: the
energy left at t = 20 is 0.254, 0.178 and 0.193 of the start with 64³ cells, 0.221,
0.196 and 0.301 with the default 48³, and MRT keeps noise from cell to cell. [Energy in time](../taylor_green_turbulence.png).
`Simulation`, dimensionless. Run time: 25 s.

```bash
python examples/taylor_green_turbulence.py
python examples/taylor_green_turbulence.py --cells 64 --device gpu --gif taylor_green_turbulence.gif   # the animation shown
```
:::{card-footer}
[Details](taylor_green_turbulence.md) · Source: [examples/taylor_green_turbulence.py](../../examples/taylor_green_turbulence.py)
:::
::::

::::{grid-item-card} Validation: Taylor–Green vortex at Re = 1600
:link: ../turbulence/taylor_green_re1600
:link-type: doc
:img-top: ../turbulence/taylor_green_re1600.png
:img-alt: Loss of kinetic energy of the Taylor-Green vortex at Re = 1600 on three grids against a spectral solution

Transition to turbulence and decay in a periodic box, against a
pseudo-spectral solution with 512³ modes. The peak of the energy loss differs
by −3.7 %, +2.3 % and +0.4 % with 128³, 256³ and 384³ cells (BGK, D3Q19).
With 128³ cells 37 % of the loss at the peak is dissipation by the method.
The reference file is not in the repository. `Simulation`, dimensionless.
Run time: 13 s, 188 s and 957 s on an NVIDIA L40.

```bash
python docs/turbulence/taylor_green_re1600.py --cells 128 --device gpu --out .
python docs/turbulence/taylor_green_re1600.py --plot    # draws the stored runs
```
:::{card-footer}
[Details](../turbulence/taylor_green_re1600.md) · Source: [docs/turbulence/taylor_green_re1600.py](../turbulence/taylor_green_re1600.py)
:::
::::

::::{grid-item-card} Validation: turbulent channel at Re_τ = 180
:link: ../turbulence/channel_re180
:link-type: doc
:img-top: ../turbulence/channel_re180.png
:img-alt: Mean velocity and Reynolds stresses of a turbulent channel on two grids against a spectral simulation

Flow between two walls driven by a uniform force, against the spectral
simulation of Moser, Kim & Mansour (1999). With 64 cells across half the
channel the mean velocity is within 0.30 u_τ and 0.5 % low at the centre.
The peak of the streamwise intensity is 6 % too high and does not converge
with the grid; the cause is open. The reference files are not in the
repository. `Simulation`, dimensionless. Run time: 27 min (48 cells) and
89 min (64 cells) on an NVIDIA A30.

```bash
python docs/turbulence/channel_re180.py --cells 48 --device gpu --out .
python docs/turbulence/channel_re180.py --plot    # draws the stored runs
```
:::{card-footer}
[Details](../turbulence/channel_re180.md) · Source: [docs/turbulence/channel_re180.py](../turbulence/channel_re180.py)
:::
::::

::::{grid-item-card} Langmuir turbulence
:link: langmuir_turbulence
:link-type: doc
:img-top: ../langmuir/langmuir_turbulence.gif
:img-alt: Vertical velocity in the upper ocean with waves and without waves

The upper ocean under wind, waves and weak cooling, against the ocean code
Oceananigans on the same grid. The Stokes drift of the waves raises the largest
vertical velocity variance 2.1 times (Oceananigans: 2.5 times), to 3.2 u*²
(3.6), as the mean of five runs. Without waves the peak lies 4 to 7 m deeper;
the cause is open. `Simulation`, SI units. Run time: 37 s on an
NVIDIA A30.

```bash
python docs/langmuir/langmuir_turbulence.py --device gpu
python docs/langmuir/langmuir_turbulence.py --device gpu --no-waves
```
:::{card-footer}
[Details](langmuir_turbulence.md) · Source: [docs/langmuir/langmuir_turbulence.py](../langmuir/langmuir_turbulence.py)
:::
::::

:::::

## Post-processing and output

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Statistics of decaying turbulence
:link: statistics
:link-type: doc
:img-top: ../statistics.gif
:img-alt: Vorticity of two-dimensional turbulence that decays in a periodic box

Decaying 2D turbulence in a periodic box: time series of energy, enstrophy
and dissipation, the energy budget, time averages, vorticity, Q criterion,
energy spectrum and vorticity PDF ([the picture that it saves](../statistics.png)).
At the end of the run the energy is within 0.31 % and the enstrophy within
1.6 % of a spectral code (Dedalus). Writes a VTK file with derived fields, a
CSV file and `statistics.png` under `build/media/statistics/`. `Simulation`,
dimensionless; the diagnostics are methods of `sim.solver`. Run time: 5 s.

```bash
python examples/statistics.py
python examples/statistics.py --gif statistics.gif --device gpu   # the animation shown
```
:::{card-footer}
[Details](statistics.md) · Source: [examples/statistics.py](../../examples/statistics.py)
:::
::::

:::::

## Run manager and checkpoints

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} A long run in two jobs
:link: long_run
:link-type: doc
:img-top: ../long_run.gif
:img-alt: Vorticity behind a cylinder, drawn from the HDF5 file that two jobs have written

A cylinder wake computed in two jobs: the first stops half-way and leaves a
checkpoint, the second goes on from it, and both write to the same HDF5 file.
Prints the largest difference between the restarted run and one without a
break: 0. The figures are made from the HDF5 file
([lift in time](../long_run.png)). Needs `h5py` (`pip install
"lattiflow[io]"`). `Simulation`, dimensionless. Run time: 80 s.

```bash
python examples/long_run.py
python examples/long_run.py --device gpu --gif long_run.gif      # the animation shown
```
:::{card-footer}
[Details](long_run.md) · Source: [examples/long_run.py](../../examples/long_run.py)
:::
::::

:::::

## Adjoint and optimization

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Sensitivities and a pipe bend
:link: adjoint_bend
:link-type: doc
:img-top: ../adjoint_bend.gif
:img-alt: Sensitivity of the dissipation to a Brinkman field, and the optimized pipe bend

One steady adjoint solve gives the sensitivity of the dissipated power to a
solid fraction in every cell; the script checks one cell against a finite
difference. A small topology optimization then finds the layout with 25 %
fluid that dissipates least between an inlet and an outlet at a right angle.
`Simulation`, the adjoint on `sim.solver`. Run time: 20 s.

```bash
python examples/adjoint_bend.py
python examples/adjoint_bend.py --device gpu --gif adjoint_bend.gif    # made the animation: one frame per iteration
```
:::{card-footer}
[Details](adjoint_bend.md) · Source: [examples/adjoint_bend.py](../../examples/adjoint_bend.py)
:::
::::

::::{grid-item-card} Shape of least drag
:link: adjoint_shape
:link-type: doc
:img-top: ../adjoint_shape.gif
:img-alt: A cylinder in a channel changes into a slender body with pointed ends while its drag coefficient falls

A body of fixed area in a channel at a Reynolds number of 40, held by
immersed-boundary markers. Its outline is a function of eight design
variables. One steady adjoint solve gives the derivative of the drag with
respect to each of them; the script checks one against a finite difference.
L-BFGS-B then changes the outline: the cylinder becomes a slender body with
two pointed ends, and the drag coefficient falls by 44 % at the same area.
The animation shows the shape after each of 12 iterations. `Simulation`, the
adjoint on `sim.solver`. Run time: 3 min (the first command).

```bash
python examples/adjoint_shape.py
python examples/adjoint_shape.py --cells 96 --iterations 12 --device gpu --gif adjoint_shape.gif    # made the animation
```
:::{card-footer}
[Details](adjoint_shape.md) · Source: [examples/adjoint_shape.py](../../examples/adjoint_shape.py)
:::
::::

:::::

## Exact coherent structures

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Onset of convection by Newton and Arnoldi
:link: ecs_onset
:link-type: doc
:img-top: ../ecs/onset_rbc_mode.png
:img-alt: Temperature and velocity of the unstable mode at Ra = 1900

Newton–Krylov finds the conduction state of a layer heated from below, also
where it is unstable, and Arnoldi gives its leading growth rate. The rate
changes sign between Ra = 1500 and Ra = 1900. `Simulation`, with
`lattiflow.ecs`. Run time: 3 s.

```bash
python examples/ecs_onset.py
```
:::{card-footer}
[Details](ecs_onset.md) · Source: [examples/ecs_onset.py](../../examples/ecs_onset.py)
:::
::::

::::{grid-item-card} Unstable steady wake and its eigenmode
:link: ecs_cylinder
:link-type: doc
:img-top: ../ecs_cylinder_mode.png
:img-alt: Steady wake at Re = 100 found by Newton and its leading eigenmode

The steady wake of a cylinder at Re = 100 by Newton–Krylov and its leading
eigenvalues by Arnoldi (about 7 min on a GPU with CuPy); the second script
draws the figure from the run's output. `--refine 1` puts the fine cells only
around the cylinder and its wake ([ECS guide, §4.7](../ecs-guide.md#47-validation)).
`Simulation`, with `lattiflow.ecs`.

```bash
python examples/ecs_cylinder.py --diameter 20 --modes 10
python examples/ecs_cylinder.py --diameter 32 --refine 1 --period 2
python examples/ecs_cylinder_mode.py --D 20
```
:::{card-footer}
[Details](ecs_cylinder.md) · Source: [examples/ecs_cylinder.py](../../examples/ecs_cylinder.py),
[examples/ecs_cylinder_mode.py](../../examples/ecs_cylinder_mode.py)
:::
::::

::::{grid-item-card} Validation: equilibrium EQ1 of plane Couette flow
:link: ecs_couette
:link-type: doc
:img-top: ../ecs/couette_eq1_fields.png
:img-alt: Equilibrium EQ1 of plane Couette flow at Re = 400 from the spectral database and from LattiFlow

The lower-branch equilibrium of plane Couette flow at Re = 400, reconverged by
Newton–Krylov from the Channelflow database, with its leading eigenvalues
against the published spectral values. Needs the database field and a GPU.

:::{card-footer}
[Details](ecs_couette.md) · Source: [docs/ecs/couette_equilibria.py](../ecs/couette_equilibria.py)
:::
::::

::::{grid-item-card} Validation: bifurcation diagram of Rayleigh–Bénard convection
:link: ../ecs-guide
:link-type: doc
:img-top: ../ecs/rbc_bifurcation.png
:img-alt: Nusselt number of the conduction state and of the convection rolls against the Rayleigh number, with a spectral reference

From the conduction state to the rolls: the onset by Newton and Arnoldi, the
switch to the roll branch, and the rolls upward in Ra by continuation. The
critical Rayleigh number is 1708.6 against 1707.9 of linear theory (Pr = 1,
k = π) and 1707.9 against 1707.8 (Pr = 0.71, k = 3.117). The Nusselt number
of the rolls is within 0.05 % of a spectral code (Dedalus) on the finest
grids; both converge at about second order. `Solver`.

```bash
python docs/ecs/rbc_bifurcation.py --case A --H 32
python docs/ecs/rbc_bifurcation.py --plot    # draws the stored runs
```
:::{card-footer}
[ECS guide, §5.4](../ecs-guide.md#54-bifurcation-diagram-of-rayleighbénard-convection) · Source: [docs/ecs/rbc_bifurcation.py](../ecs/rbc_bifurcation.py)
:::
::::

:::::

More scripts for exact coherent structures, made for a GPU:

| Example | What it does | Run |
|---|---|---|
| [ecs_rbc_validation.py](../../examples/ecs_rbc_validation.py) | Rayleigh–Bénard onset (growth rates at several Ra, Ra_c) and the convection roll at Ra 2500 by Newton | `python examples/ecs_rbc_validation.py --H 16` |
| [ecs_rbc_mode.py](../../examples/ecs_rbc_mode.py) | plots the unstable onset mode | `python examples/ecs_rbc_mode.py --H 16 --ra 1900` |
| [ecs_cylinder_modes.py](../../examples/ecs_cylinder_modes.py) | plots the leading eigenmodes of the cylinder wake | `python examples/ecs_cylinder_modes.py --D 20` |
| [ecs_cylinder_orbit.py](../../examples/ecs_cylinder_orbit.py) | vortex-shedding periodic orbit (Newton with period search) and its Floquet multipliers | `python examples/ecs_cylinder_orbit.py --diameter 8 --re 60` |

## GPU showcase

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Wake in 2D, convection and salt fingers in 3D
:link: gpu_showcase
:link-type: doc
:img-top: ../lattiflow3d.gif
:img-alt: Cylinder wake in 2D, Rayleigh–Bénard convection and salt fingers in 3D

Three flows in one animation. After `bash scripts/build.sh release`; the
3D panels are rendered with VTK, the animation needs ffmpeg
(`conda install -c conda-forge ffmpeg`).

```bash
export PYTHONPATH=$PWD/build/release/python
python examples/wake2d.py                     # build/media/wake2d/
python examples/convection3d.py --case rbc    # build/media/rbc3d/ (fields saved as .npy)
python examples/convection3d.py --case fingers
python examples/make_3d_animation.py          # docs/lattiflow3d.gif and .mp4
```
:::{card-footer}
[Details](gpu_showcase.md) · Source: [examples/wake2d.py](../../examples/wake2d.py),
[examples/convection3d.py](../../examples/convection3d.py),
[examples/make_3d_animation.py](../../examples/make_3d_animation.py)
:::
::::

:::::

The three cases of the animation
([MP4 version](../lattiflow3d.mp4)). Top: vorticity behind a cylinder. Bottom: the temperature (left) and salinity
(right) fields drawn as volumes, with values near the mean transparent. All
three ran in single precision (`--precision single`, which needs a build with
`-DLATTIFLOW_SINGLE_PRECISION=ON`; the default is double precision and several times
slower on this GPU) on one RTX 2000 Ada:

| Case | Lattice, grid | Time steps | Solver time | Speed |
|---|---|---|---|---|
| Cylinder wake, Re = 100 | D2Q9, 800 × 200 (0.2 M cells) | 72 000 | 3 s | 4 314 MLUPS |
| Rayleigh–Bénard, Ra = 3 × 10⁵, Pr = 0.71 | D3Q19 + D3Q7, 192 × 192 × 98 (3.6 M cells) | 54 000 | 3.5 min | 936 MLUPS |
| Salt fingers, Ra_S = 2 × 10⁵, Le = 4, density ratio 2 | D3Q19 + 2 × D3Q7, 192 × 192 × 98 (3.6 M cells) | 160 000 | 13.8 min | 700 MLUPS |

`python examples/render3d.py build/media/fingers3d` redraws the 3D frames from
the saved fields (to change colours or opacity) without rerunning.

## C++ programs

| Example | What it does | Run |
|---|---|---|
| [run.cpp](../../examples/run.cpp) | `lattiflow_run`: periodic shear wave, prints the speed in MLUPS | `./build/release/lattiflow_run --lattice D2Q9 --device gpu --size 2048 --steps 2000` |
| [cavity.cpp](../../examples/cavity.cpp) | `lattiflow_cavity`: lid-driven cavity against Ghia, Ghia & Shin (1982) | `./build/release/lattiflow_cavity --re 100 --n 128 --device gpu` |
| [mpi_vortices.cpp](../../examples/mpi_vortices.cpp) | `lattiflow_mpi`: decaying vortices on several processes with MPI, against the exact solution | `mpiexec -n 2 --bind-to none ./build/mpi/lattiflow_mpi --device cpu --kokkos-num-threads=4` |

`lattiflow_mpi` is built when MPI is on (`bash scripts/build.sh mpi --no-test`,
[MPI guide](../mpi-guide.md)). It prints the same largest error on any number
of processes: 1.17·10⁻⁴ of the speed with the default 256 × 256 cells (compared on 1, 2 and 4).

## Features and their examples

"Stable" and "experimental" are in the [feature status](../feature-status.md).

| Feature | Example | Not shown by an example yet |
|---|---|---|
| Flow basics and boundaries | `cavity.py`, `channel_physical.py`, `cylinder.py`; free slip in `cylinder_refined.py`; convective outflow and an inlet that changes in time in `double_diffusive_wake.py` | inlet profiles, partial slip (scripts in `docs/boundaries/`) |
| Bodies and forces | `cylinder.py` (interpolated wall, force), `cylinder_refined_ibm.py` (immersed boundary, at rest or towed), `viv_cylinder.py` (spring-mounted), `oscillating_cylinder.py` (prescribed motion), `stl_body.py` (STL file, 3D) | a body that rotates |
| Scalars and buoyancy | `rayleigh_benard.py`, `salt_fingers.py`, `salt_fingers_gradient.py`, `salt_fingers_unbounded.py`, `convection3d.py`, `water_layer.py`; a given heat flux in `ocean_surface.py`; a passive scalar in `smoke_plume.py` and `heated_channel.py` | walls with a transfer coefficient (snippet in the [units guide](../units-guide.md)) |
| Your own terms and ready formulas | the twelve [examples by field](#examples-by-field): a reaction in `stirred_reaction.py`, `plankton_bloom.py`, `gray_scott.py`, `packed_bed.py` and `blood_vessel.py`; a viscosity law in `blood_vessel.py`, `yield_stress_channel.py` and `mantle_convection.py` | a force that depends on the velocity ([guide](../user-guide/own-terms.md)) |
| Source terms and sponge layers | `lee_waves.py`, `salt_fingers_gradient.py`, `double_diffusive_wake.py` (background gradients), `kelvin_helmholtz.py` (background velocity), `magnetoconvection.py` (drag with one rate per component), `stokes_ekman.py` (rotation, wind stress, Stokes drift), `smoke_plume.py` (a source of smoke) | a source given as a rate for the whole box (script in the [units guide](../units-guide.md)) |
| Porous media | `porous_channel.py`, `packed_bed.py` (with the Forchheimer drag) | zones on refined grids ([guide](../user-guide/porous-media.md)) |
| Two-phase flow | `rayleigh_taylor.py`, `rising_bubble.py` | drops at rest, layered channel flow (scripts in `docs/multiphase/`) |
| Refined grids | `cylinder_refined.py`, `cylinder_refined_ibm.py`, `cylinder_refined_si.py`, `double_diffusive_wake.py` (scalars, sponges), `kelvin_helmholtz.py` (background velocity), `rising_bubble.py --adaptive` (two fluids, the finest level moves with the interface) | refinement in 3D |
| Turbulence and collision models | BGK, MRT, LES and HRR in `taylor_green_turbulence.py`; TRT in `channel_physical.py`, `porous_channel.py` and `adjoint_bend.py` | LES with TRT (script in `docs/collision/`) |
| Post-processing and statistics | `statistics.py`; Strouhal number in `cylinder.py`, Nusselt number in `rayleigh_benard.py` | probes |
| Output | VTK: `cylinder.py --vtk`, `cylinder_refined.py --vtk`, `statistics.py`; HDF5: `long_run.py` | NumPy snapshots ([running a simulation](../user-guide/running.md)) |
| Run manager and checkpoints | run manager in `cavity.py`, `cylinder.py`, `rayleigh_benard.py`, `salt_fingers.py`, `lee_waves.py`; checkpoint and restart in `long_run.py` | wall-clock limit ([running a simulation](../user-guide/running.md)) |
| Setup check | | all of it ([guide](../user-guide/preflight.md)) |
| MPI | `mpi_vortices.cpp` (C++ only) | bodies and scalars on several processes ([MPI guide](../mpi-guide.md)) |
| GPU | every script with `--device gpu`; `wake2d.py`, `convection3d.py` | |
| Adjoint and optimization | `adjoint_bend.py` (topology), `adjoint_shape.py` (shape) | unsteady adjoint, scalar adjoint (scripts in `docs/adjoint/`) |
| Exact coherent structures | `ecs_onset.py`, `ecs_rbc_validation.py`, `ecs_cylinder.py`, `ecs_cylinder_orbit.py` | continuation in a parameter (script `docs/ecs/cylinder_branches.py`) |

```{toctree}
:hidden:
:caption: Flow basics and boundaries

cavity
channel_physical
```

```{toctree}
:hidden:
:caption: Examples by field

blood_vessel
yield_stress_channel
water_layer
stirred_reaction
plankton_bloom
gray_scott
ocean_surface
mantle_convection
smoke_plume
heated_channel
packed_bed
micro_mixer
```

```{toctree}
:hidden:
:caption: Bodies and forces

cylinder
viv_cylinder
oscillating_cylinder
stl_body
```

```{toctree}
:hidden:
:caption: Scalars and buoyancy

rayleigh_benard
salt_fingers
salt_fingers_gradient
salt_fingers_unbounded
```

```{toctree}
:hidden:
:caption: Source terms and sponge layers

lee_waves
double_diffusive_wake
magnetoconvection
kelvin_helmholtz
kelvin_helmholtz_chaotic
```

```{toctree}
:hidden:
:caption: Porous media

porous_channel
```

```{toctree}
:hidden:
:caption: Two-phase flow

rayleigh_taylor
rising_bubble
```

```{toctree}
:hidden:
:caption: Refined grids

cylinder_refined
cylinder_refined_ibm
cylinder_refined_si
```

```{toctree}
:hidden:
:caption: Turbulence and collision models

taylor_green_turbulence
langmuir_turbulence
../turbulence/taylor_green_re1600
../turbulence/channel_re180
```

```{toctree}
:hidden:
:caption: Post-processing and output

statistics
```

```{toctree}
:hidden:
:caption: Run manager and checkpoints

long_run
```

```{toctree}
:hidden:
:caption: Adjoint and optimization

adjoint_bend
adjoint_shape
```

```{toctree}
:hidden:
:caption: Exact coherent structures

ecs_onset
ecs_cylinder
ecs_couette
```

```{toctree}
:hidden:
:caption: GPU showcase

gpu_showcase
```
