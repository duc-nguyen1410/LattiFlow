---
html_theme.sidebar_secondary.remove: true
---

# Examples

Each example is a script that you can run as it is. Choose a field, then a card: it opens the page of the
example with the problem, the commands, the result and what the result is compared with. The time at the foot
of a card is that of the default command on a CPU ([more about the scripts](#about-the-scripts)).

::::{grid} 2 2 4 4
:gutter: 2

:::{grid-item-card} Health and biology
:link: examples-health
:link-type: ref
:img-top: ../heart_waves.png
:class-card: lf-tile
:::

:::{grid-item-card} Sea, rivers and lakes
:link: examples-water
:link-type: ref
:img-top: ../salt_fingers.png
:class-card: lf-tile
:::

:::{grid-item-card} Air, Earth and planets
:link: examples-earth
:link-type: ref
:img-top: ../mantle_convection.png
:class-card: lf-tile
:::

:::{grid-item-card} Buildings, energy and machines
:link: examples-machines
:link-type: ref
:img-top: ../smoke_plume.png
:class-card: lf-tile
:::

:::{grid-item-card} Chemistry and materials
:link: examples-materials
:link-type: ref
:img-top: ../gray_scott.png
:class-card: lf-tile
:::

:::{grid-item-card} Flow basics and checks
:link: examples-basics
:link-type: ref
:img-top: ../cavity.png
:class-card: lf-tile
:::

:::{grid-item-card} Refined grids, optimization, stability
:link: examples-methods
:link-type: ref
:img-top: ../cylinder_refined.png
:class-card: lf-tile
:::

:::{grid-item-card} Find an example by feature
:link: examples-feature
:link-type: ref
:img-top: ../user-guide/equations_map.png
:class-card: lf-tile
:::

::::

(examples-health)=
## Health and biology

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} Blood in a narrowed vessel
:link: blood_vessel
:link-type: doc
:img-top: ../blood_vessel.png
:img-alt: Three pictures: steady velocity profiles of three viscosity laws on their exact lines, the largest speed during one beat, and the viscosity of blood in the narrowed vessel
:class-card: lf-short

Blood is thinner where it is sheared. Three viscosity laws against exact profiles (within 0.21 %), then a beating flow through a vessel that is 40 % closed.
:::{card-footer}
`blood_vessel.py` · 56 s
:::
::::

::::{grid-item-card} Blood in a branching artery
:link: branching_vessel
:link-type: doc
:img-top: ../branching_vessel.png
:img-alt: The speed of the blood in an artery that branches twice, and the shear stress on its wall
:class-card: lf-short

Blood beats through a vessel that branches twice. The vessel is a closed surface, as from a scan, with the flow inside and an opening at each end.
:::{card-footer}
`branching_vessel.py` · 80 s
:::
::::

::::{grid-item-card} A pulse of a drug in a capillary
:link: capillary_pulse
:link-type: doc
:img-top: ../capillary_pulse.png
:img-alt: A pulse of a drug bent by the flow between two plates, and its width in time next to the theory of Taylor and Aris
:class-card: lf-short

The flow stretches a pulse, so it spreads faster than by diffusion alone: 2.87 times as fast, 2.90 in theory.
:::{card-footer}
`capillary_pulse.py` · 2 s
:::
::::

::::{grid-item-card} Waves in heart tissue
:link: heart_waves
:link-type: doc
:img-top: ../heart_waves.png
:img-alt: A spiral wave of excitation in a square of heart tissue
:class-card: lf-short

An electric wave that is cut rolls up into a spiral. A flat front moves with the speed 4.24, the exact value is 4.20.
:::{card-footer}
`heart_waves.py` · 12 s
:::
::::

:::::

(examples-water)=
## Sea, rivers and lakes

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} The top of the sea: wind, waves and cooling
:link: ocean_surface
:link-type: doc
:img-top: ../ocean_surface.png
:img-alt: Left: vertical velocity just below the surface, streaks of rising and sinking water. Right: mean current and Stokes drift against the depth
:class-card: lf-short

Wind, waves and cooling act on the upper 40 m of the sea, in 3D. The mean current and the cooling equal the exact totals.
:::{card-footer}
`ocean_surface.py` · 14 s
:::
::::

::::{grid-item-card} Langmuir turbulence
:link: langmuir_turbulence
:link-type: doc
:img-top: ../langmuir/langmuir_turbulence.gif
:img-alt: Vertical velocity in the upper ocean with waves and without waves
:class-card: lf-short

Wind, waves and weak cooling make the upper ocean turbulent. Compared with the ocean code Oceananigans on the same grid.
:::{card-footer}
`langmuir_turbulence.py` · 37 s on a GPU
:::
::::

::::{grid-item-card} Wind-driven layer with the Stokes drift of the waves
:link: stokes_ekman
:link-type: doc
:img-top: ../stokes_ekman.png
:img-alt: Profiles of the Eulerian mean current of a wind-driven layer without and with the Stokes drift, next to the exact ones
:class-card: lf-short

The current under a steady wind on a rotating Earth, without and with the drift of the waves, within 0.08 % of the exact profiles.
:::{card-footer}
`stokes_ekman.py` · 20 s
:::
::::

::::{grid-item-card} Waste water in a river
:link: river_outfall
:link-type: doc
:img-top: ../river_outfall.png
:img-alt: A river from above: the substance from a pipe at the bank spreads downstream past an island
:class-card: lf-short

A pipe at the bank releases a substance that bacteria remove. What is released equals what is removed and what leaves, within 0.13 %.
:::{card-footer}
`river_outfall.py` · 11 s
:::
::::

::::{grid-item-card} Dam break
:link: dam_break
:link-type: doc
:img-top: ../dam_break.gif
:img-alt: A column of water falls and runs along the floor of a tank as a thin tongue
:class-card: lf-short

A column of water falls and runs along the floor. Water and air as two fluids: the front is 4.9 % behind the measurements of 1952 on average.
:::{card-footer}
`dam_break.py` · 20 s
:::
::::

::::{grid-item-card} Plankton that grows in the light
:link: plankton_bloom
:link-type: doc
:img-top: ../plankton_bloom.png
:img-alt: Plankton in still water as a thin layer under the surface, and in stirred water spread by rolls through the depth
:class-card: lf-short

Plankton eats a nutrient where there is light. In still water it soon has no food left; slow rolls bring new nutrient up.
:::{card-footer}
`plankton_bloom.py` · 9 s
:::
::::

::::{grid-item-card} Sand and silt in convection rolls
:link: settling_grains
:link-type: doc
:img-top: ../settling_grains.gif
:img-alt: Grains of three sizes in two convection rolls: the sand falls at once, a part of the silt goes round with the water
:class-card: lf-short

Quartz grains of three sizes in slowly turning water. The sand is on the floor within seconds, 44 % of the silt stays up for good.
:::{card-footer}
`settling_grains.py` · 15 s
:::
::::

::::{grid-item-card} Melting ice
:link: melting_ice
:link-type: doc
:img-top: ../melting_ice.gif
:img-alt: Ice above warm water. Cold plumes sink from the ice, warm water rises between them, and the surface of the ice becomes wavy
:class-card: lf-short

Ice lies on warm water. Cold plumes sink, warm water rises and melts more ice. Fresh or salty water; checked with two papers.
:::{card-footer}
`melting_ice.py` · 1 min
:::
::::

::::{grid-item-card} Ice in a current
:link: ../ice/ice_current
:link-type: doc
:img-top: ../ice/ice_current.png
:img-alt: Temperature and salinity of water that flows over ice, and how fast the ice melts along the current, on the line of a separate solution
:class-card: lf-short

Warm salty water flows over ice. Where it arrives the ice melts fast, further on more slowly, as in a separate solution.
:::{card-footer}
`docs/ice/ice_current.py` · 50 s
:::
::::

::::{grid-item-card} Cold water under ice
:link: cold_water
:link-type: doc
:img-top: ../cold_water.gif
:img-alt: Temperature in a box of water. Warm plumes rise from the bottom and run into a cold layer at the top that stays calm
:class-card: lf-short

Water is heaviest at 4 °C. Warm water convects under a calm, cold layer. The heat flux is within 3 % of a published simulation.
:::{card-footer}
`cold_water.py` · 20 s
:::
::::

::::{grid-item-card} Salt fingers
:link: salt_fingers
:link-type: doc
:img-top: ../salt_fingers.gif
:img-alt: Salinity in a layer of warm salty water over cold fresh water
:class-card: lf-short

Warm salty water lies over cold fresh water. Heat spreads faster than salt, and the salt sinks in fingers.
:::{card-footer}
`salt_fingers.py` · 40 s
:::
::::

::::{grid-item-card} Salt fingers in uniform gradients
:link: salt_fingers_gradient
:link-type: doc
:img-top: ../salt_fingers_gradient.gif
:img-alt: Salinity perturbation of salt fingers in a doubly periodic box
:class-card: lf-short

The same instability far from walls, in a box that is periodic in every direction. Growth rate 0.0871, at most 0.0947 in linear theory.
:::{card-footer}
`salt_fingers_gradient.py` · 45 s
:::
::::

::::{grid-item-card} Unbounded salt fingers, τ = 0.01
:link: salt_fingers_unbounded
:link-type: doc
:img-top: ../salt_fingers_unbounded.gif
:img-alt: Salinity perturbation of unbounded salt fingers on a relative periodic orbit
:class-card: lf-short

Salt that spreads 100 times slower than heat, as in the sea. The period is 0.07378, the spectral code DECS gives 0.07380.
:::{card-footer}
`salt_fingers_unbounded.py` · 5 s on a GPU
:::
::::

::::{grid-item-card} Double-diffusive wake on a refined grid
:link: double_diffusive_wake
:link-type: doc
:img-top: ../double_diffusive_wake.gif
:img-alt: Salinity perturbation in the vortex street behind a cylinder in a double-diffusive background
:class-card: lf-short

A cylinder in a stream that is layered by heat and salt, on a refined grid. Prints the drag, the lift and the frequency of the vortices.
:::{card-footer}
`double_diffusive_wake.py` · 2 min
:::
::::

:::::

(examples-earth)=
## Air, Earth and planets

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} Lee waves behind a cylinder
:link: lee_waves
:link-type: doc
:img-top: ../lee_waves.gif
:img-alt: Lee waves behind a cylinder in a stratified stream
:class-card: lf-short

A layered stream passes an obstacle and makes waves behind it: 2.91 diameters long, 2.51 in a linear estimate.
:::{card-footer}
`lee_waves.py` · 20 s
:::
::::

::::{grid-item-card} Kelvin-Helmholtz billow in a stratified shear layer
:link: kelvin_helmholtz
:link-type: doc
:img-top: ../kelvin_helmholtz.gif
:img-alt: Buoyancy and vorticity of a Kelvin-Helmholtz billow that rolls up
:class-card: lf-short

Light fluid flows over heavy fluid, and the layer between them rolls up. The grid is refined in a band around it.
:::{card-footer}
`kelvin_helmholtz.py` · 80 s
:::
::::

::::{grid-item-card} Chaotic stratified shear layer
:link: kelvin_helmholtz_chaotic
:link-type: doc
:img-top: ../kelvin_helmholtz_chaotic.gif
:img-alt: Buoyancy and vorticity of a row of billows that pair and break down into many small vortices
:class-card: lf-short

Four billows pair, and the flow becomes chaotic. 1.8 million cells on three grid levels.
:::{card-footer}
`kelvin_helmholtz.py` · 22 min on a GPU
:::
::::

::::{grid-item-card} Convection in the Earth's mantle
:link: mantle_convection
:link-type: doc
:img-top: ../mantle_convection.png
:img-alt: Temperature and viscosity in a square of rock with one convection cell: a hot stream rises at one side and a cold one sinks at the other
:class-card: lf-short

Rock that flows slowly, hot below and cold above. The Nusselt number is 4.897, the benchmark of Blankenbach et al. (1989) gives 4.884.
:::{card-footer}
`mantle_convection.py` · 7 s
:::
::::

::::{grid-item-card} Convection inside a planet
:link: planet_core
:link-type: doc
:img-top: ../planet_core.png
:img-alt: Temperature in a ring between a hot core and a cold shell, with five hot plumes
:class-card: lf-short

A liquid layer between a hot core and a cold shell, with gravity towards the centre. The inner and the outer half carry the same heat within 0.2 %.
:::{card-footer}
`planet_core.py` · 5 s
:::
::::

::::{grid-item-card} Magnetoconvection
:link: magnetoconvection
:link-type: doc
:img-top: ../magnetoconvection.gif
:img-alt: Temperature of narrow convection rolls that grow in a strong vertical magnetic field
:class-card: lf-short

A strong magnetic field brakes the flow across it and makes the rolls of a heated layer narrow. The growth rate is compared with linear theory.
:::{card-footer}
`magnetoconvection.py` · 65 s
:::
::::

:::::

(examples-machines)=
## Buildings, energy and machines

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} Air in a room with two people
:link: room_air
:link-type: doc
:img-top: ../room_air.png
:img-alt: CO2 in a room with two people, and the paths of the air
:class-card: lf-short

Fresh air enters under the ceiling. The air that leaves holds 334 ppm more CO2 than the fresh air, 336 in the exact balance.
:::{card-footer}
`room_air.py` · 11 s
:::
::::

::::{grid-item-card} Smoke behind a building
:link: smoke_plume
:link-type: doc
:img-top: ../smoke_plume.png
:img-alt: Smoke from a source above a building, carried away by the wind and rolled up in the wake
:class-card: lf-short

Wind meets a building, and a source above the roof releases smoke. Before it reaches the outlet, 99.92 % of the smoke is in the box.
:::{card-footer}
`smoke_plume.py` · 4 s
:::
::::

::::{grid-item-card} Wind turbines in a row
:link: wind_farm
:link-type: doc
:img-top: ../wind_farm.png
:img-alt: Wind speed around three turbines in a row, slower behind each one
:class-card: lf-short

Each turbine slows the wind for the next one. At the first one the wind has 0.765 of its speed, 0.750 in theory.
:::{card-footer}
`wind_farm.py` · 28 s
:::
::::

::::{grid-item-card} Air between hot plates
:link: heated_channel
:link-type: doc
:img-top: ../heated_channel.png
:img-alt: Temperature of air that warms up along a channel with hot walls, and the Nusselt number that falls to the exact value 7.541
:class-card: lf-short

Air warms up between two hot plates. The Nusselt number falls along the channel to 7.576, the exact value far from the inlet is 7.541.
:::{card-footer}
`heated_channel.py` · 5 s
:::
::::

::::{grid-item-card} Vortex-induced vibration
:link: viv_cylinder
:link-type: doc
:img-top: ../viv/viv_cylinder.gif
:img-alt: Vorticity behind a spring-mounted cylinder that moves across the stream
:class-card: lf-short

The vortices behind a cylinder on a spring push it across the stream, by more than half a diameter.
:::{card-footer}
`viv_cylinder.py` · 30 s
:::
::::

::::{grid-item-card} 3D body from an STL file
:link: stl_body
:link-type: doc
:img-top: ../stl_body.png
:img-alt: Velocity around an ellipsoid at Re = 100, its triangles, and its drag coefficient in time
:class-card: lf-short

Your own body in a 3D stream. Its drag from the force on the surface is 1.341, from the momentum that the stream has lost 1.350.
:::{card-footer}
`stl_body.py` · 75 s
:::
::::

:::::

(examples-materials)=
## Chemistry and materials

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} A reaction in stirred water
:link: stirred_reaction
:link-type: doc
:img-top: ../stirred_reaction.png
:img-alt: Three pictures: the chemical a folded by vortices, the product along the folded border, and the thin straight layers of product without stirring
:class-card: lf-short

Two chemicals react where they meet. Vortices stretch the border between them, and 3.28 times as much product forms.
:::{card-footer}
`stirred_reaction.py` · 13 s
:::
::::

::::{grid-item-card} Spots that divide: Gray-Scott patterns
:link: gray_scott
:link-type: doc
:img-top: ../gray_scott.png
:img-alt: Bright spots of the chemical V on a dark ground after 3000 time units
:class-card: lf-short

Two chemicals in water at rest form spots that grow and divide, as in Pearson (1993).
:::{card-footer}
`gray_scott.py` · 22 s
:::
::::

::::{grid-item-card} Two streams in a micro channel
:link: micro_mixer
:link-type: doc
:img-top: ../micro_mixer.png
:img-alt: Two streams in a channel of 100 micrometres that mix slowly by diffusion, and the mixing index along the channel for walls with and without friction
:class-card: lf-short

Two streams side by side in a channel of 100 micrometres mix only by diffusion. The script prints how well.
:::{card-footer}
`micro_mixer.py` · 33 s
:::
::::

::::{grid-item-card} A reactor filled with grains
:link: packed_bed
:link-type: doc
:img-top: ../packed_bed.png
:img-alt: Pressure and concentration along a box with a bed of grains: the pressure falls along the bed and the substance is used up
:class-card: lf-short

Water with a dissolved substance flows through 20 cm of grains. The pressure falls by 73.80 Pa, the exact value is 73.96 Pa.
:::{card-footer}
`packed_bed.py` · 10 s
:::
::::

::::{grid-item-card} Channel with a porous bed
:link: porous_channel
:link-type: doc
:img-top: ../porous_channel.png
:img-alt: Velocity profiles over and through a porous bed for three Darcy numbers, on the exact solution
:class-card: lf-short

Flow over and through a bed of grains on the floor of a channel, for three beds: within 0.44 % of the exact profile.
:::{card-footer}
`porous_channel.py` · 7 s
:::
::::

::::{grid-item-card} Paint, polymer and mud in a channel
:link: yield_stress_channel
:link-type: doc
:img-top: ../yield_stress_channel.png
:img-alt: Velocity profiles of four fluids between two plates, symbols on the exact lines; the Bingham fluid moves as a plug in the middle
:class-card: lf-short

Four fluids whose viscosity depends on the shear, two of them with a yield stress: within 0.29 % of the exact profiles.
:::{card-footer}
`yield_stress_channel.py` · 10 s
:::
::::

::::{grid-item-card} Rising bubble
:link: rising_bubble
:link-type: doc
:img-top: ../rising_bubble.gif
:img-alt: Phase field of a bubble rising in a box, next to its height, rise velocity and circularity in time
:class-card: lf-short

A bubble rises in a heavier fluid with surface tension: the two cases of the benchmark of Hysing et al. (2009).
:::{card-footer}
`rising_bubble.py` · 22 s
:::
::::

::::{grid-item-card} A drop on a wall
:link: drop_on_a_wall
:link-type: doc
:img-top: ../drop_on_a_wall.gif
:img-alt: A half disc of water on three plates. On the first it spreads, on the second it stays, on the third it draws together
:class-card: lf-short

The same drop of water on three plates with contact angles of 60, 90 and 120 degrees: at rest within 1 degree.
:::{card-footer}
`drop_on_a_wall.py` · 14 s
:::
::::

::::{grid-item-card} Rayleigh–Taylor instability
:link: rayleigh_taylor
:link-type: doc
:img-top: ../rayleigh_taylor.gif
:img-alt: Phase field of a heavy fluid falling through a light fluid at three times
:class-card: lf-short

Heavy fluid on top of light fluid: the light fluid rises in bubbles, the heavy fluid falls in spikes.
:::{card-footer}
`rayleigh_taylor.py` · 5 s
:::
::::

:::::

(examples-basics)=
## Flow basics and checks

The cases that flow solvers are tested with. Start here if you want to see how exact LattiFlow is.

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} Lid-driven cavity
:link: cavity
:link-type: doc
:img-top: ../cavity.png
:img-alt: Speed and streamlines in a lid-driven cavity at Re = 100, and the centre-line velocity against Ghia, Ghia and Shin
:class-card: lf-short

A square box whose lid slides at Re = 100. The largest deviation from the table of Ghia, Ghia and Shin (1982) is 0.0054 of the lid speed.
:::{card-footer}
`cavity.py` · 5 s
:::
::::

::::{grid-item-card} Water between two plates, in SI units
:link: channel_physical
:link-type: doc
:img-top: ../channel_physical.png
:img-alt: Velocity of water between two plates after 3 s
:class-card: lf-short

Water between two plates 1 mm apart, in metres, seconds and pascals, next to the exact values.
:::{card-footer}
`channel_physical.py` · 1 s
:::
::::

::::{grid-item-card} A layer of water heated from below
:link: water_layer
:link-type: doc
:img-top: ../water_layer.png
:img-alt: Temperature and velocity arrows in a layer of water of one centimetre: warm water rises in the middle and cold water sinks at the sides
:class-card: lf-short

One centimetre of water, air or glycerine between a warm and a cold plate. All properties come from the temperature.
:::{card-footer}
`water_layer.py` · 5 s
:::
::::

::::{grid-item-card} Rayleigh–Bénard convection
:link: rayleigh_benard
:link-type: doc
:img-top: ../rayleigh_benard.gif
:img-alt: Temperature in a layer heated from below at Ra = 1e5
:class-card: lf-short

A layer heated from below, given by the Rayleigh and Prandtl numbers. Prints the Nusselt number.
:::{card-footer}
`rayleigh_benard.py` · 30 s
:::
::::

::::{grid-item-card} Dye in convection rolls
:link: dye_in_convection
:link-type: doc
:img-top: ../dye_in_convection.gif
:img-alt: Two drops of dye are drawn out into spirals by two convection rolls
:class-card: lf-short

Two drops of dye, 20 000 particles each, are drawn out into spirals. None of them ever changes to the other roll.
:::{card-footer}
`dye_in_convection.py` · 1 min
:::
::::

::::{grid-item-card} Flow past a cylinder
:link: cylinder
:link-type: doc
:img-top: ../cylinder.gif
:img-alt: Vorticity behind a cylinder at Re = 100
:class-card: lf-short

The vortex street behind a cylinder at Re = 100, with the drag and the frequency of the vortices.
:::{card-footer}
`cylinder.py` · 4 min
:::
::::

::::{grid-item-card} Warm cylinder in a cool stream
:link: heated_cylinder
:link-type: doc
:img-top: ../heated_cylinder.gif
:img-alt: Temperature behind a warm cylinder, carried away in vortices
:class-card: lf-short

How much heat does a stream carry away from a warm cylinder? The Nusselt number at Re = 100 is 5.26, published values are 5.02 and 5.09.
:::{card-footer}
`heated_cylinder.py` · a few min
:::
::::

::::{grid-item-card} Oscillating cylinder
:link: oscillating_cylinder
:link-type: doc
:img-top: ../oscillating_cylinder.gif
:img-alt: Vorticity around a cylinder that moves back and forth in fluid at rest
:class-card: lf-short

A cylinder moves back and forth in fluid at rest. The force on it is compared with the exact solution of Stokes.
:::{card-footer}
`oscillating_cylinder.py` · 20 s
:::
::::

::::{grid-item-card} Turbulence on a coarse grid: four collision models
:link: taylor_green_turbulence
:link-type: doc
:img-top: ../taylor_green_turbulence.gif
:img-alt: Vorticity of the Taylor-Green vortex with four collision models; one of them stops
:class-card: lf-short

A vortex that breaks up into turbulence, on a grid far too coarse for it: which collision models stay stable.
:::{card-footer}
`taylor_green_turbulence.py` · 25 s
:::
::::

::::{grid-item-card} Validation: Taylor–Green vortex at Re = 1600
:link: ../turbulence/taylor_green_re1600
:link-type: doc
:img-top: ../turbulence/taylor_green_re1600.png
:img-alt: Loss of kinetic energy of the Taylor-Green vortex at Re = 1600 on three grids against a spectral solution
:class-card: lf-short

The same vortex on fine grids. The peak of the energy loss is within 0.4 % of a spectral solution with 384³ cells.
:::{card-footer}
`docs/turbulence/taylor_green_re1600.py` · 13 s to 16 min on a GPU
:::
::::

::::{grid-item-card} Validation: turbulent channel at Re_τ = 180
:link: ../turbulence/channel_re180
:link-type: doc
:img-top: ../turbulence/channel_re180.png
:img-alt: Mean velocity and Reynolds stresses of a turbulent channel on two grids against a spectral simulation
:class-card: lf-short

Turbulent flow between two walls, against the spectral simulation of Moser, Kim and Mansour (1999).
:::{card-footer}
`docs/turbulence/channel_re180.py` · 27 to 89 min on a GPU
:::
::::

::::{grid-item-card} Statistics of decaying turbulence
:link: statistics
:link-type: doc
:img-top: ../statistics.gif
:img-alt: Vorticity of two-dimensional turbulence that decays in a periodic box
:class-card: lf-short

Decaying turbulence in 2D: energy budget, spectrum and averages in time, next to a spectral solution.
:::{card-footer}
`statistics.py` · 5 s
:::
::::

:::::

(examples-methods)=
## Refined grids, optimization, stability

What LattiFlow can do beyond a run in time on a uniform grid.

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} Cylinder on a refined grid
:link: cylinder_refined
:link-type: doc
:img-top: ../cylinder_refined.gif
:img-alt: Vorticity on a refined grid
:class-card: lf-short

The cylinder at Re = 100 with small cells only around it and its wake, next to a uniform fine grid.
:::{card-footer}
`cylinder_refined.py` · 10 s
:::
::::

::::{grid-item-card} Refined grid in your own units
:link: cylinder_refined_si
:link-type: doc
:img-top: ../cylinder_refined_si.png
:img-alt: Vorticity behind a cylinder on three refinement levels with the block outlines
:class-card: lf-short

A refined grid in your own units: one more argument, `refine=`, a list of boxes.
:::{card-footer}
`cylinder_refined_si.py` · 5 s
:::
::::

::::{grid-item-card} Immersed cylinder on a refined grid
:link: cylinder_refined_ibm
:link-type: doc
:img-top: ../cylinder_refined_ibm.png
:img-alt: Vorticity of the wake of an immersed cylinder with the outlines of the grid blocks
:class-card: lf-short

A cylinder held by immersed-boundary markers on a refined grid, at rest or towed.
:::{card-footer}
`cylinder_refined_ibm.py` · 55 s
:::
::::

::::{grid-item-card} Sensitivities and a pipe bend
:link: adjoint_bend
:link-type: doc
:img-top: ../adjoint_bend.gif
:img-alt: Sensitivity of the dissipation to a Brinkman field, and the optimized pipe bend
:class-card: lf-short

Which layout of a pipe bend loses the least energy? Topology optimization with one adjoint solve per step.
:::{card-footer}
`adjoint_bend.py` · 20 s
:::
::::

::::{grid-item-card} Shape of least drag
:link: adjoint_shape
:link-type: doc
:img-top: ../adjoint_shape.gif
:img-alt: A cylinder in a channel changes into a slender body with pointed ends while its drag coefficient falls
:class-card: lf-short

Which body of a given area has the least drag? The outline changes step by step.
:::{card-footer}
`adjoint_shape.py` · 3 min
:::
::::

::::{grid-item-card} Onset of convection by Newton and Arnoldi
:link: ecs_onset
:link-type: doc
:img-top: ../ecs/onset_rbc_mode.png
:img-alt: Temperature and velocity of the unstable mode at Ra = 1900
:class-card: lf-short

The state of rest of a heated layer, also where it is unstable. Its growth rate changes sign between Ra = 1500 and 1900.
:::{card-footer}
`ecs_onset.py` · 3 s
:::
::::

::::{grid-item-card} Unstable steady wake and its eigenmode
:link: ecs_cylinder
:link-type: doc
:img-top: ../ecs_cylinder_mode.png
:img-alt: Steady wake at Re = 100 found by Newton and its leading eigenmode
:class-card: lf-short

The steady wake at Re = 100. It is unstable, so a run in time leaves it; Newton-Krylov finds it, with its eigenmode.
:::{card-footer}
`ecs_cylinder.py` · 7 min on a GPU
:::
::::

::::{grid-item-card} Validation: equilibrium EQ1 of plane Couette flow
:link: ecs_couette
:link-type: doc
:img-top: ../ecs/couette_eq1_fields.png
:img-alt: Equilibrium EQ1 of plane Couette flow at Re = 400 from the spectral database and from LattiFlow
:class-card: lf-short

An equilibrium of plane Couette flow at Re = 400 from the Channelflow database, with its eigenvalues.
:::{card-footer}
`docs/ecs/couette_equilibria.py` · for a GPU
:::
::::

::::{grid-item-card} Validation: bifurcation diagram of Rayleigh–Bénard convection
:link: ../ecs-guide
:link-type: doc
:img-top: ../ecs/rbc_bifurcation.png
:img-alt: Nusselt number of the conduction state and of the convection rolls against the Rayleigh number, with a spectral reference
:class-card: lf-short

From rest to convection rolls. The critical Rayleigh number is 1708.6, linear theory gives 1707.9.
:::{card-footer}
[Section 5.4 of the guide](../ecs-guide.md#54-bifurcation-diagram-of-rayleighbénard-convection)
:::
::::

::::{grid-item-card} A long run in two jobs
:link: long_run
:link-type: doc
:img-top: ../long_run.gif
:img-alt: Vorticity behind a cylinder, drawn from the HDF5 file that two jobs have written
:class-card: lf-short

One run in two jobs with a checkpoint between them. The result is the same as without the break.
:::{card-footer}
`long_run.py` · 80 s
:::
::::

::::{grid-item-card} Wake in 2D, convection and salt fingers in 3D
:link: gpu_showcase
:link-type: doc
:img-top: ../lattiflow3d.gif
:img-alt: Cylinder wake in 2D, Rayleigh–Bénard convection and salt fingers in 3D
:class-card: lf-short

Three flows in one animation, two of them in 3D.
:::{card-footer}
`wake2d.py` · for a GPU
:::
::::

:::::

## C++ programs

| Example | What it does | Run |
|---|---|---|
| [run.cpp](../../examples/run.cpp) | `lattiflow_run`: periodic shear wave, prints the speed in MLUPS | `./build/release/lattiflow_run --lattice D2Q9 --device gpu --size 2048 --steps 2000` |
| [cavity.cpp](../../examples/cavity.cpp) | `lattiflow_cavity`: lid-driven cavity against Ghia, Ghia & Shin (1982) | `./build/release/lattiflow_cavity --re 100 --n 128 --device gpu` |
| [mpi_vortices.cpp](../../examples/mpi_vortices.cpp) | `lattiflow_mpi`: decaying vortices on several processes with MPI, against the exact solution | `mpiexec -n 2 --bind-to none ./build/mpi/lattiflow_mpi --device cpu --kokkos-num-threads=4` |

`lattiflow_mpi` is built when MPI is on (`bash scripts/build.sh mpi --no-test`,
[MPI guide](../mpi-guide.md)). It prints the same largest error on any number
of processes: 1.17·10⁻⁴ of the speed with the default 256 × 256 cells (compared on 1, 2 and 4).

(examples-feature)=
## Find an example by feature

"Stable" and "experimental" are in the [feature status](../feature-status.md).

| Feature | Example | Not shown by an example yet |
|---|---|---|
| Flow basics and boundaries | `cavity.py`, `channel_physical.py`, `cylinder.py`; free slip in `cylinder_refined.py`; convective outflow and an inlet that changes in time in `double_diffusive_wake.py`; an inlet profile in `river_outfall.py` and `smoke_plume.py`; openings in any direction in `branching_vessel.py` | partial slip (scripts in `docs/boundaries/`) |
| Bodies and forces | `cylinder.py` (interpolated wall, force), `cylinder_refined_ibm.py` (immersed boundary, at rest or towed), `viv_cylinder.py` (spring-mounted), `oscillating_cylinder.py` (prescribed motion), `stl_body.py` (STL file, 3D), `branching_vessel.py` (flow inside a surface, 3D) | a body that rotates, that the flow turns, or that falls freely ([guide](../user-guide/bodies.md)) |
| Scalars and buoyancy | `rayleigh_benard.py`, `salt_fingers.py`, `salt_fingers_gradient.py`, `salt_fingers_unbounded.py`, `convection3d.py`, `water_layer.py`; a given heat flux in `ocean_surface.py`; a passive scalar in `smoke_plume.py`, `heated_channel.py` and `capillary_pulse.py`; gravity towards a centre in `planet_core.py`; the real density of water in `cold_water.py`; a warm shape and the heat that leaves it in `heated_cylinder.py` | walls with a transfer coefficient (snippet in the [units guide](../units-guide.md)), a shape with a given heat flux ([guide](../user-guide/scalars.md#a-shape-that-is-warm-or-gives-heat)) |
| Particles | dye in `dye_in_convection.py`, grains with a weight in `settling_grains.py` | in 3D and on refined grids ([guide](../user-guide/particles.md)) |
| Ice that melts and freezes | `melting_ice.py` (fresh water, or salty with `--salinity`); flat ice in a current in `docs/ice/ice_current.py` | freezing, SI units, water that is heaviest at 4 °C, small cells at the ice, flat ice on the sea (scripts in the [guide](../user-guide/ice.md)); ice in 3D |
| Your own terms and ready formulas | a reaction in `stirred_reaction.py`, `plankton_bloom.py`, `gray_scott.py`, `packed_bed.py`, `blood_vessel.py`, `river_outfall.py` and `heart_waves.py`; a viscosity law in `blood_vessel.py`, `branching_vessel.py`, `yield_stress_channel.py` and `mantle_convection.py`; a force that depends on the velocity in `wind_farm.py` | |
| Source terms and sponge layers | `lee_waves.py`, `salt_fingers_gradient.py`, `double_diffusive_wake.py` (background gradients), `kelvin_helmholtz.py` (background velocity), `magnetoconvection.py` (drag with one rate per component), `stokes_ekman.py` (rotation, wind stress, Stokes drift), `smoke_plume.py`, `room_air.py` and `river_outfall.py` (a source in one place) | a source given as a rate for the whole box (script in the [units guide](../units-guide.md)) |
| Porous media | `porous_channel.py`, `packed_bed.py` (with the Forchheimer drag) | zones on refined grids ([guide](../user-guide/porous-media.md)) |
| Two-phase flow | `rayleigh_taylor.py`, `rising_bubble.py` (`--scheme weno5`: the interface by finite volumes), `drop_on_a_wall.py` (contact angle), `dam_break.py` (water and air, against measurements; `--width 1`: in 3D) | a drop away from walls, layered channel flow (scripts in `docs/multiphase/`) |
| Refined grids | `cylinder_refined.py`, `cylinder_refined_ibm.py`, `cylinder_refined_si.py`, `heated_cylinder.py` (a warm shape), `double_diffusive_wake.py` (scalars, sponges), `kelvin_helmholtz.py` (background velocity), `rising_bubble.py --adaptive` and `dam_break.py --adaptive` (two fluids, the finest level moves with the interface), `branching_vessel.py` (3D, only blocks with fluid are stored) | finer levels in 3D |
| Turbulence and collision models | BGK, MRT, LES and HRR in `taylor_green_turbulence.py`; TRT in `channel_physical.py`, `porous_channel.py` and `adjoint_bend.py` | LES with TRT (script in `docs/collision/`) |
| Post-processing and statistics | `statistics.py`; Strouhal number in `cylinder.py`, Nusselt number in `rayleigh_benard.py` and `heated_cylinder.py` | probes |
| Output | VTK: `cylinder.py --vtk`, `cylinder_refined.py --vtk`, `statistics.py`; HDF5: `long_run.py` | NumPy snapshots ([running a simulation](../user-guide/running.md)) |
| Run manager and checkpoints | run manager in `cavity.py`, `cylinder.py`, `rayleigh_benard.py`, `salt_fingers.py`, `lee_waves.py`; checkpoint and restart in `long_run.py` | wall-clock limit ([running a simulation](../user-guide/running.md)) |
| Setup check | | all of it ([guide](../user-guide/preflight.md)) |
| MPI | `mpi_vortices.cpp` (C++ only) | bodies and scalars on several processes ([MPI guide](../mpi-guide.md)) |
| GPU | every script with `--device gpu`; `wake2d.py`, `convection3d.py` | |
| Adjoint and optimization | `adjoint_bend.py` (topology), `adjoint_shape.py` (shape) | unsteady adjoint, scalar adjoint (scripts in `docs/adjoint/`) |
| Exact coherent structures | `ecs_onset.py`, `ecs_rbc_validation.py`, `ecs_cylinder.py`, `ecs_cylinder_orbit.py` | continuation in a parameter (script `docs/ecs/cylinder_branches.py`) |

## About the scripts

The examples are scripts in the repository's [`examples/`](../../examples/)
folder. Run them from the repository root
after the [installation](../getting-started/installation.md) (the Python
examples need the Python package, and `matplotlib` for the pictures). Nothing
is run when this site is built: the pictures are the ones committed in `docs/`.

Most scripts take `--device cpu` or `--device gpu`, a size option and a time
or steps option; `--help` lists the options of each. While it runs, a script
prints a progress line about every two seconds: the step, the speed in MLUPS
(million lattice updates per second), the time passed and the time left. At
the end it prints a result and saves a picture in the current folder or in
its subfolder `build/`.

The times on the cards are for the default settings on 8 CPU threads of a
workstation that was running other jobs at the same time (`stokes_ekman.py`:
one thread; `room_air.py`, `river_outfall.py`, `heart_waves.py`,
`wind_farm.py`, `capillary_pulse.py` and `planet_core.py`: 16 threads). The
docstring of each script states the equations it solves and names a longer or
finer run.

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
animations on this page were made that way, most of them on a GPU; the page of
each example names the command. The still picture of each run is next to its animation in `docs/`
(`rayleigh_benard.png` next to `rayleigh_benard.gif`).

The scripts for the adjoint and for exact coherent structures build their case
with `Simulation` and reach the feature itself through `sim.solver`, because
`Simulation` has no method for it yet.

```{toctree}
:hidden:
:caption: Health and biology

blood_vessel
branching_vessel
capillary_pulse
heart_waves
```

```{toctree}
:hidden:
:caption: Sea, rivers and lakes

ocean_surface
langmuir_turbulence
stokes_ekman
river_outfall
dam_break
plankton_bloom
settling_grains
melting_ice
../ice/ice_current
cold_water
salt_fingers
salt_fingers_gradient
salt_fingers_unbounded
double_diffusive_wake
```

```{toctree}
:hidden:
:caption: Air, Earth and planets

lee_waves
kelvin_helmholtz
kelvin_helmholtz_chaotic
mantle_convection
planet_core
magnetoconvection
```

```{toctree}
:hidden:
:caption: Buildings, energy and machines

room_air
smoke_plume
wind_farm
heated_channel
viv_cylinder
stl_body
```

```{toctree}
:hidden:
:caption: Chemistry and materials

stirred_reaction
gray_scott
micro_mixer
packed_bed
porous_channel
yield_stress_channel
rising_bubble
drop_on_a_wall
rayleigh_taylor
```

```{toctree}
:hidden:
:caption: Flow basics and checks

cavity
channel_physical
water_layer
rayleigh_benard
dye_in_convection
cylinder
heated_cylinder
oscillating_cylinder
taylor_green_turbulence
../turbulence/taylor_green_re1600
../turbulence/channel_re180
statistics
```

```{toctree}
:hidden:
:caption: Refined grids, optimization, stability

cylinder_refined
cylinder_refined_si
cylinder_refined_ibm
adjoint_bend
adjoint_shape
ecs_onset
ecs_cylinder
ecs_couette
long_run
gpu_showcase
```
