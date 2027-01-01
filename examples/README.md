# Examples

One script per feature of LattiFlow. Run them from the repository root, after
the [installation](../docs/getting-started/installation.md); the pictures
need `matplotlib`, the `ecs_*` examples and `adjoint_shape.py` need `scipy`,
`long_run.py` needs `h5py`, `convection3d.py` and `render3d.py` need `vtk`, and the GIFs
need `pillow`.

```bash
python examples/cavity.py
```

Most scripts take `--device cpu` or `--device gpu` (default: the GPU if the
build has one), a size option and a time or steps option; `--help` lists the
options of each. While it runs, a script prints a progress line about every
two seconds. At the end it prints a result and saves a picture in the current
folder or in its subfolder `build/`.

The pictures and a short text for each example are on the
[examples page](../docs/examples/index.md) of the documentation.

## How the inputs are given

- **`Simulation`**: the script gives lengths, speeds, viscosity and
  diffusivities, and `lattiflow.Simulation` chooses the cell size and the time
  step ([units guide](../docs/units-guide.md)). The numbers are in SI units
  (`channel_physical.py`) or in the units of equations made dimensionless: the
  script then computes the coefficient in front of each term from the
  dimensionless numbers (Reynolds, Rayleigh, Prandtl, ...) in its first lines.
- **`Simulation`** and **`sim.solver`**: the scripts for exact coherent
  structures and the adjoint build their case with `Simulation` and reach the
  feature through its solver, `sim.solver`, which works in lattice units
  (lengths in cells, times in steps).

## The collection

Run times are for the default settings on 8 CPU threads of a workstation
that was running other jobs at the same time (the add-ons: on a server CPU; "More fields": 16 threads); "GPU" marks scripts that are
made for a GPU. "Check" is the number the script prints next to a reference.

| Feature | Example | Interface | Run time | Check |
|---|---|---|---|---|
| **Flow basics and boundaries** | | | | |
| Walls, a moving wall, steady state | [cavity.py](cavity.py) | `Simulation`, dimensionless | 5 s | centre-line velocity against Ghia, Ghia & Shin (1982): largest deviation 0.0054 U |
| SI units, body force, periodic sides | [channel_physical.py](channel_physical.py) | `Simulation`, SI | 1 s | exact parabola, flow rate and wall shear stress |
| Inlet, pressure outlet | [cylinder.py](cylinder.py) | `Simulation`, dimensionless | 4 min | drag coefficient and Strouhal number (printed, no reference in the script) |
| Free-slip walls | [cylinder_refined.py](cylinder_refined.py) | `Simulation`, dimensionless | see below | |
| Convective outflow, inlet that changes in time | [double_diffusive_wake.py](double_diffusive_wake.py) | `Simulation`, dimensionless | 2 min | see below |
| Inlet profiles, partial slip | none yet | | | |
| **Bodies and forces** | | | | |
| Body with an interpolated wall, force on it | [cylinder.py](cylinder.py) | `Simulation`, dimensionless | 4 min | as above |
| Immersed boundary, body at rest or towed | [cylinder_refined_ibm.py](cylinder_refined_ibm.py) (`--moving`) | `Simulation`, dimensionless | 55 s | drag, lift and Strouhal number (printed) |
| Spring-mounted body | [viv_cylinder.py](viv_cylinder.py) | `Simulation`, dimensionless | 30 s | amplitude and frequency ratio (printed; the sweep is in [docs/viv](../docs/viv/README.md)) |
| Body that moves as prescribed | [oscillating_cylinder.py](oscillating_cylinder.py) | `Simulation`, dimensionless | 20 s | added mass 1.58 and friction 0.569 against Stokes' 1.506 and 0.566 |
| Body from an STL file in 3D | [stl_body.py](stl_body.py) | `Simulation`, dimensionless | 75 s | drag coefficient from the surface and from the momentum balance: 1.341 and 1.350 |
| **Scalars and buoyancy** | | | | |
| One scalar with buoyancy: Rayleigh-Bénard convection | [rayleigh_benard.py](rayleigh_benard.py) | `Simulation`, dimensionless | 30 s | Nusselt number; 2.6462 at Ra = 10⁴ as in the units guide |
| Two scalars: salt fingers | [salt_fingers.py](salt_fingers.py) | `Simulation`, dimensionless | 40 s | Nusselt and Sherwood numbers, flux ratio below 1 (measured values) |
| Heat that leaves a body: a warm cylinder in a cool stream, on a refined grid | [heated_cylinder.py](heated_cylinder.py) | `Simulation`, dimensionless | a few min | Nusselt number 5.26 at Re = 100 (5.15 with `--cells 48`), published 5.02 and 5.09 |
| Particles that follow the flow: dye in convection rolls | [dye_in_convection.py](dye_in_convection.py) | `Simulation`, dimensionless | 1 min | steady flow: each particle stays on its streamline, mean error 2·10⁻⁴ of the largest stream function |
| Grains that settle: sand and silt in convection rolls | [settling_grains.py](settling_grains.py) | `Simulation`, SI | 15 s | share of the silt that never sinks against the share of the water inside closed lines: 43.8 % and 42.9 % |
| Convection in 3D, volume rendering | [convection3d.py](convection3d.py), [render3d.py](render3d.py) | `Simulation`, dimensionless | GPU | |
| Walls with a given heat flux or a transfer coefficient; a passive dye | none yet (snippets in the [units guide](../docs/units-guide.md)) | | | |
| **Source terms and sponge layers** | | | | |
| Scalar about a background gradient, sponge layers | [lee_waves.py](lee_waves.py) | `Simulation`, dimensionless | 20 s | wavelength 2.91 D next to the linear estimate 2.51 D |
| Two scalars about background gradients on a refined grid, sponge layers, smooth start | [double_diffusive_wake.py](double_diffusive_wake.py) | `Simulation`, dimensionless | 2 min | drag coefficient 1.117, rms lift coefficient 0.150, Strouhal number 0.1502 (printed; 1.063, 0.157 and 0.1456 with `--levels 3 --time 250`) |
| Drag with one rate per component (strong magnetic field), scalar about a background gradient | [magnetoconvection.py](magnetoconvection.py) | `Simulation`, dimensionless | 65 s | growth rate of the rolls 0.0720 (exact 0.0849; 0.0798 with `--cells 96`), Nusselt number 1.64 (1.71 with `--cells 96`, 1.78 in Bader & Zhu 2023) |
| Rotation, wind stress on a free-slip surface, Stokes drift of surface waves | [stokes_ekman.py](stokes_ekman.py) | `Simulation`, dimensionless | 20 s on one thread | largest error of the Eulerian mean current against the exact profiles: 4.0·10⁻⁴ of the largest speed without the drift, 7.9·10⁻⁴ with it |
| Background velocity (shear layer) on a refined grid, stratification | [kelvin_helmholtz.py](kelvin_helmholtz.py) | `Simulation`, dimensionless | 80 s | growth rate 0.0857 U/d, largest energy 5.56·10⁻³ U² at t = 62 |
| Two scalars about background gradients, periodic in every direction | [salt_fingers_gradient.py](salt_fingers_gradient.py) | `Simulation`, dimensionless | 45 s | growth rate of the fingers 0.0871 U / H (linear theory: 0.0947 for the fastest), flux ratio 0.82 |
| Salt of low diffusivity (`weno5`), start from a given solution | [salt_fingers_unbounded.py](salt_fingers_unbounded.py) | `Simulation`, dimensionless | 5 s on a GPU | period 0.07378 (DECS: 0.07380), Nu 1.2861 (1.2864), Sh 2303 (2304) |
| **Porous media** | | | | |
| Porous bed in a channel | [porous_channel.py](porous_channel.py) | `Simulation`, dimensionless | 7 s | exact Brinkman solution: largest error 0.04 % to 0.44 % of u_max |
| **Two-phase flow** | | | | |
| Two fluids with gravity | [rayleigh_taylor.py](rayleigh_taylor.py) | `Simulation`, dimensionless | 5 s | bubble and spike positions (printed) |
| Rising bubble with surface tension, density ratios of 10 and 1000 | [rising_bubble.py](rising_bubble.py) | `Simulation` | 22 s | benchmark of Hysing et al. (2009), test cases 1 and 2: rise velocity, centre of mass and circularity (printed next to the reference ranges); `--adaptive`: small cells only around the interface, on blocks that move with it |
| Dam break: a column of water falls and runs along the floor, water and air | [dam_break.py](dam_break.py) | `Simulation`, SI | 20 s | front against the measurements of Martin & Moyce (1952): 4.9 % behind on average at Re 500, 3.5 % at Re 4000 with `--cells 128`; in 3D between side walls (`--width 1`, for a GPU) 6.8 % at Re 500; real water (Re 61000) is out of reach |
| Contact angle of two fluids at a wall | [drop_on_a_wall.py](drop_on_a_wall.py) | `Simulation`, SI units | 27 s | drops at rest on plates of 60, 90 and 120 degrees: 58.8, 88.8 and 119.6 degrees measured (printed) |
| **Refined grids** | | | | |
| Refinement, 2 to 4 levels, in fixed boxes or (`--adaptive`) following the wake | [cylinder_refined.py](cylinder_refined.py) | `Simulation`, dimensionless | 10 s on 8 cores of a server | refined against uniform grid: wake velocity, Strouhal number |
| Immersed body on a refined grid | [cylinder_refined_ibm.py](cylinder_refined_ibm.py) | `Simulation`, dimensionless | 55 s | as above |
| Refined grid in your own units: `Simulation(..., refine=...)` | [cylinder_refined_si.py](cylinder_refined_si.py) | `Simulation`, dimensionless | 5 s on 8 cores of a server | drag coefficient 2.058 and Strouhal number 0.239 (printed; uniform grids in the [guide](../docs/user-guide/grid-refinement.md)) |
| **Turbulence and collision models** | | | | |
| TRT collision | [channel_physical.py](channel_physical.py), [adjoint_bend.py](adjoint_bend.py) | | | |
| BGK, MRT, LES and HRR at a high Reynolds number | [taylor_green_turbulence.py](taylor_green_turbulence.py) | `Simulation`, dimensionless | 25 s | BGK stops at t = 6.3; energy left with MRT, LES and HRR 0.221, 0.196 and 0.301 (stable, not exact) |
| **Post-processing and statistics** | | | | |
| Time series, energy budget, spectra, PDFs, averages, vortex criteria | [statistics.py](statistics.py) | `Simulation`, dimensionless | 5 s | energy budget dE/dt = -ε; energy and enstrophy against a spectral code |
| Strouhal number, vorticity plots | [cylinder.py](cylinder.py) | `Simulation` | 4 min | |
| Nusselt number | [rayleigh_benard.py](rayleigh_benard.py) | `Simulation` | 30 s | |
| **Output** | | | | |
| VTK for ParaView | [cylinder.py](cylinder.py) `--vtk`, [cylinder_refined.py](cylinder_refined.py) `--vtk`, [statistics.py](statistics.py) | | | |
| HDF5 snapshots | [long_run.py](long_run.py) | `Simulation`, dimensionless | 80 s | |
| NumPy snapshots | none yet | | | |
| **Run manager and checkpoints** | | | | |
| Progress lines, callbacks, stop when steady | [cavity.py](cavity.py), [cylinder.py](cylinder.py), [rayleigh_benard.py](rayleigh_benard.py), [salt_fingers.py](salt_fingers.py), [lee_waves.py](lee_waves.py) | `Simulation` | | |
| Checkpoint and restart | [long_run.py](long_run.py) | `Simulation`, dimensionless | 80 s | restarted run against a run without a break: difference 0 |
| Wall-clock limit | none yet ([guide](../docs/user-guide/running.md)) | | | |
| **Setup check** (`lattiflow.check`) | none yet | | | |
| **MPI** (C++ only) | [mpi_vortices.cpp](mpi_vortices.cpp) | C++ `Solver` | 8 s | exact solution: largest error 1.17·10⁻⁴, the same on 1, 2 and 4 processes |
| **GPU** | every script with `--device gpu`; [wake2d.py](wake2d.py), [convection3d.py](convection3d.py), [make_3d_animation.py](make_3d_animation.py) make one animation of three flows | | GPU | |
| **Adjoint and optimization** | | | | |
| Steady adjoint, topology optimization | [adjoint_bend.py](adjoint_bend.py) | `Simulation`, feature on `sim.solver` | 20 s | adjoint gradient against a finite difference |
| Shape adjoint, shape optimization at fixed area | [adjoint_shape.py](adjoint_shape.py) | `Simulation`, feature on `sim.solver` | 3 min on 8 cores of a server | adjoint gradient against a finite difference; drag before and after |
| Unsteady adjoint, scalar adjoint | none yet (scripts in [docs/adjoint](../docs/adjoint/)) | | | |
| **Exact coherent structures** | | | | |
| Newton and Arnoldi on a steady state | [ecs_onset.py](ecs_onset.py) | `Simulation` | 3 s | growth rate changes sign between Ra 1500 and 1900 |
| The same with more Rayleigh numbers, and the convection roll | [ecs_rbc_validation.py](ecs_rbc_validation.py), [ecs_rbc_mode.py](ecs_rbc_mode.py) | `Simulation` | 20 s, 40 s | critical Rayleigh number |
| Steady cylinder wake and its eigenmodes | [ecs_cylinder.py](ecs_cylinder.py), [ecs_cylinder_mode.py](ecs_cylinder_mode.py), [ecs_cylinder_modes.py](ecs_cylinder_modes.py) | `Simulation` (`ecs_cylinder.py --refine`: a refined grid) | GPU | |
| Periodic orbit and Floquet multipliers | [ecs_cylinder_orbit.py](ecs_cylinder_orbit.py) | `Simulation` | GPU | period against a reference code |
| Continuation in a parameter | none yet (script [docs/ecs/cylinder_branches.py](../docs/ecs/cylinder_branches.py)) | | | |
| **Add-ons: ready formulas for one field** | | | | |
| Blood: viscosity by Carreau and Casson, a heartbeat, a narrowed vessel, a drug that breaks down | [blood_vessel.py](blood_vessel.py) | `Simulation`, SI | 56 s | steady profiles within 0.21 % of the exact ones |
| Blood in a branching vessel in 3D: flow inside a closed surface, openings in any direction, a heartbeat, flow rates, stress on the curved wall | [branching_vessel.py](branching_vessel.py) | `Simulation`, SI | 80 s | the four ends take 98.4 % of the inflow (the curved walls lose the rest); stress on the wall: middle value 1.61 Pa |
| Yield stress and power-law fluids | [yield_stress_channel.py](yield_stress_channel.py) | `Simulation`, dimensionless | 10 s | profiles of four laws within 0.29 % of the exact ones |
| Properties of water, air and glycerine | [water_layer.py](water_layer.py) | `Simulation`, SI | 5 s | Nusselt number 3.09 in the volume, 3.02 at the walls |
| Reaction a + b, stirred and at rest | [stirred_reaction.py](stirred_reaction.py) | `Simulation`, dimensionless | 13 s | a + product constant to 8e-13; 3.28 times as much product when stirred |
| Plankton, nutrient and light | [plankton_bloom.py](plankton_bloom.py) | `Simulation`, dimensionless | 9 s | total constant to 8e-13 |
| Gray-Scott spots | [gray_scott.py](gray_scott.py) | `Simulation`, dimensionless | 22 s | largest difference to finite differences 0.032 with `--check` |
| Sea surface with wind, waves and cooling (3D) | [ocean_surface.py](ocean_surface.py) | `Simulation`, SI | 14 s | mean current and cooling equal the exact totals to 4 digits |
| Cold fresh water, heaviest at 4 °C: its real density drives the flow, convection beside a calm layer | [cold_water.py](cold_water.py) | `Simulation`, SI | 20 s | Nusselt number 6.83 in the volume, 6.96 and 6.88 at the walls, published 7.05; temperature in the middle 0.654 of the difference, published 0.649 |
| Melting ice above warm water: cold plumes sink, the surface of the ice changes its shape; also in salt water with `--salinity 2` | [melting_ice.py](melting_ice.py) | `Simulation`, dimensionless | 1 min | 17.5 % of the ice melts in 60 free-fall times; the heat of water and ice stays the same to 10⁻¹², and the ice takes the heat that the water loses |
| Mantle convection, viscosity that depends on the temperature | [mantle_convection.py](mantle_convection.py) | `Simulation`, dimensionless | 7 s | Nusselt number 4.897, benchmark 4.884 (constant viscosity) |
| Smoke behind a building in a wind profile | [smoke_plume.py](smoke_plume.py) | `Simulation`, SI | 4 s | 99.9 % of the released smoke is in the box before it reaches the outlet |
| Air between hot plates | [heated_channel.py](heated_channel.py) | `Simulation`, SI | 5 s | Nusselt number 7.576, exact 7.541 |
| Pressure and a reaction in a packed bed | [packed_bed.py](packed_bed.py) | `Simulation`, SI | 10 s | slope of the pressure 369.0 Pa/m, exact 369.8 |
| Mixing in a micro channel, walls without friction and real walls | [micro_mixer.py](micro_mixer.py) | `Simulation`, SI units | 33 s | largest error 0.0069 without friction at the walls |
| **More fields** | | | | |
| Air and CO2 in a room with two people | [room_air.py](room_air.py) | `Simulation`, SI | 11 s | CO2 in the outlet 333.9 ppm, 336.3 from the balance |
| Waste water in a river with an island | [river_outfall.py](river_outfall.py) | `Simulation`, SI | 11 s | released = removed + carried out within 0.13 % |
| Spiral wave in heart tissue | [heart_waves.py](heart_waves.py) | `Simulation`, dimensionless | 12 s | speed of a front 4.238, exact 4.200 |
| Wind turbines in a row, a force from a formula | [wind_farm.py](wind_farm.py) | `Simulation`, SI | 28 s | speed at the first disc 0.765, momentum theory 0.750 |
| A pulse of a drug in a capillary | [capillary_pulse.py](capillary_pulse.py) | `Simulation`, SI | 2 s | Taylor dispersion 2.869, exact 2.905 |
| Convection inside a planet, gravity towards the centre | [planet_core.py](planet_core.py) | `Simulation`, dimensionless | 5 s | Nusselt number 1.008 at rest; 4.02 in both halves of the layer |

Two C++ programs are built with the library: [run.cpp](run.cpp)
(`lattiflow_run`, a speed test) and [cavity.cpp](cavity.cpp)
(`lattiflow_cavity`, the lid-driven cavity). A third one is built when MPI is on:
[mpi_vortices.cpp](mpi_vortices.cpp) (`lattiflow_mpi`),

```bash
bash scripts/build.sh mpi --no-test
mpiexec -n 2 --bind-to none ./build/mpi/lattiflow_mpi --device cpu --kokkos-num-threads=4
```

[progress.py](progress.py) prints the progress lines of the scripts that do
not use the run manager.

## Longer runs

The defaults are short. The longer case of each script is named in its
docstring:

```bash
python examples/rayleigh_benard.py --cells 128                  # 512 x 128 cells
python examples/salt_fingers.py --cells 128                     # 512 x 128 cells
python examples/rayleigh_taylor.py --width 128 --time 4         # 128 x 512 cells
python examples/rising_bubble.py --case 2 --cells 128 --device gpu    # density ratio 1000, 256 x 512 cells
python examples/rising_bubble.py --cells 128 --adaptive --device gpu    # small cells only around the interface
python examples/drop_on_a_wall.py --gif drop_on_a_wall.gif         # the drops on the way to rest
python examples/branching_vessel.py --cells 16 --device gpu     # 16 cells across the first vessel
python examples/cold_water.py --cells 128 --device gpu          # finer grid for the thin warm layer
python examples/cylinder_refined.py --levels 4 --steps 30000    # 4 levels, developed vortex shedding
python examples/double_diffusive_wake.py --levels 3 --time 250 --device gpu   # 64 cells across the cylinder
python examples/kelvin_helmholtz.py --cells 18 --device gpu     # 36 cells per unit length in the layer
python examples/kelvin_helmholtz.py --waves 4 --reynolds 4000 --richardson 0.05 --cells 18 --band 6 4 --time 160 --device gpu    # chaotic, 22 min
python examples/viv_cylinder.py --cells 24 --time 150           # settled amplitude
python examples/oscillating_cylinder.py --kc 5 --cells 48 --device gpu    # long path, vortices
python examples/stl_body.py --cells 20 --time 20 --device gpu   # 1.3 million cells
python examples/taylor_green_turbulence.py --cells 64 --device gpu        # 64^3 cells
python examples/adjoint_bend.py --cells 48 --iterations 80
python examples/adjoint_shape.py --cells 96 --iterations 12 --device gpu   # finer grid
```

## Animations

The scripts whose flow changes in time take `--gif PATH` and then also save
an animated GIF: `cylinder.py`, `rayleigh_benard.py`, `salt_fingers.py`,
`salt_fingers_gradient.py`, `lee_waves.py`, `double_diffusive_wake.py`,
`kelvin_helmholtz.py`, `magnetoconvection.py`, `rayleigh_taylor.py`, `rising_bubble.py`, `dam_break.py`,
`viv_cylinder.py`, `oscillating_cylinder.py`, `taylor_green_turbulence.py`,
`gray_scott.py`, `smoke_plume.py`, `statistics.py`, `long_run.py`, `drop_on_a_wall.py`,
`branching_vessel.py`, `cold_water.py`, `melting_ice.py`, `cylinder_refined.py`, `cylinder_refined_si.py` and `heated_cylinder.py`.
`adjoint_bend.py` and `adjoint_shape.py` take it too and animate the
optimization, one frame per iteration. This needs `matplotlib` and Pillow
(`pip install pillow`); nothing else. The colour range is the same in every
frame.

`adjoint_bend.py`, `channel_physical.py`, `cylinder_refined_ibm.py` and
`porous_channel.py` take `--snapshot PATH` and then also save a picture of the
flow at the end.

```bash
python examples/rayleigh_benard.py --gif rayleigh_benard.gif
```

## Tests

`python/tests/test_examples.py` runs every script of the table that is not
marked "GPU" for a few seconds with small arguments and checks the printed
numbers loosely:

```bash
python -m pytest python/tests/test_examples.py
```
