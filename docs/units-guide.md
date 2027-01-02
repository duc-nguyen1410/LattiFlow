# Physical units

`Solver` works in lattice units: the cell size is 1, the time step is 1 and
the density is 1. A velocity of `1.0` there means one cell per time step,
about 1.7 times the lattice speed of sound, and the run fails. The module
`lattiflow.units` lets you give metres, seconds, kilograms and pascals
instead:

- `lattiflow.Simulation` is a front end over `Solver`, in 2D and
  3D. You give the size of the domain, the resolution, the fluid and a
  reference velocity; it chooses the cell size and the time step, checks
  them, builds the solver and returns results in SI units. With one more
  argument, `refine=`, the grid is refined in boxes
  ([refined grids](#refined-grids) below).
- `lattiflow.Units` is the conversion alone, for use with `Solver` or
  `RefinedSolver` directly.

The derivation of the conversion is in the
[LBM guide, section 6](lbm-guide.md#6-units-lattice-and-physical).

## 1. A complete example

Water (viscosity 10⁻⁶ m²/s, density 1000 kg/m³) between two resting plates
1 mm apart, driven by a pressure gradient of 80 Pa/m. The exact steady flow
is a parabola with 1 cm/s in the middle, so the Reynolds number is 10.

```python
import lattiflow as lf

sim = lf.Simulation(
    x=(0, 0.5e-3),            # domain: (min, max) along x (m)
    y=(0, 1e-3),              # 1 mm between the plates (m)
    ref_length=1e-3,          # reference length: the gap (m)
    cells=32,                 # cells across the reference length
    ref_velocity=0.01,        # reference velocity: the largest speed expected (m/s)
    viscosity=1e-6,           # kinematic viscosity (m^2/s)
    density=1000.0,           # density (kg/m^3)
    periodic=(True, False),   # periodic along x; the y faces are walls
    collision="trt")          # any Solver option passes through
sim.set_body_force(pressure_gradient=(80.0, 0.0))    # Pa/m
print(sim)                    # cell size, time step, tau, Mach and Reynolds number

sim.run(time=3.0)             # seconds
x, y = sim.coordinates()      # cell centres (m)
u = sim.velocity()            # m/s, shape (2, 16, 32)
p = sim.pressure()            # Pa, relative to the reference pressure
print(f"largest velocity {u[0].max():.5f} m/s after {sim.time:.2f} s")
```

It prints `largest velocity 0.00999 m/s after 3.00 s` (the exact value at the
cell centres nearest the middle is 0.00999). The script
[`examples/channel_physical.py`](../examples/channel_physical.py) runs the
same case and compares the profile, the flow rate and the shear stress on a
plate with the exact solution:

```bash
python examples/channel_physical.py
```

## 2. What the front end chooses

From `ref_length`, `cells`, `ref_velocity` and `lattice_velocity` (default 0.05):

| Quantity | Formula | Example of section 1 |
|---|---|---|
| cell size Δx | `ref_length / cells` | 31.25 µm |
| time step Δt | `lattice_velocity · Δx / ref_velocity` | 156.25 µs |
| lattice viscosity | `viscosity · Δt / Δx²` | 0.16 |
| relaxation time τ | ½ + 3 × lattice viscosity | 0.98 |
| Mach number of the lattice | `lattice_velocity · √3` | 0.087 |
| Reynolds number | `ref_velocity · ref_length / viscosity` | 10 |

```{image} pictures/units_steps.png
:alt: Three steps: the cell size from ref_length and cells, the time step from the cell size, ref_velocity and lattice_velocity, the relaxation time from the viscosity, each with the numbers of the example
:width: 100%
:target: _images/units_steps.png
```

*The first rows of the table as a chain: your inputs fix the cell size, the cell size and the two velocities
fix the time step, and the viscosity then fixes the relaxation time, which must stay away from ½.
Click the picture to enlarge it.*

`ref_velocity` does not drive the flow. It tells the front end how fast the flow
will be, so that the fastest fluid moves about `lattice_velocity` cells per
time step. If the flow turns out much faster than `ref_velocity`, the run
loses accuracy or fails: give a larger `ref_velocity`.

`length` and `velocity` are the older names of `ref_length` and `ref_velocity`;
scripts that use them run as before. `density` is 1 if it is not given: it
scales the pressures and forces, not the velocities.

Every side of `size` must be a whole number of cells; the error message names
the nearest sizes that are.

## 3. Conversion table

Physical value = lattice value × factor. `sim.units.factor(name)` returns the
factor; `sim.units.to_lattice(value, name)` and
`sim.units.to_physical(value, name)` convert numbers and arrays.

| Quantity | Name | Factor | Unit |
|---|---|---|---|
| length | `"length"` | Δx | m |
| time | `"time"` | Δt | s |
| velocity | `"velocity"` | Δx/Δt | m/s |
| acceleration | `"acceleration"` | Δx/Δt² | m/s² |
| kinematic viscosity | `"viscosity"` | Δx²/Δt | m²/s |
| density | `"density"` | ρ₀ | kg/m³ |
| pressure difference | `"pressure"` | ρ₀Δx²/Δt² | Pa |
| force per volume, pressure gradient | `"force_density"` | ρ₀Δx/Δt² | N/m³ = Pa/m |
| force (3D) | `"force"` | ρ₀Δx⁴/Δt² | N |
| force per metre of depth (2D) | `"force_per_length"` | ρ₀Δx³/Δt² | N/m |

Pressure comes from the density: $p - p_0 = \rho_0 c_s^2(\rho_{lat} - 1)
\Delta x^2/\Delta t^2$ with $c_s^2 = 1/3$, where $p_0$ is the pressure at
lattice density 1. `units.pressure(rho_lat)` and
`units.lattice_density(pressure)` do this both ways. Only pressure
differences mean something: the model is weakly compressible, and its
equation of state is not that of the real fluid.

The conversion alone, for the worked example of the LBM guide (section 6.3):

```python
from lattiflow.units import Units

un = Units.from_flow(length=0.01, cells=64, velocity=0.01, viscosity=1e-6, density=1000.0)
print(un)                                  # dx = 1.5625e-04 m, dt = 7.8125e-04 s, tau = 0.596
print(un.to_lattice(0.8, "force_density")) # 3.125e-06: the body force for 0.8 Pa/m
print(un.steps(10.0))                      # 12800 time steps for 10 s
```

## 4. What is wrapped

```{image} user-guide/equations_map.png
:alt: The momentum equation and the scalar equation, with a box at each term that names the call of Simulation that sets it
:width: 100%
:target: _images/equations_map.png
```

*Every term of the equations with the call that sets it. The table below has all the methods. Click the picture to enlarge it.*

| Method of `Simulation` | Units | `Solver` call behind it |
|---|---|---|
| `set_boundary(face, kind, velocity, pressure, slip_length, scalar, scalar_bc, scalar_transfer, total, contact_angle)` | m/s, Pa, m, the scalar's unit (a flux: that unit × m/s), m/s, degrees | `add_boundary` and `geometry` |
| `set_body_force(acceleration=...)` or `(pressure_gradient=...)` | m/s² or Pa/m, a vector or a function of time (s) | `body_force` |
| `set_body_force_field(acceleration=...)` or `(pressure_gradient=...)` | m/s² or Pa/m, a function of position (m), or of position and time (s), or an array `(dim, *shape)` | `set_body_force_field` |
| `set_body_force_field(acceleration=lattiflow.formula(f))` | m/s²; `f` of the position (m), the time (s), the velocity (m/s) and the scalars | `set_body_force_field` |
| `set_viscosity(f, lowest, highest)`, `viscosity_field()` | m²/s; `f` of the shear rate (1/s), the scalars and the position (m) | `set_viscosity`, `viscosity_field` |
| `Simulation(background_velocity=f)` | m/s, a function of position (m) or a vector | `set_fields` and `set_body_force_field` |
| `set_velocity(u)`, `set_velocity(f, total=False)` | m/s: a vector, an array or a function of position; `total=False`: on top of the background | `set_uniform`, `set_fields` |
| `add_noise(velocity, scalars, seed)`: random noise on top of the start | m/s; the scalar's unit: root mean square over the domain | `set_fields`, `set_scalar` |
| `add_geometry(shape, scale, offset, method)` (earlier name: `add_body`) | m | `add_geometry` |
| `add_geometry(shape, fluid="inside")`: the fluid is inside the shape, all around it is solid ([Domains](user-guide/domains.md)) | m | `add_geometry(fluid="inside")` |
| `add_opening(centre, normal, radius, velocity=)` or `(..., pressure=)`, with `profile="parabolic"` and `scalar=` | m; m/s or Pa, a number or a function of time (s) | `add_boundary`, `mark_opening` |
| `flow_rate(id)`: what enters through an opening, an inlet or an outlet, below 0 where it leaves | m³/s (2D: m²/s) | `flow_rate` |
| `surface_shear_stress(id)`: the friction on each triangle (2D: side) of a shape at rest | Pa, m, m² | none |
| `add_geometry(shape, velocity=, angular_velocity=)`, `set_body_motion(id, velocity, angular_velocity)` | m/s, rad/s | `add_geometry`, `set_body_motion` |
| `add_geometry(shape, spring=dict(mass=, stiffness=, damping_coefficient=, dof=))` | kg, N/m, kg/s in 3D; kg/m, N/m², kg/(m s) in 2D (per metre of depth) | `add_geometry(spring=...)` |
| `add_geometry(shape, porosity=, permeability=, forchheimer=)`: a porous zone; with `velocity=`, `angular_velocity=` or `spring=` a porous shape that moves like a body | no unit, m², no unit | `add_geometry(porosity=...)` |
| `add_geometry(shape, max_level=)`: with adaptive refinement, the level of the blocks around this shape | no unit | `add_geometry(max_level=...)` |
| `body_position(id)`, `body_history(id)` | m; s, m, m/s, N (2D: N/m) | `body_position`, `body_history` |
| `add_scalar(diffusivity, name="T")`, then `sim["T"]`; `sim["u"]`, `sim["p"]`, `sim["rho"]` for velocity, pressure, density | the scalar's unit; m/s, Pa, kg/m³ | `scalar`, `velocity`, `density` |
| `add_scalar(diffusivity, initial, expansion, reference)` | m²/s, the scalar's unit, 1 over that unit | `add_scalar` |
| `add_scalar(diffusivity, buoyancy=...)` | m/s² per unit of the scalar: the vector in front of the scalar in the momentum equation | `add_scalar` and `gravity` |
| `add_scalar(diffusivity, scheme="weno5", bounds=(lower, upper))`: limits for the values | the scalar's unit | `add_scalar` |
| `add_scalar(diffusivity, scheme="weno5", finer=2)`: cells 2 (or 4) times [finer than those of the flow](user-guide/scalars.md#finer-cells-for-the-salt-alone) for this scalar; its values there are `scalar("S", finer=True)`, their positions `coordinates(finer=2)` | the scalar's unit; m | `add_scalar`, `scalar` |
| `set_gravity(gravity)` | m/s² | `gravity` |
| `add_phase_field(density, surface_tension, viscosity, width, mobility, scheme)`: two fluids that do not mix | kg/m³ and m²/s (light fluid, heavy fluid), N/m, m, m²/s | `add_phase_field` |
| `set_phase(distance=...)` or `(phi=...)`, both with `pressure=` | m (positive in the heavy fluid), no unit, Pa: functions of position or arrays | `set_phase` |
| `phase()`, `sim["phi"]` | 0 in the light fluid, 1 in the heavy one | `phase` |
| `add_ice(region, temperature, latent_heat=, melting_point=, conductivity=, heat_capacity=, salt=)`: [ice](user-guide/ice.md) in a region, or on a face such as `"y+"` | function of the position (m); K, the latent heat over the heat capacity of the water; K; no unit | `add_ice`, `add_flat_ice` |
| `liquid_fraction()`; `melting_rate(face)` | share of water in a cell, 0 to 1; m/s | `liquid_fraction`; `melting_rate` |
| `add_scalar(diffusivity, source=...)` | scalar unit per second: a number, an array with a value per cell, or a function of position, or of position and time | `set_scalar_source` |
| `add_scalar(diffusivity, background_gradient=...)` | scalar unit per metre, one number per axis; the scalar is then the perturbation about the linear background | `set_scalar_source` |
| `add_scalar(diffusivity, turbulent_prandtl=...)` | a pure number, with `smagorinsky`: the scalar diffuses with `diffusivity` + $\nu_t$ / `turbulent_prandtl` ([guide](scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model)) | `add_scalar` |
| `set_scalar_source(i, rate, velocity, field, every)`: changes the source during a run | scalar unit per second; `rate` also as a function of time, `field` as in `source=`; `velocity` in scalar unit per metre | `set_scalar_source` |
| `set_reaction(i, f)`: a source that depends on the scalars ([how](user-guide/own-terms.md)) | scalar unit per second; `f` of the scalars and the position (m) | `set_reaction` |
| `sponge_ramp(widths, rate)`, `set_sponge(rate, velocity, scalars)` | m and 1/s; m/s; the scalar's unit | `sponge_ramp`, `set_sponge` |
| `set_drag((rate_x, rate_y))` | 1/s | `set_drag` |
| `set_rotation(f)`, 3D also `set_rotation((fx, fy, fz))` | 1/s | `set_rotation` |
| `set_boundary(face, "free_slip", stress=(tau_x, tau_y))`: wind stress on a free-slip face (2D: one number) | Pa, the force on the fluid per area | `add_boundary("free_slip", stress=...)` |
| `set_stokes_drift(profile)`: Stokes drift `(u_s, v_s)` as a function of the height z (3D) | m/s at z in m | `set_rotation` with one vector per plane, `set_body_force_field`, `update_boundary` |
| `stokes_drift(level=None)`: the drift at the cell centres, shape of `velocity()`; on a refined grid on the grid of the finest level, or of `level` | m/s | none |
| `set_scalar(values, i)`, `scalar(i)`, `scalar(i, total=True)` | the scalar's unit: a number, an array or a function of position; `total=True` adds the background of `background_gradient` | `set_scalar`, `scalar` |
| `run(time=...)` or `run(steps=...)` | s | `run` |
| `time` | s | `time_step` |
| `coordinates()` | m | |
| `velocity()`, `pressure()`, `density()` | m/s, Pa, kg/m³ | `velocity`, `density` |
| `force(id)`; in a vessel with openings its pressure is that of `pressure()`, 0 at rest | N (3D), N/m (2D) | `boundary_force` |
| `torque(id, centre)` | N m (3D), N m per metre of depth (2D) | `boundary_force` |
| `add_boundary(kind, ...)`, `update_boundary(id, ...)`, `add_porous(porosity, permeability, forchheimer)`, `update_porous(id, ...)` | as `set_boundary`; m² | the same names |
| `set_geometry(ids)`, `geometry()` | the id of every cell of the domain | `geometry` |
| `vorticity()`, `dissipation()` | 1/s, m²/s³ | `vorticity`, `dissipation` |
| `probe(points)`, `run_probes(time, points, every)` | m, s; m/s, Pa, kg/m³, the scalar's unit | the same names |
| `mean(f)`, `rms(f)`, `max(f)`, `min(f)`, `plane_average(f, axis)`; `integrate(f)`, `surface_integral(f, axis, position)`, `flux_through(axis, position)`; `norm(f)` | the unit of the field `f`, for an integral times m³ or m² (2D: m² or m); `norm`: the root of the integral of the square; positions and `region=` in m | the same names |
| `grad(f)`, `div(f)`, `curl(f)`, `laplacian(f)`, `strain_rate()`, `stream_function()`, `wall_shear_stress()` | the unit of `f` per m (`laplacian`: per m²); 1/s, m²/s, Pa | the same names |
| `q_criterion()`, `lambda2()`, `delta_criterion()`, `liutex()`, `liutex_magnitude()`, `omega_criterion()`, `liutex_omega()` | 1/s², 1/s², 1/s⁶, 1/s, 1/s, none, none | the same names |
| `pdf(f)`, `joint_pdf(f, g)`, `skewness(f)`, `flatness(f)`, `energy_spectrum()`, `scalar_spectrum(i)` | wavenumbers in rad/m, energy in m³/s² | the same names |
| `write_vtk(path)`, `vtk_series(prefix)` ([ParaView](user-guide/paraview-output.md)) | files in m, s and SI units | `write_vtk`, `VtkSeries` |
| `mass()`, `kinetic_energy()`, `enstrophy()`; `nusselt(i)`, `sherwood(i)`, `reynolds_number(length)` | kg, J, m³/s² (2D: per metre of depth); no unit | the same names |
| `gradient(objective, time=None)`: how one number (a drag, the losses, a mean temperature) changes with the resistance of every cell, the inlet and outlet values and the diffusivity ([Adjoint optimization](workflows/adjoint-usage.md)) | the unit of that number per 1/s, m/s, Pa, m²/s | `adjoint`, `unsteady_adjoint` |
| `buoyancy_flux()`, `thermal_dissipation(i)` | m²/s³, the scalar's unit squared per second | the same names |
| `start_averaging(fields, every)`, `stop_averaging()`, `time_average(name)`, `time_rms(name)`, `time_covariance(a, b)`, `reynolds_stress()` | s; the unit of the field; m²/s² | the same names |
| `save_checkpoint(path)`, `load_checkpoint(path)` | | the same names |
| `steps`, `num_cells`, `num_fluid_cells`, `mlups`, `run_seconds`, `device`, `precision`, `shape` | numbers of the run | |
| `set_adaptive_refinement(vorticity, max_level, every, scalars)` | no unit, no unit, s, the scalar's unit | adaptive refinement, with `refine=`: the finer levels follow the flow and the scalars that you name, or with two fluids their interface (then without `vorticity` and `scalars`); `refine="adaptive"` is this call with its defaults ([refined grids](#refined-grids)) |
| `tau(level)`, `cell_size(level)`, `levels`, `blocks`, `level_map()` | no unit, m | the grid: one level and no blocks unless `refine=` is given; `level_map()` is the level that covers each cell of the field arrays |

All of these work on a refined grid (`refine=`) too ([refined grids](#refined-grids)).

**Boundaries.** An axis is periodic unless `periodic` says otherwise. The two
faces of a non-periodic axis are resting walls until `set_boundary` changes
them. Faces are named `"x-"`, `"x+"`, `"y-"`, `"y+"`, `"z-"`, `"z+"`, and
`kind` is any kind of `Solver.add_boundary`
([walls, inlets and outlets](boundaries/boundary-guide.md)):

```python
sim.set_boundary("x-", "velocity", velocity=(0.01, 0.0))   # inlet, m/s
sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)  # outlet, Pa
sim.set_boundary("y+", "wall", velocity=(0.01, 0.0))       # moving wall, m/s
```

Boundaries lie exactly on the faces of `size`. Where an inlet or outlet meets
a wall, the wall takes the edge cells; where it meets a free-slip face, the
inlet or outlet has them ([why](boundaries/boundary-guide.md#9-limits)). Set
the boundaries before adding bodies.

**Body force.** `acceleration` is a vector in m/s² (gravity, for example).
`pressure_gradient` is a vector in Pa/m: the pressure drop per metre that the
force replaces, pointing the way the flow is pushed. The two are the same
force: `pressure_gradient = density × acceleration`. Both may vary in space and
in time ([functions of time](#forces-and-sources-that-depend-on-time)).

**Bodies.** `add_geometry` takes a polygon in 2D (`lattiflow.circle(centre,
radius)` with metres) and an STL file or mesh in 3D; `scale=1e-3` reads a
file drawn in millimetres. It returns the id for `force(id)`. A body rests,
moves as you say, or hangs on a spring
([moving bodies](#moving-and-spring-mounted-bodies)). With `fluid="inside"` the
shape is a vessel with the flow in it ([Domains](user-guide/domains.md)).

**Force in 2D.** A 2D body stands for a cylinder of any length, so `force`
returns newtons per metre of depth. In 3D it returns newtons.

**Arrays.** The getters return the fluid domain: `velocity()` has the shape
`(dim, *sim.shape)` and `coordinates()` gives the matching cell centres.

### Moving and spring-mounted bodies

```{image} pictures/body_kinds.png
:alt: Five small pictures, each with the argument of add_geometry. A ball at rest in a stream. A ball that moves along a given path, velocity. A ball on a spring that the stream shakes, spring. A flap that the stream turns about its centre, spring with inertia. A leaf that falls and swings from side to side, density
:width: 100%
:target: _images/body_kinds.png
```

*One call, five kinds of bodies. Click the picture to enlarge it.*

`add_geometry(shape, velocity=..., angular_velocity=...)` adds a body that
moves with a velocity in m/s and turns about its centre in rad/s;
`set_body_motion(id, ...)` changes both during a run. `spring=dict(...)` mounts
the body on a spring instead. Along its free axes it obeys

    m x'' + c x' + k x = F

with x the displacement from where it was added and F the force of the fluid.
The coefficients are plain numbers:

| Key of `spring` | Meaning | 3D | 2D, per metre of depth |
|---|---|---|---|
| `mass` | m | kg | kg/m |
| `stiffness` | k | N/m | N/m² |
| `damping_coefficient` | c | kg/s | kg/(m s) |
| `dof` | free axes: `"y"` (default), `"x"`, `"xy"`, ... | | |
| `inertia` | moment of inertia about the centre: the flow turns the body | not yet | kg m |
| `torsion` | spring against turning, torque per radian; default 0 | not yet | N |

The keys of `Solver` without a unit work too: `mass_ratio` (m over the mass of
the displaced fluid) in place of `mass`, `reduced_velocity` U/(f_n D) with `U`
in m/s and `D` in m in place of `stiffness`, and the damping ratio
`damping` = c/(2 √(k m)) in place of `damping_coefficient`.

In place of `spring`, `density=` (kg/m³) makes a free body that falls or rises with the
gravity of `set_gravity` (m/s²): [Bodies](user-guide/bodies.md#bodies-that-fall-or-rise-freely).

`body_history(id)` returns the motion, one row per time step: `"time"` (s),
`"displacement"` (m), `"velocity"` (m/s), `"force"` (N, in 2D N/m), `"angle"` (rad),
`"angular_velocity"` (rad/s) and `"torque"` about the centre (N m, in 2D N).

```python
import numpy as np
import lattiflow as lf

# water at 1 cm/s past a cylinder of 10 mm that can move across the flow (Re = 100)
sim = lf.Simulation(x=(-0.05, 0.15), y=(-0.05, 0.05), ref_length=0.01, cells=10,
                    ref_velocity=0.01, viscosity=1e-6, density=1000.0,
                    periodic=(False, True))
sim.set_boundary("x-", "velocity", velocity=(0.01, 0.0))
sim.set_boundary("x+", "pressure_extrapolated")
cylinder = sim.add_geometry(lf.circle((0.0, 0.0), 0.005), method="ibm",
                            velocity=(0.0, 0.001),               # m/s, at the start
                            spring=dict(mass=0.8, stiffness=1.2,  # kg/m, N/m^2
                                        damping_coefficient=0.0, dof="y"))
sim.set_velocity((0.01, 0.0))
sim.run(time=40.0)
h = sim.body_history(cylinder)                                   # one row per time step
y, late = 1000 * h["displacement"][:, 1], h["time"] > 30
print(f"t = {h['time'][-1]:.1f} s: largest displacement after 30 s {np.abs(y[late]).max():.2f} mm, "
      f"mean drag {1000 * h['force'][late, 0].mean():.2f} mN/m")
```

```text
t = 40.0 s: largest displacement after 30 s 3.85 mm, mean drag 0.92 mN/m
```

With lengths in D, velocities in U and a density of 1 the same arguments take
the coefficients of the equations without units:
[examples/viv_cylinder.py](../examples/viv_cylinder.py). A moving body uses the
immersed boundary method, and a light one (m about the displaced mass or less)
can be unstable ([bodies](user-guide/bodies.md)). On a refined grid with
fixed boxes the level around the body must cover its whole path; with adaptive
refinement the blocks go with the body.

### Forces and sources that depend on time

A force or a source can be a Python function. Its arguments say what it
depends on, and other parameters come from the surrounding code:

| Call | Function | Returns |
|---|---|---|
| `set_body_force(acceleration=f)` or `(pressure_gradient=f)` | `f(t)` | a vector |
| `set_body_force_field(acceleration=f)` or `(pressure_gradient=f)` | `f(x, y[, z])` or `f(x, y[, z], t)` | one array or number per component |
| `add_scalar(..., source=f)`, `set_scalar_source(i, field=f)` | `f(x, y[, z])` or `f(x, y[, z], t)` | an array |
| `set_scalar_source(i, rate=f)` | `f(t)` | a number |

Positions are arrays in metres, t is `sim.time` in seconds and the results have
the units of the table in section 4. Arguments with a default value do not
count.

```python
import numpy as np
import lattiflow as lf

# water over a plate, driven to and fro with a period of 10 s (a Stokes layer)
nu, U, omega = 1e-6, 0.01, 2 * np.pi / 10                        # m^2/s, m/s, 1/s
delta = np.sqrt(2 * nu / omega)                                  # thickness of the layer, m
sim = lf.Simulation(x=(0, 2e-3), y=(0, 20e-3), ref_length=20e-3, cells=40, ref_velocity=U,
                    viscosity=nu, density=1000.0, periodic=(True, False))
sim.set_boundary("y+", "free_slip")
sim.set_body_force(acceleration=lambda t: (U * omega * np.cos(omega * t), 0.0))
sim.set_velocity(lambda x, y: (U * np.exp(-y / delta) * np.sin(y / delta), 0.0))
# a tracer released for 2 s, 5 mm above the plate (its unit per second)
sim.add_scalar(diffusivity=1e-6, name="C",
               source=lambda x, y, t: (t < 2.0) * np.exp(-((y - 5e-3) / 1e-3) ** 2))
sim.run(time=12.5)

x, y = sim.coordinates()
t = sim.time
exact = U * (np.sin(omega * t) - np.exp(-y / delta) * np.sin(omega * t - y / delta))
print(f"t = {t:.1f} s: velocity error {np.abs(sim['u'][0] - exact).max() / U:.1e} of U, "
      f"tracer {sim['C'].mean() * 20:.3f} (released: {2 * np.sqrt(np.pi):.3f})")
```

```text
t = 12.5 s: velocity error 6.5e-03 of U, tracer 3.545 (released: 3.545)
```

**How often it is evaluated.** Every time step, unless `every=` (seconds,
rounded to whole steps; `every=10 * sim.units.dt` is ten steps) says otherwise.
The term is constant in between, with its value at the middle of the interval,
so the error is second order in `every`: at most (ω × `every`)²/8 of the velocity
amplitude for a force cos(ωt). `f(t)` costs little. A function of position and
time is computed by NumPy and copied to the device each time, which on a GPU
takes longer than the time step itself:

| Time per step, RTX 2000 Ada, double precision | 2D, 1024² | 3D, 128³ |
|---|---|---|
| no force | 1.4 ms | 5.5 ms |
| force field, steady | 2.4 ms | 8.9 ms |
| `set_body_force(f(t))` | 2.4 ms | 9.2 ms |
| `set_body_force_field(f(x, y[, z], t))`, every step | 44 ms | 137 ms |
| the same, `every=10 * sim.units.dt` | 8.4 ms | 24 ms |
| the same, `every=100 * sim.units.dt` | 3.0 ms | 10 ms |
| a scalar without a source | 3.8 ms | 10 ms |
| a scalar with `source=f(x, y[, z], t)`, every step | 37 ms | 92 ms |

With a `background_velocity` a force field in time takes about four times as
long, because the force that holds the background is computed with it.

So use `set_body_force` for a force that is the same everywhere, and `every=`
for a slow one.

**The start** does not depend on the order of the calls when the force is a
function of time: the velocity at t = 0 is the one of `set_velocity`, and an
oscillating force leaves no constant velocity behind. Set a steady force before
`set_velocity` ([pitfalls, section 6](students/pitfalls.md#6-a-force-set-after-the-initial-state));
a force given later, or during a run, starts half a time step late.

On a refined grid a function is evaluated once per time step of the coarsest
level, and every level gets the value of the same time. Functions of time do not
work with `run_probes`, the adjoint or `lattiflow.ecs`.

### Walls, inlets and bodies that depend on time

The values of a face and the motion of a body can be functions of the time too:

| Call | Function | Returns |
|---|---|---|
| `set_boundary(face, "wall", velocity=f)`, also for an inlet | `f(t)` | a vector |
| `set_boundary(face, "velocity", velocity=f)` (inlet profile) | `f(x, y[, z])` or `f(x, y[, z], t)` | one array or number per component |
| `set_boundary(face, ..., scalar={"T": f})`, value, flux or surroundings (`scalar_bc`) | `f(t)` | a number |
| `set_boundary(face, "pressure_extrapolated", pressure=f)` | `f(t)` | a number |
| `add_geometry(shape, velocity=f, angular_velocity=g)`, `set_body_motion(id, ...)` | `f(t)`, `g(t)` | a vector; a number (3D: a vector) |

A value on a wall is uniform along the face. The motion of a body is given as its
velocity, the time derivative of its path.

A shear flow whose strength changes in time, U = S(t) y, with a lower wall whose
temperature oscillates. The walls move with the shear, and the force dU/dt keeps
the fluid between them in step (for a curved profile U(y, t) the force is
dU/dt − ν d²U/dy²):

```python
import numpy as np
import lattiflow as lf

nu, kappa, omega = 0.02, 0.02, 2 * np.pi / 5             # viscosity, diffusivity, frequency
S = lambda t: 1.0 + 0.5 * np.sin(omega * t)              # shear rate
dSdt = lambda t: 0.5 * omega * np.cos(omega * t)

sim = lf.Simulation(x=(0, 1), y=(-0.5, 0.5), ref_length=1.0, cells=32, ref_velocity=0.75,
                    viscosity=nu, density=1.0, periodic=(True, False))
sim.add_scalar(kappa, name="T")
sim.set_boundary("y-", "wall", velocity=lambda t: (-0.5 * S(t), 0.0),
                 scalar={"T": lambda t: np.sin(omega * t)})
sim.set_boundary("y+", "wall", velocity=lambda t: (0.5 * S(t), 0.0), scalar={"T": 0.0})
sim.set_body_force_field(acceleration=lambda x, y, t: (dSdt(t) * y, 0.0))
sim.set_velocity(lambda x, y: (S(0.0) * y, 0.0))
sim.run(time=21.25)                                      # sin(omega t) = 1

x, y = sim.coordinates()
error = np.abs(sim["u"][0] - S(sim.time) * y).max()
print(f"t = {sim.time:.2f}: shear rate {S(sim.time):.2f}, velocity error {error:.1e}, "
      f"T next to the lower wall {sim['T'][0, 0]:.2f}")
```

```text
t = 21.25: shear rate 1.50, velocity error 2.0e-07, T next to the lower wall 0.91
```

A cylinder that moves up and down and turns to and fro in fluid at rest:

```python
import numpy as np
import lattiflow as lf

A, omega = 0.3, 2 * np.pi / 2                            # amplitude, frequency
sim = lf.Simulation(x=(-2, 2), y=(-2, 2), ref_length=1.0, cells=16, ref_velocity=A * omega,
                    viscosity=0.05, density=1.0)
cylinder = sim.add_geometry(lf.circle((0.0, 0.0), 0.5), method="ibm",
                            velocity=lambda t: (0.0, A * omega * np.cos(omega * t)),
                            angular_velocity=lambda t: 0.5 * np.sin(omega * t))
sim.run(time=4.5)
print(f"t = {sim.time:.2f}: y = {sim.body_position(cylinder)[1]:.3f}, "
      f"path A sin(omega t) = {A * np.sin(omega * sim.time):.3f}")
```

```text
t = 4.50: y = 0.300, path A sin(omega t) = 0.300
```

These functions are evaluated at the middle of every time step (faces: or every
`every=` seconds). A value that is uniform on a face costs little; an inlet
profile in time is computed by NumPy each time. `set_body_motion` or
`set_boundary` with constant values ends the dependence on time. A body on a
spring takes no function: the fluid moves it.

### Scalars

```{image} pictures/scalar_coupling.png
:alt: A cell of the flow with nine populations and a cell of a scalar with five. An arrow from the flow to the scalar: the mass flux of the flow carries the scalar. An arrow back: buoyancy pushes the flow. Below, the diffusivity from the relaxation time, seven populations in 3D, and up to four scalars
:width: 100%
:target: _images/scalar_coupling.png
```

*What `add_scalar` adds to every cell. Click the picture to enlarge it.*

A scalar is a field carried by the flow that also diffuses: temperature, a
concentration, dye. `add_scalar` takes the diffusivity in m²/s and returns
the index of the scalar (0 for the first; up to 4 scalars). The values keep
the unit you give them in (°C, K, kg/m³): they are not converted.

Water at rest between a plate at 20 °C and a plate at 40 °C, 1 mm apart
(thermal diffusivity 1.4 × 10⁻⁷ m²/s):

```python
import lattiflow as lf

sim = lf.Simulation(x=(0, 0.25e-3), y=(0, 1e-3), ref_length=1e-3, cells=32,
                    ref_velocity=0.01, viscosity=1e-6, density=1000.0,
                    periodic=(True, False))
sim.add_scalar(diffusivity=1.4e-7, initial=20.0, name="T")   # m^2/s
sim.set_boundary("y-", "wall", scalar=20.0)            # held at 20 °C
sim.set_boundary("y+", "wall", scalar=40.0)            # held at 40 °C

x, y = sim.coordinates()                               # cell centres (m)
for time in (0.5, 10.0):                               # seconds
    sim.run(time=time - sim.time)
    temperature = sim["T"]                             # °C, shape sim.shape = (8, 32)
    print(f"t = {sim.time:4.1f} s: {temperature[0, 15]:.3f} °C at y = {y[15] * 1e3:.3f} mm, "
          f"{temperature[0, 31]:.3f} °C at y = {y[31] * 1e3:.3f} mm")
```

It prints

```text
t =  0.5 s: 23.367 °C at y = 0.484 mm, 39.335 °C at y = 0.984 mm
t = 10.0 s: 29.687 °C at y = 0.484 mm, 39.687 °C at y = 0.984 mm
```

After 10 s (1.4 times the diffusion time, gap² / diffusivity = 7.1 s) the
temperature is the straight line between the plates, 20 °C + 20 °C × y / (1 mm):
29.6875 °C and 39.6875 °C at these two points.

- `set_boundary(..., scalar=value)`: a wall holds the value; without `scalar`
  it is insulated. An inlet brings the value in (0 if none is given) and an
  outlet lets the scalar leave. `scalar_bc="value"`, `"zero_flux"` or
  `"outflow"` chooses the rule yourself.
- Names: `add_scalar(..., name="T")` gives the scalar a name, and every call that
  takes a scalar takes the name. `sim["T"]` is the field, the same array as
  `sim.scalar("T")`; `sim["u"]`, `sim["p"]` and `sim["rho"]` are the velocity, the
  pressure and the density. The number that `add_scalar` returns works too.
- Several scalars: give the values by name, or one entry per scalar with `None`
  where none applies. With scalars named T and S, `scalar={"T": 40.0}` and
  `scalar=[40.0, None]` both hold T at 40 and insulate S. The same holds for
  `scalars` in `add_noise` and `set_sponge`.
- `set_scalar(values, i=0)` sets scalar `i` (number or name) to a number, an array of
  shape `sim.shape` or a function of position, e.g.
  `sim.set_scalar(lambda x, y: 1.0 - y, "T")`; `scalar(i=0)` returns it in that
  shape.
- Snapshots: `runner.NpzSeries(prefix, fields=("velocity", "T"))` stores the
  velocity and the scalar named `T`; `"scalar"` is scalar 0 ([running a simulation](user-guide/running.md)).
- Buoyancy: `add_scalar(diffusivity, expansion=2.1e-4, reference=20.0)` with
  `sim.set_gravity((0, -9.81))` gives the fluid the acceleration
  `-gravity * expansion * (C - reference)`: the expansion coefficient in 1/K
  for a temperature (negative for salinity), gravity in m/s². `set_gravity`
  acts only through `expansion`; a uniform force is `set_body_force`.

**A given flux and a transfer coefficient.** Two more rules for a face:

| `scalar_bc` | `scalar` is | Flux into the fluid |
|---|---|---|
| `"flux"` | the flux q, in the scalar's unit × m/s | q |
| `"robin"` | the value C∞ of the surroundings, in the scalar's unit | h (C∞ − C on the face), with h = `scalar_transfer` in m/s |

The flux is the diffusive flux −κ ∂C/∂n, with n the normal of the face
pointing into the fluid: a positive flux adds scalar to the fluid on every
face, a negative one takes it out. For a temperature, divide a heat flux in
W/m² and a heat transfer coefficient in W/(m² K) by ρ c_p (J/(m³ K)). For a
concentration in kg/m³ the flux is in kg/(m² s) and h is the mass transfer
coefficient.

Water at rest between a lower plate that heats it with 2000 W/m² and an
upper plate that loses heat to surroundings at 20 °C with 5000 W/(m² K):

```python
import lattiflow as lf

# the water is at rest: the reference velocity only sets the time step
sim = lf.Simulation(x=(0, 0.25e-3), y=(0, 1e-3), ref_length=1e-3, cells=32,
                    ref_velocity=0.005, viscosity=1e-6, density=1000.0,
                    periodic=(True, False))
kappa, rho_cp = 1.4e-7, 1000.0 * 4180.0                # m^2/s, J/(m^3 K)
T = sim.add_scalar(diffusivity=kappa, initial=20.0)
q = 2000.0 / rho_cp                                    # 4.785e-4 K m/s
h = 5000.0 / rho_cp                                    # 1.196e-3 m/s
sim.set_boundary("y-", "wall", scalar=q, scalar_bc="flux")
sim.set_boundary("y+", "wall", scalar=20.0, scalar_bc="robin", scalar_transfer=h)

sim.run(time=40.0)                                     # seconds
x, y = sim.coordinates()
temperature = sim.scalar(T)[0]                         # °C along y
slope = (temperature[-1] - temperature[0]) / (y[-1] - y[0])
upper = temperature[-1] + slope * (1e-3 - y[-1])       # on the upper plate
lower = temperature[0] - slope * y[0]                  # on the lower plate
print(f"-kappa dT/dy = {-kappa * slope:.4e} K m/s, given flux {q:.4e} K m/s")
print(f"upper plate {upper:.3f} °C, expected 20 + q/h = {20.0 + q / h:.3f} °C")
print(f"lower plate {lower:.3f} °C, expected {20.0 + q / h + q * 1e-3 / kappa:.3f} °C")
```

It prints

```text
-kappa dT/dy = 4.7846e-04 K m/s, given flux 4.7847e-04 K m/s
upper plate 20.400 °C, expected 20 + q/h = 20.400 °C
lower plate 23.818 °C, expected 23.818 °C
```

After 40 s the state is steady to four digits, and the flux q crosses the
whole gap. The upper plate is
warmer than the surroundings by q/h, and the temperature falls from the
lower plate to the upper one by q × gap / κ.

- Conversion: the solver adds the lattice flux to a cell next to the face
  in every step. In SI the cell gains q Δx^(d−1) Δt through its face in one
  step, which raises its value by q Δt/Δx. So the lattice flux is q Δt/Δx,
  the conversion of a velocity, and the lattice transfer coefficient is
  h Δt/Δx: `sim.units.to_lattice(q, "velocity")`. The scalar itself is not
  rescaled.
- `scalar_transfer` is one number for all scalars or one entry per scalar,
  like `scalar` and `scalar_bc`: `scalar=[q, None], scalar_bc=["flux",
  "auto"]` gives scalar 0 a flux and leaves scalar 1 with the default rule.
  `"robin"` without `scalar_transfer` is an error; a coefficient of 0 is an
  insulated face.
- Both rules work for finite-volume scalars too, with the same values and
  signs: only `add_scalar(..., scheme="fv")` or `"weno5"` changes in the script.

The method, the boundary rules and their accuracy are in
[heat, salt and other scalars](user-guide/scalars.md).

### Source terms and sponge layers

A source of a scalar is given where the scalar is added. Both arguments are
optional, and a scalar added without them has no source term:

| Argument of `add_scalar` | Meaning |
|---|---|
| `source=` | amount of the scalar created per unit time (the scalar's unit per second): a number for the same everywhere, an array of shape `sim.shape` for a value per cell, or a function of position, or of position and time |
| `background_gradient=` | gradient G of a linear background (the scalar's unit per metre, one number per axis); the scalar is then the perturbation about the background |

With a background gradient the whole field is C = G . x + C' and the solver
carries the perturbation C':

    dC'/dt + u . grad C' = diffusivity lap C' - G . u + source

The term -G . u, what the flow does to the background, is added for you.
This form suits periodic faces and sponge layers, where the whole field
could not be periodic. Initial values, boundary values and sponge targets of
such a scalar are values of C'. `sim.scalar(i)` returns C', and
`sim.scalar(i, total=True)` returns G . x + C' with x the cell centres of
`sim.coordinates()`: the background is zero at the origin of the coordinates
of the domain. `print(sim)` names the background gradient and the source of
each scalar.

```python
import numpy as np
import lattiflow as lf

# a box of 0.2 m x 0.1 m, periodic in both directions, in a temperature gradient of 40 K/m
sim = lf.Simulation(x=(-0.1, 0.1), y=(0.0, 0.1), ref_length=0.1, cells=32, ref_velocity=0.01,
                    viscosity=1.0e-5, density=1000.0, device="cpu")
T = sim.add_scalar(1.0e-5, buoyancy=(0.0, 9.81 * 2.1e-4),     # m/s^2 per K
                   background_gradient=(0.0, 40.0))           # K/m: warm on top, stable
x, y = sim.coordinates()
sim.set_scalar(0.1 * np.exp(-((x[:, None]) ** 2 + (y[None, :] - 0.05) ** 2) / 0.01 ** 2), T)
print(sim)

sim.run(time=20.0)
perturbation = sim.scalar(T)                # what the solver carries, K
whole = sim.scalar(T, total=True)           # 40 K/m * y + perturbation
print(f"perturbation from {perturbation.min():+.4f} to {perturbation.max():+.4f} K")
print(f"whole field  from {whole.min():+.4f} to {whole.max():+.4f} K")
print(f"largest vertical speed {np.abs(sim.velocity()[1]).max():.2e} m/s")
```

```text
lattiflow.Simulation(x=(-0.1, 0.1), y=(0, 0.1) m, cells=(64, 32), Units(dx=0.003125 m, dt=0.015625 s, rho0=1000 kg/m^3, tau=0.548, lattice velocity=0.05 (Mach 0.0866), Re=100), device='cpu')
  scalar 0: the perturbation about a background with gradient (0.0, 40.0) per m
perturbation from -0.0024 to +0.0061 K
whole field  from +0.0601 to +3.9436 K
largest vertical speed 2.54e-05 m/s
```

`set_scalar_source(i, rate, velocity, field)` changes the source during a
run: it sets `Q = rate + velocity . u + field(x)` and replaces the source
given before, also the `source` of `add_scalar`. A background gradient is not
a source and stays; `velocity` of `set_scalar_source` comes on top of its
term.

A background flow is given the same way, in the constructor:
`background_velocity` is a function of position (or one vector), for example
a shear layer. The simulation starts from it, and a force equal to
`-viscosity` times its Laplacian keeps viscosity from smoothing it. The solver
computes the total velocity; `velocity(total=False)` is the flow without the
background, and `set_velocity(..., total=False)` starts a disturbance on top
of it. A wall set with `set_boundary(face, "wall", total=False)` moves with
the background on that face, so the disturbance is zero on it: with
`background_velocity=lambda x, y, z: (y, 0 * y, 0 * y)` and both walls set
this way the case is plane Couette flow written for the fluctuation about
laminar flow ([example](examples/ecs_couette.md)). The first example:

```python
import numpy as np
import lattiflow as lf

# a shear layer of half depth 1, Reynolds number 100, between free-slip walls
sim = lf.Simulation(x=(0, 8), y=(-8, 8), ref_length=1.0, cells=8, ref_velocity=1.0,
                    viscosity=1.0 / 100, density=1.0, periodic=(True, False),
                    background_velocity=lambda x, z: (np.tanh(z), 0.0), device="cpu")
sim.set_boundary("y-", "free_slip")
sim.set_boundary("y+", "free_slip")
sim.set_velocity(lambda x, z: (0.0 * x, 0.01 * np.cos(np.pi * x / 4) * np.exp(-z**2)), total=False)
sim.run(time=10.0)
print(f"largest speed              {np.abs(sim.velocity()).max():.3f}")
print(f"largest disturbance speed  {np.abs(sim.velocity(total=False)).max():.3f}")
```

```text
largest speed              1.001
largest disturbance speed  0.009
```

The profile must be a steady solution apart from viscosity, as every parallel
flow is. An inlet and a sponge take the background when no other velocity is
given. A longer case is
[examples/kelvin_helmholtz.py](../examples/kelvin_helmholtz.py).

A steady force of your own that varies in space is `set_body_force_field`, a
function of position (or an array `(dim, *sim.shape)`) in m/s²; it adds to
`set_body_force` and to the force that holds a background. Here it drives
vortices against viscosity, $u = A / (2 \nu k^2)$ times the pattern:

```python
import numpy as np
import lattiflow as lf

k, nu = 2 * np.pi, 0.01                   # 1/m, m²/s
A = 0.1 * 2 * nu * k**2                   # m/s², for a speed of 0.1 m/s
sim = lf.Simulation(x=(0, 1), y=(0, 1), ref_length=1.0, cells=32, ref_velocity=0.1,
                    viscosity=nu, density=1.0, periodic=(True, True), device="cpu")
sim.set_body_force_field(lambda x, y: (A * np.sin(k * x) * np.cos(k * y),
                                       -A * np.cos(k * x) * np.sin(k * y)))
sim.set_velocity((0.0, 0.0))
sim.run(time=6.0)
print(f"largest speed {np.abs(sim.velocity()).max():.4f} m/s")
```

```text
largest speed 0.0978 m/s
```

With such a force, or with buoyancy, a steady or slowly changing flow depends a
little on the time step when τ is above about 1. Two options of `Simulation`
remove this: `collision="trt", forcing="first_order"`
([methods, section 5.1](methods.md#51-steady-flow-and-the-time-step-forcingfirst_order)).
Leave `forcing` as it is where the force speeds the flow up and slows it down
quickly.

`set_sponge(rate, velocity, scalars)` pulls the flow and the chosen scalars
towards targets where `rate` (1/s, an array of shape `sim.shape`) is positive; a difference to the target decays as
`exp(-rate t)`. This is not the `rate` of a source, which adds a fixed amount
per second. A drag that belongs to the equations is `set_drag((rate_x, rate_y))`
(1/s), for example the force of a strong magnetic field
([example](../examples/magnetoconvection.py)). `sponge_ramp(widths,
rate)` builds the usual layers next to faces, with the thickness in metres.

```python
import numpy as np
import lattiflow as lf

# a channel 0.4 m long and 0.1 m high, inflow 5 cm/s, Reynolds number 50
sim = lf.Simulation((0.4, 0.1), ref_length=0.1, cells=32, ref_velocity=0.05,
                    viscosity=1.0e-4, density=1000.0,
                    periodic=(False, False), device="cpu")
x, y = sim.coordinates()
heater = 2.0 * np.exp(-((x[:, None] - 0.1) ** 2 + (y[None, :] - 0.05) ** 2) / 0.01 ** 2)
T = sim.add_scalar(1.0e-4, initial=20.0, source=heater)       # temperature, deg C; deg C per second
sim.set_boundary("x-", "inlet", velocity=(0.05, 0.0), scalar=20.0)
sim.set_boundary("x+", "pressure_extrapolated")
sim.set_velocity((0.05, 0.0))

rate = sim.sponge_ramp({"x+": 0.1}, 5.0)                      # last 0.1 m, 5 per second at the outlet
sim.set_sponge(rate, velocity=(0.05, 0.0), scalars=[20.0])

sim.run(time=8.0)
temp = sim.scalar(T)
print(f"warmest cell             {temp.max():.3f} deg C")
print(f"mean at x = 0.25 m       {temp[np.argmin(abs(x - 0.25))].mean():.3f} deg C")
print(f"mean in the outlet plane {temp[-1].mean():.3f} deg C")
```

```text
warmest cell             20.411 deg C
mean at x = 0.25 m       20.110 deg C
mean in the outlet plane 20.008 deg C
```

The warm wake of the heater is pulled back to 20 °C in the layer before it
reaches the outlet. The scheme, its accuracy and the limit on the rate
(`rate * dt` below 2) are in
[scalar source terms and sponge layers](source-sponge-guide.md).

### Random noise on the start

An instability needs a disturbance to grow from. `add_noise` adds one on top of
what `set_velocity` and `set_scalar` have set; call it after them and before
the first `run`:

```python
import numpy as np
import lattiflow as lf

Ra, Pr = 1e5, 0.71
# a layer of height 1 between a hot (T = 1) and a cold (T = 0) wall
sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=64, ref_velocity=1.0,
                    viscosity=(Pr / Ra) ** 0.5, density=1.0,
                    periodic=(True, False), device="cpu")
T = sim.add_scalar((Ra * Pr) ** -0.5, buoyancy=(0.0, 1.0))
sim.set_boundary("y-", "wall", scalar=1.0)
sim.set_boundary("y+", "wall", scalar=0.0)
x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
sim.set_scalar(1.0 - y, T)
sim.add_noise(velocity=1e-3, scalars=1e-3, seed=1)
sim.run(time=20.0)
print("largest speed", np.abs(sim.velocity()).max())
```

- `velocity` and `scalars` are the sizes of the noise, as a root mean square
  over the domain. With several scalars give one entry per scalar, `None` for a
  scalar without noise: `scalars=[1e-3, None]`.
- The velocity noise has no divergence, so it starts almost no sound waves.
- The noise is smooth over about four cells of `cells` and fades to zero at the
  faces that are not periodic.
- The same `seed` and `cells` give the same noise, on a refined grid too; there
  the fine levels get it by linear interpolation.

### Refined grids

```{image} pictures/refined_blocks.png
:alt: The domain with the cylinder, the two boxes of refine= as dashed lines, and the blocks of the three levels that the program makes from them
:width: 100%
:target: _images/refined_blocks.png
```

*Two boxes of `refine=` (dashed) and the blocks that the program makes from them. Click the picture to enlarge it.*

`refine=` is the one extra input of a refined run: a list of boxes
`(lower corner, upper corner, level)` in the coordinates of the domain.
Level 1 halves the cell size inside the box, level 2 halves it again; each
level also halves its time step. `cells` then counts the cells of the
coarsest level across `ref_length`. Every other argument and method keeps its
name, meaning, unit and default, and the same script without `refine=` is
the uniform run:

```python
import lattiflow as lf

sim = lf.Simulation(
    x=(-5, 15), y=(-2.5, 2.5), ref_length=1.0, cells=10, ref_velocity=1.0,
    viscosity=1.0 / 100.0, density=1.0, periodic=(False, False),
    refine=[((-1.5, -1.5), (12.0, 1.5), 1),    # (lower corner, upper corner, level)
            ((-1.0, -1.0), (1.5, 1.0), 2)])
print(sim)                       # cell size, time step, relaxation time and region of each level
u = sim.velocity()               # on the uniform grid of the finest level, shape (2, 800, 200)
x, y = sim.coordinates()         # the cell centres of that grid
u0 = sim.velocity(level=0)       # on the grid of `cells`, shape (2, 200, 50)
```

The fields come on the uniform grid of the finest level over the whole
domain, converted as on a uniform grid; `level=` gives the grid of another
level. A resting body of `add_geometry` has its wall at its exact position, as
on a uniform grid; the body must lie inside one level. The complete script, what `print(sim)`
shows, and the table of what works are in the
[grid refinement guide](user-guide/grid-refinement.md).

With adaptive refinement the finer levels follow the flow.
`refine="adaptive"` turns it on with its defaults. To choose them, give
`refine=[]`, or the boxes that shall stay refined, and call
`set_adaptive_refinement` before the first run:

```python
sim.set_adaptive_refinement(vorticity=0.1, max_level=2)    # finer where the velocity changes by more than 0.1 ref_velocity across a cell
```

| Argument of `set_adaptive_refinement` | Unit | Meaning |
|---|---|---|
| `vorticity` | none | the largest change of the velocity across one cell, as a part of `ref_velocity`; a smaller value refines more |
| `max_level` | none | the finest level that may be used |
| `every` | s | time from one look at the flow to the next; default: the time in which `ref_velocity` crosses two cells of the coarsest level (with two fluids or ice: of the finest level) |
| `scalars` | the scalar's unit | finer cells also where a scalar changes by more than this from one cell to the next, e.g. `{"S": 0.1}` ([salt](user-guide/grid-refinement.md#small-cells-where-a-scalar-changes-quickly)) |

When it saves time, and what it does not work with yet, is in
[adaptive refinement](user-guide/grid-refinement.md#adaptive-refinement).

### Equations in your own units

The numbers do not have to be in SI units. They only have to belong to one
consistent set, so equations made dimensionless work as they are: each
equation takes its own coefficient. The page
[equations and their terms](user-guide/equations.md) lists every term and its call.

| Equation | Coefficient | Where it goes |
|---|---|---|
| Momentum | viscosity | `viscosity=` of `Simulation` |
| Each scalar | its diffusivity | `add_scalar(diffusivity)` |
| Buoyancy of each scalar | the vector in front of the scalar | `add_scalar(..., buoyancy=)` |

With `buoyancy=(0, b)` the fluid feels the acceleration `b (C - reference)`
upwards. No call to `set_gravity` is needed, and the coefficient is not split
into gravity and an expansion coefficient. `buoyancy=(0, 9.81 * beta)` is the
same as gravity `(0, -9.81)` with `expansion=beta`. A simulation uses one of
the two forms, not both.

Rayleigh-Benard convection (height 1, temperature difference 1) in two
common scalings:

| Scaling | viscosity | diffusivity | buoyancy | speed scale |
|---|---|---|---|---|
| Free fall | `sqrt(Pr / Ra)` | `1 / sqrt(Ra Pr)` | 1 | 1 |
| Thermal diffusion | `Pr` | 1 | `Ra Pr` | `sqrt(Ra Pr)` |

`ref_velocity=` of `Simulation` is still needed, in the same units: an estimate of
the largest speed of the flow. It fixes the time step (section 2). In
free-fall units it is about 1; in diffusive units speeds are large, about
`sqrt(Ra Pr)`. The cost of the run is the same in both.

Write the coefficients at the top of the script, from the dimensionless
numbers, and pass them as they are:

```python
import numpy as np
import lattiflow as lf

Ra, Pr = 1.0e4, 0.71
nu = (Pr / Ra) ** 0.5            # viscosity, in front of the Laplacian of u
kappa = (Ra * Pr) ** -0.5        # diffusivity, in front of the Laplacian of T

# ref_length, ref_velocity and density: the reference length, the largest speed expected
# (it fixes the time step) and the density, in the units chosen
sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0,
                    viscosity=nu, density=1.0,
                    periodic=(True, False), device="cpu")
T = sim.add_scalar(kappa, buoyancy=(0.0, 1.0))  # du/dt = ... + 1.0 * T upwards
sim.set_boundary("y-", "wall", scalar=0.5)
sim.set_boundary("y+", "wall", scalar=-0.5)

x, y = sim.coordinates()
sim.set_scalar(0.5 - y[None, :]
               + 0.01 * np.cos(np.pi * x)[:, None] * np.sin(np.pi * y)[None, :])
sim.run(time=60.0)                              # 60 free-fall times

v = sim.velocity()[1]
print(f"Nu = {1.0 + (v * sim.scalar(T)).mean() / kappa:.4f}")
```

```text
Nu = 2.6462
```

The same case with the diffusive row of the table (`viscosity=Pr`,
`ref_velocity=sqrt(Ra Pr)`, `buoyancy=(0, Ra Pr)` and `sim.run(time=60 /
sqrt(Ra Pr))`) prints the same Nusselt number, 2.6462, and the same largest
speed, 0.3632 free-fall speeds.

Several scalars: give each its own diffusivity and its own vector, for
example `buoyancy=(0, 1)` for temperature and `buoyancy=(0, -1 / R)` for
salinity with density ratio `R`. The vectors must lie on one line, because the
solver has one direction of gravity.

## 5. Limits

The front end checks its choice when it is built, and `Units` does the same:

| Check | Result | What to change |
|---|---|---|
| lattice velocity above 0.3 | error | lower `lattice_velocity` |
| lattice velocity above 0.1 | warning (`UnitsWarning`) | lower `lattice_velocity`; the compressibility error grows like its square |
| τ below 0.51 | warning | more `cells` or a higher `lattice_velocity`; or `collision="trt"`, `"hrr"`, or `smagorinsky=0.17` ([collision guide](collision-guide.md)) |
| τ above 2 | warning | lower `lattice_velocity` or fewer `cells` |
| τ above 1 in a steady or slow flow with buoyancy or a force per cell | note of [`lattiflow.check`](user-guide/preflight.md), if it matters in the current flow | `collision="trt", forcing="first_order"`, or a lower `lattice_velocity` |
| refined grid: τ above 2 on the finest level | warning that names the finest and the coarsest value | lower `lattice_velocity`, fewer `cells` or fewer levels; or `collision="trt"` |

On a refined grid the checks above apply to the coarsest level, which has
the smallest τ. Level L has τ − ½ larger by the factor 2^L (`sim.tau(L)`).

τ − ½ = 3 × `lattice_velocity` × `cells` / Re, so a high Reynolds number needs
many cells across `ref_length`. The limits on τ are the same for every collision
model; they are a guide, not a guarantee
([LBM guide, section 6.2](lbm-guide.md#6-units-lattice-and-physical)).

`Solver` itself warns when a boundary or initial velocity is above 0.3 in
lattice units, which is almost always a physical value given by mistake.

## 6. What is not covered

Reach these through `sim.solver`, the ordinary `Solver`, in lattice units;
`sim.units` converts the values:

- the optimization drivers (`lattiflow.optimize`, `lattiflow.shape`, `lattiflow.heat`) and exact coherent structures;
- the populations, and `monitor` (`lattiflow.post.TimeSeries` records any numbers of a `Simulation` in time,
  from a callback of the [run manager](user-guide/running.md#callbacks)).

With `refine=`, `sim.solver` is the `RefinedSolver` that
`Solver(..., refine=...)` returns, in lattice units of the coarsest level.

The grid of `sim.solver` has one extra layer of boundary cells on each side
of a non-periodic axis. The point (0, 0) of the domain is at the lattice
position `sim.origin`, and `sim.solver.velocity()` includes the boundary
layers, where `sim.velocity()` does not:

```python
ids = sim.solver.geometry                   # cell ids, with the boundary layers
ids = sim.geometry()                        # cell ids of the domain alone
```
