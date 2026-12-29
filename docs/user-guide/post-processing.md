# Post-processing in brief

A run gives you the velocity and the pressure in every cell. Often you want to know something else: how
often the wake swings, how much water passes, where a vortex is, how strong the mean flow is. Each of these is one call
of `lf.Simulation`. You give positions in metres and times in seconds, and the results are in SI units.

```{image} ../pictures/post_map.png
:alt: Six cards. After a run: a new field such as the vorticity, a number such as the mean or the largest value, a profile from wall to wall, a spectrum. During a run, to be asked for before it starts: a mean over time, a signal in time and its frequency
:width: 100%
:target: ../_images/post_map.png
```

*What a run can tell you, and the call for each. The small plots are sketches of a made-up
flow. Click the picture to enlarge it.*

## A first example

Water flows past a rod of 2 mm, and vortices leave the rod on both sides in turn:

```python
import lattiflow as lf
from lattiflow import post

# water at 5 cm/s past a rod of 2 mm in a channel of 40 mm x 12 mm, Re = 100
sim = lf.Simulation((0.040, 0.012), ref_length=0.002, cells=16,
                    ref_velocity=0.05, viscosity=1e-6, density=1000.0,
                    periodic=(False, False))
sim.set_boundary("x-", "velocity", velocity=(0.05, 0.0))
sim.set_boundary("x+", "outflow")
sim.set_boundary("y-", "free_slip")
sim.set_boundary("y+", "free_slip")
sim.add_geometry(lf.circle((0.008, 0.0061), 0.001))
sim.set_velocity((0.05, 0.0))
sim.run(time=2.0)                              # until the wake swings evenly

# during a run: the velocity at one point, and the mean over time in all cells
sim.start_averaging("velocity", every=0.005)
signal = sim.run_probes(2.0, [(0.017, 0.006)], every=0.002)
f = post.dominant_frequency(signal["velocity"][:, 1, 0], dt=0.002)
print(f"the wake swings {f:.2f} times per second")

# after a run: numbers
speed, (x, y) = sim.max("velocity")
print(f"largest speed: {speed:.3f} m/s at x = {x:.4f} m, y = {y:.4f} m")
print(f"flow through the line x = 0.02 m: {sim.flux_through(0, 0.02):.2e} m2/s")
box = ((0.010, 0.004), (0.014, 0.008))         # lower and upper corner, in m
u, v = sim.mean("avg:velocity", region=box)
print(f"mean speed in the box behind the rod: {u:.3f} m/s")

# after a run: fields, one value per cell
vorticity = sim.vorticity()                    # in 1/s
q = sim.q_criterion()                          # in 1/s2, above 0 in a vortex
print(f"a vortex in {100 * (q > 0).mean():.0f} % of the cells")

sim.write_vtk("rod", extra=("vorticity", "avg:velocity"))   # rod.vti for ParaView
```

It prints

```text
the wake swings 4.78 times per second
largest speed: 0.074 m/s at x = 0.0078 m, y = 0.0047 m
flow through the line x = 0.02 m: 6.01e-04 m2/s
mean speed in the box behind the rod: 0.029 m/s
a vortex in 14 % of the cells
```

```{image} ../pictures/post_rod.png
:alt: Left, the vorticity behind the rod with the places of four calls: a point, a line across the channel, a box, and the place of the largest speed. Right, the velocity across the flow at the point, a wave with an even period
:width: 100%
:target: ../_images/post_rod.png
```

*Left: the vorticity at the end of the run (red turns anticlockwise, blue clockwise) and where each call looks. Right:
the velocity across the flow at the point P for half a second. Click the picture to enlarge it.*

The run takes about 20 seconds on 8 threads of a CPU.

## The calls

`f` stands for a field: a name (`"velocity"`, `"pressure"`, `"density"`, the name of a scalar, `"vorticity"`, `"dissipation"` and the
other fields of the first table), or an array of your own with one value per cell. Cells inside walls and bodies are left out.

**A new field, one value in every cell**

| You want to know | Call | Unit |
|---|---|---|
| how the fluid turns | `vorticity()` | 1/s |
| where the vortices are | `q_criterion()`, above 0 in a vortex; also `lambda2()` (3D), `liutex()`, `omega_criterion()`, `delta_criterion()`, `liutex_omega()` | 1/s²; [each one](../post-guide.md#3-vortex-criteria) |
| where the friction on a wall is large | `wall_shear_stress()`; on a curved shape `surface_shear_stress(id)` | Pa |
| where friction uses up energy | `dissipation()` | m²/s³ |
| how a field changes from place to place | `grad(f)`, `div(f)`, `curl(f)`, `laplacian(f)`, `strain_rate()` | that of `f` per metre (`laplacian`: per m²) |
| the streamlines of a 2D flow | `stream_function()` | m²/s |

**A number**

| You want to know | Call | Unit |
|---|---|---|
| the mean, the sum over the volume | `mean(f)`, `integrate(f)` | that of `f`; times m³ (2D: m²) |
| the largest or the smallest value and its place | `max(f)`, `min(f)` | that of `f`, m |
| how much flows through a plane, an inlet or an outlet | `flux_through(axis, position)`, `flow_rate(id)` | m³/s (2D: m²/s) |
| the force on a body | `force(id)` | N (2D: N/m) |
| the size of a field, whatever its sign | `rms(f)`; `norm(f)`, the root of the integral of its square | that of `f`; times m³ᐟ² (2D: m) |
| the energy of the flow | `kinetic_energy()`, `enstrophy()` | J, m³/s² (2D: per metre of depth) |
| how well a flow carries heat or salt | `nusselt(i)`, `sherwood(i)`, `buoyancy_flux()`, `thermal_dissipation(i)` | [Nusselt number](../post-guide.md#5-the-nusselt-number) |
| the Reynolds number of the flow now | `reynolds_number(length)` | none |

**A profile, a distribution, a spectrum**

| You want to know | Call |
|---|---|
| the mean of each layer from wall to wall | `plane_average(f, axis)`, at the positions `coordinates()[axis]` |
| how often each value occurs | `pdf(f)`, `joint_pdf(f, g)`, `skewness(f)`, `flatness(f)` |
| how much energy the large and the small eddies have | `energy_spectrum()`, `scalar_spectrum(i)`, along periodic axes |

**Something in time**

| You want to know | Call |
|---|---|
| the values at some points now | `probe(points)` |
| the same again and again during a run | `run_probes(time, points, every=)`; then `post.dominant_frequency(signal, dt)` or `post.time_spectrum(signal, dt)` |
| the mean in every cell | `start_averaging(fields, every=)`, `run(...)`, then `time_average()` |
| the fluctuations about it | `time_rms()`, `reynolds_stress()`, `time_covariance(a, b)` |
| any number of the tables above in time | a callback of the [run manager](running.md#callbacks) |

Most calls take two more arguments:

- `region=` keeps to a part of the domain: a box `((x, y), (x, y))` with its lower and upper corner in m (`None`: to the end), or an array
  that is true in the cells to use, such as `q > 0`.
- `level=`, on a [refined grid](grid-refinement.md), computes on the uniform grid of that level. Without it that is the finest one.

`sim.write_vtk` and `sim.vtk_series` write these fields for [ParaView](paraview-output.md). The
[post-processing guide](../post-guide.md) has the derivations, the checks and the pitfalls.

## The same calls on a Solver

`lf.Solver` and a refined solver have the same names. They work in lattice units: a position is the number of a cell, a time is a number of steps.
A field there is also `"scalar"` or `"scalar:1"`, by number. The work is done on the device (GPU or CPU threads) in double, and the time step is not
touched. The result is a NumPy array; with `device=True`, or for a CuPy input, it stays on the GPU. The field
`"pressure"` is (rho - 1) / 3 in lattice units, the difference to the state at rest; the method
`Solver.pressure()` returns rho / 3, and `Simulation.pressure()` the difference in pascals. With two
fluids all three give the pressure of the two-fluid model (`Simulation`: in pascals).

```python
import numpy as np
import lattiflow as lf

n = 64
sim = lf.Solver((n, n), tau=0.8)                         # periodic box
x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
k = 2 * np.pi / n
sim.set_fields(np.ones((n, n)), 0.02 * np.stack([-np.cos(k * x) * np.sin(k * y),
                                                np.sin(k * x) * np.cos(k * y)]))
sim.run(100)

w = sim.vorticity()                     # (n, n); in 3D (3, nx, ny, nz)
g = sim.grad("velocity")                # (2, 2, n, n): g[i, j] = du_i/dx_j
S = sim.strain_rate()                   # finite differences; "moments": from the populations
Q, R = sim.q_criterion(), sim.liutex()
d = sim.div(sim.velocity(), dx=0.5)     # any array; dx scales the derivatives
sim.write_vtk("results/tg.vti", extra=("vorticity", "q_criterion", "liutex"))
```

Second-order central differences in the fluid, periodic wrap, second-order
one-sided differences next to walls. Formulas and references:
[docs/algorithms/derivatives.md](../algorithms/derivatives.md).

### Diagnostics

Reductions over the fluid cells, on the device, summed in double:

```python
sim.integrate("density"); sim.mean("vorticity"); sim.rms("velocity")
sim.norm("vorticity", ord=np.inf)          # also ord=1, 2
value, cell = sim.max("vorticity")         # (value, (x, y)); |u| for a vector field
sim.plane_average("velocity", axis=1)      # (2, ny): profile across y
sim.flux_through(axis=0, index=10)         # volume flow through the plane x = 10
sim.integrate("q_criterion", region=((0, 0), (32, None)))   # box x < 32, or a mask
sim.kinetic_energy(), sim.enstrophy(), sim.reynolds_number(length=n)
```

For convection, `sim.nusselt()` returns the Nusselt number between the two
walls normal to the gravity axis in four forms (wall flux, volume flux, and
the exact relations with the viscous and thermal dissipation), plus Ra, Pr,
H and ΔT in lattice units; `sim.sherwood(i)` for a concentration,
`sim.buoyancy_flux()`, `sim.thermal_dissipation()`. For 2D Rayleigh–Bénard
at Ra = 1e4, Pr = 0.71 the forms agree within 0.8 % and give 2.65 (Clever &
Busse: 2.661). See [docs/algorithms/reductions.md](../algorithms/reductions.md).

### Statistics

```python
from lattiflow import post

sim.start_averaging(["velocity", "density"], every=10)   # running sums on the device
sim.run(1000)
U, urms = sim.time_average("velocity"), sim.time_rms("velocity")
uu = sim.reynolds_stress()                               # <u'_i u'_j>, (2, 2, n, n)
sim.stop_averaging()                                     # run() is unchanged again

k, E = sim.energy_spectrum()            # shells of |k|; sum(E) * dk = KE per cell
centres, p = sim.pdf("vorticity", bins=50)
sim.skewness("vorticity"), sim.flatness("vorticity")
ts = sim.monitor(energy=sim.kinetic_energy).run(1000, every=50)   # ts["energy"], ts.time_step
f = post.dominant_frequency(ts["energy"], dt=50)          # also time_spectrum, strouhal
```

Averaging off costs nothing (the time step is bit-identical). Spectra use
NumPy / CuPy FFTs over the periodic axes only; see
[docs/algorithms/statistics.md](../algorithms/statistics.md). A full
example: `python examples/statistics.py`.

In C++ the same is on `lattiflow::Solver`: `grad`, `div`, `curl`,
`vorticity`, `strain_rate`, `derived(name)`, `reduce(op, field)`,
`nusselt()`, `start_averaging(...)` (lattiflow.hpp).
