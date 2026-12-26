# Post-processing in brief

Derivatives, vortex criteria, integrals and time averages are computed on
the device (GPU or CPU threads) from the solver's fields, in double, without
touching the time step. A field is a name (`"velocity"`, `"density"`,
`"pressure"`, `"scalar"` / `"scalar:1"`, any derived name such as
`"vorticity"`) or an array of the grid's shape (NumPy, or CuPy / torch). The
result is a NumPy array; with `device=True`, or for a CuPy input, it stays on
the GPU. Wall and obstacle cells are 0. The field
`"pressure"` is (rho - 1) / 3 in lattice units, the difference to the state at rest; the method
`Solver.pressure()` returns rho / 3, and `Simulation.pressure()` the difference in pascals. With two
fluids all three give the pressure of the two-fluid model (`Simulation`: in pascals).
Guide with derivations, validations and pitfalls: [docs/post-guide.md](../post-guide.md).

```{image} ../pictures/post_map.png
:alt: Six cards. After a run: a new field such as the vorticity, a number such as the mean or the largest value, a profile from wall to wall, a spectrum. During a run, to be asked for before it starts: a mean over time, a signal in time and its frequency
:width: 100%
:target: ../_images/post_map.png
```

*What a run can tell you, and the call for each. The small plots are sketches of a made-up
flow. Click the picture to enlarge it.*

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
Q, R = sim.q_criterion(), sim.liutex()  # also lambda2 (3D), liutex_magnitude, omega_criterion,
                                        # liutex_omega, delta_criterion, dissipation,
                                        # stream_function (2D), wall_shear_stress
d = sim.div(sim.velocity(), dx=0.5)     # any array; dx scales the derivatives
sim.write_vtk("results/tg.vti", extra=("vorticity", "q_criterion", "liutex"))
```

Second-order central differences in the fluid, periodic wrap, second-order
one-sided differences next to walls. Formulas and references:
[docs/algorithms/derivatives.md](../algorithms/derivatives.md).

## Diagnostics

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

## Statistics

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
