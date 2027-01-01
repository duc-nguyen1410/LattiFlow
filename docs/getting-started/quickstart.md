# Quick start

## A first simulation in Python

Flow past a cylinder at Reynolds number 100 in a channel 20 diameters long and
5 diameters high. The diameter, the inflow speed and the density are 1, so the
results are dimensionless; with values in metres, m/s and kg/m³ the same script
works in SI units:

```python
import lattiflow as lf

Re = 100.0                      # Reynolds number = U D / viscosity, with U = D = 1 below
U_ref = 1.0                     # reference velocity: the inflow speed

sim = lf.Simulation(
    x=(-5, 15), y=(-2.5, 2.5),  # domain: (min, max) along each axis
    ref_length=1.0, cells=20,   # reference length: the diameter, 20 cells across it
    ref_velocity=U_ref,
    viscosity=1.0 / Re,         # kinematic viscosity, from the Reynolds number
    periodic=(False, False))    # no periodic axis: the y faces are walls
sim.set_boundary("x-", "velocity", velocity=(U_ref, 0.0))  # inlet
sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)  # outlet
sim.set_velocity((U_ref, 0.05))  # initial velocity; the small cross-flow starts the vortex shedding
cylinder = sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5))

sim.run(time=100.0)             # 100 time units, each D / U
```

Full script to run this case and plot the results: [`examples/cylinder.py`](../../examples/cylinder.py).

Read the results after the run, or between several calls of `run`:

```python
drag, lift = sim.force(cylinder)   # per unit length of cylinder; the coefficients are 2 drag, 2 lift
u = sim.velocity()                 # NumPy array of shape (2, 400, 100)
p = sim.pressure()                 # relative to the outlet
```

`lf` is the short name that all pages and examples of this documentation use for
`lattiflow`. `print(sim)` shows the cell size, the time step and the relaxation time that
were chosen.

`Simulation` chooses the cell size and the time step, warns when the choice
is inaccurate or unstable, and builds the solver. The
[physical units guide](../units-guide.md) explains what it wraps and how the
conversion works.

## The same flow on a refined grid

One more argument, `refine=`, puts finer cells where they are needed: a list
of boxes `(lower corner, upper corner, level)` in the coordinates of the
domain. Level 1 halves the cell size, level 2 halves it again. `cells` is
then the resolution of the coarsest level; everything else is given and read
as before:

```python
import lattiflow as lf

Re = 100.0                      # Reynolds number = U D / viscosity, with U = D = 1 below

sim = lf.Simulation(
    x=(-5, 15), y=(-2.5, 2.5),  # domain: (min, max) along each axis
    ref_length=1.0, cells=10,   # 10 cells across the diameter on the coarsest level
    ref_velocity=1.0,
    viscosity=1.0 / Re,
    periodic=(False, False),
    refine=[((-1.5, -1.5), (12.0, 1.5), 1),    # (lower corner, upper corner, level): the wake
            ((-1.0, -1.0), (1.5, 1.0), 2)])    # level 2 around the cylinder
sim.set_boundary("x-", "velocity", velocity=(1.0, 0.0))    # inlet
sim.set_boundary("x+", "pressure_extrapolated", pressure=0.0)  # outlet
sim.set_velocity((1.0, 0.05))
cylinder = sim.add_geometry(lf.circle(centre=(0.0, 0.0), radius=0.5))
print(sim)                    # one line per level: cell size, time step, relaxation time, region

sim.run(time=20.0)
drag, lift = sim.force(cylinder)                           # per unit length of cylinder
print(f"t = {sim.time:.1f}: drag coefficient {2 * drag:.3f}, lift coefficient {2 * lift:+.3f}")
u = sim.velocity()            # on the uniform grid of the finest level
x, y = sim.coordinates()      # the cell centres of that grid
u0 = sim.velocity(level=0)    # on the grid of `cells`
print(u.shape, x.shape, y.shape, u0.shape, sim.cell_size())
```

```text
lattiflow.Simulation(x=(-5, 15), y=(-2.5, 2.5) m, cells=(200, 50) on level 0, levels=3, Units(dx=0.1 m, dt=0.005 s, rho0=1 kg/m^3, tau=0.515, lattice velocity=0.05 (Mach 0.0866), Re=100), device='cpu')
  refined grid: 3 level(s), 172 blocks of 16 x 16 cells, 44032 cells (the uniform grid of level 2 would have 212992)
  level 0: cell size 0.1 m (10 cells across ref_length), time step 0.005 s, tau 0.515, 7168 cells
  level 1: cell size 0.05 m (20 cells across ref_length), time step 0.0025 s, tau 0.53, 20480 cells within x=(-2.2, 12.2), y=(-2.5, 2.5) m
  level 2: cell size 0.025 m (40 cells across ref_length), time step 0.00125 s, tau 0.56, 16384 cells within x=(-1.4, 1.8), y=(-1.6, 1.6) m
  boundary layers added outside the domain to fill whole blocks (level-0 cells; they hold no fluid): x: 3 below, 3 above; y: 6 below, 6 above
t = 20.0: drag coefficient 1.757, lift coefficient -0.339
(2, 800, 200) (800,) (200,) (2, 200, 50) 0.025
```

The cylinder has 40 cells across its diameter here, on 44 032 cells; the
uniform grid with 40 cells per diameter has 162 004. The cylinder must lie
inside one level, with a margin of two of its cells. The
[grid refinement guide](../user-guide/grid-refinement.md) explains the
blocks and lists what a refined grid does not have yet.

## The lower level: lattice units

`Simulation` is a front end over `Solver`, which works in lattice units: the
cell size, the time step and the density are 1, sizes are in cells and
velocities in cells per time step. Everything the library can do is reached
through `Solver`; the same kind of flow set up on it directly:

```python
import numpy as np, lattiflow as lf

sim = lf.Solver((800, 200), tau=0.572, device="gpu")
wall   = sim.add_boundary("wall")
inlet  = sim.add_boundary("velocity", velocity=(0.06, 0))
outlet = sim.add_boundary("pressure_extrapolated", density=1.0)
ids = np.zeros(sim.shape, np.uint8)
ids[:, [0, -1]] = wall; ids[0, 1:-1] = inlet; ids[-1, 1:-1] = outlet
x, y = np.indices(sim.shape)
ids[(x - 200)**2 + (y - 101)**2 <= 20**2] = wall        # cylinder
sim.geometry = ids
sim.run(60_000)
u = sim.velocity()                                     # NumPy, shape (2, 800, 200)
```

![Vorticity behind a cylinder at Re = 100](../cylinder.png)

*`examples/cylinder.py`, Re = 100, 800 × 200 cells: 72 000 steps (90 D/U) take 3.4 s on an
RTX 2000 Ada (single precision, 4 200 MLUPS), including 1 800 readings of the force on the
cylinder. It prints a drag coefficient of 2.07 and a Strouhal number of 0.240; the channel
walls (blockage 0.2) raise both above the values of an unconfined cylinder.*

This needs the Python package: [Installation](installation.md) sets it up.

## Using it from Python

```python
import numpy as np
import lattiflow as lf

lf.initialize(num_threads=8)           # optional; starts automatically otherwise

sim = lf.Solver((256, 256, 128),                  # 3D -> D3Q19 by default
                lattice="D3Q19",                  # or "D3Q27"; 2D shapes use "D2Q9"
                tau=0.6, device="gpu")            # "cpu", "gpu" or "auto"

sim.set_uniform(rho=1.0, u=(0.02, 0, 0))      # or sim.set_fields(rho, u) with arrays
wall = sim.add_boundary("wall")               # no-slip; velocity=(...) -> moving wall
inlet = sim.add_boundary("velocity", velocity=(0.05, 0, 0))
outlet = sim.add_boundary("pressure_extrapolated", density=1.0)
ids = np.zeros(sim.shape, np.uint8)           # one number per cell, 0 = fluid
ids[0], ids[-1] = inlet, outlet               # planes x = 0 and x = nx - 1
ids[:, 0] = ids[:, -1] = wall                 # planes y = 0 and y = ny - 1
sim.geometry = ids
sim.body_force = (1e-6, 0, 0)                 # optional

sim.run(1000)
rho = sim.density()        # (nx, ny, nz)       rho[x, y, z]
u = sim.velocity()         # (3, nx, ny, nz)    u[component, x, y, z]
print(sim.mlups, sim.mass(), sim.viscosity, sim.backend)

sim.update_boundary(inlet, "velocity", velocity=(0.08, 0, 0))   # e.g. ramp the inflow
```

More boundary kinds ([docs/boundaries/boundary-guide.md](../boundaries/boundary-guide.md)):

```python
sym = sim.add_boundary("free_slip")                        # also "symmetry", "stress_free"
slip = sim.add_boundary("partial_slip", slip_length=4.0)   # u_t = l_s du_t/dn
inlet = sim.add_boundary("velocity",                       # per-cell profile: array (dim, *shape)
                         velocity=lambda x, y, z: (0.05 * (1 - ((y - 50) / 50) ** 2), 0 * y, 0 * y),
                         amplitude=lambda t: 1 + 0.2 * np.sin(t / 500))  # or a number
outlet = sim.add_boundary("zero_gradient")                 # Neumann outlet; free-slip sides only, not walls
hot = sim.add_boundary("wall", scalar=1e-3, scalar_bc="flux")            # fixed scalar flux
cool = sim.add_boundary("wall", scalar=0.0, scalar_bc="robin", scalar_transfer=0.05)
```

Collision operator (both solvers; the default is BGK, unchanged):

```python
sim = lf.Solver((400, 100), tau=0.8,
                collision="trt",             # "bgk" (default), "trt", "mrt" (D2Q9 / D3Q19) or "hrr"
                trt_lambda=3/16,             # TRT magic parameter: walls exactly half-way for any tau
                smagorinsky=0.15)            # Smagorinsky LES constant Cs; 0 = off (default)
# collision="hrr", hrr_sigma=0.995: hybrid recursive regularized BGK (no LES)
```
Which one to use, and why: [docs/collision-guide.md](../collision-guide.md).

- Arrays come back as fresh NumPy arrays. Each call computes the field into a new
  device array (a pass over the populations), copies it once to the host and
  hands that buffer to NumPy without a further copy. On a GPU one call costs as
  much as tens of time steps (21 steps for `velocity()` on a 2048² grid, [GPU guide,
  section 5.1](../gpu-guide.md)); to read fields often, use `device_array()` or
  probes (below).
- `run()` releases the GIL, so other Python threads keep working meanwhile.
- `lattiflow.gpu_available()` tells whether the build has a GPU backend (false in
  the CPU-only build).
- On the CPU the package starts one thread per processor core. If a small grid runs
  slowly or seems to hang while other programs are busy, try fewer threads, with
  `lattiflow.initialize(num_threads=6)` before the first solver or with
  `LATTIFLOW_NUM_THREADS=6` ([pitfall 11](../students/pitfalls.md#11-more-threads-than-free-cores)).
  The package sets `OMP_PROC_BIND=spread` / `OMP_PLACES=cores` unless you set them
  yourself.
- At interpreter exit LattiFlow releases every solver and shuts the backend down
  cleanly; it cannot be restarted in the same process afterwards.

### Probes and zero-copy GPU arrays

To follow a signal (e.g. the shedding period of a wake) there is no need to
copy whole fields: probes are evaluated on the device and only their values
come back, and `run_probes` records a time series without a Python call per
step. `device_array` hands out a field where the solver keeps it (GPU memory
on a GPU) through DLPack, for CuPy, PyTorch or NumPy, without a copy.

```python
import numpy as np
import lattiflow as lf

sim = lf.Solver((128, 64), tau=0.6)
sim.set_uniform(1.0, u=(0.05, 0.0))
wall = sim.add_boundary("wall")
x, y = np.indices(sim.shape)
sim.geometry = np.where((x - 32) ** 2 + (y - 32) ** 2 < 6 ** 2, wall, 0)  # a cylinder

p = sim.probe([(64, 32), (100, 40)])      # p["density"] (2,), p["velocity"] (2, 2)
rec = sim.run_probes(2000, [(64, 40)], every=10)   # 200 samples, one copy at the end
uy, t = rec["velocity"][:, 1, 0], rec["time_step"]  # u_y(t) at cell (64, 40)

if sim.device == "gpu":
    import cupy as xp      # or torch.from_dlpack(...)
else:
    xp = np
u = xp.from_dlpack(sim.device_array("velocity"))     # (2, 128, 64), no copy
f = xp.from_dlpack(sim.device_array("populations"))  # (128, 64, 9), the state itself
print(float(np.max(uy)), float(xp.abs(u).max()), f.dtype)
```

- Probes take integer cells (for a point, its nearest cell) and return
  exactly what `density()`, `velocity()` and `scalar()` give there.
  `rec["scalar"]` holds the scalars, `(samples, num_scalars, cells)`.
- `device_array("density" | "velocity" | "scalar")` is computed into one
  device buffer per quantity, which the next call for the same quantity
  overwrites: copy it to keep it.
- `device_array("populations")` (`field=s` for scalar s) is the solver's own
  state, valid until the next `run()` or `set_*()` call (the two population
  buffers swap every step); ask for a new one after each run. Writing to it
  changes the state; on a GPU, synchronise your stream before `run()`.
  Axes are as in `populations()`; memory order is in the strides (x fastest
  on GPUs), precision is the solver's (`float32` in single precision).
- The arrays keep the solver alive; `lattiflow.finalize()` frees them.

## Using it from C++

```cpp
#include <lattiflow/lattiflow.hpp>

int main(int argc, char** argv) {
  lattiflow::ScopeGuard kokkos(argc, argv);   // start/stop Kokkos

  lattiflow::Config cfg;
  cfg.lattice = lattiflow::Lattice::D2Q9;
  cfg.device  = lattiflow::Device::GPU;       // CPU, GPU or Auto
  cfg.nx = 402; cfg.ny = 66;
  cfg.tau = 0.8;
  // optional: cfg.collision = lattiflow::Collision::TRT;  (BGK default, TRT, MRT, HRR)
  //           cfg.trt_lambda = 3.0 / 16.0;  cfg.smagorinsky = 0.15;  (LES; 0 = off)
  auto sim = lattiflow::make_solver(cfg);

  // Geometry: one uint8 id per cell, 0 = fluid. Register boundary behaviours,
  // then mark cells. Directions without boundary cells stay periodic.
  auto wall   = sim->add_boundary({lattiflow::BoundaryType::Wall});
  auto inlet  = sim->add_boundary({lattiflow::BoundaryType::Velocity, {0.05, 0, 0}});
  auto outlet = sim->add_boundary({lattiflow::BoundaryType::PressureExtrapolated, {}, 1.0});
  std::vector<lattiflow::CellId> ids(cfg.nx * cfg.ny, lattiflow::kFluid);
  auto at = [&](int x, int y) { return x * cfg.ny + y; };
  for (int x = 0; x < cfg.nx; ++x) ids[at(x, 0)] = ids[at(x, cfg.ny - 1)] = wall;
  for (int y = 1; y < cfg.ny - 1; ++y) { ids[at(0, y)] = inlet; ids[at(cfg.nx - 1, y)] = outlet; }
  // ... e.g. mark a cylinder of `wall` cells ...
  sim->set_geometry(ids);

  sim->set_body_force(0.0, 0.0);          // optional, e.g. gravity
  sim->run(10000);

  std::vector<double> rho = sim->density();   // shape (nx, ny, nz), C order
  std::vector<double> u   = sim->velocity();  // shape (dim, nx, ny, nz)
  double speed = sim->last_mlups();
}
```

Link against the `lattiflow::lattiflow` CMake target. Only the library itself is
compiled with Kokkos/CUDA, so your own code needs nothing but the header.

Several CPUs or GPUs with MPI: [GPUs, CPUs and MPI](gpu-mpi.md#mpi-several-cpus-or-gpus).

## Boundary tips

- Boundaries sit half-way between a fluid cell and a boundary cell.
- `update_boundary(id, ...)` changes an inlet velocity or outlet pressure
  between `run()` calls (e.g. to ramp up the inflow) without resending geometry.
- Where a moving wall meets a stationary one (cavity corners), give the corner
  cell to **one** behaviour consistently on both sides; mixing them makes the
  moving-wall terms add net mass every step. The cavity example shows the
  pattern.

## Where to go next

- The [example gallery](../examples/index.md) has complete cases.
- The [user guide](../user-guide/index.md) derives each method and ends in
  checks that run from a fresh clone.
- The [Python API](../api/python.md) lists every class and function.

```{image} ../pictures/user_guide_map.png
:alt: The lines of a script in eight groups, each with an arrow to the page of the user guide that explains it: physical units, grid refinement, equations and their terms, walls, inlets and outlets, bodies, checks before a run, running a simulation, post-processing
:width: 100%
:target: ../_images/user_guide_map.png
```

*A longer script than the first one above, and the page of the [user guide](../user-guide/index.md) for
each part of it. Click the picture to enlarge it.*
