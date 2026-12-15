# Quick start for students

This page is for readers who know fluid mechanics and are new to the lattice
Boltzmann method. It takes you from an empty Python environment to three
notebooks that each compare a computed flow with a known result. A laptop
without a GPU is enough.

## 1. Install

```bash
pip install lattiflow matplotlib jupyter
```

`lattiflow` is the CPU build: no compiler is needed on x86-64 Linux, on WSL2
and on Windows (see [Install](../index.md#install) for the Python versions).
On Windows itself the package is several times slower than under WSL2.

The notebooks and the first run below use `lattiflow.check`, and the
notebooks also `lattiflow.viz` and `lattiflow.runner`. The releases 0.1.x do
not have them. Each notebook tests this in its first code cell and tells you
to upgrade (`pip install --upgrade lattiflow`) if they are missing.

## 2. A first run

Save this as `first.py` and run `python first.py`. It computes the flow of
water between two resting plates 1 mm apart, driven by a pressure gradient,
and prints the largest velocity: `0.00999 m/s`. The exact maximum of the
parabola is $G h^2 / (8 \rho \nu)$ = 0.01 m/s; it lies in the middle of the
gap, between two cell centres.

```python
import lattiflow

sim = lattiflow.Simulation(
    x=(0, 0.5e-3), y=(0, 1e-3),   # domain (m): 1 mm between the plates
    length=1e-3, cells=32,        # 32 cells across the gap
    velocity=0.01,                # the largest speed expected (m/s)
    viscosity=1e-6,               # kinematic viscosity of water (m^2/s)
    density=1000.0,               # density (kg/m^3)
    periodic=(True, False))       # periodic along x; the y faces are walls
sim.set_body_force(pressure_gradient=(80.0, 0.0))    # Pa/m
print(sim)                        # cell size, time step, relaxation time, Mach number
print(lattiflow.check(sim))       # the preflight check
sim.run(time=3.0)                 # seconds
print(f"largest velocity {sim.velocity()[0].max():.5f} m/s")
```

You give metres, seconds and pascals. `Simulation` chooses the cell size and
the time step and converts the results back
([Physical units](../units-guide.md)).

## 3. The notebooks

The notebooks are in the folder
[`notebooks/`](https://github.com/duc-nguyen1410/LattiFlow/tree/main/notebooks)
of the repository. Download the folder (or clone the repository), then:

```bash
cd notebooks
jupyter lab            # or: jupyter notebook
```

Open a notebook and choose *Run All*. The measured run times are in
[`notebooks/README.md`](https://github.com/duc-nguyen1410/LattiFlow/blob/main/notebooks/README.md).

| Notebook | Flow | What it teaches |
|---|---|---|
| `N01_poiseuille_couette.ipynb` | Plane Poiseuille and Couette flow | Cell size, time step and lattice velocity; the relaxation time and the viscosity; walls; a body force in place of a pressure gradient; grid convergence against the exact profiles |
| `N02_lid_driven_cavity.ipynb` | Lid-driven cavity at Re = 100 | A moving wall; running to a steady state and knowing when it is reached; streamlines; comparison with the table of Ghia, Ghia and Shin (1982) on two grids |
| `N03_cylinder_wake.ipynb` | Cylinder in a channel at Re = 100 | Inlet and outlet; a body; drag and lift coefficients; the Strouhal number from the lift signal; the effect of the channel walls (blockage) and of the grid |

Each notebook ends with a check cell: it asserts that the result agrees with
the reference within a stated bound, so you know that your installation
computes the same flow. Three exercises follow.

## 4. Three numbers to watch

A lattice Boltzmann run has three numbers that decide whether the result can
be trusted. `print(sim)` shows the first two; `lattiflow.check(sim)` tests all
three and proposes a fix ([Preflight checks](../user-guide/preflight.md)).

| Number | What it is | Keep it |
|---|---|---|
| Relaxation time τ | τ = ½ + 3 ν Δt / Δx²: the viscosity in units of the grid | above 0.51 and below about 1; the check warns below 0.51 and above 2 |
| Mach number | the largest speed divided by the lattice speed of sound, Δx / (√3 Δt) | below 0.1; the error from compressibility grows like its square, and the check warns above 0.3 |
| Cells across the smallest length | the gap of a channel, the diameter of a body | at least 8 across a channel (the check notes fewer); refine until the result stops changing |

The three are linked. With the default `lattice_velocity=0.05` the Mach number
is 0.087, and then τ = ½ + 0.15 × `cells` / Re: more cells raise τ, a higher
Reynolds number lowers it. When τ comes close to ½, use more cells or pass
`collision="trt"`. The derivation is in the
[LBM guide, section 6](../lbm-guide.md#6-units-lattice-and-physical).

## 5. Where to go next

- [Quick start](quickstart.md): the same solver in lattice units, probes and
  the C++ interface.
- [Physical units](../units-guide.md): everything `Simulation` wraps.
- [Running a simulation](../user-guide/running.md): schedules, output files
  and checkpoints for longer runs.
- [Plotting](../viz-guide.md): the functions of `lattiflow.viz`.
- [The lattice Boltzmann method in Lattiflow](../lbm-guide.md): the method
  from the Boltzmann equation to the Navier–Stokes equations.
- [Examples](../examples/index.md): scripts for more flows, with a GPU when
  you have one ([Installation](installation.md)).
