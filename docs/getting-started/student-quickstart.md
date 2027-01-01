# Quick start for students

This page is for readers who know fluid mechanics and are new to the lattice
Boltzmann method. It takes you from an empty Python environment to seven
notebooks that each compare a computed flow with a known result. A laptop
without a GPU is enough.

## 1. Install

```bash
pip install lattiflow matplotlib jupyter
```

`lattiflow` is the CPU build: no compiler is needed on x86-64 Linux, on WSL2
and on Windows (see [Install](../index.md#install) for the Python versions).
On Windows itself the package is several times slower than under WSL2.

The first run below needs version 0.3.0 or later, the notebooks need 0.5.0. Each notebook tests this in its first code cell and tells you
to upgrade (`pip install --upgrade lattiflow`) if they are missing.

## 2. A first run

Save this as `first.py` and run `python first.py`. It computes the flow of
water between two resting plates 1 mm apart, driven by a pressure gradient,
and prints the largest velocity: `0.00999 m/s`. The exact maximum of the
parabola is $G h^2 / (8 \rho \nu)$ = 0.01 m/s; it lies in the middle of the
gap, between two cell centres.

```python
import lattiflow as lf

sim = lf.Simulation(
    x=(0, 0.5e-3), y=(0, 1e-3),   # domain (m): 1 mm between the plates
    ref_length=1e-3, cells=32,    # 32 cells across the gap
    ref_velocity=0.01,            # the largest speed expected (m/s)
    viscosity=1e-6,               # kinematic viscosity of water (m^2/s)
    density=1000.0,               # density (kg/m^3)
    periodic=(True, False))       # periodic along x; the y faces are walls
sim.set_body_force(pressure_gradient=(80.0, 0.0))    # Pa/m
print(sim)                        # cell size, time step, tau, Mach number
print(lf.check(sim))              # the preflight check
sim.run(time=3.0)                 # seconds
print(f"largest velocity {sim.velocity()[0].max():.5f} m/s")
```

```{image} ../pictures/first_channel.png
:alt: Left: water between two plates 1 mm apart, pushed from the higher to the lower pressure, periodic along the flow. Right: the 32 computed velocities across the gap lie on the exact parabola; the largest is 0.00999 m/s, the exact one 0.01 m/s
:width: 100%
:target: ../_images/first_channel.png
```

*Left: the setup. Right: the velocities that this script computes across the gap (points) and the exact parabola (line). Click the picture to enlarge it.*

You give metres, seconds and pascals. `Simulation` chooses the cell size and
the time step and converts the results back
([Physical units](../units-guide.md)).

## 3. The notebooks

A card opens the notebook with its figures and results. Do N01 to N03 in order;
N04 to N07 each add one topic and can be taken in any order.

:::::{grid} 1 2 3 3
:gutter: 3

::::{grid-item-card} N01: Flow between two plates
:link: ../notebooks/N01_poiseuille_couette
:link-type: doc
:img-top: ../pictures/notebook_N01.png
:img-alt: The computed velocities lie on the exact parabola between two plates
:class-card: lf-model

Cells, time steps, walls and a body force: from metres and seconds to a run.
:::{card-footer}
Compared with the exact profiles
:::
::::

::::{grid-item-card} N02: A box with a moving lid
:link: ../notebooks/N02_lid_driven_cavity
:link-type: doc
:img-top: ../pictures/notebook_N02.png
:img-alt: Streamlines of the large vortex below the moving lid of a box
:class-card: lf-model

A moving wall, and how to see that a flow has become steady.
:::{card-footer}
Compared with the table of Ghia, Ghia and Shin (1982)
:::
::::

::::{grid-item-card} N03: The wake of a cylinder
:link: ../notebooks/N03_cylinder_wake
:link-type: doc
:img-top: ../pictures/notebook_N03.png
:img-alt: Vortices of both signs behind a cylinder in a channel
:class-card: lf-model

Inlet, outlet, drag and lift, and the frequency of the vortices.
:::{card-footer}
Compared with a run on a finer grid
:::
::::

::::{grid-item-card} N04: Heat and convection
:link: ../notebooks/N04_scalars_convection
:link-type: doc
:img-top: ../pictures/notebook_N04.png
:img-alt: Temperature in a box with a hot left wall and a cold right wall, with streamlines
:class-card: lf-model

A temperature that the flow carries and that drives the flow.
:::{card-footer}
Compared with de Vahl Davis (1983)
:::
::::

::::{grid-item-card} N05: Porous media
:link: ../notebooks/N05_porous_media
:link-type: doc
:img-top: ../pictures/notebook_N05.png
:img-alt: Fast flow through the gaps between grains
:class-card: lf-model

Flow between grains, and a zone that stands for many pores.
:::{card-footer}
Compared with Darcy's law and the exact profile at a wall
:::
::::

::::{grid-item-card} N06: Bodies of any shape
:link: ../notebooks/N06_complex_geometry
:link-type: doc
:img-top: ../pictures/notebook_N06.png
:img-alt: Streamlines and pressure around a cylinder in a channel
:class-card: lf-model

Polygons, STL files, and the force and the torque on a body.
:::{card-footer}
Compared with Schäfer and Turek (1996)
:::
::::

::::{grid-item-card} N07: Refined grids
:link: ../notebooks/N07_refined_grids
:link-type: doc
:img-top: ../pictures/notebook_N07.png
:img-alt: The wake of a cylinder with the outlines of the small blocks around it
:class-card: lf-model

Small cells only where the flow needs them.
:::{card-footer}
Compared with a uniform grid that is as fine at the body
:::
::::

:::::

To run the notebooks, download the folder [`notebooks/`](../../notebooks) of the
repository (or clone the repository), then:

```bash
cd notebooks
jupyter lab            # or: jupyter notebook
```

Open a notebook and choose *Run All*. The measured run times are in
[`notebooks/README.md`](../../notebooks/README.md).

Each notebook ends with a check cell: it asserts that the result agrees with
the reference within a stated bound, so you know that your installation
computes the same flow. Three exercises follow; their solutions, with the
numbers of a real run, are in [`notebooks/solutions/`](../../notebooks/solutions);
to read them here: [N01](../../notebooks/solutions/N01_solutions.ipynb),
[N02](../../notebooks/solutions/N02_solutions.ipynb),
[N03](../../notebooks/solutions/N03_solutions.ipynb),
[N04](../../notebooks/solutions/N04_solutions.ipynb),
[N05](../../notebooks/solutions/N05_solutions.ipynb),
[N06](../../notebooks/solutions/N06_solutions.ipynb) and
[N07](../../notebooks/solutions/N07_solutions.ipynb).

To run the notebooks without opening them, and see whether all checks pass:

```bash
python run_notebooks.py N01 N02      # without a name: all seven
```

```{toctree}
:hidden:

../notebooks/N01_poiseuille_couette
../notebooks/N02_lid_driven_cavity
../notebooks/N03_cylinder_wake
../notebooks/N04_scalars_convection
../notebooks/N05_porous_media
../notebooks/N06_complex_geometry
../notebooks/N07_refined_grids
../notebooks/N01_solutions
../notebooks/N02_solutions
../notebooks/N03_solutions
../notebooks/N04_solutions
../notebooks/N05_solutions
../notebooks/N06_solutions
../notebooks/N07_solutions
```

## 4. Three numbers to watch

A lattice Boltzmann run has three numbers that decide whether the result can
be trusted. `print(sim)` shows the first two; `lattiflow.check(sim)` tests all
three and proposes a fix ([Checks before a run](../user-guide/preflight.md)).

| Number | What it is | Keep it |
|---|---|---|
| Relaxation time τ | τ = ½ + 3 ν Δt / Δx²: the viscosity in units of the grid | above 0.51 and below about 1; the check warns below 0.51 and above 2 |
| Mach number | the largest speed divided by the lattice speed of sound, Δx / (√3 Δt) | below 0.1; the error from compressibility grows like its square, and the check warns above 0.3 |
| Cells across the smallest length | the gap of a channel, the diameter of a body | at least 8 across a channel (the check notes fewer); refine until the result stops changing |

```{image} ../pictures/check_ranges.png
:alt: Three bars with the ranges fine, note and warning: the relaxation time of the flow, the Mach number and the relaxation time of a scalar
:width: 100%
:target: ../_images/check_ranges.png
```

*The relaxation time and the Mach number: what the check calls fine, notes or warns about. The third bar is for a scalar. Click the picture to enlarge it.*

The three are linked. With the default `lattice_velocity=0.05` the Mach number
is 0.087, and then τ = ½ + 0.15 × `cells` / Re: more cells raise τ, a higher
Reynolds number lowers it. When τ comes close to ½, use more cells first; other
remedies are in [Pitfalls](../students/pitfalls.md#1-relaxation-time-close-to-one-half).
The derivation is in the
[LBM guide, section 6](../lbm-guide.md#6-units-lattice-and-physical).

## 5. Where to go next

- [The lattice Boltzmann method in 30 minutes](../students/lbm-in-30-minutes.md):
  why the method works, with the few formulas you need.
- [Pitfalls](../students/pitfalls.md): symptom, cause and remedy of the usual
  mistakes.
- [Glossary](../students/glossary.md).
- [Quick start](quickstart.md): the same solver in lattice units, probes and
  the C++ interface.
- [Physical units](../units-guide.md): everything `Simulation` wraps.
- [Running a simulation](../user-guide/running.md): schedules, output files
  and checkpoints for longer runs.
- [Plotting](../viz-guide.md): the functions of `lattiflow.viz`.
- [The lattice Boltzmann method: fundamentals](../lbm-guide.md): the method
  from the Boltzmann equation to the Navier–Stokes equations.
- [Examples](../examples/index.md): scripts for more flows, with a GPU when
  you have one ([Installation](installation.md)).
