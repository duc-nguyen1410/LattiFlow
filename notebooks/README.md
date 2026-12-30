# Notebooks

Seven notebooks for readers who know fluid mechanics and are new to the
lattice Boltzmann method. Each one computes a flow with a known result,
explains every step before the code that does it, and ends with a check cell
and three exercises. Do N01 to N03 in order; N04 to N07 each add one topic and
can be taken in any order. The exercises are solved in
[`solutions/`](solutions), one notebook for each.

| Notebook | Flow | What it teaches |
|---|---|---|
| [`N01_poiseuille_couette.ipynb`](N01_poiseuille_couette.ipynb) | Plane Poiseuille and Couette flow | Cell size, time step and lattice velocity; the relaxation time and the viscosity; walls; a body force in place of a pressure gradient; grid convergence against the exact profiles |
| [`N02_lid_driven_cavity.ipynb`](N02_lid_driven_cavity.ipynb) | Lid-driven cavity at Re = 100 | A moving wall; running to a steady state; streamlines; the centre-line profile on two grids against the table of Ghia, Ghia and Shin (1982); the vortex centre |
| [`N03_cylinder_wake.ipynb`](N03_cylinder_wake.ipynb) | Cylinder in a channel at Re = 100 | Inlet, outlet and a body; drag and lift coefficients; the Strouhal number; the effect of the channel walls and of the grid |
| [`N04_scalars_convection.ipynb`](N04_scalars_convection.ipynb) | Heated square cavity, Ra = 10³ to 10⁵ (air) | A scalar carried by the flow (advection and diffusion) against an exact solution; buoyancy (Boussinesq); Rayleigh and Prandtl numbers; the Nusselt number measured in two ways against de Vahl Davis (1983) |
| [`N05_porous_media.ipynb`](N05_porous_media.ipynb) | Flow between grains, and through a porous zone | Pore scale and the scale of many pores (REV); permeability and Darcy's law; the Forchheimer correction; the Brinkman layer at a wall against the exact profile |
| [`N06_complex_geometry.ipynb`](N06_complex_geometry.ipynb) | Cylinder in a channel at Re = 20, tilted ellipse, array of spheres | Polygons and STL files; bounce-back on a staircase and at the true position of the wall; drag, lift and torque against Schäfer and Turek (1996); a balance of forces as a test |
| [`N07_refined_grids.ipynb`](N07_refined_grids.ipynb) | The cylinder of N03 on block-refined grids | `refine=` on an ordinary `Simulation`; accuracy and cost against the uniform grid that is as fine at the body; where to put the refined region; two levels |

## How to run them

```bash
pip install lattiflow matplotlib jupyter
cd notebooks
jupyter lab            # or: jupyter notebook
```

Open a notebook and choose *Run All*. No GPU is needed: `pip install lattiflow`
gives the CPU build.

The notebooks use `lattiflow.check`, `lattiflow.viz`, `lattiflow.post` and
`lattiflow.runner`. They need version 0.5.0 or later; the first code cell of each notebook stops with a message if your version is too old
(`pip install --upgrade lattiflow`).

To run notebooks from the command line and see whether their checks pass:

```bash
python run_notebooks.py                  # all seven
python run_notebooks.py N01 N04          # some of them
python run_notebooks.py --solutions N01  # the solutions of the exercises
```

The notebook files are not changed; with `--save` the new output is stored in
them. `--threads 4` sets the number of CPU threads.

The number of CPU threads is set with the environment variable
`LATTIFLOW_NUM_THREADS` before Jupyter starts, for example
`LATTIFLOW_NUM_THREADS=8 jupyter lab`. Without it the package starts one thread per processor core.

## Run times

Measured on 24 December 2026 with LattiFlow 0.3.2 from PyPI (the CPU package)
on a Linux server (AMD EPYC 7763), each notebook alone on 4 cores, double
precision, with `python run_notebooks.py --threads 4`. The time is that of the
whole notebook, start of the Python kernel included. On a computer that runs
other programs at the same time a notebook can take several times as long.

| Notebook | Run time | Its solutions | Largest grid | Size of the file with output |
|---|---|---|---|---|
| `N01_poiseuille_couette.ipynb` | 5 s | 3 s | 4 × 64 cells | 0.12 MB |
| `N02_lid_driven_cavity.ipynb` | 27 s | 190 s | 128 × 128 cells | 0.21 MB |
| `N03_cylinder_wake.ipynb` | 26 s | 93 s | 320 × 80 cells | 0.31 MB |
| `N04_scalars_convection.ipynb` | 12 s | 16 s | 64 × 64 cells | 0.33 MB |
| `N05_porous_media.ipynb` | 28 s | 19 s | 96 × 96 cells | 0.13 MB |
| `N06_complex_geometry.ipynb` | 71 s | 53 s | 440 × 82 cells; 24 × 24 × 24 in 3D | 0.32 MB |
| `N07_refined_grids.ipynb` | 128 s | 359 s | 400 × 100 cells; 44 032 cells on three levels | 0.27 MB |

The native Windows package is several times slower than the Linux one on the
same machine (see the installation notes in the readme of the repository);
under WSL2 the Linux package is used.

## The check cells

The last code cell of each notebook asserts the result within a stated bound
and prints the measured values:

| Notebook | What is asserted |
|---|---|
| N01 | Poiseuille profile: error below 0.5 % of the largest velocity with 16 cells and below 0.05 % with 64 cells at a fixed relaxation time; order of convergence between 1.9 and 2.1; two-relaxation-time collision and Couette flow exact to 10⁻⁹ |
| N02 | Centre-line velocity within 2 % of the lid speed of the table of Ghia, Ghia and Shin (1982) with 64 cells and within 1 % with 128 cells; the two grids within 1 % of each other; vortex centre within 0.005 of the side between the grids; mass conserved to 10⁻⁹ |
| N03 | The wake sheds vortices; mean drag coefficient and Strouhal number within 5 % of the values documented for this case with 40 cells across the diameter (2.07 and 0.240, `docs/getting-started/quickstart.md`), with 16 and with 10 cells across the diameter |
| N04 | Advected blob: error below 1 % of the largest value with 64 cells, order between 1.7 and 2.3, total scalar conserved to 10⁻¹⁰; heated cavity: Nusselt number within 1 % of de Vahl Davis (1983) at Ra = 10³, 10⁴ and 10⁵ (1.118, 2.243 and 4.519, `docs/resources/validation.md`), the values at the walls within 0.5 % of that over the cavity |
| N05 | Pore scale: the permeability is the same within 0.1 % for two forces that differ by a factor 10, and the apparent permeability falls below 80 % of it at the largest force; porous zone: Darcy and Forchheimer laws to 10⁻⁶, Brinkman profile within 0.2 % (Da = 10⁻²) and 2 % (Da = 10⁻³) of the largest velocity (exact solutions, `docs/scalar-porous-guide.md`, section 5.4) |
| N06 | Cylinder at Re = 20: drag coefficient within 1 % of 5.5795 and lift coefficient within 0.005 of 0.0106 (Schäfer and Turek 1996, `docs/user-guide/bodies.md`); ellipse: lift and torque symmetric to 10⁻⁶; array of spheres: drag factor within 2 % of the series of Sangani and Acrivos (1982, `tests/test_geometry.cpp`), force balance within 0.1 % |
| N07 | Refined grid against the uniform grid with the same cell size at the cylinder: mean drag coefficient and Strouhal number within 1 %, lift amplitude within 3 %, with fewer cells and cell updates; with two levels within 1 % of the drag coefficient and Strouhal number documented for the uniform grid with 40 cells across the diameter (2.0971 and 0.2389, `docs/user-guide/cylinder_refined_si_runs.txt`) |

If a check cell fails on your machine, the installation computes something
else than the stored output shows: compare the printed values with those in
the notebook as committed.

The table of Ghia, Ghia and Shin (1982) in N02 is copied from
`examples/cavity.cpp` of this repository.
