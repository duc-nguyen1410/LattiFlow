# Notebooks

Three notebooks for readers who know fluid mechanics and are new to the
lattice Boltzmann method. Each one computes a flow with a known result,
explains every step before the code that does it, and ends with a check cell
and three exercises. Do them in order.

| Notebook | Flow | What it teaches |
|---|---|---|
| [`N01_poiseuille_couette.ipynb`](N01_poiseuille_couette.ipynb) | Plane Poiseuille and Couette flow | Cell size, time step and lattice velocity; the relaxation time and the viscosity; walls; a body force in place of a pressure gradient; grid convergence against the exact profiles |
| [`N02_lid_driven_cavity.ipynb`](N02_lid_driven_cavity.ipynb) | Lid-driven cavity at Re = 100 | A moving wall; running to a steady state; streamlines; the centre-line profile on two grids against the table of Ghia, Ghia and Shin (1982); the vortex centre |
| [`N03_cylinder_wake.ipynb`](N03_cylinder_wake.ipynb) | Cylinder in a channel at Re = 100 | Inlet, outlet and a body; drag and lift coefficients; the Strouhal number; the effect of the channel walls and of the grid |

## How to run them

```bash
pip install lattiflow matplotlib jupyter
cd notebooks
jupyter lab            # or: jupyter notebook
```

Open a notebook and choose *Run All*. No GPU is needed: `pip install lattiflow`
gives the CPU build.

The notebooks use `lattiflow.check`, `lattiflow.viz`, `lattiflow.post` and
`lattiflow.runner`. The releases 0.1.x do not have all of them; the first code
cell of each notebook stops with a message if your version is too old
(`pip install --upgrade lattiflow`).

To run a notebook from the command line and keep its output:

```bash
jupyter nbconvert --to notebook --execute --inplace N01_poiseuille_couette.ipynb
```

The number of CPU threads is set with the environment variable
`LATTIFLOW_NUM_THREADS` before Jupyter starts, for example
`LATTIFLOW_NUM_THREADS=8 jupyter lab`. Without it the package uses every core.

## Run times

Measured on 15 December 2026 with the CPU build (OpenMP) on a workstation,
8 threads (`LATTIFLOW_NUM_THREADS=8`) on 4 cores, double precision, under
Linux (WSL2). The time is that of the whole notebook with `jupyter nbconvert
--execute`, start of the Python kernel included. Other jobs ran on the
machine at the same time, so the times are upper estimates for this machine.

| Notebook | Run time | Largest grid | Size of the file with output |
|---|---|---|---|
| `N01_poiseuille_couette.ipynb` | 6 s | 4 × 64 cells | 0.12 MB |
| `N02_lid_driven_cavity.ipynb` | 28 s | 128 × 128 cells | 0.21 MB |
| `N03_cylinder_wake.ipynb` | 23 s | 320 × 80 cells | 0.31 MB |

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

If a check cell fails on your machine, the installation computes something
else than the stored output shows: compare the printed values with those in
the notebook as committed.

The table of Ghia, Ghia and Shin (1982) in N02 is copied from
`examples/cavity.cpp` of this repository.
