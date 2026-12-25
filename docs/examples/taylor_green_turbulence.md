# Turbulence on a coarse grid: four collision models

A periodic box is filled with large vortices that break up into smaller and
smaller ones, at a Reynolds number of 19 200 and on a grid far too coarse for
the smallest of them. The script runs the same flow with four collision models
and shows which of them stay stable. Stable is not the same as exact.

![Vorticity of the Taylor-Green vortex with four collision models; one of them stops](../taylor_green_turbulence.gif)

*Size of the vorticity in the plane of cells next to $x = \pi / 4$ for the four
models side by side, 31 frames over the run with 64³ cells, saved with `--gif`
(the second command under [Run it](#run-it)). The still picture of the same
run is under [Result](#result).*

## Problem formulation

The box has the side $L$ and is periodic along every axis. $U$ is the largest
speed of the start. The one input is the Reynolds number $Re = U L / \nu$.
With velocities in $U$, lengths in $L / (2 \pi)$ and times in $L / (2 \pi U)$
the box has the side $2 \pi$ and the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{2 \pi}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0 .
$$

The start is the Taylor–Green vortex,

$$
u = \sin x \cos y \cos z, \qquad v = -\cos x \sin y \cos z, \qquad w = 0 .
$$

The script follows the kinetic energy $E = \tfrac12 \langle |\mathbf u|^2 \rangle$,
the mean over the box, and prints it over its value at the start.

The collision model is the part of the method that holds the viscosity. The
four of the script:

| Name (`--models`) | Arguments of `Simulation` | What it is |
|---|---|---|
| `bgk` | `collision="bgk"` | the plain model, one relaxation time |
| `mrt` | `collision="mrt"` | one relaxation time per moment; accurate at walls, not meant as a cure here |
| `les` | `collision="bgk", smagorinsky=0.17` | the plain model with an eddy viscosity that stands for the missing small vortices (Smagorinsky 1963, constant 0.17) |
| `hrr` | `collision="hrr"` | hybrid recursive regularized (Jacob, Malaspinas & Sagaut 2018): filters the part of the motion that the grid cannot hold, without an eddy viscosity |

| | |
|---|---|
| Domain | the cube $0 \le x, y, z \le 2 \pi$ |
| Grid | 48 cells along each side (`--cells`): 48³ cells, lattice D3Q19 |
| Faces | all periodic |
| Initial state | the Taylor–Green vortex above, with a uniform pressure |
| Reynolds number | $Re = U L / \nu = 19\,200$ (`--reynolds`) |
| Viscosity | $\nu = 2 \pi / Re = 3.27 \cdot 10^{-4}$, the coefficient in front of $\nabla^2 \mathbf u$ |
| `ref_length`, `ref_velocity`, density | $2 \pi$, 1, 1: the side $L$, the speed $U$ and the density |
| Time step | $U$ is 0.1 cells per time step (`lattice_velocity=0.1`) |
| Relaxation time | 0.50075 with 48 cells and 0.501 with 64: very close to 1/2, and `Simulation` warns about it |
| Length of each run | 20 $L / (2 \pi U)$ (`--time`): 1528 time steps with 48 cells |
| Stop rule | the energy is read every 0.1 time units; a run stops when it is above 1.01 times the start, or not a number |

The models, the start, and one run:

```{literalinclude} ../../examples/taylor_green_turbulence.py
:language: python
:start-at: "MODELS = {"
:end-before: p = argparse.ArgumentParser
```

```{literalinclude} ../../examples/taylor_green_turbulence.py
:language: python
:pyobject: start
```

```{literalinclude} ../../examples/taylor_green_turbulence.py
:language: python
:pyobject: simulate
```

## Reference

Two things are known about this flow, and one is not.

- Nothing drives the flow and the box is periodic, so the kinetic energy can
  only fall. A run whose energy rises above the start is wrong, whatever the
  model. This is the rule by which the script stops a run; its margin of 1 %
  leaves room for the small waves of sound at the start. It is the only exact
  check of this example.
- The repository has a second set of runs of the same case with 64³ cells,
  made with `Solver` in lattice units:
  [docs/collision/taylor_green_les.py](../collision/taylor_green_les.py) with
  the file `taylor_green_les.csv`, Figure 2 of the
  [collision guide](../collision-guide.md), section 8.2. It is the same code,
  so it is a check of the script, not of the method.
- How fast the energy should fall is not known here. The repository holds no
  reference solution for this Reynolds number: the collision guide states
  that a direct simulation needs 512³ cells or more, and that its own curves
  are not compared with one.

The flow is the Taylor–Green vortex of Brachet et al. (1983). The repository
lists that paper in the collision guide and takes no number from it. The
papers are under [References](#references); they were not read again for this
page.

## Result

Energy left at $t = 20$ over the energy at the start, or where the run
stopped:

| Model | Grid | LattiFlow, this script | The same case in the collision guide | Number from |
|---|---|---|---|---|
| `bgk` | 48³, the default | stopped at $t = 6.3$: the energy rose above the start | | [examples/README.md](../../examples/README.md); a run of the default command made for this page |
| `mrt` | 48³ | 0.221 | | card of the [examples page](index.md); the run for this page printed 0.2212 |
| `les` | 48³ | 0.196 | | the same; 0.1958 |
| `hrr` | 48³ | 0.301 | | the same; 0.3007 |
| `bgk` | 64³ (`--cells 64`) | stopped at $t = 6.7$ | energy 1.84 times the start at $t = 6.7$, then not a number | card of the [examples page](index.md), and the cross in the picture below, which is of this grid; [collision guide](../collision-guide.md), section 8.2 |
| `mrt` | 64³ | 0.254 | blows up at $t \approx 2.7$ | docstring of `examples/taylor_green_turbulence.py`; collision guide, section 8.2 |
| `les` | 64³ | 0.178 | 0.180 | docstring; `docs/collision/taylor_green_les.csv` |
| `hrr` | 64³ | 0.193 | 0.177 | docstring; `docs/collision/taylor_green_les.csv` |

What the table shows:

- The plain model fails on both grids, as expected so close to a relaxation
  time of 1/2.
- `mrt`, `les` and `hrr` run to the end. The energy they leave depends on the
  model and on the grid: `hrr` leaves 0.301 with 48³ cells and 0.193 with 64³.
  So none of these numbers is the answer of the equations.
- `mrt` runs to the end in this script and blows up in the guide. The script
  uses the bound on the parameter Λ of MRT near a relaxation time of 1/2, and
  the runs of the guide were made without it (collision guide, sections 3.2
  and 8.2). The card notes that `mrt` keeps noise from cell to cell, which
  the picture below shows.
- For `les` the script and the guide differ by 1 %, for `hrr` by 9 %
  (computed here from the two columns). The docstring gives the reason: the
  start of the guide's runs lies half a cell further, and on so coarse a grid
  that is enough to change the last part of the run.

![Kinetic energy in time for the four models with 64 cells along each side, and the vorticity in a plane at the end](../taylor_green_turbulence.png)

*The picture that the script saves, here from the run with 64³ cells. Top: the
kinetic energy over its value at the start; the cross marks where `bgk` was
stopped. The small waves at the start are sound, because the run starts with a
uniform pressure. Bottom: the size of the vorticity in a plane at the end of
each run.*

The test `test_taylor_green_turbulence` runs 24³ cells to $t = 10$ and passes
if `bgk` stops and the other three end with an energy between 0.1 and 0.99 of
the start.

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/taylor_green_turbulence.py`, four models | 8 CPU threads of a workstation that ran other jobs | 48³ | 20 $L / (2 \pi U)$ for three models, 6.3 for `bgk` | 25 s | card of the [examples page](index.md), [examples/README.md](../../examples/README.md) |

The collision guide gives the time of its seven runs with 64³ cells
(2037 steps each) only as "minutes on a GPU".

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/taylor_green_turbulence.py
```

The run with 64³ cells that the docstring names, for a GPU, here with the
animation:

```bash
python examples/taylor_green_turbulence.py --cells 64 --device gpu --gif taylor_green_turbulence.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--reynolds` | `19200` | Reynolds number $U L / \nu$ |
| `--models` | `bgk mrt les hrr` | the models to run, one or more of the four |
| `--cells` | `48` | cells along each side of the box |
| `--time` | `20` | length of each run in $L / (2 \pi U)$ |
| `--gif PATH` | off | also save an animation of the vorticity of all models side by side |

The script prints the Reynolds number and the grid, then for each model its
name and a progress line about every two seconds, and at the end how each run
ended. `Simulation` warns that the relaxation time is closer to 1/2 than 0.51,
and that the Smagorinsky model is experimental in LattiFlow. These are the
lines of the default command in a run on a CPU made for this page, without
the progress lines and the warnings:

```text
Re = 19200, 48^3 cells
model bgk
model mrt
model les
model hrr
bgk: stopped at t = 6.3, the energy rose above the start
mrt: ran to t = 20.0, energy 0.2212 of the start
les: ran to t = 20.0, energy 0.1958 of the start
hrr: ran to t = 20.0, energy 0.3007 of the start
saved build/taylor_green_turbulence.png
```

It writes `build/taylor_green_turbulence.png`, in the folder `build` below the
current folder, and with `--gif` also the animation.

## References

Brachet, M. E., Meiron, D. I., Orszag, S. A., Nickel, B. G., Morf, R. H. &
Frisch, U. (1983). Small-scale structure of the Taylor–Green vortex. *Journal
of Fluid Mechanics* **130**, 411–452.
[doi:10.1017/S0022112083001159](https://doi.org/10.1017/S0022112083001159)

Jacob, J., Malaspinas, O. & Sagaut, P. (2018). A new hybrid recursive
regularised Bhatnagar–Gross–Krook collision model for lattice Boltzmann
method-based large eddy simulation. *Journal of Turbulence* **19**(11–12),
1051–1076.
[doi:10.1080/14685248.2018.1540879](https://doi.org/10.1080/14685248.2018.1540879)

Smagorinsky, J. (1963). General circulation experiments with the primitive
equations: I. The basic experiment. *Monthly Weather Review* **91**(3),
99–164.
[doi:10.1175/1520-0493(1963)091\<0099:GCEWTP\>2.3.CO;2](https://doi.org/10.1175/1520-0493(1963)091%3C0099:GCEWTP%3E2.3.CO;2)

## See also

- Guides: the [collision guide](../collision-guide.md): section 1 for which
  model to use, sections 4 to 6 for MRT, the Smagorinsky model and HRR,
  section 7.1 for how close to 1/2 the relaxation time may come, section 8.2
  for the runs of this case; the
  [feature status](../feature-status.md) for what is validated of each model.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_velocity <lattiflow.units.Simulation.set_velocity>`,
  {py:meth}`velocity <lattiflow.units.Simulation.velocity>`,
  {py:class}`lattiflow.runner.Runner`,
  {py:meth}`add_callback <lattiflow.runner.Runner.add_callback>`,
  {py:meth}`stop <lattiflow.runner.Runner.stop>`,
  {py:class}`lattiflow.runner.EveryTime`.
- Related: [statistics of decaying turbulence](statistics.md), a
  two-dimensional box with spectra and budgets;
  [water between two plates](channel_physical.md), where the choice of the
  collision model sets the error at the walls.
- Source: [examples/taylor_green_turbulence.py](../../examples/taylor_green_turbulence.py)
