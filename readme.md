<p align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/_static/logo/lattiflow-name-dark.svg">
<img alt="LattiFlow" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/_static/logo/lattiflow-name-light.svg" width="300">
</picture>
</p>

<h3 align="center">Build your flow. Run it on a GPU.</h3>

<p align="center">
LattiFlow simulates fluid flow from Python. Add a term or a body with one line, in your own units.<br>
It sets up the lattice Boltzmann solver for you.
</p>

<p align="center">
<a href="https://pypi.org/project/lattiflow/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/lattiflow.svg?color=0B7A73"></a>
<a href="https://duc-nguyen1410.github.io/LattiFlow/"><img alt="Documentation" src="https://img.shields.io/badge/docs-online-0B7A73.svg"></a>
<a href="https://github.com/duc-nguyen1410/LattiFlow/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/duc-nguyen1410/LattiFlow/actions/workflows/ci.yml/badge.svg?branch=development"></a>
<a href="https://github.com/duc-nguyen1410/LattiFlow/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-0B7A73.svg"></a>
<a href="https://doi.org/10.5281/zenodo.25783574"><img alt="DOI: 10.5281/zenodo.25783574" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25783574-0B7A73.svg"></a>
</p>

<p align="center">
<b><a href="https://duc-nguyen1410.github.io/LattiFlow/getting-started/quickstart.html">Get started</a></b> ·
<b><a href="https://duc-nguyen1410.github.io/LattiFlow/students/index.html">For students</a></b> ·
<b><a href="https://duc-nguyen1410.github.io/LattiFlow/examples/index.html">Examples</a></b> ·
<b><a href="https://duc-nguyen1410.github.io/LattiFlow/">Documentation</a></b> ·
<b><a href="https://github.com/duc-nguyen1410/LattiFlow/blob/main/CHANGELOG.md">Changelog</a></b>
</p>

<p align="center">
<img alt="A script for a fluid layer on a warm floor. With a line for buoyancy, warm plumes rise. With one more line for wind, the wind bends them." src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/readme/window.gif" width="760">
</p>

```bash
pip install lattiflow
```

This is the CPU version, for Linux and Windows. For an NVIDIA GPU,
[build from source](https://duc-nguyen1410.github.io/LattiFlow/getting-started/installation.html).

## One line per term

| Your flow has | You write |
|---|---|
| heat or salt that drives it | `sim.add_scalar(kappa, buoyancy=(0, 1))` |
| a wind or a mean pressure gradient | `sim.set_body_force((0.03, 0))` |
| a force field of your own | `sim.set_body_force_field(my_function)` |
| rotation | `sim.set_rotation(f)` |
| surface waves | `sim.set_stokes_drift(my_profile)` |
| drag, or a strong magnetic field | `sim.set_drag((rx, ry))` |
| a body | `sim.add_geometry(lf.circle((0, 0), 0.5))` |
| ice that melts or freezes | `sim.add_ice(region, latent_heat=80)` |
| dye that goes with it | `sim.add_particles(points)` |
| details that need smaller cells | `refine=[(lower, upper, level)]` |

Each call takes the coefficient that stands in your equation. All of them are on the page
[Equations and their terms](https://duc-nguyen1410.github.io/LattiFlow/user-guide/equations.html); what can be combined is on the
[feature status page](https://duc-nguyen1410.github.io/LattiFlow/feature-status.html).

## Why LattiFlow

- **Custom.** Your equations, your units, your own functions of space and time.
- **Fast.** The same script runs on all cores of a CPU or on an NVIDIA GPU. One A100 updates 4,375 million cells
  per second (3D, double precision). [Measured speeds](https://duc-nguyen1410.github.io/LattiFlow/resources/performance.html)
- **Friendly.** Results are NumPy arrays. `lf.check(sim)` names what could go wrong before a long run, and how to
  fix it. [The check](https://duc-nguyen1410.github.io/LattiFlow/user-guide/preflight.html)
- **Validated.** Convection starts at Ra = 1711.9; theory gives 1707.8. Every comparison is listed with its
  reference and its error. [All comparisons](https://duc-nguyen1410.github.io/LattiFlow/resources/validation.html)

## A first simulation

A fluid layer between a warm floor and a cold ceiling, the flow above with fewer cells:

```python
import lattiflow as lf
import matplotlib.pyplot as plt

Ra, Pr = 1e6, 1.0                          # Rayleigh and Prandtl number
nu = (Pr / Ra)**0.5                        # viscosity
kappa = nu / Pr                            # diffusivity of the temperature

sim = lf.Simulation((4, 1), ref_length=1,  # a box 4 wide and 1 high
    ref_velocity=1, cells=80, viscosity=nu,
    periodic=(True, False))
sim.add_scalar(kappa, buoyancy=(0, 1), name="T")
sim.set_boundary("y-", "wall", scalar=1)   # warm floor
sim.set_boundary("y+", "wall", scalar=0)   # cold ceiling
sim.add_noise(scalars=1e-3)
sim.run(time=24)

plt.imshow(sim["T"].T, origin="lower")     # a NumPy array
plt.savefig("plumes.png", bbox_inches="tight")
```

<img alt="Temperature: two warm plumes rise from the floor" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/readme/plumes.png" width="560">

It takes one to two minutes on 8 CPU threads.
[examples/rayleigh_benard.py](https://github.com/duc-nguyen1410/LattiFlow/blob/main/examples/rayleigh_benard.py) is the full
script: it also measures the heat transfer and saves an animation. The
[quick start](https://duc-nguyen1410.github.io/LattiFlow/getting-started/quickstart.html) explains a script step by step, in
Python and in C++.

## What you can simulate

<table>
<tr>
<td width="50%"><img alt="Heat and salt" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/readme/salt.jpg" width="100%"><br><b>Heat and salt.</b> Salt fingers below warm, salty water.</td>
<td width="50%"><img alt="Wind and waves" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/readme/ocean.jpg" width="100%"><br><b>Wind and waves.</b> Langmuir turbulence in the ocean.</td>
</tr>
<tr>
<td width="50%"><img alt="Shear layers" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/readme/shear.jpg" width="100%"><br><b>Shear layers.</b> Light fluid slides over heavy fluid.</td>
<td width="50%"><img alt="Two fluids" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/readme/fluids.jpg" width="100%"><br><b>Two fluids.</b> A heavy fluid falls through a light one.</td>
</tr>
<tr>
<td width="50%"><img alt="Bodies" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/readme/body.jpg" width="100%"><br><b>Bodies.</b> At rest, moving as you say, or on a spring.</td>
<td width="50%"><img alt="Optimization" src="https://raw.githubusercontent.com/duc-nguyen1410/LattiFlow/main/docs/readme/shape.jpg" width="100%"><br><b>Optimization.</b> The shape of least drag for a given area.</td>
</tr>
</table>

The scripts are in [examples/](https://github.com/duc-nguyen1410/LattiFlow/tree/main/examples), with their pictures and checks on the
[examples page](https://duc-nguyen1410.github.io/LattiFlow/examples/index.html).

## More than simulation

- **When does a flow change?** Newton's method finds steady states and periodic orbits, stable or not. Their
  stability tells which disturbances grow. [Steady states, orbits, stability](https://duc-nguyen1410.github.io/LattiFlow/workflows/ecs-usage.html)
- **Which design is best?** One extra solve gives the gradient for every design variable at once: the outline of a
  body, or the material in each cell. [Gradients and optimization](https://duc-nguyen1410.github.io/LattiFlow/workflows/adjoint-usage.html)

## Install

`pip install lattiflow` is ready to run on x86-64 processors: on Linux and WSL2 with Python 3.10 or newer, on
Windows with Python 3.12 or newer. On Windows itself the runs are several times slower than on WSL2.

For an NVIDIA GPU, build from source on Linux or WSL2, with `git` and
[Miniforge](https://github.com/conda-forge/miniforge) in `~/miniforge3`:

```bash
git clone https://github.com/duc-nguyen1410/LattiFlow.git
cd LattiFlow
bash scripts/setup_wsl_env.sh             # one time: conda environment and Kokkos
bash scripts/build.sh release --no-test
bash scripts/install_python.sh
```

The [installation page](https://duc-nguyen1410.github.io/LattiFlow/getting-started/installation.html) explains each step.

## Learn more

[User guide](https://duc-nguyen1410.github.io/LattiFlow/user-guide/index.html) ·
[Methods, with every formula](https://duc-nguyen1410.github.io/LattiFlow/methodology/index.html) ·
[Python and C++ API](https://duc-nguyen1410.github.io/LattiFlow/api/index.html) ·
[For students](https://duc-nguyen1410.github.io/LattiFlow/students/index.html) ·
[Known issues](https://duc-nguyen1410.github.io/LattiFlow/known-issues.html) ·
[Contributing](https://github.com/duc-nguyen1410/LattiFlow/blob/main/CONTRIBUTING.md)

The solver on a regular grid, its boundaries, scalars and buoyancy are checked against exact solutions and published
benchmarks. Refined grids are newer, and some features have no reference comparison yet; the
[feature status page](https://duc-nguyen1410.github.io/LattiFlow/feature-status.html) says which.

LattiFlow is free software under the [MIT license](https://github.com/duc-nguyen1410/LattiFlow/blob/main/LICENSE).

## How to cite

There is no paper on LattiFlow yet. If you use it in your work, please cite the software on Zenodo, with the version
you used:

```bibtex
@software{lattiflow,
  author    = {Nguyen, Van Duc},
  title     = {{LattiFlow}: fluid flow simulation from {Python} with the
               lattice {Boltzmann} method, on {CPUs} and {GPUs}},
  year      = {2027},
  version   = {0.6.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25783574}
}
```

This DOI stands for all versions. Each version since 0.5.0 also has its own, listed on the [Zenodo page](https://doi.org/10.5281/zenodo.25783574).
