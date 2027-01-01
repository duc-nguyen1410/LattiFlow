---
html_theme.sidebar_secondary.remove: true
---

```{title} LattiFlow: fluid flow simulation in Python
```

% The headline and the sentence below it stand here and in readme.md. The window and the
% two clips with a slider are made from the files in home/ (README.md there, in the
% branch development).

# Build your flow. Run it on a GPU.

:::::{div} lf-lead
LattiFlow simulates fluid flow from Python. Add a term, a second fluid or a body
with one line, in your own units. It sets up the lattice Boltzmann solver for you.

::::{div} lf-go
```{button-ref} getting-started/quickstart
:ref-type: doc
:color: primary

Get started
```
```{button-ref} examples/index
:ref-type: doc
:color: secondary
:outline:

See the examples
```
::::

```bash
pip install lattiflow
```

The CPU version, for Linux and Windows. For a GPU,
[build from source](getting-started/installation.md).
:::::

```{home-window}
```

:::::{div} lf-words
::::{div}
```{rubric} Custom
:heading-level: 2
```
Buoyancy, rotation, waves, drag, heat sources, your own force field: one line
each.

[Equations and their terms](user-guide/equations.md)\
[What can be combined](feature-status.md)
::::

::::{div}
```{rubric} Fast
:heading-level: 2
```
The same script runs on all cores of a laptop or a workstation, or on one NVIDIA
GPU. The plumes with wind above: 76,800 time steps in 3.4 seconds on an A30.

[Measured speeds](resources/performance.md)
::::

::::{div}
```{rubric} Friendly
:heading-level: 2
```
SI or dimensionless units. `lf.check(sim)` names what could go wrong before a
long run, and how to fix it.

[The check](user-guide/preflight.md)
::::

::::{div}
```{rubric} Validated
:heading-level: 2
```
Convection starts at Ra&nbsp;=&nbsp;1711.9; theory gives 1707.8. Every comparison is
listed with its error.

[All comparisons](resources/validation.md)
::::
:::::

## More than simulation

:::{div} lf-sub
A run shows what a flow does. The same setup also tells when it changes, and how
to make it better. Move the sliders.
:::

::::::{div} lf-two
:::::{div} lf-ask
```{rubric} When does a wake start to swing?
:heading-level: 3
```
```{home-slider} wake
```
::::{div} lf-text
At **Re&nbsp;=&nbsp;45.74**. A spectral-element code gives 46.05.

Newton's method finds the steady and the periodic flow at a given Reynolds
number, also the unstable ones, which a run in time never shows.

[Steady states and stability](ecs-guide.md)\
[Example](examples/ecs_cylinder.md)
::::
```python
from lattiflow import ecs

flow = ecs.FlowMap(sim)
orbit = ecs.newton(flow, flow.state(), period,
                   search_period=True)
ecs.stability(flow, orbit.x, orbit.period)
```
:::::

:::::{div} lf-ask
```{rubric} Which shape has the least drag?
:heading-level: 3
```
```{home-slider} shape
```
::::{div} lf-text
**44 % less drag** with the same area, at Re&nbsp;=&nbsp;40 in a channel three
diameters high.

The outline is a function that you write, with a few numbers to find. One extra
solve tells how the drag changes with each of them. In the same way you can ask
where to place material, for less loss or more heat flux.

[Gradients and optimization](adjoint-guide.md)\
[Example](examples/adjoint_shape.md)
::::
```python
from lattiflow import shape

# outline(b, s): a curve of your own
body = shape.CurveShape(outline, n_markers=384)
result = shape.adjoint(sim.solver,
                       marker_force=(1, 0))
slope = body.gradient(b, result)
```
:::::
::::::

## Validated against known results

:::::{div} lf-table
| Flow | Quantity | Compared with | Difference |
|---|---|---|---|
| Heated cavity, Ra = 10³ to 10⁵ | heat flux | de Vahl Davis (1983) | 0.31 % or less |
| Fluid layer heated from below | start of convection, Ra = 1711.9 | 1707.8, linear theory | 0.24 % |
| Wake of a cylinder | start of the oscillation, Re = 45.74 | 46.05, spectral elements | 0.7 % |
| Taylor–Green vortex, Re = 1600 | largest dissipation | spectral code, 512³ modes | 0.4 % |
| Turbulent channel, Re{sub}`τ` = 178 | peak of ⟨uu⟩ | spectral simulation | 6 % too high, cause open |
:::::

[All comparisons](resources/validation.md), each with its reference.

## Install

::::::{div} lf-first
:::::{div} lf-steps
```{rubric} 1. Install
:heading-level: 3
```
```bash
pip install lattiflow matplotlib
```

```{rubric} 2. Run
:heading-level: 3
```
Save the script as `plumes.py`.
```bash
python plumes.py
```

```{rubric} 3. Look
:heading-level: 3
```
The temperature, after one to two minutes on 8 CPU threads:

```{image} readme/plumes.png
:alt: Warm plumes rise from the floor of a layer 4 wide and 1 high
:loading: lazy
```
:::::

```{literalinclude} home/first.py
:language: python
```
::::::

pip installs the CPU version, ready to run on x86-64 processors:

- Linux, and Windows with WSL2: Python 3.10 and newer.
- Windows itself: Python 3.12 and newer. The results are the same, but it is
  several times slower, so use WSL2 for long runs.
- Other systems: pip compiles the code. This needs a C++20 compiler and takes
  several minutes.

For an NVIDIA GPU, or for the full speed of your processor, build from
source on Linux or WSL2. You need `git` and [Miniforge](https://github.com/conda-forge/miniforge)
in `~/miniforge3`. [Installation](getting-started/installation.md) explains each step.

```bash
git clone https://github.com/duc-nguyen1410/LattiFlow.git
cd LattiFlow
bash scripts/setup_wsl_env.sh
bash scripts/build.sh release --no-test
bash scripts/install_python.sh
```

A conda-forge package is under review.

## Where to go next

:::::{div} lf-next
[For students](students/index.md)\
New to fluid simulation? Start here: the method in 30 minutes, and notebooks
with solved exercises.

[Quick start](getting-started/quickstart.md)\
Flow past a cylinder, with every input explained.

[Examples](examples/index.md)\
Each with its script, its picture and its check.

[Methods](methodology/index.md)\
Every algorithm with its formulas and its limits.
:::::

LattiFlow is free software under the [MIT licence](../LICENSE). There is no paper on it yet:
please [cite the software](resources/citing.md) with its DOI,
[10.5281/zenodo.25783574](https://doi.org/10.5281/zenodo.25783574).

```{toctree}
:hidden:
:maxdepth: 2

Get started <getting-started/index>
For students <students/index>
User guide <user-guide/index>
Examples <examples/index>
Validation <resources/validation>
Methods <methodology/index>
API <api/index>
Status and news <resources/index>
Developer <developer/index>
```
