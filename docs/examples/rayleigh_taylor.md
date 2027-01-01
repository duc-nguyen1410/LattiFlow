# Rayleigh–Taylor instability

A heavy fluid lies on top of a light one, and the two do not mix. Gravity
pulls the heavy fluid down through the light one: a spike of heavy fluid
falls in the middle and bubbles of light fluid rise at the sides. The script
prints the height of the bubble and of the spike at each time unit.

![Phase field of a heavy fluid falling through a light fluid](../rayleigh_taylor.gif)

*The phase field (red: heavy fluid, blue: light fluid) over 4 time units with
128 cells across the width, saved with `--gif` (the second command under
[Run it](#run-it)). The animation shows four periods of the domain side by
side, which makes a square of the 1 : 4 domain. The still picture of the
same run, one panel per time unit, is
[rayleigh_taylor.png](../rayleigh_taylor.png).*

```{note}
Two-phase flow with a moving interface is an experimental feature: see the
[feature status](../feature-status.md).
```

## Problem formulation

A box of width $L$ and height $4\,L$ holds two fluids of density
$\rho_h$ (heavy, above) and $\rho_l$ (light, below) with the same kinematic
viscosity $\nu$. Gravity $g$ points down. The numbers of the case are those
of He, Chen & Zhang (1999), as the script states:

$$
At = \frac{\rho_h - \rho_l}{\rho_h + \rho_l} = 0.5, \qquad
Re = \frac{\sqrt{g L}\, L}{\nu} = 256 .
$$

$At$ is the Atwood number; 0.5 is a density ratio of 3. Two more numbers
belong to the model of the interface and are fixed in the script:

$$
Bo = \frac{(\rho_h - \rho_l)\, g L^2}{\sigma} = 16384, \qquad
Pe = \frac{\sqrt{g L}\, L}{M} = 1000 ,
$$

the Bond number with the surface tension $\sigma$, which is small and only
keeps the interface smooth, and the Peclet number with the mobility $M$ of
the interface.

The phase field $\phi$ is 0 in the light fluid and 1 in the heavy one. With
lengths in $L$, velocities in $\sqrt{g L}$, times in $\sqrt{L / g}$ and
densities in $\rho_l$, the density is $\rho(\phi) = 1 + 2 \phi$ and the
equations are

$$
\begin{aligned}
\rho(\phi) \Bigl( \frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u \Bigr)
  &= -\nabla p + \frac{1}{Re}\, \nabla \cdot \bigl[ \rho(\phi)\, (\nabla \mathbf u + \nabla \mathbf u^{\mathsf T}) \bigr] \\
  &\quad {} + \mathbf F_\sigma - \rho(\phi)\, \mathbf e_y, \\
\nabla \cdot \mathbf u &= 0, \\
\frac{\partial \phi}{\partial t} + \nabla \cdot (\phi\, \mathbf u)
  &= \frac{1}{Pe}\, \nabla \cdot \Bigl[ \nabla \phi - \frac{4 \phi (1 - \phi)}{W}\, \mathbf n \Bigr], \\
\mathbf n &= \frac{\nabla \phi}{|\nabla \phi|} .
\end{aligned}
$$

The second one is the conservative Allen–Cahn equation. It keeps the
interface at the width $W$, here 4 cells. $\mathbf F_\sigma$ is the force of
the surface tension; in these units $\sigma = 2 / Bo$. The
[multiphase guide](../multiphase-guide.md) derives both (its sections 2.2
and 3.3).

| | |
|---|---|
| Domain | $0 \le x \le 1$ (shifted by half a cell, see below), $-2 \le y \le 2$: width $L$, height $4\,L$ |
| Grid | 64 cells across the width (`--width`): 64 × 256 cells, lattice D2Q9, double precision |
| Faces `x-`, `x+` | periodic |
| Faces `y-`, `y+` | walls at rest |
| Initial state | fluid at rest; the interface at $y = 0.1 \cos(2 \pi x)$ with the heavy fluid above, as the profile $\phi = \tfrac12 + \tfrac12 \tanh\bigl(2 (y - y_0) / W\bigr)$; the pressure is the one that the two fluids at rest take at once under gravity and surface tension |
| Atwood number | $At = 0.5$: $\rho_h = 3\, \rho_l$ |
| Reynolds number | $Re = 256$ (`--re`) |
| Viscosity | $\nu = 1 / Re$, the same in both fluids |
| Surface tension | $\sigma = (\rho_h - \rho_l)\, g L^2 / Bo$ |
| Mobility | $M = 1 / Pe$ |
| Gravity | `set_gravity((0, -g))`: with a phase field it is the force $\rho(\phi)\, \mathbf g$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1: the width $L$, the speed $\sqrt{g L}$ and the density $\rho_l$ |
| Time step | $\sqrt{g L}$ is 0.04 cells per time step (`lattice_velocity`): 1600 steps per time unit with 64 cells |
| Length of the run | 3 time units $\sqrt{L / g}$ (`--time`, a whole number): 4800 time steps |

The sides are periodic, so $x$ may start anywhere. The script starts it half
a cell left of 0, which puts one column of cells on $x = 0$, the axis of the
bubble, and one on $x = L / 2$, the axis of the spike.

`lf.Simulation` takes the two fluids with `add_phase_field` and gravity with
`set_gravity`. `set_phase` puts the fluids in place from the distance to the
interface, positive in the heavy fluid, and computes the start pressure:

```{literalinclude} ../../examples/rayleigh_taylor.py
:language: python
:start-at: At, Re, Pe, Bo = 0.5
:end-before: print(sim)
```

The height of the bubble is the height of the interface ($\phi = 0.5$) in
the column at $x = 0$, and that of the spike in the column at $x = L / 2$,
both measured from mid-height:

```{literalinclude} ../../examples/rayleigh_taylor.py
:language: python
:pyobject: tip
```

## Reference

The script holds no reference value. The repository compares this flow with
two results of theory in a script of its own,
[docs/multiphase/rayleigh_taylor.py](../multiphase/rayleigh_taylor.py), which
sets up the same case with `Solver` in lattice units and saves the two
heights in time (the files `rt_*.csv` next to it). The comparisons are in the
validation table of [methods](../methods.md), section 18:

- The speed of the bubble at late times,
  $\sqrt{2\, At\, g / \bigl( (1 + At)\, 3 k \bigr)}$ with $k = 2 \pi / L$:
  the formula of Goncharov (2002) as quoted by Bian et al. (2020). For
  $At = 0.5$ it is 0.188 $\sqrt{g L}$ (computed here from the formula).
- The growth rate of a small disturbance for Re = 3000 and an interface
  that starts with the amplitude $0.01\,L$. The formula
  $n = \sqrt{At\, g k + \nu^2 k^4} - \nu k^2$ is an approximation for a density that jumps at a
  surface. [docs/multiphase/rt_linear.py](../multiphase/rt_linear.py) solves the linear
  equations for the interface of 4 cells that the solver has. The example always starts with
  $0.1\,L$, so it does not measure this rate.

The repository holds no curve of He, Chen & Zhang (1999) to compare with.

## Result

| Case | Cells across $L$ | LattiFlow | Reference | Number from |
|---|---|---|---|---|
| Default; bubble and spike at $t^*$ = 1, 2, 3, in $L$ | 64 | +0.199 and −0.216, +0.391 and −0.524, +0.577 and −0.889 | none in the repository | a run of the default command on a CPU made for this page |
| `--width 128 --time 4`; bubble and spike at $t^*$ = 1, 2, 3, 4 | 128 | +0.202 and −0.220, +0.395 and −0.536, +0.580 and −0.898, +0.764 and −1.244 | none in the repository | the run on a GPU that made the animation |
| The same case with `docs/multiphase/rayleigh_taylor.py`, which starts from the hydrostatic pressure of each column of cells; bubble and spike at $t^*$ = 1, 2, 3, 4 | 128 | +0.201 and −0.219, +0.394 and −0.534, +0.579 and −0.899, +0.762 and −1.247 | | `docs/multiphase/rt_L128_Re256_At0.5_a0.1_bgk.csv` (heights there are from the bottom wall; 2 is subtracted here) |
| The same case; speed of the bubble at $t^*$ = 2, 3, 4 over the formula above | 128 | 1.02, 0.97, 0.99 | 1 | [methods](../methods.md), section 18 |
| Re = 3000, start amplitude $0.01\,L$ with `docs/multiphase/rayleigh_taylor.py`; growth rate of the disturbance | 128 and 256 | 0.0 % and +0.4 % from linear theory for an interface of 4 cells (−5.1 % and −3.4 % from the formula) | | [methods](../methods.md), section 18; [validation list](../resources/validation.md) |
| Short run of the test (`--width 32 --time 2`); bubble and spike at $t^* = 2$ | 32 | +0.381 and −0.497 | | comment in `python/tests/test_examples.py`, `test_rayleigh_taylor` |

The bubble of the default run is within 0.004 $L$ of the run with 128 cells
at the three times; the spike, which is thinner, differs by up to 0.012 $L$.

From the printed heights, the bubble rises by 0.185 $L$ from $t^* = 2$ to 3
and by 0.184 $L$ from 3 to 4 with 128 cells, and by 0.186 $L$ from 2 to 3
with 64 cells (differences computed here). The formula gives 0.188.

The start pressure hardly matters here. From the hydrostatic pressure of each
column of cells, which leaves out the pressure differences between the
columns, the two heights with 128 cells differ by at most 0.003 $L$ (second and
third line of the table).

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/rayleigh_taylor.py` | 8 CPU threads | 64 × 256 | 3 time units (4800 steps) | about 5 s | docstring of `examples/rayleigh_taylor.py`, card of the [examples page](index.md) |
| The same command | 8 CPU threads of a workstation that ran other jobs | 64 × 256 | the same | 6.6 s | the run made for this page |
| LattiFlow, `--width 128 --time 4 --device gpu --gif rayleigh_taylor.gif` | the workstation GPU, shared with other jobs | 128 × 512 | 4 time units (12 800 steps) | 23.6 s | the run that made the animation |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/rayleigh_taylor.py
```

The finer and longer run that the docstring names, for a GPU, with the
animation (49 frames, 12 per time unit):

```bash
python examples/rayleigh_taylor.py --width 128 --time 4 --device gpu --gif rayleigh_taylor.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--width` | `64` | width $L$ of the domain in cells; the height is $4\,L$ |
| `--re` | `256` | Reynolds number $\sqrt{g L}\, L / \nu$ |
| `--time` | `3` | length of the run in $\sqrt{L / g}$, a whole number |
| `--gif PATH` | off | also save an animation of the phase field |

The script prints the set-up that `Simulation` chose, the numbers of the
case, a progress line about every two seconds, one line with the two heights
at each time unit, and the number of steps with the speed. This is the
output of the default command in the run on a CPU made for this page,
without the progress lines:

```text
lattiflow.Simulation(x=(-0.0078125, 0.992188), y=(-2, 2) m, cells=(64, 256), Units(dx=0.015625 m, dt=0.000625 s, rho0=1 kg/m^3, tau=0.53, lattice velocity=0.04 (Mach 0.0693), Re=256), device='cpu')
  two fluids: light 1 kg/m^3 and 0.00390625 m^2/s (tau 0.53), heavy 3 kg/m^3 and 0.00390625 m^2/s (tau 0.53); surface tension 0.00012207 N/m; interface 0.0625 m wide (4 cells), mobility 0.001 m^2/s
Rayleigh-Taylor, At = 0.5, Re = 256, L = 64 cells
t* = 1: bubble +0.199 L, spike -0.216 L
t* = 2: bubble +0.391 L, spike -0.524 L
t* = 3: bubble +0.577 L, spike -0.889 L
4800 steps: 12 MLUPS in the solver, 6.6 s total
saved rayleigh_taylor.png
```

It writes `rayleigh_taylor.png` in the current folder, one panel of the
phase field per time unit, and with `--gif` also the animation.

## References

The entries are as listed in [methods](../methods.md); they were not read in
the papers again for this page.

Bian, X., Aluie, H., Zhao, D., Zhang, H. & Livescu, D. (2020). Revisiting
the late-time growth of single-mode Rayleigh-Taylor instability and the role
of vorticity. *Physica D*.
[doi:10.1016/j.physd.2019.132250](https://doi.org/10.1016/j.physd.2019.132250)

Goncharov, V. N. (2002). Analytical model of nonlinear, single-mode,
classical Rayleigh-Taylor instability at arbitrary Atwood numbers.
*Physical Review Letters* **88**, 134502.

He, X., Chen, S. & Zhang, R. (1999). A lattice Boltzmann scheme for
incompressible multiphase flow and its application in simulation of
Rayleigh-Taylor instability. *Journal of Computational Physics* **152**, 642.

## See also

- Guides: [two-phase flow](../user-guide/two-phase.md) for `add_phase_field`
  and what does not combine with a phase field; the
  [multiphase guide](../multiphase-guide.md) for the model, its parameters
  and its validation; [methods](../methods.md), section 18.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_gravity <lattiflow.units.Simulation.set_gravity>`,
  {py:meth}`add_phase_field <lattiflow.units.Simulation.add_phase_field>`,
  {py:meth}`set_phase <lattiflow.units.Simulation.set_phase>`,
  {py:meth}`phase <lattiflow.units.Simulation.phase>`,
  {py:class}`lattiflow.runner.Runner`.
- Related: the scripts in [docs/multiphase](../multiphase/README.md): drops
  at rest, a layered channel flow, a rising bubble.
- Source: [examples/rayleigh_taylor.py](../../examples/rayleigh_taylor.py)
