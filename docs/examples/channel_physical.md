# Water between two plates, in SI units

Water flows between two plates 1 mm apart, driven by a pressure gradient. The
script gives metres, seconds and pascals, and compares the velocity, the flow
rate and the shear stress on a plate with the exact solution.

![Velocity along the plates in the simulated piece of the gap after 3 s, in colours and arrows](../channel_physical.png)

*The velocity along $x$ after 3.00 s (19 200 time steps) in the simulated
piece of the gap, 0.5 mm long and 1 mm high, on 16 × 32 cells: colours in
cm/s from 0 to the expected 1 cm/s, arrows at every second row of cells. The
flow is steady and the same at every $x$. Saved by
`python examples/channel_physical.py --snapshot channel_physical.png` on a
CPU. The numbers are under [Result](#result).*

## Problem formulation

Two plates at rest lie a distance $h$ apart. A pressure gradient $G$ along the
plates drives a fluid of kinematic viscosity $\nu$ and density $\rho$. The
script gives the gradient as a force on the fluid, so the pressure $p$ that is
left is periodic along the plates. The equations are in SI units:

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\frac{1}{\rho} \nabla p + \nu \nabla^2 \mathbf u + \frac{G}{\rho}\, \mathbf e_x,
  \qquad \nabla \cdot \mathbf u = 0 .
$$

| | |
|---|---|
| Domain | $0 \le x \le 0.5$ mm, $0 \le y \le 1$ mm: the gap $h$ = 1 mm, and half a gap along the plates |
| Grid | 32 cells across the gap (`--cells`): 16 × 32 cells, lattice D2Q9 |
| Faces `x-`, `x+` | periodic |
| Faces `y-`, `y+`, the plates | walls at rest: $\mathbf u = 0$ |
| Driving | pressure gradient $G$ = 80 Pa/m along $x$ |
| Initial state | fluid at rest (the script sets none) |
| Fluid | water: $\nu = 10^{-6}$ m²/s, $\rho$ = 1000 kg/m³ |
| Reynolds number | $Re = u_{max}\, h / \nu = 10$, with $u_{max}$ the exact speed in the middle, 0.01 m/s |
| `ref_length`, `ref_velocity`, density | 1 mm, 0.01 m/s, 1000 kg/m³: the gap, the speed expected in the middle and the density of water |
| Collision model | `collision="trt"`, two relaxation times |
| Chosen by `Simulation` | cell size 31.25 µm, time step 156.25 µs, relaxation time 0.98 |
| Length of the run | 3 s, which is three diffusion times $h^2 / \nu$; 19 200 time steps |

The cell size, the time step and the relaxation time are in the
[units guide](../units-guide.md), section 2, which has this case as its
example. The script prints them, and the number of time steps.

The calls that set this up:

```{literalinclude} ../../examples/channel_physical.py
:language: python
:start-at: h, length = 1.0e-3
:end-before: print(sim)
```

`ref_velocity` does not drive the flow. It tells `Simulation` how fast the flow
will be, and that fixes the time step. After the run the script reads the
results in SI units and compares them with the exact solution:

```{literalinclude} ../../examples/channel_physical.py
:language: python
:start-at: x, y = sim.coordinates()
```

## Reference

The reference is the exact steady solution of the equations above, plane
Poiseuille flow:

$$
u(y) = \frac{G}{2 \rho \nu}\, y\, (h - y), \qquad
u_{max} = \frac{G h^2}{8 \rho \nu}, \qquad
Q = \frac{G h^3}{12 \rho \nu}, \qquad
\tau_w = \frac{G h}{2} .
$$

$Q$ is the flow rate per metre of depth and $\tau_w$ the shear stress on each
plate. With the numbers of this case $u_{max}$ = 1 cm/s, $Q$ = 6.6667 mm²/s and
$\tau_w$ = 0.04 Pa. The formulas are in the script itself, in its docstring and
in the lines above. No paper is needed.

The collision model matters for this comparison. With `collision="trt"` and
its default parameter the wall of a channel lies exactly half-way between the
last cell of the fluid and the first cell of the wall, for every relaxation
time of 0.6 or more; it is 0.98 here. The parabola is then reproduced to
round-off ([collision guide](../collision-guide.md), sections 3.2 and 8). With
the plain model (`"bgk"`) the wall moves with the relaxation time, and the
profile has an error.

## Result

| Quantity | Grid | LattiFlow | Exact | Difference | Number from |
|---|---|---|---|---|---|
| Velocity profile, largest error | 16 × 32, the default | | parabola at the cell centres | 7.9 · 10⁻¹³ $u_{max}$ | a run of the default command made for this page |
| Velocity profile, largest error | 8 × 16 (`--cells 16`) | | the same | 5.4 · 10⁻¹³ $u_{max}$ | comment in `python/tests/test_examples.py`, `test_channel_physical` |
| Largest velocity | 16 × 32 | 0.9990 cm/s | 0.9990 cm/s at the cell centres nearest the middle | none in these digits | the run for this page; the [units guide](../units-guide.md), section 1, prints 0.00999 m/s for the same case |
| Flow rate per metre of depth | 16 × 32 | 6.6699 mm²/s | 6.6667 mm²/s | +0.05 % | the run for this page |
| Shear stress on the bottom plate | 16 × 32 | 0.04000 Pa | 0.04000 Pa | none in these digits | the run for this page |

The difference of the flow rate is computed here from the two columns. It is
not an error of the flow: the script adds up the velocities at the cell
centres, and the exact parabola added up in the same way gives 6.6699 mm²/s
too (computed for this page). The sum is larger than the integral by the
factor $1 + 1 / (2 N^2)$ with $N$ = 32 cells across the gap.

The test `test_channel_physical` runs 16 cells across the gap and passes if the
largest error of the profile is below 0.01 $u_{max}$.

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, `python examples/channel_physical.py` | 8 CPU threads of a workstation that ran other jobs | 16 × 32 | 3 s (19 200 steps) | 1 s | card of the [examples page](index.md), [examples/README.md](../../examples/README.md) |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The script needs no
plotting package.

```bash
python examples/channel_physical.py
```

The docstring names no longer or finer run of this script.

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `32` | cells across the gap |
| `--snapshot PATH` | off | also save a picture of the velocity field at the end (needs `matplotlib`) |

The script prints the set-up that `Simulation` chose, a progress line about
every two seconds, and the results next to the exact values. This is the
output of the default command in a run on a CPU made for this page, without
the progress lines:

```text
lattiflow.Simulation(x=(0, 0.0005), y=(0, 0.001) m, cells=(16, 32), Units(dx=3.125e-05 m, dt=0.00015625 s, rho0=1000 kg/m^3, tau=0.98, lattice velocity=0.05 (Mach 0.0866), Re=10), device='cpu')
Reynolds number 10, cell size 31.25 um, time step 156.3 us, relaxation time 0.98
after 3.000 s (19200 steps):
  largest velocity     0.9990 cm/s   (exact at the cell centres 0.9990)
  largest error        7.9e-13 of u_max
  flow rate            6.6699 mm^2/s   (exact 6.6667)
  shear stress, plate  0.04000 Pa   (exact 0.04000)
```

It writes no file.

## References

This page names no paper: the reference is the exact solution above.

## See also

- Guides: [physical units](../units-guide.md), whose section 1 is this case
  and whose section 2 lists what `Simulation` chooses;
  [equations and their terms](../user-guide/equations.md) for the force and
  the pressure gradient; the [collision guide](../collision-guide.md) for the
  collision models and the wall error in a channel.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`set_boundary <lattiflow.units.Simulation.set_boundary>`,
  {py:meth}`set_body_force <lattiflow.units.Simulation.set_body_force>`,
  {py:meth}`coordinates <lattiflow.units.Simulation.coordinates>`,
  {py:meth}`velocity <lattiflow.units.Simulation.velocity>`,
  {py:meth}`force <lattiflow.units.Simulation.force>`,
  {py:class}`lattiflow.units.Units`,
  {py:meth}`Units.steps <lattiflow.units.Units.steps>`.
- Related: the notebook
  [N01, plane Poiseuille and Couette flow](../../notebooks/N01_poiseuille_couette.ipynb);
  the [lid-driven cavity](cavity.md), the other example of this group; the
  channel rows of the [validation list](../resources/validation.md).
- Source: [examples/channel_physical.py](../../examples/channel_physical.py)
