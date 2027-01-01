# Wake in 2D, convection and salt fingers in 3D

Three flows that make one animation: the vortex street
behind a cylinder in 2D, Rayleigh–Bénard convection in 3D and salt fingers in
3D. Each script saves frames and a small file with the grid, the number of
time steps and the run time; a fourth script joins the frames. The scripts are
made for a GPU and show its speed. They print no number that is compared with
a reference.

![Cylinder wake in 2D, Rayleigh–Bénard convection and salt fingers in 3D](../lattiflow3d.gif)

*Top: vorticity behind a cylinder at Re = 100. Bottom: the temperature in
Rayleigh–Bénard convection (left) and the salinity in salt fingers (right),
drawn as volumes with the values near the mean transparent. Each panel shows
60 frames. The lines above each panel are written by
`examples/make_3d_animation.py` from the files of the runs. An
[MP4 version](../lattiflow3d.mp4) is next to it.*

## Problem formulation

### Cylinder wake, `examples/wake2d.py`

The case of the [first example](cylinder.md): a stream past a cylinder between
two walls. With lengths in the diameter $D$, velocities in the inflow speed
$U$ and times in $D / U$,

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0,
  \qquad Re = \frac{U D}{\nu} .
$$

| | |
|---|---|
| Domain | $-5 \le x \le 15$, $-2.5 \le y \le 2.5$: 20 $D$ long and 5 $D$ high, the cylinder at the origin |
| Grid | 40 cells across the diameter (`--cells`): 800 × 200 cells, lattice D2Q9 |
| Face `x-`, the inlet | given velocity $\mathbf u = (1, 0)$ |
| Face `x+`, the outlet | given pressure (kind `"pressure_extrapolated"`) |
| Faces `y-`, `y+` | walls at rest |
| Cylinder | a circle of radius 0.5 |
| Initial state | $\mathbf u = (1, 0.05)$ everywhere; the small cross-flow starts the shedding |
| Reynolds number | $Re = 100$ (`--re`); viscosity $\nu = 1 / Re$ |
| `ref_length`, `ref_velocity`, density | 1, 1, 1 |
| Length of the run | 60 $D / U$ before the first frame (`--warmup`), then 60 frames (`--frames`), one every 0.5 $D / U$ (`--every`): 90 $D / U$, 72 000 time steps |

The whole case is built with `lf.Simulation`:

```{literalinclude} ../../examples/wake2d.py
:language: python
:start-at: sim = lf.Simulation(
:end-before: print(sim)
```

A callback of the runner draws the vorticity of each frame.

### Convection and salt fingers in 3D, `examples/convection3d.py`

A layer of height $H$ lies between two walls at rest and is periodic in $x$
and $y$, with a width of $2\,H$ in both. Gravity points along $-z$. The script
gives the case to `lf.Simulation` with lengths in $H$, velocities in the
free-fall speed $U = \sqrt{g \beta_T\, \Delta T\, H}$, times in $H / U$ and
each scalar in the difference between its two wall values. The equations are
those of a Boussinesq fluid with one or two scalars $c_i$,

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \nu \nabla^2 \mathbf u
     + \sum_i b_i \Bigl(c_i - \tfrac12\Bigr)\, \mathbf e_z,
  \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial c_i}{\partial t} + \mathbf u \cdot \nabla c_i
  &= \kappa_i \nabla^2 c_i .
\end{aligned}
$$

Each scalar is 0 or 1 on the walls, and $b_i$ is its buoyancy coefficient. In
these units the one of the temperature is $b_T = 1$.

**`--case rbc`: Rayleigh–Bénard convection.** One scalar, the temperature:
$T = 1$ on the bottom wall and $T = 0$ on the top wall. The inputs are

$$
Ra = \frac{g \beta_T\, \Delta T\, H^3}{\nu \kappa} = 3 \times 10^5, \qquad
Pr = \frac{\nu}{\kappa} = 0.71,
$$

so in the units above $\nu = \sqrt{Pr / Ra}$ and $\kappa = 1 / \sqrt{Ra\, Pr}$.
The time step is set so that $U$ is 0.05 cells per step.

**`--case fingers`: salt fingers.** Two scalars: the temperature and the
salinity, both 0 on the bottom wall and 1 on the top wall, so warm salty water
lies over cold fresh water. The temperature has $b_T = 1$ and makes the layer
stable; the salinity has $b_S = -1 / R_\rho$ and makes it unstable. The inputs
are

$$
Le = \frac{\kappa_T}{\kappa_S} = 4, \qquad
R_\rho = \frac{b_T}{|b_S|} = 2, \qquad
Ra = \frac{1}{\nu \kappa_T} = 10^5, \qquad
Pr = \frac{\nu}{\kappa_T} = 1,
$$

so the Rayleigh number of the salt is
$Ra_S = |b_S| / (\nu \kappa_S) = Ra\, Le / R_\rho = 2 \times 10^5$. The time step
is set so that the viscosity is 0.05 cells² per step. The density is stable as
a whole, and the fingers grow because heat diffuses 4 times faster than salt.

| | |
|---|---|
| Grid | $H = 96$ cells (`--height`): 192 × 192 × 98 cells with the two wall layers, 3.6 million; lattice D3Q19 for the flow |
| Directions $x$, $y$ | periodic |
| Bottom and top | walls at rest with the scalar values given above |
| Initial state | fluid at rest, each scalar linear between its wall values, plus noise of size $10^{-2}$ that vanishes at the walls |
| Length of the run, `rbc` | 30 000 steps before the first frame, then 60 frames, one every 400 steps: 54 000 steps |
| Length of the run, `fingers` | 40 000 steps before the first frame, then 60 frames, one every 2000 steps: 160 000 steps |
| Relaxation time | 0.522 for `rbc`, 0.65 for `fingers` (printed by the script) |

After every frame the script saves the temperature (`rbc`) or the salinity
(`fingers`) of the fluid cells as 8-bit numbers and draws it as a volume with
VTK (`examples/render3d.py`).

```{note}
Buoyant convection in 3D is marked experimental in the
[feature status](../feature-status.md): the repository has no reference value
in 3D for it. The script prints a notice that says so.
```

## Reference

None. These scripts show flows and the speed of the GPU. They compute no
Nusselt number, flux or frequency. For checked numbers of the same flows see
the [cylinder example](cylinder.md) (Strouhal number),
[Rayleigh–Bénard convection](rayleigh_benard.md) (Nusselt number in 2D) and
[salt fingers](salt_fingers.md) in 2D.

## Result

Each script prints, and saves as `meta.json`, the grid, the number of time
steps, the time the solver took and the speed in MLUPS (million cell updates
per second). These are the measured values, all in single precision on the
workstation GPU:

| Case | Lattice, grid | Time steps | Solver time | Speed | Number from |
|---|---|---|---|---|---|
| Cylinder wake, Re = 100 | D2Q9, 800 × 200 (0.2 M cells) | 72 000 | 3 s | 4314 MLUPS | lines in the animation `docs/lattiflow3d.gif` |
| Rayleigh–Bénard, Ra = 3 × 10⁵, Pr = 0.71 | D3Q19 and one scalar, 192 × 192 × 98 (3.6 M cells) | 54 000 | 3.5 min | 936 MLUPS | lines in the animation |
| The same, a later run | the same | 54 000 | 205.8 s; 329 s with the drawing | 948 MLUPS | own run |
| Salt fingers, Ra_S = 2 × 10⁵, Le = 4, density ratio 2 | D3Q19 and two scalars, 192 × 192 × 98 (3.6 M cells) | 160 000 | 13.8 min | 700 MLUPS | lines in the animation |
| The same, a later run | the same | 160 000 | 767.3 s; 910 s with the drawing | 753 MLUPS | own run |

The two later runs are of
15 December 2026. The speed counts all cells of the grid for the 3D cases and
the fluid cells for the wake.

Single precision needs a build with `-DLATTIFLOW_SINGLE_PRECISION=ON`
([installation](../getting-started/installation.md)). The default is double
precision.

## Run time

The times of the full runs are in the table above. Short runs on a CPU, of
the kind the tests use:

| Command | Hardware | Grid | Time steps | Solver time | Number from |
|---|---|---|---|---|---|
| `convection3d.py --case rbc --height 32 --warmup 2000 --frames 3 --every 200 --device cpu` | CPU threads of a workstation that ran other jobs, double precision | 64 × 64 × 34 | 2600 | 170.5 s | own run |
| `convection3d.py --case fingers --height 32 --warmup 2000 --frames 3 --every 200 --device cpu` | the same | 64 × 64 × 34 | 2600 | 227.5 s | own run |

Both logs show 1 to 2 MLUPS on a machine that was busy, so they state that
the commands run, not how fast the code is. The
[performance page](../resources/performance-details.md) and the
[GPU guide](../gpu-guide.md) hold the measured speeds.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md) with a GPU
([GPU and MPI](../getting-started/gpu-mpi.md)). The frames of the wake need
`matplotlib`; the 3D frames need the Python package `vtk`; the animation
needs Pillow and ffmpeg (`conda install -c conda-forge ffmpeg`).

```bash
python examples/wake2d.py --device gpu                     # build/media/wake2d/
python examples/convection3d.py --case rbc --device gpu    # build/media/rbc3d/
python examples/convection3d.py --case fingers --device gpu
python examples/make_3d_animation.py                       # docs/lattiflow3d.gif and .mp4
```

Add `--precision single` to the first three commands for the runs of the
table, with a build that has single precision. The fourth command overwrites
the two files of the animation in `docs/`.

A short run of each on a CPU, and the 3D frames drawn again from the saved
fields, to change colours or opacity without a new run:

```bash
python examples/wake2d.py --cells 10 --warmup 2 --frames 2
python examples/convection3d.py --case rbc --height 32 --warmup 2000 --frames 3 --every 200
python examples/render3d.py build/media/fingers3d
```

Options of `wake2d.py`:

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--re` | `100` | Reynolds number |
| `--cells` | `40` | cells across the diameter |
| `--warmup` | `60` | time before the first frame, in $D / U$ |
| `--frames` | `60` | number of frames |
| `--every` | `0.5` | time between frames, in $D / U$ |

Options of `convection3d.py`:

| Option | Default | Meaning |
|---|---|---|
| `--case` | required | `rbc` or `fingers` |
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--height` | `96` | height $H$ of the layer in cells; the width is $2\,H$ |
| `--warmup` | 30 000 or 40 000 | time steps before the first frame |
| `--frames` | `60` | number of frames |
| `--every` | 400 or 2000 | time steps between frames |

`make_3d_animation.py` has no options. `render3d.py` takes the folder of a
run.

`wake2d.py` writes `build/media/wake2d/frame_*.png` and `meta.json`.
`convection3d.py` writes `build/media/rbc3d/` or `build/media/fingers3d/`:
`field_*.npy`, `frame_*.png` and `meta.json`. The last line that
`convection3d.py --case rbc` printed in the later run of the table:

```text
{'case': 'Rayleigh-Benard convection, Ra = 3e5', 'preset': 'rbc', 'lattice': 'D3Q19', 'grid': [192, 192, 98], 'cells': 3612672, 'steps': 54000, 'precision': 'single', 'device': 'gpu', 'scalars': 1, 'solver_seconds': 205.8, 'total_seconds': 329.0, 'mlups': 948}
```

## References

The page uses no value from the literature.

## See also

- Guides: the [GPU guide](../gpu-guide.md) for what limits the speed;
  [GPU and MPI](../getting-started/gpu-mpi.md) for the build and the memory a
  grid needs; the [performance page](../resources/performance-details.md);
  [heat, salt and other scalars](../user-guide/scalars.md).
- Related: [flow past a cylinder](cylinder.md);
  [Rayleigh–Bénard convection](rayleigh_benard.md);
  [salt fingers](salt_fingers.md).
- Source: [examples/wake2d.py](../../examples/wake2d.py),
  [examples/convection3d.py](../../examples/convection3d.py),
  [examples/render3d.py](../../examples/render3d.py),
  [examples/make_3d_animation.py](../../examples/make_3d_animation.py)
