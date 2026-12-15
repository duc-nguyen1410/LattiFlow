# Examples

The examples are scripts in the repository's [`examples/`](../../examples/)
folder. Run them from the repository root, inside the `LattiFlow` conda
environment, after the [installation](../getting-started/installation.md)
(the Python examples need the Python package). Nothing is run when this site
is built: the images below are the ones committed in `docs/`.

While it runs, each script prints a progress line about every two seconds:
the step, the speed in MLUPS (million lattice updates per second), the time
passed and the time left.

:::::{grid} 1 1 2 2
:gutter: 3

::::{grid-item-card} Flow past a cylinder
:img-top: ../cylinder.png
:img-alt: Vorticity behind a cylinder at Re = 100

Von Kármán vortex street at Re = 100, set up with `Simulation` in cylinder
diameters and inflow speed. Saves `cylinder.png` and prints the drag
coefficient and the vortex-shedding Strouhal number.

```bash
python examples/cylinder.py --device gpu
```
:::{card-footer}
Source: [examples/cylinder.py](../../examples/cylinder.py)
:::
::::

::::{grid-item-card} Rayleigh–Bénard convection and salt fingers
:img-top: ../convection.png
:img-alt: Rayleigh–Bénard convection and salt fingers

A layer heated from below at Ra = 10⁵, and warm salty water over cold fresh
water (double-diffusive convection), one script each. They save
`rayleigh_benard.png` and `salt_fingers.png`.

```bash
python examples/rayleigh_benard.py --device gpu
python examples/salt_fingers.py --device gpu
```
:::{card-footer}
Source: [examples/rayleigh_benard.py](../../examples/rayleigh_benard.py),
[examples/salt_fingers.py](../../examples/salt_fingers.py)
:::
::::

::::{grid-item-card} Lee waves behind a cylinder
:img-top: ../lee_waves.png
:img-alt: Lee waves behind a cylinder in a stratified stream

A linearly stratified stream past a cylinder in perturbation form: a scalar
source term for the background gradient, and sponge layers that absorb the
waves. Saves `lee_waves.png`.

```bash
python examples/lee_waves.py --device cpu
```
:::{card-footer}
Source: [examples/lee_waves.py](../../examples/lee_waves.py)
:::
::::

::::{grid-item-card} Cylinder on a refined grid
:img-top: ../cylinder_refined.png
:img-alt: Vorticity on a refined grid

The cylinder at Re = 100 with static block-structured refinement, compared
with a uniform fine grid. Saves `cylinder_refined.png`.

```bash
python examples/cylinder_refined.py --device gpu
```
:::{card-footer}
Source: [examples/cylinder_refined.py](../../examples/cylinder_refined.py)
:::
::::

::::{grid-item-card} Vortex-induced vibration
:img-top: ../viv/viv.png
:img-alt: Amplitude and frequency of a spring-mounted cylinder against reduced velocity

A spring-mounted cylinder (immersed boundary method), one run per reduced
velocity, a few minutes each on the GPU. The figure is drawn from the sweep
data in [docs/viv](../viv/README.md).

```bash
python examples/viv_cylinder.py --ustar 5 --mstar 10    # prints A/D and f/f_n
```
:::{card-footer}
Source: [examples/viv_cylinder.py](../../examples/viv_cylinder.py)
:::
::::

::::{grid-item-card} Unstable steady wake and its eigenmode
:img-top: ../ecs_cylinder_mode.png
:img-alt: Steady wake at Re = 100 found by Newton and its leading eigenmode

The steady wake of a cylinder at Re = 100 by Newton–Krylov and its leading
eigenvalues by Arnoldi (about 7 min on a GPU with CuPy); the second script
draws the figure from the run's output.

```bash
python examples/ecs_cylinder.py --diameter 20 --modes 10
python examples/ecs_cylinder_mode.py --D 20
```
:::{card-footer}
Source: [examples/ecs_cylinder.py](../../examples/ecs_cylinder.py),
[examples/ecs_cylinder_mode.py](../../examples/ecs_cylinder_mode.py)
:::
::::

::::{grid-item-card} Wake in 2D, convection and salt fingers in 3D
:img-top: ../lattiflow3d.gif
:img-alt: Cylinder wake in 2D, Rayleigh–Bénard convection and salt fingers in 3D

The animation of the front page. After `bash scripts/build.sh release`; the
3D panels are rendered with VTK, the animation needs ffmpeg
(`conda install -c conda-forge ffmpeg`).

```bash
export PYTHONPATH=$PWD/build/release/python
python examples/wake2d.py                     # build/media/wake2d/
python examples/convection3d.py --case rbc    # build/media/rbc3d/ (fields saved as .npy)
python examples/convection3d.py --case fingers
python examples/make_3d_animation.py          # docs/lattiflow3d.gif and .mp4
```
:::{card-footer}
Source: [examples/wake2d.py](../../examples/wake2d.py),
[examples/convection3d.py](../../examples/convection3d.py),
[examples/make_3d_animation.py](../../examples/make_3d_animation.py)
:::
::::

:::::

## Showcase runs

The three cases of the animation on the front page
([MP4 version](../lattiflow3d.mp4)). Top: vorticity behind a cylinder. Bottom: the temperature (left) and salinity
(right) fields drawn as volumes, with values near the mean transparent. All
three ran in single precision on one RTX 2000 Ada:

| Case | Lattice, grid | Time steps | Solver time | Speed |
|---|---|---|---|---|
| Cylinder wake, Re = 150 | D2Q9, 2048 × 512 (1.0 M cells) | 74 000 | 30 s | 2 630 MLUPS |
| Rayleigh–Bénard, Ra = 3 × 10⁵, Pr = 0.71 | D3Q19 + D3Q7, 192 × 192 × 98 (3.6 M cells) | 54 000 | 3.5 min | 936 MLUPS |
| Salt fingers, Ra_S = 2 × 10⁵, Le = 4, density ratio 2 | D3Q19 + 2 × D3Q7, 192 × 192 × 98 (3.6 M cells) | 160 000 | 13.8 min | 700 MLUPS |

`python examples/render3d.py build/media/fingers3d` redraws the 3D frames from
the saved fields (to change colours or opacity) without rerunning.

## More examples

These have no image in `docs/` yet.

| Example | What it does | Run |
|---|---|---|
| [ecs_onset.py](../../examples/ecs_onset.py) | onset of Rayleigh–Bénard convection by Newton and Arnoldi, in a few seconds | `python examples/ecs_onset.py` |
| [ecs_rbc_validation.py](../../examples/ecs_rbc_validation.py) | Rayleigh–Bénard onset (growth rates at several Ra, Ra_c) and the convection roll at Ra 2500 by Newton | `python examples/ecs_rbc_validation.py --H 16` |
| [ecs_rbc_mode.py](../../examples/ecs_rbc_mode.py) | plots the unstable onset mode | `python examples/ecs_rbc_mode.py --H 16 --ra 1900` |
| [ecs_cylinder_orbit.py](../../examples/ecs_cylinder_orbit.py) | vortex-shedding periodic orbit (Newton with period search) and its Floquet multipliers | `python examples/ecs_cylinder_orbit.py --diameter 8 --re 60` |
| [adjoint_bend.py](../../examples/adjoint_bend.py) | adjoint sensitivities and a small topology optimization of a 90-degree bend | `python examples/adjoint_bend.py` |
| [cylinder_refined_ibm.py](../../examples/cylinder_refined_ibm.py) | cylinder at Re = 100 as an immersed body on a refined grid | `python examples/cylinder_refined_ibm.py` |
| [rayleigh_taylor.py](../../examples/rayleigh_taylor.py) | Rayleigh–Taylor instability with the phase-field model | `python examples/rayleigh_taylor.py` |
| [statistics.py](../../examples/statistics.py) | post-processing tour: decaying 2D turbulence in a periodic box | `python examples/statistics.py` |
| [run.cpp](../../examples/run.cpp) | `lattiflow_run`: periodic shear wave, prints the speed in MLUPS | `./build/release/lattiflow_run --lattice D2Q9 --device gpu --size 2048 --steps 2000` |
| [cavity.cpp](../../examples/cavity.cpp) | `lattiflow_cavity`: lid-driven cavity against Ghia, Ghia & Shin (1982) | `./build/release/lattiflow_cavity --re 100 --n 128 --device gpu` |
