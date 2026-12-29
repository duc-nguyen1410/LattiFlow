# Langmuir turbulence

Wind and surface waves stir the upper ocean. The waves carry water along with them,
the Stokes drift, and the drift turns the wind-driven current into rolls along the
wind, Langmuir circulation. This page repeats the "Langmuir turbulence" example of
the ocean code Oceananigans, with the waves and without them, and compares the two codes.

![Vertical velocity with and without waves over four hours](../langmuir/langmuir_turbulence.gif)

*Vertical velocity over 4 hours, 2.5 m below the surface (top) and on a vertical plane
along the wind (bottom). With waves, water sinks (blue) in strong streaks; without
them the motion is weaker and has no clear streaks.*

## Problem formulation

A box of water under a flat surface, periodic in both horizontal directions, with
rotation, a wind stress and weak cooling at the surface. The equations are those of
Craik and Leibovich for $\mathbf u$, the Lagrangian mean velocity (current plus Stokes
drift $\mathbf u_s$):

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p - (f\, \mathbf e_z - \nabla \times \mathbf u_s) \times \mathbf u
     + b\, \mathbf e_z + \nabla \cdot (2 \nu_t\, \mathsf S),
     \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial b}{\partial t} + \mathbf u \cdot \nabla b &= \kappa\, \nabla^2 b ,
\qquad \mathbf u_s = U_s\, e^{2 k z}\, \mathbf e_x .
\end{aligned}
$$

| | |
|---|---|
| Domain | 128 m × 128 m × 64 m |
| Grid | 128 × 128 × 64 cells of 1 m, lattice D3Q19 |
| Wind stress over density | $3.72 \times 10^{-5}$ m²/s² along $x$, so $u_* = 0.0061$ m/s |
| Waves | 60 m long, amplitude 0.8 m, along $x$: $U_s = 0.068$ m/s at the surface |
| Rotation | $f = 10^{-4}$ s⁻¹ |
| Buoyancy | loss of $2.307 \times 10^{-8}$ m²/s³ at the surface; mixed layer of 33 m over water with $N^2 = 1.936 \times 10^{-5}$ s⁻² |
| Small eddies | Smagorinsky model with constant 0.1; Oceananigans has no model here, its ninth-order upwind scheme removes the smallest scales |
| Start | rest, with small noise close to the surface |
| Length | 4 hours; the profiles are means over the last 30 minutes |

The calls that set this up:

```{literalinclude} ../langmuir/langmuir_turbulence.py
:language: python
:start-at: options = {"smagorinsky"
:end-before: rng = np.random
```

## Reference

The reference is a run of the
[Oceananigans example](https://clima.github.io/OceananigansDocumentation/stable/literated/langmuir_turbulence)
with Oceananigans 0.117.2, on the same grid, with the profiles averaged over the last
30 minutes. The script, `docs/langmuir/langmuir_turbulence_oceananigans.jl`, and its
profiles are in the repository.

## Result

![Profiles of both codes](../langmuir/langmuir_turbulence.png)

*Mean velocity along and across the wind, variance of the vertical velocity, and mean
buoyancy. Lines: Oceananigans. Circles: LattiFlow, one of five runs. Blue: with waves.
Orange: without.*

A mean over 30 minutes of a turbulent flow differs from run to run. Five LattiFlow runs show
by how much: two random starts, single and double precision, and two time steps. There is one
run of Oceananigans, so its own scatter is not known.

| | LattiFlow, mean of five runs | LattiFlow, range | Oceananigans, one run |
|---|---|---|---|
| Largest $\langle w'w' \rangle / u_*^2$, waves | 3.23 | 3.05 to 3.57 | 3.61 |
| Its depth | | 5.5 to 9.5 m | 6.5 m |
| Largest $\langle w'w' \rangle / u_*^2$, no waves | 1.56 | 1.41 to 1.78 | 1.45 |
| Its depth | | 9.5 to 12.5 m | 5.5 m |
| Increase by the waves | 2.1 times | 1.8 to 2.3 times | 2.5 times |
| Mean velocity along the wind in the top cell, waves | 10.6 $u_*$ | 10.4 to 10.8 $u_*$ | 11.2 $u_*$ |
| The same, no waves | 7.5 $u_*$ | 7.2 to 7.8 $u_*$ | 9.8 $u_*$ |

What the comparison shows:

- **The effect of the waves is reproduced, but weaker.** They raise the largest vertical
  variance about 2.1 times, against 2.5 times in Oceananigans. With waves the largest value is
  11 % smaller in the mean of the five runs, and 1 to 16 % smaller in the single runs.
- **The momentum put in by the wind is right.** The mean velocity of the whole box follows
  the exact solution of its momentum balance to about 0.1 %.
- **With waves the profile agrees within the scatter of the runs, except near its peak.** The
  mean profile of the five runs peaks at the same depth as Oceananigans, 6.5 m, and differs
  from it by 3.6 % of the range over the whole depth; single runs differ by 4 to 7 %.
- **Without waves it does not agree in detail.** All five runs peak 4 to 7 m deeper than
  Oceananigans, and the mean profile differs by 11 % of the range. The cause is open.
- **The current in the top cell is smaller** in all runs: 5 % with waves, 24 % without.

**What moves the peak.** Runs with waves on a coarser grid, 64 × 64 × 32 cells, with one
input changed at a time:

| Run with waves | Largest $\langle w'w' \rangle / u_*^2$ | Its depth | $\langle w'w' \rangle / u_*^2$ at 20 m |
|---|---|---|---|
| 64 cells, constant 0.1 | 2.95 | 5 m | 1.65 |
| the same, another random start | 2.87 | 7 m | 1.70 |
| constant of the eddy viscosity 0.16 | 3.36 | 11 m | 2.05 |
| constant of the eddy viscosity 0.05 | unstable | | |
| viscosity $2 \times 10^{-5}$ m²/s | 2.67 | 5 m | 1.43 |
| 128 cells, constant 0.1, five runs | 3.05 to 3.57 | 5.5 to 9.5 m | 1.31 to 1.88 |
| Oceananigans, 128 cells | 3.61 | 6.5 m | 1.55 |

A stronger eddy viscosity gives a deeper peak and more motion below it, but the changes are
about as large as the scatter of the five runs on 128 cells, and each row on 64 cells is one
run. More runs are needed to separate the effect of the constant from the scatter.

## Run time

Four hours on 128 × 128 × 64 cells, every run on one NVIDIA A30. The times are those of the time loop,
without the start of the program:

| Code | Steps | With waves | Without waves |
|---|---|---|---|
| LattiFlow | 36000 of 0.4 s | 37 s | 37 s |
| LattiFlow, `--precision single` | 36000 of 0.4 s | 25 s | 23 s |
| LattiFlow, `--scheme fv` | 36000 of 0.4 s | 35 s | 33 s |
| LattiFlow, `--speed 0.2` | 14400 of 1 s | 21 s | 20 s |
| LattiFlow, `--speed 0.2 --precision single` | 14400 of 1 s | 14 s | 14 s |
| LattiFlow 0.3.2 | 36000 of 0.4 s | 78 s | 74 s |
| LattiFlow 0.3.2, `--precision single` | 36000 of 0.4 s | 46 s | 44 s |
| Oceananigans | 2155 and 2445 | 22 s | 25 s |

The rows without a version are from the development version of 0.4.0 of 25 December 2026. Each of
these runs was made twice, and the two times differ by at most 5 %. The rows of 0.3.2 are earlier
runs on the same type of GPU, one run each. Oceananigans ran twice on 29 December 2026, in turn with
LattiFlow 0.5.0, which took 37 s and 35 s. Its own clock says 34 s and 36 s, but it also counts the
initialization and the first step, 11 s in every start of the program. An earlier version of this page
gave those times without saying so.

Oceananigans runs in double precision. In double precision and with the default scheme LattiFlow takes
1.4 to 1.7 times as long; `fv`, a cheaper scheme for the buoyancy, saves 2 to 4 s of that. In single
precision, or with `--speed 0.2`, LattiFlow takes about as long as Oceananigans.

The faster runs give the same picture: the largest $\langle w'w' \rangle / u_*^2$ is 3.11 (double),
3.43 (single) and 3.55 (`fv`) with waves, 1.61, 1.59 and 1.47 without, inside the range of the
five runs above. Two other random starts (`--seed`, single precision) gave 3.06 and 3.12 with
waves, and 1.31 and 1.35 without, a little below that range (Oceananigans: 1.45).

**Why more steps.** The lattice Boltzmann method is explicit and also carries sound waves, so
the flow may cross only a small part of a cell in one step. The script lets 0.2 m/s cross
0.08 of a cell, which gives a step of 0.4 s. Oceananigans solves for the pressure, has no sound
waves, and may let the flow cross a whole cell: steps of about 6 s. One LattiFlow step is
cheaper, about 1 ms against about 10 ms, but there are 15 to 17 times as many.

**Where the time goes.** Time per step on the A30, double precision:

| Part of the step | `weno5` buoyancy | `lattice` buoyancy |
|---|---|---|
| Flow, with the `lattice` scalar or, for `weno5`, the mass through the cell faces inside | 0.77 ms | 0.71 ms |
| That mass for the cells beside the top and the bottom | 0.03 ms | |
| The `weno5` scheme itself, away from the top and the bottom | 0.10 ms | |
| The same in the three layers of cells at the top and at the bottom | 0.07 ms | |
| Densities and copies for the scheme | 0.06 ms | |
| All | 1.0 ms | 0.7 ms |

The scheme works in windows of about 9 flow steps, so its parts are small per step.

**The larger step.** With `--speed 0.2` a run takes about 40 % less time. With waves its profiles are as
close to Oceananigans as those with the default step. Without waves $\langle w'w' \rangle$ differs from
Oceananigans by 10 to 16 % of its range in four runs, against 6 to 15 % in six runs with the default
step. These are too few runs to tell whether the larger step costs accuracy, so the default stays at
0.08.

## Why the buoyancy uses `weno5`

A `lattice` scalar costs less time, but it needs a diffusivity that is not too small in lattice
units. Runs with waves on 64 × 64 × 32 cells:

| Buoyancy | Diffusivity | Result | Difference of $b$ | Difference of $\langle w'w' \rangle$ |
|---|---|---|---|---|
| `weno5` | $10^{-4}$ m²/s | stable | 0.6 % | 7.4 % |
| `lattice` | $10^{-4}$, $10^{-3}$ and $5 \times 10^{-3}$ m²/s | unstable | | |
| `lattice` | $10^{-2}$ m²/s | stable | 10.8 % | 22 % |
| `lattice` | $2 \times 10^{-2}$ m²/s | stable | 20 % | 25 % |

The same with waves on 128 × 128 × 64 cells:

| Buoyancy | Diffusivity | Result | Difference of $b$ | Difference of $\langle w'w' \rangle$ |
|---|---|---|---|---|
| `weno5` | $10^{-4}$ m²/s | stable | 0.5 % | 7.0 % |
| `lattice` | $5 \times 10^{-3}$ m²/s | stable | 8.5 % | 16 % |
| `lattice` | $10^{-2}$ m²/s | stable | 14 % | 21 % |

The differences are r.m.s. values against Oceananigans, relative to the range of the profile.
Where the `lattice` scalar is stable, its diffusivity is 50 to 200 times larger and smooths the
stratification under the mixed layer away.

**An eddy diffusivity** (`--turbulent-prandtl`, [scalar guide §2.9](../scalar-porous-guide.md#29-eddy-diffusivity-scalars-with-the-smagorinsky-model))
does not change that choice. On 64 × 64 × 32 cells, with $10^{-4}$ m²/s and a turbulent Prandtl number of 1, 0.5 or 0.33, the
`lattice` scalar still becomes unstable after 970 to 1010 s, in the lowest layer of cells. The water is almost at rest there:
$\nu_t/Pr_t$ is at most $4 \times 10^{-4}$ m²/s, and this scalar needs $10^{-2}$ m²/s.

The `weno5` scalar does not need it, and $Pr_t = 1$ changes little. The mean of $\nu_t$ is $2 \times 10^{-4}$ m²/s in the upper 4 m of
the water and $7 \times 10^{-5}$ m²/s in the mixed layer below, about as large as the diffusivity itself:

| Runs with `weno5` | Difference of $b$, without | with $Pr_t = 1$ | Difference of $\langle w'w' \rangle$, without | with $Pr_t = 1$ |
|---|---|---|---|---|
| 64 cells, waves | 0.6 % | 0.7 % | 7.4 and 7.7 % (two random starts) | 7.2 % |
| 128 cells, waves | 0.5 % | 0.5 % | 4.0 to 7.4 % (the five runs above) | 2.4 % |
| 128 cells, no waves | 0.4 to 0.5 % | 0.4 % | 6 to 16 % (the five runs above) | 6.4 % |

Each number with $Pr_t = 1$ is from one run, which is too little to call it an improvement.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md):

```bash
python docs/langmuir/langmuir_turbulence.py --device gpu --out waves.csv --slices waves.npz
python docs/langmuir/langmuir_turbulence.py --device gpu --no-waves --out nowaves.csv --slices nowaves.npz
python docs/langmuir/langmuir_compare.py waves.csv nowaves.csv langmuir_turbulence.png
python docs/langmuir/langmuir_movie.py waves.npz nowaves.npz langmuir_turbulence_w.png
```

The animation needs the fields during the run: add `--frames waves_frames.npz` to the first command
and `--frames nowaves_frames.npz` to the second, then

```bash
python docs/langmuir/langmuir_movie.py waves_frames.npz nowaves_frames.npz langmuir_turbulence.gif
```

A first look on a coarser grid is `--cells 64`.

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `128` | cells along 128 m |
| `--time` | `14400` | length of the run in seconds |
| `--average` | `1800` | length of the time mean at the end |
| `--no-waves` | off | leave out the Stokes drift |
| `--scheme` | `weno5` | scheme of the buoyancy: `weno5`, `fv` or `lattice` |
| `--diffusivity` | the viscosity | diffusivity of the buoyancy, m²/s |
| `--speed` | `0.08` | lattice velocity of 0.2 m/s; sets the time step |
| `--smagorinsky` | `0.1` | constant of the eddy viscosity |
| `--turbulent-prandtl` | none | turbulent Prandtl number: the buoyancy also diffuses with the eddy viscosity divided by it |
| `--viscosity` | `1e-4` | viscosity below the eddy viscosity, m²/s |
| `--precision` | `double` | `double` or `single`; a build from source has `single` only with `-DLATTIFLOW_SINGLE_PRECISION=ON` |
| `--seed` | `1` | random start |
| `--slices PATH` | off | save the vertical velocity at the end |
| `--frames PATH` | off | save the vertical velocity every 4 minutes, for an animation with `langmuir_movie.py` |

## References

- Oceananigans, example "Langmuir turbulence",
  <https://clima.github.io/OceananigansDocumentation/stable/literated/langmuir_turbulence>.

## See also

- Source: [langmuir_turbulence.py](../langmuir/langmuir_turbulence.py),
  [langmuir_compare.py](../langmuir/langmuir_compare.py),
  [langmuir_movie.py](../langmuir/langmuir_movie.py),
  [langmuir_turbulence_oceananigans.jl](../langmuir/langmuir_turbulence_oceananigans.jl).
