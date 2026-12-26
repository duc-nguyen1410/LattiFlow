# Unbounded salt fingers at τ = 0.01

Salt fingers in uniform gradients of temperature and salinity, in a box that is
periodic in both directions, at the diffusivity ratio of heat and salt in water.
The run starts from an exact solution of the equations, a relative periodic orbit
computed by the spectral code DECS, and is compared with it over one period.

![Salinity perturbation on the orbit](../salt_fingers_unbounded.gif)

*The salinity perturbation $S'$ over one and a half periods, from the second
command under [Run it](#run-it). After one period the pattern is the same again,
moved by half the width of the box. The still picture of the script is
[salt_fingers_unbounded.png](../salt_fingers_unbounded.png).*

## Problem formulation

Temperature and salinity rise with height, warm and salty on top:
$T = \Gamma_T\, y + T'$ and $S = \Gamma_S\, y + S'$. There is no wall; $H$ is the
height of the box. The inputs are

$$
Ra = \frac{g \beta_T\, \Gamma_T\, H^4}{\nu \kappa_T}, \qquad
Pr = \frac{\nu}{\kappa_T}, \qquad
\tau = \frac{\kappa_S}{\kappa_T}, \qquad
R = \frac{\beta_T\, \Gamma_T}{\beta_S\, \Gamma_S}.
$$

With lengths in $H$, velocities in $\kappa_T / H$, times in $H^2 / \kappa_T$, $T'$ in
$\Gamma_T H$ and $S'$ in $\Gamma_S H$ the equations of the perturbations are

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + Pr\, \nabla^2 \mathbf u
     + Pr\, Ra \Bigl(T' - \frac{S'}{R}\Bigr)\, \mathbf e_y,
     \qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T'}{\partial t} + \mathbf u \cdot \nabla T' &= \nabla^2 T' - v, \\
\frac{\partial S'}{\partial t} + \mathbf u \cdot \nabla S' &= \tau\, \nabla^2 S' - v .
\end{aligned}
$$

| | |
|---|---|
| Domain | $0 \le x \le 0.8$, $0 \le y \le 1$, periodic in both directions |
| Grid | 128 × 160 cells (`--cells` 128 across the box), lattice D2Q9 |
| Rayleigh number | $Ra = 10^5$ |
| Prandtl number | $Pr = 7$ |
| Diffusivity ratio | $\tau = 0.01$ |
| Density ratio | $R = 40$ (fingers grow for $1 < R < 1 / \tau = 100$) |
| Salt | `scheme="weno5"`, finite volumes (`--scheme`) |
| Force term | `forcing="first_order"` (`--forcing`), for the reason see [below](#the-force-term) |
| Backgrounds | `background_gradient=(0, 1)` for both scalars, which gives the terms $-v$ |
| Initial state | the orbit of DECS, moved to the cell centres by Fourier interpolation |
| Length of the run | 0.15 $H^2 / \kappa_T$ (`--time`), two periods |

The calls that set this up:

```{literalinclude} ../../examples/salt_fingers_unbounded.py
:language: python
:start-at: speed = 16.0
:end-before: print(sim)
```

The averages over the box

$$
Nu = 1 - \langle v\, T' \rangle, \qquad Sh = 1 - \frac{\langle v\, S' \rangle}{\tau}
$$

are the fluxes of heat and salt over the fluxes by diffusion alone.

## Reference

[DECS](https://github.com/duc-nguyen1410/decs) computes exact solutions with a
Newton-Krylov method on the spectral solver Dedalus. Its folder `examples` holds four
solutions at these parameters. This example uses `Lx0.8_RPO2`, computed with
128 × 128 Fourier modes: a relative periodic orbit, a flow that is the same again after
one period, but moved, here by half the width of the box. DECS finds only decaying
disturbances of it, so a simulation that starts there should stay there. The other three
are a steady state (`Lx0.6_WF`), a travelling wave (`Lx0.6_TM1`) and a periodic orbit
(`Lx0.8_PO3`); DECS finds growing disturbances of each, so a simulation leaves them after
some time, and the script does not run them. A Newton solver can hold them:
[below](#the-four-solutions-with-lattiflow-ecs) all four are computed with `lattiflow.ecs`.

The state and the averages of $Nu$ and $Sh$ over the period, from the time history of
DECS, are stored in `docs/examples/reference/salt_fingers_rpo2.npz`.

## Result

The default run, two periods, on 128 × 160 cells:

| | LattiFlow | DECS | Difference |
|---|---|---|---|
| Period, $H^2 / \kappa_T$ | 0.07378 | 0.07380 | −0.03 % |
| Mean $Nu$ | 1.2861 | 1.2864 | −0.02 % |
| Mean $Sh$ | 2303 | 2304 | −0.06 % |

After one period and the shift by half the box, $S'$ differs from the start by 0.6 %
(root mean square).

With `--scheme fv` the same command gives a period of 0.07390 (+0.13 %), a mean $Nu$ of 1.2841
(−0.2 %) and a mean $Sh$ of 2285 (−0.8 %).

**Longer runs drift.** Two periods show that the start is close to an orbit of the
simulation; they do not show where the simulation settles. The mean $Sh$ of each period,
with `--time 0.6` (256 cells: `--time 0.3`), against 2304 of DECS:

| Cells across | Period 1 | Period 2 | Period 4 | Period 8 |
|---|---|---|---|---|
| 64 | 2304 | 2298 | 2284 | 2244 |
| 128 | 2304 | 2303 | 2298 | 2286 |
| 256 | 2304 | 2304 | 2303 | not run |

In the fourth period the difference from DECS is 0.9 %, 0.2 % and 0.06 %: three to four times
smaller with every doubling of the cells. The time step is four times smaller too, so both
errors are in these numbers. The drift goes on until the disturbance has decayed; the
slowest one that DECS finds decays by a factor $e$ in 0.76 $H^2 / \kappa_T$, about ten
periods.

**Where it settles, and why `weno5`.** The run was continued to 3 $H^2 / \kappa_T$,
40 periods, with three ways to carry the salt and two time steps (a viscosity of 1/2 in
lattice units, as in the script, and 1/6, a three times smaller step). The means are over
the last 0.5 $H^2 / \kappa_T$; DECS has $Nu = 1.2864$ and $Sh = 2304$:

| Salt | Cells across | Time step | Mean $Nu$ | Mean $Sh$ | Difference of $Sh$ |
|---|---|---|---|---|---|
| `weno5` | 64 | as in the script | 1.2706 | 2172 | −5.7 % |
| `weno5` | 64 | 1/3 of it | 1.2724 | 2190 | −5.0 % |
| `weno5` | 128 | as in the script | 1.2821 | 2268 | −1.5 % |
| `weno5` | 128 | 1/3 of it | 1.2827 | 2273 | −1.3 % |
| `fv` | 64 | as in the script | 1.2090 | 1639 | −29 % |
| `fv` | 64 | 1/3 of it | 1.2100 | 1649 | −28 % |
| `fv` | 128 | as in the script | 1.2708 | 2168 | −5.9 % |
| `fv` | 128 | 1/3 of it | 1.2712 | 2172 | −5.7 % |
| `lattice` | 64 | as in the script | 1.4029 | 3297 | +43 % |
| `lattice` | 64 | 1/3 of it | 1.4086 | 3337 | +45 % |
| `lattice` | 128 | as in the script | 1.3156 | 2548 | +11 % |

`weno5` comes within 1.5 % of the salt flux of DECS on 128 cells, and what is left belongs to the grid: a smaller
time step changes little. `fv` stays further away in every case: its limiter flattens the thin maxima and minima of the
salinity (largest $\lvert S' \rvert$ with 64 cells: 4.2, against 5.0 with `weno5`), and the flux of salt falls with them. With
the `lattice` scheme the flux is too large, by 43 % on 64 cells, and a smaller time step does not help, because the
diffusivity of the salt in lattice units, 0.0007 and 0.0002, is too small for that scheme on this grid. In the
first two periods the `lattice` scheme looks as good as `weno5`; only the long run shows the
difference.

(the-force-term)=
**The force term.** The script sets `forcing="first_order"`. With the usual force term, `--forcing guo` (the default of
`Simulation`), the runs with `weno5` settle further from DECS:

| Cells across | Force term | Mean $Nu$ | Mean $Sh$ | Period |
|---|---|---|---|---|
| 64 | `guo` | 1.2268 | 1819 (−21 %) | +13 % |
| 64 | `first_order` | 1.2706 | 2172 (−5.7 %) | +3.3 % |
| 128 | `guo` | 1.2694 | 2164 (−6.1 %) | +3.3 % |
| 128 | `first_order` | 1.2821 | 2268 (−1.5 %) | +0.9 % |

In a flow that changes slowly under a force that differs from place to place, the usual term leaves a small false
stress, which grows with the square of the time step
([methods, section 5.1](../methods.md#51-steady-flow-and-the-time-step-forcingfirst_order)). It is 0.1 to 0.5 % of the friction
here, but the flow returns to its cycle so slowly that the error adds up. With a third of the time step `guo` gives
2147 (−6.8 %) and 2261 (−1.9 %), about what `first_order` gives with the large one.

(the-four-solutions-with-lattiflow-ecs)=
## The four solutions with `lattiflow.ecs`

The Newton-Krylov solver of [lattiflow.ecs](../ecs-guide.md) was started from each of the
four DECS solutions, on 80 and on 160 cells per $H$, with `weno5` for the salt, the
force term `guo` and the viscosity 1/2 in lattice units. The time step is then four times smaller on the finer grid.

![The four solutions of DECS and LattiFlow](../salt_fingers_solutions.png)

*Top: $S'$ of DECS. Middle: $S'$ of LattiFlow on 160 cells per $H$. Bottom: the leading
growth rates and frequencies of small disturbances, in $\kappa_T / H^2$.*

| Solution | Quantity | DECS | 80 cells | 160 cells | Extrapolated |
|---|---|---|---|---|---|
| WF, steady | $Nu$ | 1.04989 | 1.04618 (−0.35 %) | 1.04891 (−0.09 %) | 1.04982 (−0.01 %) |
| | $Sh$ | 330.37 | 306.55 (−7.2 %) | 324.10 (−1.9 %) | 329.95 (−0.13 %) |
| TM1, travelling wave | speed along $y$ | −1.2232 | −1.2865 (+5.2 %) | −1.2386 (+1.3 %) | −1.2226 (−0.05 %) |
| | $Sh$ | 27.247 | 28.740 (+5.5 %) | 27.605 (+1.3 %) | 27.226 (−0.08 %) |
| PO3, periodic orbit | period | 0.215225 | 0.217428 (+1.0 %) | 0.215777 (+0.26 %) | 0.215227 (below 0.01 %) |
| RPO2, relative periodic orbit | period | 0.073803 | 0.083528 (+13 %) | 0.076254 (+3.3 %) | 0.073829 (+0.04 %) |
| | mean $Nu$ | 1.2864 | 1.2270 (−4.6 %) | 1.2692 (−1.3 %) | 1.2833 (−0.24 %) |
| | mean $Sh$ | 2304 | 1821 (−21 %) | 2165 (−6.0 %) | 2279 (−1.1 %) |

The percentages are differences from DECS. "Extrapolated" uses both grids and assumes an
error that falls four times when the cells are halved; the errors in the table fall 3.5 to
4.2 times. For PO3 only the period is compared, because DECS stores $Nu$ and $Sh$ at one
instant of the orbit and not their means. The means of RPO2 are those that the long
simulations with `--forcing guo` settle to: 1819 and 2164 for $Sh$.

The leading growth rates, on 160 cells:

| Solution | DECS | LattiFlow |
|---|---|---|
| WF | 5.387, 0.817 ± 9.87i, −0.323 ± 15.42i, −0.646 ± 4.82i | 5.362, 0.820 ± 9.79i, −0.283 ± 15.57i, −0.643 ± 5.07i |
| TM1 | 1.518 ± 13.73i, 1.404, 1.294, −0.364 ± 3.84i | 1.531 ± 13.94i, 1.403, 1.299, −0.338 ± 3.47i |
| PO3 | 0.840, 0.827, 0.103, −0.127 ± 2.38i | 0.838, 0.825, 0.105, −0.111 ± 2.38i |
| RPO2 | −1.308 ± 5.69i, −1.486 ± 5.87i, −1.649, −1.942 ± 0.85i | −1.522 ± 5.88i, −1.617 ± 6.07i, −1.686, −1.982 ± 0.86i |

Both codes find WF, TM1 and PO3 unstable and RPO2 stable, with the same number of growing
disturbances. The disturbances of WF and TM1 were followed over 0.2 $H^2 / \kappa_T$ in both
codes, so their frequencies are known only up to a multiple of $2\pi / 0.2 = 31.4$. Over half
that time, on 80 cells, the pair written as ±5.07i for WF has the frequency 25.6, and the
pair ±3.47i of TM1 has 29.1.

The residual, relative to the size of the solution, is below $10^{-8}$ on 160 cells except for
PO3, where it stops at $1.7 \cdot 10^{-8}$. On 80 cells it is $6 \cdot 10^{-7}$ for PO3 and
$6 \cdot 10^{-8}$ for RPO2; more iterations bring both below $10^{-8}$ and change no digit of the
table. Each solution took between half an hour and two and a half hours on
an NVIDIA RTX 2000 Ada that ran two to three of them at a time.

The script is [salt_finger_solutions.py](../ecs/salt_finger_solutions.py). RPO2 starts from the
orbit stored in the repository; the other three need `--start` with the file of the solution:

```bash
python docs/ecs/salt_finger_solutions.py --device gpu
python docs/ecs/salt_finger_solutions.py WF --start wf.npz --stability 60 --device gpu
```

`--scheme fv` takes another finite-volume scheme for the salt and `--forcing first_order` another force
term; the [ECS guide, section 2.7](../ecs-guide.md#27-the-scheme-of-a-finite-volume-scalar) compares them.

## Run time

| Code | Hardware | Grid | Time simulated | Wall time |
|---|---|---|---|---|
| LattiFlow, default command | NVIDIA RTX 2000 Ada | 128 × 160 | 0.15 $H^2 / \kappa_T$, 53760 steps | 5 s |
| the same with `--device cpu` | 8 cores of an AMD EPYC 7H12 | 128 × 160 | the same | 52 s |

No run time of DECS for this simulation is stored, so there is no comparison.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs `matplotlib`, the
animation Pillow.

```bash
python examples/salt_fingers_unbounded.py --device gpu
python examples/salt_fingers_unbounded.py --device gpu --gif salt_fingers_unbounded.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `128` | cells across the box, a multiple of 8 |
| `--time` | `0.15` | length of the run in $H^2 / \kappa_T$ |
| `--scheme` | `weno5` | how the salt is carried: `weno5`, `fv` or `lattice` |
| `--forcing` | `first_order` | force term of the flow: `first_order` or `guo` |
| `--start PATH` | the stored orbit | `.npz` file with `u`, `v`, `T`, `S` on a periodic grid and the reference values `period`, `Nu`, `Sh` |
| `--csv PATH` | off | also save $t$, $Nu$, $Sh$ |
| `--gif PATH` | off | also save an animation of $S'$ |

The last lines of the default command:

```text
53760 steps: 220 MLUPS in the solver, 5.2 s total
period 0.07378 (DECS 0.07380), distance to the start 0.006; mean Nu = 1.2861 (DECS 1.2864), mean Sh = 2303 (DECS 2304)
saved salt_fingers_unbounded.png
```

## References

- DECS, <https://github.com/duc-nguyen1410/decs>, folder `examples/Lx0.8_RPO2`.

## See also

- [Salt fingers in uniform gradients](salt_fingers_gradient.md): the same equations at a
  Lewis number of 4, started from noise and compared with linear theory;
  [finite-volume scalars](../algorithms/weno_scalar.md), the method of `weno5`.
- API: {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:class}`lattiflow.runner.Runner`.
- Source: [examples/salt_fingers_unbounded.py](../../examples/salt_fingers_unbounded.py)
