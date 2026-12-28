# Blood in a narrowed vessel

Blood is thinner where it is sheared. The script first compares the steady flow in a
straight vessel with the exact profile, for three viscosity laws. Then the heart beats: a
flow that changes in time passes a narrow place in the vessel and carries a drug that breaks down.
All inputs are in SI units.

```{image} ../blood_vessel.png
:alt: Three pictures: steady velocity profiles of three viscosity laws on their exact lines, the largest speed during one beat, and the viscosity of blood in the narrowed vessel
:width: 100%
```

*Left: steady profiles, symbols LattiFlow, lines exact. Middle: the largest speed during one
beat. Right: the viscosity at the end of the beat, low at the walls and in the narrow part.*

## Problem formulation

The viscosity $\nu$ depends on the shear rate $\dot\gamma$:

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\frac{\nabla p}{\rho} + \nabla \cdot \bigl(\nu(\dot\gamma)\,(\nabla \mathbf u + \nabla \mathbf u^T)\bigr), \\
\nabla \cdot \mathbf u &= 0 .
\end{aligned}
$$

In the second run the blood carries a drug with the concentration $c$, which breaks down at the rate $k$:

$$
\frac{\partial c}{\partial t} + \mathbf u \cdot \nabla c = D_c \nabla^2 c - k\,c .
$$

The three laws are Carreau, $\rho\nu = \mu_\infty + (\mu_0 - \mu_\infty)\,(1 + (\lambda\dot\gamma)^2)^{(n-1)/2}$,
Casson, $\rho\nu = (\sqrt{\tau_y / \dot\gamma} + \sqrt{\mu})^2$, and a constant viscosity. The constants of
blood and their sources are in [ready formulas](../user-guide/ready-formulas.md#blood-bio).

| | |
|---|---|
| Vessel | two walls at the distance $D$ = 2 mm (2D: a channel, not a tube), rigid |
| Grid | 24 cells across the vessel (`--cells`) |
| First run | straight and periodic along the flow; a pressure gradient that gives a mean speed of 0.1 m/s with constant viscosity |
| Second run | 16 mm long, narrowed from both sides by smooth hills; 0.4 of the diameter is closed (`--narrowing`) |
| Inlet of the second run | parabolic profile, mean $U\,(1 + \sin(2\pi t / T))$ with $U$ = 0.1 m/s and $T$ = 0.9 s |
| Outlet | `pressure_extrapolated` |
| Drug in the second run | $c$ = 1 at the inlet, $k$ = 2 1/s; $D_c$ is a tenth of the viscosity, far more than that of a real drug, which needs a much finer grid |

The first run, once for each law:

```{literalinclude} ../../examples/blood_vessel.py
:language: python
:start-at: laws = {"Carreau"
:end-before:     y, u = rheology.channel_flow(law
```

The second run:

```{literalinclude} ../../examples/blood_vessel.py
:language: python
:start-at: length, bump = 8 * D
:end-before: largest = []
```

## Reference

For the steady flow between two walls the exact profile follows from the balance of friction and
push at every height $y$, with the push $a$ (pressure gradient over density):

$$
\nu(\dot\gamma)\,\dot\gamma = a\,\lvert D/2 - y \rvert .
$$

`rheology.channel_flow` solves this equation for $\dot\gamma$ and integrates it. The second run has no
reference; it shows what the law does in a real shape.

## Result

| Law | Largest error of the profile, in parts of the largest speed |
|---|---|
| Carreau | 0.21 % |
| Casson | 0.20 % |
| constant viscosity | 0.18 % |

In the narrowed vessel the largest speed of the beat is 0.433 m/s, against 0.300 m/s at the inlet. The
Womersley number is 1.46: the flow follows the beat with a small delay. At the end of the beat the
concentration of the drug near the outlet is 0.422 of that at the inlet.

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/blood_vessel.py
```

A vessel that is half closed:

```bash
python examples/blood_vessel.py --narrowing 0.5
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `24` | cells across the vessel |
| `--beats` | `1` | length of the pulsating run in periods |
| `--narrowing` | `0.4` | closed part of the diameter |

The default command prints, after its progress lines:

```text
Carreau: largest error 2.1e-03 of u_max
Casson: largest error 2.0e-03 of u_max
constant: largest error 1.8e-03 of u_max
Womersley number 1.46, largest speed 0.433 m/s in the narrowed vessel (inlet: 0.300 m/s)
drug near the outlet: 0.422 of the inlet value
saved build/blood_vessel.png
```

It takes about 56 s on 8 threads of a CPU.

## See also

- [Ready formulas](../user-guide/ready-formulas.md#blood-bio): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [paint, polymer and mud](yield_stress_channel.md).
- Source: [examples/blood_vessel.py](../../examples/blood_vessel.py)
