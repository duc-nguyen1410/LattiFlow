# Paint, polymer and mud in a channel

A pressure gradient pushes a fluid between two plates. Water has a parabolic profile. Paint and
polymers have a flatter one, and mud moves in the middle like a solid plug. The script compares four
viscosity laws with their exact profiles.

```{image} ../yield_stress_channel.png
:alt: Velocity profiles of four fluids between two plates, symbols on the exact lines; the Bingham fluid moves as a plug in the middle
:width: 100%
```

*Symbols: LattiFlow, lines: exact, each profile over its largest speed. The Bingham fluid (green)
and the Herschel-Bulkley fluid (pink) are almost flat between 0.4 and 0.6: there the stress is below the
yield stress.*

## Problem formulation

The steady flow between plates at rest, driven by the push $a$ (pressure gradient over density):

$$
0 = a + \frac{\partial}{\partial y}\Bigl(\nu(\dot\gamma)\,\frac{\partial u}{\partial y}\Bigr),
\qquad \dot\gamma = \Bigl\lvert \frac{\partial u}{\partial y} \Bigr\rvert , \qquad u(0) = u(1) = 0 .
$$

Height, speed and density are 1, and $a = 0.1$. The laws:

| Fluid | $\rho\nu$ | Constants |
|---|---|---|
| power law | $K \dot\gamma^{\,n-1}$ | $K = 0.02$, $n = 0.5$ |
| Cross | $\mu_\infty + (\mu_0 - \mu_\infty) / (1 + (\lambda\dot\gamma)^n)$ | $\mu_0 = 0.05$, $\mu_\infty = 0.01$, $\lambda = 1$, $n = 0.8$ |
| Bingham | $\tau_y\,(1 - e^{-m\dot\gamma}) / \dot\gamma + \mu$ | $\tau_y = 0.01$, $\mu = 0.01$, $m = 20$ |
| Herschel-Bulkley | $\tau_y\,(1 - e^{-m\dot\gamma}) / \dot\gamma + K \dot\gamma^{\,n-1}$ | $\tau_y = 0.01$, $K = 0.02$, $n = 0.7$, $m = 20$ |

The factor with $m$ replaces the solid part of a yield-stress fluid by a very viscous one
(Papanastasiou 1987). The grid has 32 cells between the plates (`--cells`), and each run lasts 3 times
$H^2 / \nu$ with the typical viscosity $\nu = 0.02$ (`--time`).

The setup, once for each law:

```{literalinclude} ../../examples/yield_stress_channel.py
:language: python
:start-at: laws = {"power law"
:end-before:     y, u = rheology.channel_flow(law
```

## Reference

The balance of friction and push, $\nu(\dot\gamma)\,\dot\gamma = a\,\lvert 1/2 - y \rvert$, gives the shear
rate at every height. `rheology.channel_flow` solves it for each law and integrates the shear rate.

## Result

| Fluid | Largest speed: LattiFlow | exact | Largest error of the profile |
|---|---|---|---|
| power law | 1.0407 | 1.0420 | 0.29 % |
| Cross | 0.4310 | 0.4316 | 0.16 % |
| Bingham | 0.8048 | 0.8050 | 0.15 % |
| Herschel-Bulkley | 0.4483 | 0.4484 | 0.25 % |

The error is in parts of the largest speed. With 64 cells (the second command below) it is 0.07 %, 0.03 %,
0.04 % and 0.18 %. LattiFlow then warns that the formula of the two yield-stress fluids passes the upper limit
of the viscosity in some cells: there it uses the limit.

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/yield_stress_channel.py
```

Twice as many cells:

```bash
python examples/yield_stress_channel.py --cells 64
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `32` | cells across the channel |
| `--time` | `3` | length of each run in H^2 / nu |

The default command prints, after its progress lines:

```text
power law: u_max = 1.0407 (exact 1.0420), largest error 2.9e-03 of u_max
Cross: u_max = 0.4310 (exact 0.4316), largest error 1.6e-03 of u_max
Bingham: u_max = 0.8048 (exact 0.8050), largest error 1.5e-03 of u_max
Herschel-Bulkley: u_max = 0.4483 (exact 0.4484), largest error 2.5e-03 of u_max
saved build/yield_stress_channel.png
```

It takes about 10 s on 8 threads of a CPU.

## References

- T. C. Papanastasiou, Flows of materials with yield, Journal of Rheology 31, 385 (1987).

## See also

- [Ready formulas](../user-guide/ready-formulas.md#paint-mud-and-polymers-rheology): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [blood in a narrowed vessel](blood_vessel.md).
- Source: [examples/yield_stress_channel.py](../../examples/yield_stress_channel.py)
