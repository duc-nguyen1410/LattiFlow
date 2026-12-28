# Convection in the Earth's mantle

Rock flows, very slowly. It is hot below and cold above, so hot rock rises at one side of the square and cold
rock sinks at the other. With a constant viscosity the script repeats a published benchmark. With `--contrast` the
viscosity falls with the temperature, as in the Earth.

```{image} ../mantle_convection.png
:alt: Temperature and viscosity in a square of rock with one convection cell: a hot stream rises at one side and a cold one sinks at the other
:width: 100%
```

*Temperature and viscosity of the default run (contrast 1: constant viscosity).*

## Problem formulation

Lengths in the height $H$, times in $H^2 / \kappa$:

$$
\begin{aligned}
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  &= -\nabla p + \nabla \cdot \bigl(\nu(T)\,(\nabla \mathbf u + \nabla \mathbf u^T)\bigr) + Ra\,Pr\;T\,\mathbf e_y,
\qquad \nabla \cdot \mathbf u = 0, \\
\frac{\partial T}{\partial t} + \mathbf u \cdot \nabla T &= \nabla^2 T, \qquad
\nu(T) = Pr\; c^{-T} .
\end{aligned}
$$

| | |
|---|---|
| Domain | a square; no heat and no friction at the sides |
| Bottom, top | free slip, $T = 1$ and $T = 0$ |
| Grid | 48 × 48 cells (`--cells`) |
| Rayleigh number | $10^4$ (`--rayleigh`) |
| Prandtl number | 20 (`--prandtl`). In rock it is so large that the left side of the first equation does not matter |
| Viscosity contrast $c$ | 1 (`--contrast`): cold rock over hot rock. Up to about 10 works with these settings |
| Length of the run | 0.4 (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/mantle_convection.py
:language: python
:start-at: speed = 100.0 *
:end-before: runner.Runner(sim
```

## Reference

Case 1a of the benchmark of Blankenbach et al. (1989): constant viscosity, $Ra = 10^4$, infinite Prandtl
number.

## Result

| | LattiFlow | Benchmark | Difference |
|---|---|---|---|
| Nusselt number, volume | 4.8967 | 4.884 | 0.26 % |
| Nusselt number, lower plate | 4.9043 | 4.884 | 0.42 % |
| Nusselt number, upper plate | 4.9051 | 4.884 | 0.43 % |
| root mean square of the speed | 42.99 | 42.86 | 0.3 % |

With a contrast of 10 (the second command below) the Nusselt number is 7.10 in the volume and 7.13 at both
plates. For that case the page has no reference.

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/mantle_convection.py
```

Hot rock ten times less viscous than cold rock:

```bash
python examples/mantle_convection.py --contrast 10
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `48` | cells along each side |
| `--time` | `0.4` | length of the run in H^2 / kappa |
| `--contrast` | `1` | viscosity of cold over hot rock |
| `--rayleigh` | `10000` | Rayleigh number |
| `--prandtl` | `20` | Prandtl number |

The default command prints, after its progress lines:

```text
Nu = 4.8967 (volume average), 4.9043 (lower plate), 4.9051 (upper plate); benchmark 4.884
root mean square of the speed 42.99 kappa / H; benchmark 42.86
saved build/mantle_convection.png
```

It takes about 7 s on 8 threads of a CPU.

## References

- B. Blankenbach et al., A benchmark comparison for mantle convection codes, Geophysical Journal International 98, 23 (1989).

## See also

- [Ready formulas](../user-guide/ready-formulas.md#the-earth-s-mantle-geo): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [Rayleigh–Bénard convection](rayleigh_benard.md).
- Source: [examples/mantle_convection.py](../../examples/mantle_convection.py)
