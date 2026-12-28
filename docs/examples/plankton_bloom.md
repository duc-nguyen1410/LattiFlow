# Plankton that grows in the light

Plankton eats a nutrient where there is light, and light fades with the depth. In still water a thin
layer grows until its nutrient is used up. Slow rolls bring new nutrient into the light, and more plankton
grows.

```{image} ../plankton_bloom.png
:alt: Plankton in still water as a thin layer under the surface, and in stirred water spread by rolls through the depth
:width: 100%
```

*Plankton after 40 time units, without flow and with slow rolls. The surface is at the top.*

## Problem formulation

Nutrient $N$ and plankton $P$, with the height $y$ and the surface at $y = 1$:

$$
\begin{aligned}
\text{uptake} &= g\,\frac{N}{h + N}\,e^{-a (1 - y)}\,P , \\
\frac{\partial N}{\partial t} + \mathbf u \cdot \nabla N &= D \nabla^2 N + m P - \text{uptake} , \\
\frac{\partial P}{\partial t} + \mathbf u \cdot \nabla P &= D \nabla^2 P + \text{uptake} - m P .
\end{aligned}
$$

Dead plankton becomes nutrient again. The depth of the water is the unit of length and $1/g$ the unit of time.

| | |
|---|---|
| Domain | 2 × 1, periodic in $x$, free slip at the bottom and the surface |
| Grid | 48 cells over the depth (`--cells`) |
| Coefficients | $g = 1$, $h = 0.5$, loss $m = 0.05$, light $a = 5$, $D = 10^{-3}$, viscosity 0.01 |
| Start | $N = 1$ and $P = 0.05$ everywhere |
| Flow | none, or rolls with the speed 0.1, which a force holds against friction |
| Length of the run | 40 (`--time`) |

The rates and the setup of one run:

```{literalinclude} ../../examples/plankton_bloom.py
:language: python
:start-at: rates = ecology.plankton(
:end-before:     runner.Runner(sim
```

## Reference

What the plankton eats, the nutrient loses, so the total of both must not change. There is no value from
another code for the amount of plankton.

## Result

| Water | Mean plankton | Largest value | Change of the total N + P |
|---|---|---|---|
| still | 0.4558 | 1.0192 | 8.0 × 10⁻¹³ |
| stirred | 0.5879 | 1.0200 | 7.9 × 10⁻¹³ |

Stirred water has 1.29 times as much plankton.

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/plankton_bloom.py
```

Twice the time:

```bash
python examples/plankton_bloom.py --time 80
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `48` | cells over the depth |
| `--time` | `40` | length of each run in 1 / g |

The default command prints, after its progress lines:

```text
still: mean plankton 0.4558, largest 1.0192, change of the total 8.0e-13
stirred: mean plankton 0.5879, largest 1.0200, change of the total 7.9e-13
stirred water has 1.29 times as much plankton
saved build/plankton_bloom.png
```

It takes about 9 s on 8 threads of a CPU.

## See also

- [Ready formulas](../user-guide/ready-formulas.md#populations-and-plankton-ecology): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [a reaction in stirred water](stirred_reaction.md).
- Source: [examples/plankton_bloom.py](../../examples/plankton_bloom.py)
