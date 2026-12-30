# A reaction in stirred water

Two chemicals react where they meet: a + b → product. In water at rest they meet only by
diffusion. Vortices stretch and fold the border between them, and much more product forms.

```{image} ../stirred_reaction.png
:alt: Three pictures: the chemical a folded by vortices, the product along the folded border, and the thin straight layers of product without stirring
:width: 100%
```

*The chemical a and the product after 3 time units with vortices, and the product without them.*

## Problem formulation

$$
\begin{aligned}
\frac{\partial a}{\partial t} + \mathbf u \cdot \nabla a &= D \nabla^2 a - k\,a\,b, \\
\frac{\partial b}{\partial t} + \mathbf u \cdot \nabla b &= D \nabla^2 b - k\,a\,b, \\
\frac{\partial c}{\partial t} + \mathbf u \cdot \nabla c &= D \nabla^2 c + k\,a\,b .
\end{aligned}
$$

| | |
|---|---|
| Domain | a box of side 1, periodic in both directions |
| Grid | 128 × 128 cells (`--cells`) |
| Start | a = 1 in the strip 0.25 < x < 0.75, b = 1 in the rest, no product |
| Flow | at rest, or four vortices $\mathbf u = (\sin 2\pi x \cos 2\pi y,\ -\cos 2\pi x \sin 2\pi y)$ that decay by friction |
| Coefficients | $D$ = 1/1000, viscosity 1/1000, rate constant $k$ = 20 (`--rate`) |
| Length of the run | 3 (`--time`) |

The setup of one run; `chemistry.combine` gives the rate of each scalar:

```{literalinclude} ../../examples/stirred_reaction.py
:language: python
:start-at:     sim = lf.Simulation(
:end-before:     start = sim.scalar("a")
:dedent:
```

## Reference

Every a that disappears becomes one product, so the total of a and product must not change. That is
exact for the equations, and the scheme keeps it to round-off, because both rates are the same number in every
cell ([how](../algorithms/scalar.md#reactions-reactions-real-detail-formula-formula-hpp)).

## Result

| Run | Product (mean over the box) | Change of a + product |
|---|---|---|
| at rest | 0.12139 | 8.0 × 10⁻¹³ |
| with vortices | 0.39847 | 8.0 × 10⁻¹³ |

Stirring makes 3.28 times as much product.

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/stirred_reaction.py
```

A faster reaction:

```bash
python examples/stirred_reaction.py --rate 100
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `128` | cells along each side of the box |
| `--time` | `3` | length of each run in L / U |
| `--rate` | `20` | rate constant k |

The default command prints, after its progress lines:

```text
at rest: product 0.12139, change of a + product 8.0e-13
stirred: product 0.39847, change of a + product 8.0e-13
stirring makes 3.28 times as much product
saved build/stirred_reaction.png
```

It takes about 13 s on 8 threads of a CPU.

## See also

- [Ready formulas](../user-guide/ready-formulas.md#chemistry-chemistry): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [plankton that grows in the light](plankton_bloom.md).
- Source: [examples/stirred_reaction.py](../../examples/stirred_reaction.py)
