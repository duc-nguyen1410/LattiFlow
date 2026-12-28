# Spots that divide: Gray-Scott patterns

Two chemicals in a fluid at rest. U is fed into the box, V eats it. From a small square grow spots, and each
spot that becomes too large divides into two. Pearson (1993) made this system known.

```{image} ../gray_scott.png
:alt: Bright spots of the chemical V on a dark ground after 3000 time units
:width: 60%
```

*The chemical V after 3000 time units.*

## Problem formulation

$$
\begin{aligned}
\frac{\partial U}{\partial t} &= D_u \nabla^2 U - U V^2 + F\,(1 - U), \\
\frac{\partial V}{\partial t} &= D_v \nabla^2 V + U V^2 - (F + k)\,V .
\end{aligned}
$$

| | |
|---|---|
| Domain | a box of side 0.75, periodic (`--size`). Pearson takes 2.5 |
| Grid | 144 × 144 cells (`--cells`), cells of 0.0052. Pearson takes 256 cells for 2.5 |
| Diffusivities | $D_u = 2 \times 10^{-5}$, $D_v = 10^{-5}$ |
| Rates | $F = 0.02$ (`--feed`), $k = 0.059$ (`--kill`) |
| Start | $U = 1$, $V = 0$; in a square in the middle $U = 1/2$, $V = 1/4$; 1 % noise |
| Length of the run | 3000 (`--time`) |

The edge of a spot is only 0.01 wide. With fewer than two cells across it the spots grow at a wrong rate or
die.

The calls that set this up; the time step is chosen for an accurate diffusion:

```{literalinclude} ../../examples/gray_scott.py
:language: python
:start-at: dt = 0.1 * h**2 / Du
:end-before: if args.check:
```

## Reference

With `--check` the script also solves the first 200 time units with simple finite differences on the same
grid and compares the two fields.

## Result

| | |
|---|---|
| Largest difference to finite differences at $t = 200$ | 0.032, where the largest V is 0.380 |
| Part of the box that the pattern covers at $t = 3000$ | 23.5 % |
| Largest V at $t = 3000$ | 0.287 |

The numbers are from the run on a CPU that is printed below.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/gray_scott.py
```

With the comparison and an animation:

```bash
python examples/gray_scott.py --check --gif build/gray_scott.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `144` | cells along each side |
| `--size` | `0.75` | side of the box |
| `--time` | `3000` | length of the run |
| `--feed` | `0.02` | feed rate $F$ |
| `--kill` | `0.059` | removal rate $k$ |
| `--check` | off | compare with finite differences at t = 200 |
| `--gif PATH` | off | also save an animation of V |

`python examples/gray_scott.py --check` prints, after its progress lines:

```text
t = 200: largest difference to finite differences 0.0323 (largest V 0.380)
t = 3000: the pattern covers 23.5 % of the box, largest V 0.287
saved build/gray_scott.png
```

It takes about 22 s on 8 threads of a CPU.

## References

- J. E. Pearson, Complex patterns in a simple system, Science 261, 189 (1993).

## See also

- [Ready formulas](../user-guide/ready-formulas.md#patterns-and-fronts-patterns): the functions that this example uses, and
  [write your own terms](../user-guide/own-terms.md).
- Related: [a reaction in stirred water](stirred_reaction.md).
- Source: [examples/gray_scott.py](../../examples/gray_scott.py)
