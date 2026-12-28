# Waves in heart tissue

The heart beats because an electric wave runs through its muscle. Behind the wave the tissue needs a rest
before it can be excited again. So a wave that is cut rolls up into a spiral, as in some disorders of the
rhythm of the heart. The script computes such a spiral with a simple model of the tissue. Nothing flows here:
LattiFlow solves only the equations of the two quantities.

```{image} ../heart_waves.gif
:alt: A spiral wave of excitation that turns in a square of heart tissue
:width: 100%
```

*The excitation $E$ from the start to $t = 12$. Bright tissue is excited, dark tissue is at rest.*

## Problem formulation

The model of Barkley (1991), without units. $E$ is the excitation and $R$ the recovery that follows it:

$$
\frac{\partial E}{\partial t} = \nabla^2 E + \frac{1}{\varepsilon}\, E\,(1 - E)\left(E - \frac{R + b}{a}\right), \qquad
\frac{\partial R}{\partial t} = E - R .
$$

| | |
|---|---|
| Domain | a square of tissue with the side 20 (`--size`); nothing passes through the sides |
| Grid | 160 cells along each side (`--cells`): 8 cells per unit of length. The front is only about 0.4 wide, so keep at least this number |
| Constants | $a$ = 0.75, $b$ = 0.06, $\varepsilon$ = 0.02 |
| Spreading of $R$ | none in the model; the script uses a very small diffusivity, 10⁻³ |
| Start | a cut wave: the upper half is excited, the right half still recovers ($R = a/2$) |
| Length of the run | $t$ = 12 (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/heart_waves.py
:language: python
:start-at: def tissue(nx, ny
:end-at: return sim
```

## Reference

Without recovery ($R = 0$) a flat front keeps its shape and moves with a speed that is known exactly:

$$
\text{speed} = \frac{1 - 2 b / a}{\sqrt{2 \varepsilon}} = 4.200 .
$$

The script checks this first. There is no reference for the spiral.

## Result

| | LattiFlow | Exact |
|---|---|---|
| Speed of a flat front | 4.238 | 4.200 |
| Tissue that is excited at $t$ = 12 | 19.4 % | |

The front is 0.9 % too fast on this grid.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/heart_waves.py
```

With the animation at the top of this page:

```bash
python examples/heart_waves.py --gif heart_waves.gif
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `160` | cells along each side |
| `--size` | `20` | side of the tissue |
| `--time` | `12` | length of the run |
| `--gif PATH` | off | also save an animation of $E$ |

The default command prints, after its progress lines:

```text
flat front: speed 4.238 (exact 4.200)
t = 12: 19.4 % of the tissue is excited
saved build/heart_waves.png
```

It takes about 12 s on 16 threads of a CPU.

## References

- D. Barkley, A model for fast computer simulation of waves in excitable media, *Physica D* **49**, 61-70
  (1991), [doi:10.1016/0167-2789(91)90194-E](https://doi.org/10.1016/0167-2789%2891%2990194-E)

## See also

- [Write your own terms](../user-guide/own-terms.md): reactions as Python functions.
- Related: [Gray-Scott patterns](gray_scott.md), two chemicals that react and spread.
- Source: [examples/heart_waves.py](../../examples/heart_waves.py)
