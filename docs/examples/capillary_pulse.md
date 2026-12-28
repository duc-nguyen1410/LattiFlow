# A pulse of a drug in a capillary

A drug is injected into the flow between two plates that are 0.1 mm apart. The flow is fastest in the middle
and stretches the pulse; diffusion across the gap evens this out. Together the pulse spreads along the channel
as if its diffusivity were larger. This is how the diffusivity of a drug is measured, and why pulses get wide in
devices for chemical analysis.

```{image} ../capillary_pulse.png
:alt: Above: the pulse of the drug, bent by the flow. Below: its width in time next to the theory of Taylor and Aris
:width: 100%
```

*Above: the drug after 20 s, bent by the flow. Below: the width of the pulse in time; the circles are the run, the
line is the theory.*

## Problem formulation

The drug $c$ moves with the flow and diffuses:

$$
\frac{\partial c}{\partial t} + u(y)\, \frac{\partial c}{\partial x} = D\, \nabla^2 c .
$$

| | |
|---|---|
| Domain | channel with the gap $h$ = 0.1 mm, periodic along the flow, 3.2 mm long |
| Grid | 24 cells over the gap (`--cells`) |
| Flow | parabola with the mean speed 0.1 mm/s, driven by a body force |
| Diffusivity | $D$ = 5·10⁻¹⁰ m²/s, a small molecule in water |
| Péclet number | mean speed × gap / $D$ = 20 (`--peclet`) |
| Viscosity | equal to $D$. A steady channel flow does not depend on it, and that of water would need a very small time step |
| Start | a pulse with the shape of a bell curve, 0.2 mm wide (standard deviation) |
| Length of the run | $h^2 / D$ = 20 s (`--time`) |

The calls that set this up:

```{literalinclude} ../../examples/capillary_pulse.py
:language: python
:start-at: sim = lf.Simulation((length, gap)
:end-before: x, y = sim.coordinates()
```

## Reference

Taylor (1953) and Aris (1956) computed how fast such a pulse spreads in a tube. The same theory gives for
two plates

$$
D_{\text{eff}} = D \left(1 + \frac{Pe^2}{210}\right) .
$$

## Result

| | LattiFlow | Theory | Difference |
|---|---|---|---|
| $D_{\text{eff}} / D$ at $Pe$ = 20 | 2.8689 | 2.9048 | −1.2 % |

The script takes the value from the growth of the width in the last 60 % of the run. The theory does not hold
at the start, while the drug still mixes across the gap.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`.

```bash
python examples/capillary_pulse.py
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--cells` | `24` | cells over the gap |
| `--peclet` | `20` | Péclet number |
| `--time` | `1` | length of the run in $h^2 / D$ (20 s) |

The default command prints, after its progress lines:

```text
Pe = 20: D_eff / D = 2.8689 (exact 2.9048)
saved build/capillary_pulse.png
```

It takes about 2 s on 16 threads of a CPU.

## References

- G. I. Taylor, Dispersion of soluble matter in solvent flowing slowly through a tube, *Proc. R. Soc. Lond. A*
  **219**, 186-203 (1953), [doi:10.1098/rspa.1953.0139](https://doi.org/10.1098/rspa.1953.0139)
- R. Aris, On the dispersion of a solute in a fluid flowing through a tube, *Proc. R. Soc. Lond. A* **235**, 67-77
  (1956), [doi:10.1098/rspa.1956.0065](https://doi.org/10.1098/rspa.1956.0065)

## See also

- Related: [two streams in a micro channel](micro_mixer.md), [blood in a narrowed vessel](blood_vessel.md).
- Source: [examples/capillary_pulse.py](../../examples/capillary_pulse.py)
