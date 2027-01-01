# Write your own terms

Your equations have a term that no call offers: a reaction, a viscosity that
depends on the shear rate, a push that changes in time? Write it as a short Python
function. LattiFlow evaluates it in every cell at every time step, on the GPU too.
You compile nothing. For many fields, from blood to the sea, the common laws are
[ready to use](ready-formulas.md).

```{image} ../pictures/own_terms.png
:alt: The momentum equation with boxes at the viscosity, the force and the buoyancy, the scalar equation with boxes at the reaction and the source, each with its call; below, a function is called once, its operations are written down, and every cell does them with its own values
:width: 100%
:target: ../_images/own_terms.png
```

*Top: where your own terms can go, the call for each, and what the function `f` may
read. Bottom: what happens with your function. Click the picture to enlarge it.*

## A first example

A colony that grows and spreads. Its growth is your own term:

$$
\frac{\partial c}{\partial t} + \mathbf{u}\cdot\nabla c = D\nabla^2 c
+ \underbrace{r\,c\,(1 - c)}_{\text{your term}}
$$

```python
import lattiflow as lf
import numpy as np

r = 2.0                          # growth rate
D = 1e-3                         # diffusivity

def spot(x, y):                  # the start: a small spot in the middle
    return np.where((x - 0.5)**2 + (y - 0.5)**2 < 0.05**2, 1.0, 0.0)

sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=128, ref_velocity=1.0,
                    viscosity=0.01, density=1.0, periodic=(True, True))
sim.add_scalar(D, name="c")
sim.set_scalar(spot, "c")

sim.set_reaction("c", lambda c: r * c * (1 - c))        # your term

sim.run(time=4.0)
print(f"the colony covers {100 * (sim['c'] > 0.5).mean():.0f} % of the box")
```

It prints `the colony covers 23 % of the box`.

```{image} ../pictures/own_terms_growth.png
:alt: Left, the growth rate as a curve over c, zero at 0 and 1 and largest in the middle; then the small spot at the start and the large round colony at time 4
:width: 100%
```

*The term of this script, and the colony at the start and at the end of the run.*

- **The names say what the function reads.** `c` is the name given in
  `add_scalar(..., name="c")`.
- **The units are those of your script**, metres and seconds or dimensionless.
- **Take functions from NumPy**: `np.exp(c)`, not `math.exp(c)`.

## Which call for which term

| Your term | Call | `f` may read |
|---|---|---|
| reaction $R$ of a scalar | `sim.set_reaction("c", f)` | the scalars; `x, y, z` |
| viscosity $\nu$ | `sim.set_viscosity(f)` | `shear_rate`; the scalars; `x, y, z` |
| force $\mathbf{a}$ per mass | `sim.set_body_force_field(acceleration=lf.formula(f))` | `u, v, w`; the scalars; `x, y, z`; `t` |
| source $q$ of a scalar | `sim.set_scalar_source("c", field=lf.formula(f))` | `x, y, z`; `t` |
| buoyancy $\mathbf{b}$ of a scalar | `sim.add_scalar(kappa, buoyancy=f)` | `x, y, z` |

Use only the arguments that you need, in any order. Scalars without a name are
`c0` to `c3`. A force and a buoyancy return one value per axis, e.g. `(ax, ay)`;
the others return one value.

**Constants are read once**, in the call. After a change of `r`, call again:

```python
def growth(r):
    return lambda c: r * c * (1 - c)

sim.set_reaction("c", growth(2.0))
sim.run(time=2.0)
sim.set_reaction("c", growth(0.5))      # slower from here on
sim.run(time=2.0)
```

## A viscosity: a fluid that gets thinner when it is sheared

Paint, blood and polymer solutions flow more easily the faster they are sheared.
Here the viscosity falls from `nu0` at rest to `nu1`:

```python
import lattiflow as lf
import numpy as np

nu0, nu1 = 0.1, 0.02             # viscosity at rest and at a high shear rate
K = 0.5                          # how soon it falls
F = 1.0                          # force that drives the flow

def nu(shear_rate):
    return nu1 + (nu0 - nu1) / (1 + K * shear_rate)

sim = lf.Simulation((0.25, 1.0), ref_length=1.0, cells=64, ref_velocity=4.0,
                    viscosity=nu0, density=1.0, periodic=(True, False))
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall")
sim.set_body_force((F, 0.0))

sim.set_viscosity(nu)            # your term

sim.run(time=40.0)
speed, field = sim["u"][0].max(), sim.viscosity_field()
print(f"largest speed {speed:.2f} ({F / (8 * nu0):.2f} without your term)")
print(f"viscosity {field.min():.3f} at the walls, {field.max():.3f} in the middle")
```

It prints

```text
largest speed 3.62 (1.25 without your term)
viscosity 0.028 at the walls, 0.097 in the middle
```

```{image} ../pictures/own_terms_viscosity.png
:alt: Left, the viscosity falls with the shear rate from 0.1 to 0.02; right, the velocity across the channel, fast and blunt for the thinning fluid with dots on the exact line, slow and parabolic for the constant viscosity
:width: 100%
```

*Left: your term. Right: the speed across the channel. The dots of the run lie on the
exact profile, which follows from the balance of forces (largest difference 0.04 %).*

`viscosity=` of `Simulation` still sets the Reynolds number and the relaxation time
that LattiFlow shows: give a typical value.

## A force: a flow that swings back and forth

Here the push on the fluid changes its direction all the time:

```python
import lattiflow as lf
import numpy as np

A = 6.0                          # largest push
T = 1.0                          # period
nu = 0.05                        # viscosity

def push(t):
    return A * np.cos(2 * np.pi * t / T), 0.0

sim = lf.Simulation((0.25, 1.0), ref_length=1.0, cells=64, ref_velocity=1.0,
                    viscosity=nu, density=1.0, periodic=(True, False))
sim.set_boundary("y-", "wall")
sim.set_boundary("y+", "wall")

sim.set_body_force_field(acceleration=lf.formula(push))        # your term

sim.run(time=10 * T)
u = sim["u"][0].mean(axis=0)
print(f"at the largest push: speed {u[32]:.2f} in the middle, "
      f"{u[6]:.2f} near the wall")
```

It prints `at the largest push: speed -0.03 in the middle, 0.31 near the wall`.

```{image} ../pictures/own_terms_force.png
:alt: Left, the push over one period, a cosine, with four numbered times in its first quarter; right, the speed across the channel at these times, the fluid near the walls moves first and the middle follows, with dots of the run on the exact lines
:width: 100%
```

*Left: your term, with four times in the first quarter of a period. Right: the speed
across the channel at these times. The fluid near the walls moves first, the middle
follows late. The dots of the run lie on the exact lines (largest difference 0.08 %).*

A force can also read the velocity, for example the turning of the wind on a rotating
Earth, `lambda y, u, v: (f(y) * v, -f(y) * u)`, or a scalar, as in [the next section](#a-buoyancy-water-that-is-heaviest-at-4-c).

A **drag** as a formula has a limit: in one time step it can take away 33 % of the velocity.
Above it small errors grow until the run fails. BGK holds less, the part
$2\,(\tau - \tfrac12)$ with $\tau$ = `sim.tau()`: 2 % at $\tau = 0.51$, 20 % at $\tau = 0.6$. With
`collision="trt"` it is 33 % at every $\tau$ from 0.505 to 1. The run warns once when a drag is
too strong ([where the limit comes from](../source-sponge-guide.md#the-limit-of-a-drag-that-is-a-formula)).

For a drag $-k\,\mathbf{u}$ with a constant $k$ use `sim.set_drag(k)`, which has no such
limit, and [a porous zone](porous-media.md) for plants or a filter.

## A buoyancy: water that is heaviest at 4 °C

A force that reads the temperature is a buoyancy, and the density can follow any law. Fresh water is heaviest
at 4 °C and gets lighter on both sides:

$$
\rho = \rho_4\,\bigl(1 - \beta\,(T - 4)^2\bigr)
$$

```python
import lattiflow as lf
import numpy as np

g = 9.81                         # gravity (m/s2)
beta = 8e-6                      # how fast the water gets lighter (1/K2)
H = 0.04                         # height of the water (m)

def lift(T):                     # force per mass, zero at 4 °C
    return 0.0, g * beta * (T - 4)**2

def start(x, y):                 # 8 °C at the floor, 0 °C at the top
    wave = np.cos(2 * np.pi * x / H) * np.sin(np.pi * y / H)
    return 8 * (1 - y / H) + 0.1 * wave

sim = lf.Simulation((H, H), ref_length=H, cells=64, ref_velocity=0.003,
                    viscosity=1.57e-6, density=1000.0, periodic=(True, False))
sim.add_scalar(1.36e-7, name="T")
sim.set_boundary("y-", "wall", scalar={"T": 8.0})
sim.set_boundary("y+", "wall", scalar={"T": 0.0})
sim.set_scalar(start, "T")

sim.set_body_force_field(acceleration=lf.formula(lift))        # your term

sim.run(time=600.0)                                            # 10 minutes
print(f"{100 * (sim['T'] < 4).mean():.0f} % of the water is colder than 4 °C")
```

It prints `13 % of the water is colder than 4 °C`. At the start it was half of the water.

```{image} ../pictures/own_terms_buoyancy.png
:alt: Left, the lift over the temperature, a parabola that is zero at 4 degrees. Middle, the temperature after 10 minutes, warm water circulates below a thin cold layer that lies calmly at the top. Right, the density over the height, nearly the same everywhere for this script, and 16 percent larger at the floor when a small part of the weight is left in the formula
:width: 100%
```

*Left: your term. Middle: the water after 10 minutes. The black line is at 4 °C. The colder water above it stays
calm, as under the ice of a lake. Right: how much the density on the lattice changes over the height.*

**Write the difference, not the whole weight.** The weight of this water is `-g * (1 - beta * (T - 4)**2)`. Leave out
the constant part `-g`. Between walls it moves nothing, because the pressure holds it. But on the lattice
[pressure is density](../lbm-guide.md#54-the-result), so a constant force makes the fluid denser towards the floor. With 1/2000
of the weight left in, the density changes by 16 %. With the whole weight the run fails. In the same way
write `T - 0.5`, not `T`, for a temperature from 0 to 1.

A run warns once when the constant part changes the density by more than 5 %, and says what to subtract
([checks before a run](preflight.md)).

For a density that is a straight line in the temperature take [`buoyancy=`](equations.md#terms-of-the-momentum-equation) of
`add_scalar`. For fresh water and seawater as they are, take [`ocean.buoyancy`](ready-formulas.md#the-sea-surface-ocean).

## Force and source: with or without `lf.formula`

`set_body_force_field` and `set_scalar_source` also take a plain Python function,
as in earlier versions. Then Python computes the values, not the solver.

| Your function reads | Take | Why |
|---|---|---|
| the position only | a plain function | evaluated once; it may use any Python code, e.g. an interpolation in measured data |
| the time | `lf.formula(f)` | a plain function is evaluated by Python in every step, which is slow; `every=` makes it rarer |
| the velocity or a scalar | `lf.formula(f)` | a plain function cannot read them |

The source of a [finite-volume scalar](scalars.md#finite-volumes-for-a-sharp-scalar), `scheme="weno5"` or `"fv"`, takes
a plain function only; `lf.formula` is an error there. A force as a formula works beside every scalar.

`set_reaction` and `set_viscosity` always use a formula and need no `lf.formula`.

## What a formula can use

- **Arithmetic:** `+`, `-`, `*`, `/`, `**`, and the comparisons `<`, `<=`, `>`, `>=`.
- **Functions of NumPy:** `np.where`, `np.minimum`, `np.maximum`, `np.exp`, `np.log`,
  `np.sqrt`, `np.sin`, `np.cos`, `np.tanh`, `np.abs`.

LattiFlow calls your function once and writes down its operations. No value is known
at that moment, so some Python code cannot work. The error message says what to write:

| Instead of | Write |
|---|---|
| `if c > 1: ... else: ...` | `np.where(c > 1, a, b)` |
| `min(a, b)`, `max(a, b)` | `np.minimum(a, b)`, `np.maximum(a, b)` |
| `c > 1 and x < 2` | `np.where(c > 1, np.where(x < 2, 1, 0), 0)` |
| `math.exp(c)` | `np.exp(c)` |
| an array of values per cell | a plain function, or an array as `field=` of a source |

A formula has at most 64 operations; numbers and names count too, and all reactions
of a run share the 64. Compute constants before the function: `K = a * b / c`
outside counts as one number.

## What it costs

Extra time per step against the same 2D run without the formula, on an NVIDIA A30:

| Formula | Double precision | Single precision |
|---|---|---|
| viscosity from the position | 16 % | 30 % |
| viscosity from the shear rate, short law | 79 % | 96 % |
| viscosity from the shear rate, Carreau law with a power | 102 % | 122 % |
| force from `x` and `t` | 110 % | 179 % |
| source from the position and the time | 56 % | 98 % |

A force that reads the velocity or a scalar also keeps two more arrays per component.
A reaction adds 31 % on the GPU, and 9 % as a ready law of `lf.reactions` (`decay`,
`logistic`, `michaelis_menten`, `second_order`). On a CPU a reaction adds 2 to 6 %.

## Check your term

1. **Plot it.** The function also works with arrays:
   `plt.plot(c, r * c * (1 - c))`. Is the sign right? Is it finite everywhere?
2. **Start with a case that you can solve by hand.** In a uniform field the flow and
   the diffusion do nothing, and only your term is left:

   ```python
   import lattiflow as lf
   import numpy as np

   r, c0 = 2.0, 0.1
   for speed in (0.1, 0.05, 0.025):      # half the time step each time
       sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=16,
                           ref_velocity=1.0, viscosity=0.01, density=1.0,
                           periodic=(True, True), lattice_velocity=speed)
       sim.add_scalar(0.01, name="c", initial=c0)
       sim.set_reaction("c", lambda c: r * c * (1 - c))
       sim.run(time=1.0)
       exact = 1 / (1 + (1 / c0 - 1) * np.exp(-r * sim.time))
       error = abs(sim["c"].mean() - exact)
       print(f"time step {sim.units.dt:.5f}: error {error:.1e}")
   ```

   It prints

   ```text
   time step 0.00625: error 6.1e-06
   time step 0.00313: error 1.5e-06
   time step 0.00156: error 3.8e-07
   ```

   Half the time step gives a quarter of the error: the term is right.
3. **Halve the time step and the cell size** in your real case. A result that changes much
   is not finished.
4. **Look at the sums.** What a reaction takes from one scalar must arrive in the other.

## When the run becomes unstable

- **Call `print(lf.check(sim))` first.** It names the values that are out of range
  ([checks before a run](preflight.md)).
- **The term is too fast for the time step.** Keep the largest rate times `sim.units.dt`
  below 0.2; the error of a reaction is then below 1 %. Above 1 the run warns once, and a
  decay above 2 blows up. More `cells` or a smaller `lattice_velocity` (default 0.05) make
  the step smaller.
- **A root or a logarithm of a negative number.** A scalar can fall a little below zero
  beside a sharp edge, and `np.sqrt(c)` is then not a number. Write
  `np.sqrt(np.maximum(c, 0.0))`.
- **A viscosity outside the safe range**, e.g. `1 / shear_rate` in a fluid at rest.
  LattiFlow then takes the nearest safe value and warns. Set the limits yourself with
  `lowest=` and `highest=`, or take more cells.

## Limits

- Formulas work on regular and [refined grids](grid-refinement.md), fixed and adaptive.
- All scalars of one reaction are of one kind: lattice (the default) or finite-volume
  (`scheme="weno5"` or `"fv"`). In a run with both kinds only the finite-volume ones can react.
- A few features do not work with a formula, for example `set_viscosity` in a run with
  finite-volume scalars. The call then raises an error and names a way out:
  [what works together](combinations.md).
- A checkpoint does not hold your terms. Set them again before `load_checkpoint`.
