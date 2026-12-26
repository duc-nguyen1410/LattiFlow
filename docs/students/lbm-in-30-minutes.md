# The lattice Boltzmann method in 30 minutes

You know the Navier–Stokes equations. This page takes you from there to a
simulation of your own. It states the few formulas you need and explains each
one; the derivations are in [the LBM guide](../lbm-guide.md), and every section
links to its part of it.

## 1. What we want to solve

The flow of a viscous fluid with constant viscosity $\nu$ obeys

$$
\nabla\cdot\mathbf u = 0, \qquad
\frac{\partial\mathbf u}{\partial t} + \mathbf u\cdot\nabla\mathbf u
= -\frac{1}{\rho}\nabla p + \nu\nabla^2\mathbf u + \mathbf g .
$$

The pressure is the awkward part. It has no equation of its own: at every
moment it must take the values that keep $\nabla\cdot\mathbf u = 0$ everywhere.
A classical solver therefore solves a Poisson equation for $p$ over the whole
domain in each time step.

The lattice Boltzmann method avoids this. It lets the fluid be very slightly
compressible, so that pressure travels as sound from cell to cell. Then every
cell needs to know its neighbours only. That makes the method simple, and fast
on a GPU.

## 2. Populations instead of velocity and pressure

A gas is made of molecules that fly and collide. The method keeps a strongly
reduced version of this picture. Space is a grid of square cells, time goes in
steps, and in each cell the fluid is sorted by where it is going. In 2D there
are nine choices: stay, move to one of the four nearest neighbours, or move to
one of the four diagonal ones. This set is called **D2Q9**: 2 dimensions,
9 velocities.

```text
   6   2   5
     \ | /
   3 - 0 - 1        each cell holds nine numbers f_0 ... f_8
     / | \
   7   4   8
```

The nine numbers $f_i$ are the **populations**: $f_i$ is the amount of fluid in
the cell that moves with the velocity $\mathbf c_i$, where $\mathbf c_i$ points
to a neighbour. Density and velocity are sums over them:

$$
\rho = \sum_i f_i, \qquad \rho\,\mathbf u = \sum_i \mathbf c_i f_i . \tag{1}
$$

So a cell does not store its velocity. It stores the populations, and the
velocity is computed when somebody asks for it. (With a body force, half of the
force of one step is added to the sum; `sim.velocity()` does that for you.)

In 3D the usual set is D3Q19, with 19 velocities. More:
[LBM guide, section 2](../lbm-guide.md#2-velocity-sets-d2q9-d3q19-d3q27).

```{image} ../pictures/velocity_sets.png
:alt: The velocity sets in 2D and 3D: the neighbours to which the populations of a cell go in one time step
:width: 100%
:target: ../_images/velocity_sets.png
```

*The sets of LattiFlow: where the numbers of a cell go in one time step. Click the picture
to enlarge it.*

## 3. One time step: stream, then collide

A step has two parts.

```{image} ../pictures/stream_collide.png
:alt: Three drawings of nine cells: the numbers of the middle cell now, after they have moved one cell in their direction, and after the collision
:width: 100%
:target: ../_images/stream_collide.png
```

*An arrow is as long as its number, compared with a fluid at rest. The pale bars are the
numbers before the collision. Click the picture to enlarge it.*

**Streaming.** Each population moves to the neighbour it points to. This is
exact: no interpolation, no truncation error.

**Collision.** Inside each cell the populations move towards an equilibrium,

$$
f_i \;\leftarrow\; f_i - \frac{1}{\tau}\,\big(f_i - f_i^{eq}\big). \tag{2}
$$

The number $\tau$ is the **relaxation time**, counted in time steps. A large
$\tau$ means a slow return to equilibrium. The equilibrium depends only on the
density and the velocity of the cell:

$$
f_i^{eq} = w_i\,\rho\left[1 + 3\,\mathbf c_i\cdot\mathbf u
+ \tfrac92(\mathbf c_i\cdot\mathbf u)^2 - \tfrac32|\mathbf u|^2\right], \tag{3}
$$

with fixed weights $w_i$ (4/9 for staying, 1/9 for the four near neighbours,
1/36 for the diagonal ones). Read (3) as follows: in a fluid at rest the
populations are $w_i\rho$, and a velocity makes those that point along it larger
and the others smaller. The sums (1) of $f_i^{eq}$ give back $\rho$ and
$\rho\mathbf u$, so a collision changes neither mass nor momentum.

```{image} ../pictures/cell_moments.png
:alt: Four steps at one cell: nine numbers; their two sums, density and velocity; the equilibrium for this density and velocity; and the collision, which moves every number towards its equilibrium
:width: 100%
:target: ../_images/cell_moments.png
```

*The middle cell after streaming, with its numbers: the sums (1), the equilibrium (3) and
the collision (2). The area of a disc is its number. Click the picture to enlarge it.*

That is the whole method. This collision, with one relaxation time, is called
**BGK**. More: [LBM guide, section 4](../lbm-guide.md#4-one-time-step-as-the-code-does-it).

## 4. Why this gives the Navier–Stokes equations

Mass and momentum are conserved in every collision, and streaming only moves
them. So on scales much larger than a cell, $\rho$ and $\rho\mathbf u$ obey
conservation laws. What remains is the question of which stress appears in the
momentum equation. Expanding the step for slow changes in space and time (the
Chapman–Enskog expansion) gives the answer: the Navier–Stokes equations of a
weakly compressible fluid, with

$$
p = c_s^2\,\rho, \qquad c_s = \frac{1}{\sqrt3}, \qquad
\nu = \frac13\left(\tau - \frac12\right) \tag{4}
$$

in units of cells and time steps.

- **The pressure is the density** times a constant. There is no Poisson
  equation. A pressure difference is a small density difference.
- **$c_s$ is the speed of sound** on the lattice, 0.577 cells per step.
- **The viscosity comes from the relaxation time.** The closer the populations
  stay to equilibrium, the smaller the viscosity. At $\tau = \tfrac12$ it is
  zero.

The result holds when the flow is slow compared with $c_s$. The ratio
$\mathrm{Ma} = |\mathbf u|/c_s$ is the **Mach number**, and the difference from
an incompressible flow grows like $\mathrm{Ma}^2$. The error from the grid falls
like the square of the cell size. More:
[LBM guide, section 5](../lbm-guide.md#5-chapmanenskog-where-the-navierstokes-equations-come-from).

## 5. Walls

At a wall the velocity is zero. The populations make this simple. A population
that would enter the wall is sent back where it came from: **bounce-back**. The
fluid at that place moves towards the wall and away from it in equal amounts, so
on average it is at rest.

The wall then lies half-way between the last fluid cell and the first wall
cell, not at a cell centre. For a curved body LattiFlow measures the true
distance to the surface and interpolates. A moving wall adds a little momentum
to what it sends back. Notebooks N01 and N06 show all three.

```{image} ../pictures/wall_rules.png
:alt: Three walls with the population that comes back from each, and the velocity near the wall: no slip, free slip and partial slip
:width: 100%
:target: ../_images/wall_rules.png
```

*The wall of this section is the one on the left. The other two let the fluid slip along
the surface. Click the picture to enlarge it.*

## 6. From metres to cells

The formulas above have no metres in them: the cell is 1, the step is 1. You
must choose how large a cell $\Delta x$ and a step $\Delta t$ are in your
problem. Take a length $L$, a speed $U$ and the viscosity $\nu$. There are two
choices to make.

1. **How many cells $N$ across $L$?** This fixes $\Delta x = L/N$. Choose $N$ so
   that the smallest thing that matters has enough cells.
2. **How many cells may the fluid cross in one step?** This is the lattice
   velocity $u_{lat}$, and it fixes $\Delta t = u_{lat}\,\Delta x/U$. It must be
   small, because $\mathrm{Ma} = \sqrt3\,u_{lat}$. The default is 0.05.

```{image} ../pictures/units_steps.png
:alt: Three steps: the cell size from the reference length and the number of cells, the time step from the lattice velocity, the relaxation time from the viscosity
:width: 100%
:target: ../_images/units_steps.png
```

*The two choices and what follows from them, with the numbers of water between two plates
1 mm apart, the first example of Physical units. Click the picture to enlarge it.*

The relaxation time is then no longer free. From (4), with the Reynolds number
$\mathrm{Re} = UL/\nu$,

$$
\tau = \frac12 + 3\,\nu\,\frac{\Delta t}{\Delta x^2}
= \frac12 + \frac{3\,u_{lat}\,N}{\mathrm{Re}} . \tag{5}
$$

This is the most useful formula of the page. It says that a high Reynolds number
pushes $\tau$ towards ½, where the method becomes unstable, and that more cells
push it back up. Work an example: $\mathrm{Re} = 100$, $N = 64$ and
$u_{lat} = 0.05$ give $\tau = 0.5 + 9.6/100 = 0.596$, which is fine. The same
grid at $\mathrm{Re} = 10\,000$ gives 0.501, which is asking for trouble.

`lattiflow.Simulation` does this arithmetic. You give $L$, $N$, $U$ and $\nu$ in
any consistent units, SI or dimensionless, and you get the results in the same
units. More: [Physical units](../units-guide.md).

## 7. Your first simulation

The Taylor–Green vortex is a pattern of vortices in a periodic box. It keeps its
shape and decays by viscosity alone, and it is an exact solution of the
Navier–Stokes equations:

$$
\mathbf u = U\begin{pmatrix} -\cos kx\,\sin ky \\ \phantom{-}\sin kx\,\cos ky\end{pmatrix}
e^{-2\nu k^2 t}, \qquad k = \frac{2\pi}{L} .
$$

So the run tests directly whether the relaxation time gives the viscosity that
we asked for. Save this as `first_vortex.py` and run `python first_vortex.py`
(after `pip install lattiflow`):

```{literalinclude} first_vortex.py
:language: python
```

It takes about a second and prints:

```{literalinclude} first_vortex.txt
:language: text
```

```{image} ../pictures/first_vortex.png
:alt: Left, the vortices at the start with low pressure in each. Right, the largest speed in time: the five printed values lie on the exact solution
:width: 100%
:target: ../_images/first_vortex.png
```

*Left: the start, with the pressure that belongs to it. Right: the output above, on the
exact solution. Click the picture to enlarge it.*

Go through the output with the sections above.

- `dx` is $1/64$, and `tau` is the 0.596 of section 6.
- `Mach` is $\sqrt3 \times 0.05$.
- The preflight check has no warning. Its notes are information.
- The largest speed decays as the exact solution says, to within about 0.2 %. The
  relaxation time does give the viscosity that we asked for.
- The last column is larger, up to 2 %, and it goes up and down. This is not the
  viscosity. It is sound.

Why sound? `set_velocity` sets a velocity and a uniform pressure. But a vortex
has low pressure in its centre. The fluid makes that pressure by itself in the
first moments, and the mismatch travels through the box as sound waves. You can
avoid it when you know the pressure. For this flow it is
$p = -\tfrac14\rho U^2(\cos 2kx + \cos 2ky)$. Replace the line
`sim.set_velocity(start)` by

```python
p0 = -0.25 * (np.cos(2 * k * X) + np.cos(2 * k * Y))
density = 1.0 + 3.0 * sim.units.to_lattice(p0, "pressure")     # p = rho / 3 in lattice units
sim.solver.set_fields(density, sim.units.to_lattice(start, "velocity"))
```

and the largest error at `t = 0.25` falls from 1.99 % to 0.16 %. In most flows
you do not know the pressure, and you wait until the sound is gone. See
[Pitfalls](pitfalls.md#3-sound-waves-at-the-start).

## 8. Make it yours

Change one thing at a time and predict the result before you run.

Keep the start with the right pressure, so that sound does not hide what you
look for.

1. **`cells=32`.** What is $\tau$ now? By which factor should the error grow?
   (Measured at `t = 0.25`: 0.65 % instead of 0.16 %, a factor 4. The method is
   of second order.)
2. **`lattice_velocity=0.1`**, one more argument of `Simulation`. The run needs
   half as many steps. What does it cost? (0.38 % instead of 0.16 %. With 0.025
   the error stays at 0.16 %: there the grid is what limits it.)
3. **`Re = 1000.0`.** The vortex decays ten times more slowly. What does
   `print(lattiflow.check(sim))` say about $\tau$, and why? Use (5).
4. **A wall.** Add `periodic=(True, False)` and the two $y$ faces become resting
   walls. The exact solution no longer applies. Plot the speed:

   ```python
   import matplotlib.pyplot as plt
   from lattiflow import viz

   viz.plot_speed(sim.velocity(), sim.units.dx)
   plt.savefig("speed.png")
   ```

Then take a flow from your own course: a channel, a cavity, a cylinder. The
notebooks have a worked case of each.

## 9. The five questions before you trust a result

1. Is $\tau$ above 0.51? (`print(sim)`)
2. Is the largest speed *in the flow* below about 0.1 cells per step? The
   reference velocity should be the largest speed you expect.
3. Did you run long enough? A steady flow must have stopped changing, an
   unsteady one needs many periods after the start.
4. Does the result change when you double the cells?
5. Does it agree with something known: an exact solution, a benchmark, a
   balance of forces or of mass?

`lattiflow.check(sim)` answers the first two for the state it sees. The other
three are up to you. What goes wrong when the answer is no is on the next page,
[Pitfalls](pitfalls.md).

## Where to go next

- The [notebooks](../getting-started/student-quickstart.md#3-the-notebooks):
  N01 to N03 in order, then the topic you need.
- [The LBM guide](../lbm-guide.md): the derivations behind formulas (2) to (5).
- [Collision operators](../collision-guide.md): what to use instead of BGK, and
  when.
- [Glossary](glossary.md).
