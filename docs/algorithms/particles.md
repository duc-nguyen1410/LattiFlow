# Particles in the flow

Source: `detail/particles.hpp`

`add_particles(start)` follows points that move with the fluid (tracers). With a diameter and a density they are
small spheres with a weight (grains). Both move in a step of their own after each step of the flow, and the flow does not
feel them.

```{image} ../pictures/grain_step.png
:alt: Three panels. The velocity of the water at a point is linear between the cell centres and goes to that of the wall beside it. The drag is solved exactly: with a step of 2.4 response times a simple step overshoots and this one does not. The path goes from the start over a first place to the new place
:width: 100%
:target: ../_images/grain_step.png
```

*The step of a grain. A tracer takes the same step with no weight and no lag. Click the picture to enlarge it.*

## The velocity at a point

Linear between the cell centres, axis by axis (`Square::mix()`). Beside a wall it goes to the velocity of the wall,
which it reaches on the wall (`between()`); beyond it the point is not in the fluid. On a refined grid the cells are
those of the block that holds the point (`BlockSampler`), and the velocity is linear in time over the step of level 0. On
level $L$ a particle takes $2^L$ parts per step of level 0.

## Tracers

$\dot{\mathbf x} = \mathbf u(\mathbf x, t)$ by the scheme of Heun, second order (`TracerStep`). A step that would end
in a wall is taken along one axis after the other, so a tracer slides along the wall.

## Grains: the equation

For a sphere of diameter $d$ and mass $m$ much smaller than a cell, $m_f$ the mass of the fluid in its place
[1, 2]:

$$ \begin{aligned} m \frac{d\mathbf V}{dt} &= 3 \pi \mu d\, \phi\, (\mathbf U - \mathbf V) + (m - m_f)\, \mathbf g \\
   &\quad + m_f \frac{D\mathbf U}{Dt} + \frac{m_f}{2} \left( \frac{D\mathbf U}{Dt} - \frac{d\mathbf V}{dt} \right). \end{aligned} $$

| Term | Kept | Why |
|---|---|---|
| drag of Stokes | yes | the main force |
| $\phi = 1 + 0.15\,\mathrm{Re}^{0.687}$, $\mathrm{Re} = \lvert\mathbf U - \mathbf V\rvert d / \nu$ | yes | Schiller and Naumann [3], for $\mathrm{Re}$ up to 800. Sand of 0.2 mm in water has $\mathrm{Re} = 5$ and falls 1.45 times slower than by Stokes |
| weight less buoyancy | yes | $\mathbf g$ from `set_gravity` |
| force of the fluid that speeds up, added mass | yes | as large as the inertia of the grain when the densities are close; light grains need them |
| history (Basset) | no | needs the whole past of every grain. It slows the approach to the end speed when the densities are close, and does not change that speed |
| lift, slower fall near a wall, terms in $d^2 \nabla^2 \mathbf u$ | no | small for grains much smaller than a cell |
| change of the density of the fluid with temperature or salt | no | counts only when the densities differ by about as much |

With $\beta = 3 \rho_f / (2 \rho + \rho_f)$ and the response time $\tau = d^2 / (12 \beta \nu)$ this is

$$ \frac{d\mathbf V}{dt} = \frac{\phi}{\tau} (\mathbf U - \mathbf V) + (1 - \beta)\, \mathbf g + \beta \frac{D\mathbf U}{Dt}. $$

## Grains: one step

The response time can be a thousandth of the time step or a thousand steps. So the drag is solved exactly (`Relax`): with

$$ \mathbf R = \mathbf U + \frac{\tau}{\phi} \left( (1 - \beta)\, \mathbf g + \beta \frac{D\mathbf U}{Dt} \right) $$

linear in time from $\mathbf R_0$ to $\mathbf R_1$ over a step $h$, and $z = h \phi / \tau$,

$$ \begin{aligned} \mathbf V' &= \mathbf V + e\,(\mathbf R_0 - \mathbf V) + c\,(\mathbf R_1 - \mathbf R_0), \\
   \mathbf x' &= \mathbf x + h \left( \mathbf V + c\,(\mathbf R_0 - \mathbf V) + b\,(\mathbf R_1 - \mathbf R_0) \right), \end{aligned} $$

$$ e = 1 - \mathrm e^{-z}, \qquad c = 1 - e / z, \qquad b = \tfrac12 - c / z . $$

There is no limit on the time step from the drag. For $\tau \to 0$ without weight this is the scheme of the tracers. A step
(`GrainStep`):

1. With $\mathbf R$ as at the start, without $D\mathbf U/Dt$: a first place $\mathbf x^*$.
2. Read $\mathbf U$ at $\mathbf x^*$ after the step of the flow. This gives a first velocity at the end of the step.
   $\phi$ comes from the mean of the slip at both ends.
3. Along the path of the grain
   $D\mathbf U/Dt = d\mathbf U/dt + ((\mathbf U - \mathbf V) \cdot \nabla) \mathbf U$. The first part is the change of
   $\mathbf U$ over the step, the second a difference of $\mathbf U$ along the slip, at both ends (`along()`).
4. The formulas above give the new place. There $\mathbf U$ is read again, and the new velocity uses that value.

Second order in time in a smooth flow (`test_grains.py`). The gradient of a velocity that is linear between the cell
centres jumps from cell to cell. For response times of many steps this leaves a part of first order, about 1e-5 cells
after 400 steps in the test.

**Walls.** A grain whose new place is in a wall stops at the last point in the fluid on its way (`stop()`) and stays
there for good. In an outlet it stops at the first point outside.

**Kept between steps.** The place, the velocity of the grain, $\mathbf U$ and the second part of $D\mathbf U/Dt$. A
checkpoint holds the first two; the others follow from the flow, so a run in pieces gives the same numbers.

## References

1. Maxey, M. R. & Riley, J. J. (1983). Equation of motion for a small rigid sphere in a nonuniform flow. *Phys.
   Fluids* **26**, 883–889.
2. Auton, T. R., Hunt, J. C. R. & Prud'homme, M. (1988). The force exerted on a body in inviscid unsteady non-uniform
   rotational flow. *J. Fluid Mech.* **197**, 241–257 (the added mass with $D\mathbf U/Dt$).
3. Clift, R., Grace, J. R. & Weber, M. E. (1978). *Bubbles, Drops, and Particles*. Academic Press (the drag of
   Schiller and Naumann and its range).
