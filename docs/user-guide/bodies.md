# Bodies: STL files, polygons, moving and spring-mounted bodies

```python
sim = lf.Solver((400, 160, 160), device="gpu")                              # D3Q19
car = sim.add_geometry("car.stl", scale=50.0, offset=(80, 30, 0))     # x_lattice = 50 x + offset
F, T = sim.boundary_force(car, centre=(120, 50, 20))                  # force and torque on it

sim2 = lf.Solver((442, 84))                                                # 2D: polygons
cyl = sim2.add_geometry(lf.circle((41, 41), 10.0))
```

`add_geometry()` takes an STL file (binary or ASCII), a `lattiflow.Mesh`
(`lattiflow.sphere()`, `lattiflow.load_stl()`) or, in 2D, a polygon (`lattiflow.circle()`
or any (n, 2) array). It registers a new wall id, marks the cells whose centre
lies inside, and, for static bodies (the default `method="auto"`), uses
**interpolated bounce-back** (Bouzidi, Firdaouss & Lallemand 2001): for every
lattice link from a fluid cell into the body the exact fraction q at which the
link crosses the surface is computed (ray-triangle tests), so the wall acts at
its true position instead of a staircase. `method="staircase"` gives plain
bounce-back. Call it after setting `geometry` (which replaces bodies).
On a [refined grid](grid-refinement.md) the call and its defaults are the same;
the body must lie inside one level.

```{image} ../pictures/body_methods.png
:alt: One circle on a grid three times: as solid cells with a stepped wall, with the wall on the circle itself, and as markers on the circle
:width: 100%
:target: ../_images/body_methods.png
```

*The three methods of `add_geometry()` for the same circle. The first two are for a body at rest (this
section), the third is for a body that moves ([below](#moving-bodies-immersed-boundary-method)).
Click the picture to enlarge it.*

For a flow **inside** a shape, such as a bend, a pipe or a vessel, add `fluid="inside"`: see
[Domains](domains.md).

`add_geometry()` can be called several times, once per body. A shape can also
be porous instead of solid, each with its own porosity:
`sim.add_geometry(shape, porosity=0.4, permeability=50.0)` fills the shape
with a porous zone and returns the zone id; with `velocity`,
`angular_velocity` or `spring` the porous shape moves like a body
([Porous media](porous-media.md#a-porous-shape-that-moves)).

`boundary_force(id, centre)` returns the hydrodynamic force and torque on any
wall id (bodies, channel walls, a cavity lid) by momentum exchange. For the id
of a porous shape or zone it returns the force of the fluid on its solid matrix:
the drag and the pressure.

```{image} ../pictures/wall_force.png
:alt: A circle on a grid with short lines from the fluid cells next to it into the body, each ending in a dot on the surface. One link is enlarged: one population goes into the wall, one comes back, and the wall receives the momentum of both
:width: 100%
:target: ../_images/wall_force.png
```

*How the force on a body is found: from the populations that cross its links. Click the picture to enlarge it.*

Example: [examples/stl_body.py](../../examples/stl_body.py), the drag of a body
read from an STL file.

| Check (`tests/test_geometry.cpp`) | Reference | Result |
|---|---|---|
| Schäfer–Turek 2D-1, cylinder D = 20 cells, Re = 20, interpolated | C_D = 5.5795, C_L = 0.0106 | C_D = 5.5826 (**+0.06 %**), C_L = 0.0124 |
| same, staircase bounce-back | | C_D = 5.6746 (+1.7 %) |
| Stokes flow through a cubic array of spheres (STL round trip), τ = 0.6 | Sangani–Acrivos drag factor | +1.3 %; momentum-exchange drag = body force to 3.5·10⁻⁴ |

With BGK collision the effective wall position of bounce-back schemes drifts
with τ: with spheres of radius 8 cells the drag factor is +1.3 % at τ = 0.6,
+0.3 % at 0.8 and −0.7 % at 1.0. The errors shrink with the resolution (radius
12 cells: +0.6 % at τ = 0.6, −0.4 % at 1.0). With TRT (`collision="trt"`) the
wall position depends less on τ: 0.0 %, −0.2 % and −0.4 % with radius 8.

## Moving bodies: immersed boundary method

```python
sim = lf.Solver((400, 200))
cyl = sim.add_geometry(lf.circle((100, 100), 10.0), velocity=(0.02, 0))         # moving -> IBM
rot = sim.add_geometry(lf.circle((250, 100), 10.0), angular_velocity=0.002)
for n in range(1000):
    sim.set_body_motion(cyl, velocity=(0.02, 0.01 * np.sin(2 * np.pi * n / 500)))  # forced vibration
    sim.run(1)
    F, T = sim.boundary_force(cyl, centre=sim.body_position(cyl))
```

A body given a `velocity` or `angular_velocity` (or added with
`method="ibm"`) uses the **immersed boundary method**: markers on its surface
(about one per 0.7 × 0.7 cells; finer meshes are merged) push the fluid towards the body velocity through a force
spread with Peskin's 4-point delta function; four direct-forcing iterations per
time step (multi-direct forcing, Wang et al. 2008) keep the slip small. No cell
is marked as solid, so the body moves freely through the grid (and across
periodic boundaries); the fluid inside follows it. Markers sit 0.5 cell inside
the surface to compensate for the thickness of the diffuse interface (Breugem
2012). The motion is constant until `set_body_motion()` changes it (call
`run(1)` in a loop for a time-dependent motion); rotation is about the body
centre (`body_position()`, the centroid of its surface), which moves with the
body. `boundary_force()` returns minus the sum of the marker forces of the last
step plus the inertia of the enclosed fluid (volume × change of velocity). For a
body driven by a body force, the markers also hold the force on the fluid
inside: subtract `G × volume` for the drag.

Example: [examples/oscillating_cylinder.py](../../examples/oscillating_cylinder.py),
a prescribed motion with the force in time.

| Check (`tests/test_ibm.cpp`) | Reference | Result |
|---|---|---|
| Schäfer–Turek 2D-1 with a static IBM cylinder, D = 20 cells | C_D = 5.5795 | C_D = 5.5613 (−0.3 %; +5.6 % without marker retraction) |
| Cylinder moving at U through fluid at rest vs fixed cylinder in a stream −U | Galilean invariance | forces equal to 2.6·10⁻³; distance travelled exact |
| Circular Couette flow: rotating IBM cylinder R1 = 12 inside a wall at R2 = 36 | u_θ = A r + B/r, torque 4πμΩR1²R2²/(R2²−R1²) | L2 error 1.1 %, torque −0.55 % (+9 % without retraction) |
| Stokes flow through a cubic array of IBM spheres (3D mesh) | Sangani–Acrivos drag factor | K = 1.8769 vs 1.8314 (+2.5 %) |
| Spring integrator alone, free decay, T_n = 50 / 100 steps, ζ = 0 / 0.05 | exact damped oscillator | period error −1.3·10⁻³ / −3.3·10⁻⁴ (= −(ωΔt)²/12, exact for the trapezoidal rule); energy kept to 10⁻¹³; error ratio 3.98–4.00 (second order) |
| Spring-mounted cylinder (D = 24, m\* = 2) released in fluid at rest inside a wall at R2 = 5 R1 | added mass: potential flow 1.083 + viscous 4/√(πβ) = 1.57 (β = 21) | C_A = 1.71 (without the enclosed-fluid term it would be about 1 larger) |

Static bodies stay with interpolated bounce-back by default: its wall is sharp
and second order, whereas the IBM surface is about two cells thick.

Cost: a 48³ box with a sphere of radius 8 takes 2.8 ms per
step on the RTX 2000 Ada, against 0.9 ms with interpolated bounce-back (double
precision). The IBM part is independent of the grid size; on small grids it is
dominated by kernel launches (about 15 per step).

## Spring-mounted bodies: fluid–structure interaction

An IBM body can sit on springs and move under the fluid force (2D and 3D):

```python
D, U = 24, 0.05
cyl = sim.add_geometry(lf.circle((10 * D, 240), D / 2), method="ibm",
                       spring=dict(mass_ratio=10, reduced_velocity=5, U=U, D=D,
                                   damping=0.0, dof="y"))
sim.run(50_000)
h = sim.body_history(cyl)  # per step: "displacement", "velocity", "force"
y = h["displacement"][:, 1] / D
```

Along the free axes (`dof`, default `"y"`) the centre obeys
m x'' + c x' + k x = F, with c = 2 ζ √(k m) and F the hydrodynamic force of
the step. `mass` or `mass_ratio` (m* = m / (ρ × body volume), 2D: area),
`stiffness` or `reduced_velocity` (U* = U / (f_n D), f_n = √(k/m) / 2π in
vacuum) and the damping ratio `damping` set the mount; `velocity` is the
initial velocity on the free axes. The velocity of the body and the force of
the fluid at that velocity are solved together in every step, so light bodies
are stable: checked in 2D for **m\* = 0.5 and above** with 12 cells per diameter or
more.
`body_displacement()`,
`body_velocity()` and `body_history(clear=False)` return the motion; C++:
`GeometryOptions::spring` and `Solver::body_history()`. The same calls work on
a [refined grid](grid-refinement.md). Equations:
[docs/methods.md §13.1](../methods.md#131-spring-mounted-bodies-fluidstructure-interaction).

In 2D the flow can turn the body too. `inertia` is its moment of inertia about its
centre, `torsion` the torque per radian of a spring against turning (default 0):

```python
flap = sim.add_geometry(shape, spring=dict(inertia=0.5, torsion=2.0))  # it only turns
sim.run(time=5.0)
h = sim.body_history(flap)   # also "angle", "angular_velocity", "torque"
```

The body obeys I a'' + c_t a' + k_t a = T with the angle a since it was added, the
torque T of the fluid and c_t = 2 ζ √(k_t I) (`damping` = ζ). With `mass`, `stiffness`
and `dof` as well it shifts and turns. The centre is that of its surface.

### Bodies that fall or rise freely

With `density` in place of a spring the body is free. It moves by its weight, less
that of the fluid it displaces, and by the force and torque of the fluid:

```python
sim.set_gravity((0, 0, -9.81))
ball = sim.add_geometry(lf.sphere((0.05, 0.05, 0.1275), 0.0075), density=1120.0)  # kg/m3
sim.run(time=1.0)
z = sim.body_history(ball)["displacement"][:, 2]
```

It turns about its centre of mass, in 3D about every axis. The density is the same
everywhere in the body; `velocity` and `angular_velocity` are those at the start.
There is no model for a contact: the run stops with a message when the body comes
within about two cells of a wall or three of another body.

`lattiflow.Simulation` takes the same arguments in your own units: `velocity` in
m/s, `angular_velocity` in rad/s, and `spring` with `mass`, `stiffness` and
`damping_coefficient` in SI units, per metre of depth in 2D
([units guide](../units-guide.md#moving-and-spring-mounted-bodies)).

Vortex-induced vibration of a cylinder (Re = 100, one run per reduced
velocity, a few minutes each on the GPU):

```bash
python examples/viv_cylinder.py --ustar 5 --mstar 10    # prints A/D and f/f_n
python examples/viv_cylinder.py --ustar 4 --mstar 2.546 --re 150 --D 20 --U 0.08 --periods 100  # a validation point
```

![VIV sweep](../viv/viv.png)

Lock-in of a spring-mounted cylinder (1 DOF across the flow, no damping):
(a) amplitude against reduced velocity, with literature values; (b) the
response frequency locks onto the spring frequency, f ≈ f_n, for U\* ≈ 4–7;
(c) the motion at Re 150 inside (U\* = 4) and outside (U\* = 8) lock-in.
Data and script: [docs/viv](../viv/README.md).
