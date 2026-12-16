"""Moving and spring-mounted bodies in the physical-units front end
(lattiflow.Simulation, docs/units-guide.md): the oscillation of a heavy body
against the exact solution in SI units, prescribed motion, and the same case
set up by hand on Solver, on a uniform and on a refined grid."""
import numpy as np
import pytest

import lattiflow
from lattiflow.units import Simulation

D, RHO, NU, U = 0.01, 1000.0, 1.0e-5, 0.05              # m, kg/m^3, m^2/s, m/s
KW = dict(length=D, velocity=U, viscosity=NU, density=RHO, device="cpu")


def _box(dim, refined, cells=8):
    """A periodic box of 4 D around the origin; ``refined``: 2 D around the body."""
    side = dict(zip("xyz"[:dim], [(-2 * D, 2 * D)] * dim))
    refine = [((-D,) * dim, (D,) * dim, 1)] if refined else None
    return Simulation(**side, cells=cells, refine=refine, **KW)


def _shape(dim, cells):
    if dim == 2:
        return lattiflow.circle((0.0, 0.0), D / 2), np.pi * D**2 / 4
    return lattiflow.sphere((0.0, 0.0, 0.0), D / 2), np.pi * D**3 / 6


@pytest.mark.parametrize("dim, refined", [(2, False), (2, True), (3, False)])
def test_heavy_body_on_a_spring_swings_as_the_exact_solution(dim, refined):
    """A body 10^5 times heavier than the fluid it displaces: the load of the
    fluid changes the motion by about 10^-5, so y = v0 exp(-g t) sin(w t) / w
    with g = c / (2 m) and w^2 = k / m - g^2, mass, stiffness and damping in SI
    units (2D: per metre of depth)."""
    cells = 8 if dim == 2 else 4
    sim = _box(dim, refined, cells)
    shape, volume = _shape(dim, cells)
    mass = 1.0e5 * RHO * volume                             # kg, 2D kg/m
    T, v0 = 400 * sim.units.dt, 0.02                        # s, m/s
    k = mass * (2 * np.pi / T) ** 2                         # N/m, 2D N/m^2
    c = 2 * 0.05 * np.sqrt(k * mass)                        # kg/s, 2D kg/(m s)
    start = np.zeros(dim)
    start[1] = v0
    id = sim.add_geometry(shape, velocity=start,
                          spring=dict(mass=mass, stiffness=k, damping_coefficient=c))
    sim.run(time=T)
    h = sim.body_history(id)
    t, g = h["time"], c / (2 * mass)
    w = np.sqrt(k / mass - g**2)
    assert t.shape == (400,) and t[0] == pytest.approx(sim.units.dt) and t[-1] == pytest.approx(T)
    y = v0 * np.exp(-g * t) * np.sin(w * t) / w
    v = v0 * np.exp(-g * t) * (np.cos(w * t) - g / w * np.sin(w * t))
    assert np.abs(h["displacement"][:, 1] - y).max() < 3e-4 * v0 / w
    assert np.abs(h["velocity"][:, 1] - v).max() < 3e-4 * v0
    assert not h["displacement"][:, 0].any()                # dof="y" is the default
    assert np.allclose(sim.body_position(id), h["displacement"][-1], atol=1e-9 * D)
    assert len(sim.body_history(id, clear=True)["time"]) == 400
    sim.run(steps=2)
    assert np.allclose(sim.body_history(id)["time"], np.array([401, 402]) * sim.units.dt)


@pytest.mark.parametrize("refined", [False, True])
def test_prescribed_motion_in_metres_and_radians_per_second(refined):
    """The body moves by velocity * time from where it was placed, also in a
    domain with walls that does not start at 0; set_body_motion changes it."""
    sim = Simulation(x=(0.1, 0.1 + 4 * D), y=(-2 * D, 2 * D - 2 * D / 8), cells=8,
                     periodic=(True, False), **KW,
                     refine=[((0.1 + D, -D), (0.1 + 3 * D, D), 1)] if refined else None)
    id = sim.add_geometry(lattiflow.circle((0.0, 0.0), D / 2), offset=(0.1 + 2 * D, 0.0),
                          velocity=(0.02, 0.0), angular_velocity=1.0)
    n = 16
    sim.run(steps=1)
    assert sim.force(id)[0] < 0                             # the fluid at rest holds it back
    sim.run(steps=n - 1)
    t = n * sim.units.dt
    assert np.allclose(sim.body_position(id), (0.1 + 2 * D + 0.02 * t, 0.0), rtol=0, atol=1e-8 * D)
    sim.set_body_motion(id, velocity=(0.0, -0.02))
    sim.run(steps=n)
    assert np.allclose(sim.body_position(id), (0.1 + 2 * D + 0.02 * t, -0.02 * t), rtol=0,
                       atol=1e-8 * D)


@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("kind", ["mass", "mass_ratio", "rotation"])
def test_bodies_equal_the_solver_with_converted_values(refined, kind):
    """The same case by hand on Solver, every number converted by the formulas."""
    sim = _box(2, refined)
    dx, dt = sim.units.dx, sim.units.dt
    m, k, w = 2.0 * RHO * np.pi * D**2 / 4, 1.0, 3.0
    si = {"mass": dict(velocity=(0.0, 0.1 * U), spring=dict(mass=m, stiffness=k, dof="xy")),
          "mass_ratio": dict(velocity=(0.0, 0.1 * U),
                             spring=dict(mass_ratio=2.0, reduced_velocity=5.0, U=U, D=D,
                                         damping=0.01, dof="xy")),
          "rotation": dict(angular_velocity=w)}[kind]
    u, cells = 0.05, 8                                      # U and D in lattice units
    v = dict(velocity=(0.0, 0.1 * u))
    by_hand = {"mass": dict(v, spring=dict(mass=m / (RHO * dx**2), dof="xy",
                                           stiffness=k * dt**2 / (RHO * dx**2))),
               "mass_ratio": dict(v, spring=dict(mass_ratio=2.0, reduced_velocity=5.0, U=u,
                                                 D=cells, damping=0.01, dof="xy")),
               "rotation": dict(angular_velocity=w * dt)}[kind]
    id = sim.add_geometry(lattiflow.circle((0.0, 0.0), D / 2), **si)
    sim.set_velocity((U, 0.0))
    solver = lattiflow.Solver((32, 32), tau=0.5 + 3 * NU * dt / dx**2, device="cpu",
                              **(dict(refine=[((8, 8), (24, 24), 1)]) if refined else {}))
    body = solver.add_geometry(lattiflow.circle((16.0, 16.0), cells / 2), **by_hand)
    solver.set_uniform(1.0, (u, 0.0))
    sim.run(steps=40)
    solver.run(40)
    newton = RHO * dx**3 / dt**2                            # per metre of depth
    f = solver.boundary_force(body)[0] * newton
    assert np.allclose(sim.force(id), f, rtol=0, atol=1e-9 * np.abs(f).max())
    assert np.abs(sim.velocity() - solver.velocity() * dx / dt).max() < 1e-11 * U
    if kind != "rotation":
        a, b = sim.body_history(id), solver.body_history(body)
        for key, factor in (("displacement", dx), ("velocity", dx / dt), ("force", newton)):
            assert np.abs(b[key]).max() > 0
            assert np.abs(a[key] - b[key] * factor).max() < 1e-9 * np.abs(b[key]).max() * factor


def test_body_errors_say_what_is_wrong():
    sim = _box(2, False)
    circle = lattiflow.circle((0.0, 0.0), D / 2)
    with pytest.raises(ValueError, match="damping_coefficient.*needs 'mass' and 'stiffness'"):
        sim.add_geometry(circle, spring=dict(mass_ratio=2.0, stiffness=1.0, damping_coefficient=1.0))
    with pytest.raises(ValueError, match="exactly one of 'mass' or 'mass_ratio'"):
        sim.add_geometry(circle, spring=dict(stiffness=1.0))
    id = sim.add_geometry(circle, velocity=(0.01, 0.0))
    with pytest.raises(ValueError, match="not a spring-mounted body"):
        sim.body_history(id)
