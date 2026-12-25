"""Two-phase flow and porous zones of lattiflow.Simulation: inputs and results in SI units."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import ecs
from lattiflow.units import UnitsWarning

D, G = 0.5, 0.98                                    # the bubble of examples/rising_bubble.py (m, m/s^2)
FLUIDS = dict(density=(100.0, 1000.0), viscosity=(0.01, 0.01), surface_tension=24.5)


def box(cells=16, density=100.0, **options):
    return lf.Simulation(x=(0, 1), y=(0, 2), ref_length=D, cells=cells, ref_velocity=(G * D) ** 0.5,
                         lattice_velocity=0.02, viscosity=0.01, density=density,
                         periodic=(True, False), device="cpu", precision="double", **options)


def distance(x, y):
    """Distance to the surface of the bubble (m), positive in the heavy fluid."""
    return np.hypot(x - 0.5, y - 0.5) - D / 2


def bubble(**options):
    sim = box(**options)
    sim.set_gravity((0, -G))
    sim.add_phase_field(**FLUIDS)
    sim.set_phase(distance=distance)
    return sim


def by_hand(pressure):
    """The same bubble with the calls of Solver, the values converted one by one."""
    sim = box()
    to, s, dx = sim.units.to_lattice, sim.solver, sim.units.dx
    s.add_phase_field(to(100.0, "density"), to(1000.0, "density"), to(0.01, "viscosity"),
                      to(0.01, "viscosity"), sigma=to(24.5, "force_per_length"), width=4.0, mobility=0.02)
    i, j = np.indices(sim.shape)
    phi = 0.5 + 0.5 * np.tanh(2 * distance((i + 0.5) * dx, (j + 0.5) * dx) / (4 * dx))
    phi = np.pad(phi, ((0, 0), (1, 1)), mode="edge")                               # the wall cells
    s.set_phase(phi, pressure=np.pad(to(pressure, "pressure"), ((0, 0), (1, 1)), mode="edge"))
    s.gravity = to((0, -G), "acceleration")
    return sim


def test_two_fluids_are_the_solver_with_converted_values():
    a = bubble()
    b = by_hand(a.pressure())
    for sim in (a, b):
        sim.run(steps=400)
    u = b.velocity()
    assert np.abs(u).max() > 1e-3                                                  # m/s: it moves
    assert np.abs(a.velocity() - u).max() < 1e-10 * np.abs(u).max()
    assert np.abs(a.phase() - b.solver.phase()[b._inner]).max() < 1e-9
    p = b.units.to_physical(b.solver.pressure()[b._inner], "pressure")             # Pa, up to a constant
    assert np.abs((a.pressure() - a.pressure().mean()) - (p - p.mean())).max() < 1e-8 * np.ptp(p)
    assert a.phase().shape == a.pressure().shape == a.density().shape == a.shape
    assert np.array_equal(a["phi"], a.phase())


def test_density_is_that_of_the_fluid_in_each_cell():
    sim = bubble()
    phi = sim.phase()
    assert np.allclose(sim.density(), 100 + 900 * phi, rtol=1e-12)
    assert sim.density().min() == pytest.approx(100, rel=0.01)                     # 8 cells from the interface
    assert sim.density().max() == pytest.approx(1000, rel=1e-6)


def test_the_density_of_the_constructor_is_only_a_scale():
    a, b = bubble(), bubble(density=1000.0)
    for sim in (a, b):
        sim.run(steps=200)
    assert np.abs(a.velocity() - b.velocity()).max() < 1e-9 * np.abs(a.velocity()).max()
    assert np.abs(a.pressure() - b.pressure()).max() < 1e-9 * np.abs(a.pressure()).max()


def test_pressure_in_a_drop_at_rest_is_sigma_over_r():
    # an oil drop of 2 mm radius in water without gravity: sigma / R = 15 Pa
    sigma, R = 0.03, 2e-3
    sim = lf.Simulation(x=(-4e-3, 4e-3), y=(-4e-3, 4e-3), ref_length=R, cells=12, ref_velocity=0.05,
                        viscosity=1e-5, density=1000.0, lattice_velocity=0.002, device="cpu",
                        precision="double")
    sim.add_phase_field(density=(900.0, 1000.0), viscosity=(2e-5, 1e-5), surface_tension=sigma)
    sim.set_phase(distance=lambda x, y: np.hypot(x, y) - R)
    r = np.hypot(*np.meshgrid(*sim.coordinates(), indexing="ij"))
    jump = []
    for steps in (0, 4000):                                             # from the start on: no sound waves
        sim.run(steps=steps)
        p = sim.pressure()
        jump.append(p[r < 0.4 * R].mean() - p[r > 1.6 * R].mean())
        assert np.abs(sim.velocity()).max() < 3e-3 * (sigma / (1000 * R)) ** 0.5   # almost at rest
    print("jump R / sigma at the start and after 4000 steps", np.array(jump) * R / sigma)
    assert jump[1] == pytest.approx(sigma / R, rel=0.03)     # 0.93 without the factor of set_interface()
    assert 0 < jump[0] / jump[1] - 1 < 0.05                  # 3.4 %; -4 % without it in the start pressure


def test_a_bubble_starts_without_sound_waves():
    def shaking(**start):
        sim = box()
        sim.set_gravity((0, -G))
        sim.add_phase_field(**FLUIDS)
        sim.set_phase(distance=distance, **start)
        rise = []
        for _ in range(60):
            rise.append(sim.velocity()[1][sim.phase() < 0.5].mean())
            sim.run(steps=10)
        return np.abs(np.diff(rise, 2)).max()

    assert shaking() < 0.1 * shaking(pressure=lambda x, y: 1000 * G * (2 - y))     # of the heavy fluid alone


def test_heavy_fluid_below_light_fluid_stays_at_rest():
    # the start holds the pressure of the fluid above, whatever the order of the calls
    speed = []
    for gravity_last in (False, True):
        sim = box()
        if not gravity_last:
            sim.set_gravity((0, -G))
        sim.add_phase_field(**FLUIDS)
        sim.set_phase(distance=lambda x, y: 1.0 - y)
        if gravity_last:
            sim.set_gravity((0, -G))
        p = sim.pressure()
        assert p[0, 0] - p[0, -1] == pytest.approx(G * (1000 + 100), rel=0.03)      # rho g h of both layers, Pa
        sim.run(steps=500)
        speed.append(np.abs(sim.velocity()).max())
    assert speed[0] == pytest.approx(speed[1], rel=1e-6) and speed[0] < 1e-3 * sim.units.velocity
    sim = box()
    sim.set_gravity((0, -G))
    sim.add_phase_field(**FLUIDS)
    sim.set_phase(distance=lambda x, y: 1.0 - y, pressure=0.0)                      # from p = 0: sound waves
    sim.run(steps=500)
    assert np.abs(sim.velocity()).max() > 5 * speed[0]


def test_start_pressure_holds_the_uniform_force_too():
    # a force of 1000 G per volume carries the heavy fluid; the light one above it presses on the lid
    speed = []
    for force_last in (False, True):
        sim = box()
        sim.set_gravity((0, -G))
        sim.add_phase_field(**FLUIDS)
        if not force_last:
            sim.set_body_force(pressure_gradient=(0, 1000 * G))
        sim.set_phase(distance=lambda x, y: 1.0 - y)
        if force_last:
            sim.set_body_force(pressure_gradient=(0, 1000 * G))
        p = sim.pressure()
        assert p[0, -1] - p[0, 0] == pytest.approx(G * 900, rel=0.05)              # of the light layer, Pa
        sim.run(steps=500)
        speed.append(np.abs(sim.velocity()).max())
    assert speed[0] == pytest.approx(speed[1], rel=1e-6)
    assert speed[0] < 0.01 * G * sim.time                          # of the free fall: weak sound waves


def test_start_pressure_follows_new_fluids():
    sim = box()
    sim.set_gravity((0, -G))
    sim.add_phase_field(**FLUIDS)
    sim.set_phase(distance=lambda x, y: 1.0 - y)
    sim.add_phase_field(density=(100, 500), viscosity=0.01, surface_tension=24.5)
    p = sim.pressure()
    assert p[0, 0] - p[0, -1] == pytest.approx(G * (500 + 100), rel=0.03)


def test_a_phase_slightly_below_zero_starts():
    # as the phase of an earlier run: the density is cut off at that of the light fluid
    sim = box()
    sim.set_gravity((0, -G))
    sim.add_phase_field(density=(1, 1000), viscosity=0.01, surface_tension=1.96)
    phi = 0.5 + 0.5 * np.tanh(2 * distance(*np.meshgrid(*sim.coordinates(), indexing="ij")) / (4 * sim.units.dx))
    sim.set_phase(np.where(phi < 1e-3, -2e-3, phi))
    assert np.isfinite(sim.pressure()).all()
    sim.run(steps=20)
    assert np.isfinite(sim.velocity()).all()


def test_phase_as_array_or_function_and_the_defaults():
    a, b, c = box(), box(), box()
    dx = a.units.dx
    for sim in (a, b, c):
        sim.add_phase_field(density=(100, 1000), surface_tension=24.5)              # both with viscosity=0.01
    phi = lambda x, y: 0.5 + 0.5 * np.tanh(2 * distance(x, y) / (4 * dx))           # noqa: E731
    a.set_phase(distance=distance)
    b.set_phase(phi)
    c.set_phase(phi(*np.meshgrid(*c.coordinates(), indexing="ij")))
    for sim in (a, b, c):
        sim.run(steps=50)
    assert np.array_equal(a.phase(), b.phase()) and np.array_equal(a.phase(), c.phase())
    wide = box()
    wide.add_phase_field(**FLUIDS, width=6 * dx, mobility=0.01 * dx**2 / wide.units.dt)
    wide.set_phase(distance=lambda x, y: 1.0 - y)
    y = wide.coordinates()[1]
    assert np.allclose(wide.phase()[0], 0.5 + 0.5 * np.tanh((1.0 - y) / (3 * dx)), atol=1e-12)


def test_print_names_the_two_fluids():
    text = repr(bubble())
    for part in ("100 kg/m^3", "1000 kg/m^3", "24.5 N/m", "interface"):
        assert part in text


def test_errors_of_two_fluids_say_what_to_change():
    sim = box()
    with pytest.raises(ValueError, match="light fluid first"):
        sim.add_phase_field(density=(1000, 100), surface_tension=24.5)
    with pytest.raises(ValueError, match="light fluid first"):
        sim.add_phase_field(density=1000, surface_tension=24.5)
    with pytest.raises(RuntimeError, match="add_phase_field"):
        sim.set_phase(distance=distance)
    sim.add_phase_field(**FLUIDS)
    with pytest.raises(TypeError, match="distance"):
        sim.set_phase()
    with pytest.raises(ValueError, match="shape"):
        sim.set_phase(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="set_gravity"):                # a uniform force would float nothing
        sim.set_body_force(acceleration=(0, -G))
    sim.set_body_force(pressure_gradient=(10.0, 0.0))
    other = box()
    other.set_body_force(acceleration=(0, -G))
    with pytest.raises(ValueError, match="set_gravity"):
        other.add_phase_field(**FLUIDS)
    refined = box(refine=[((0.2, 0.4), (0.8, 1.6), 1)])
    with pytest.raises(NotImplementedError, match="refined"):
        refined.add_phase_field(**FLUIDS)
    with pytest.raises(NotImplementedError, match="walls or periodic"):  # an inlet would bring no phase
        sim.set_boundary("y-", "velocity", velocity=(0, 0.1))
    sim.set_boundary("y+", "wall", velocity=(0.1, 0))
    opened = box()
    opened.set_boundary("y+", "pressure")
    with pytest.raises(NotImplementedError, match="walls or periodic"):
        opened.add_phase_field(**FLUIDS)
    with pytest.raises(NotImplementedError, match="two fluids"):         # the phase is not in its state
        ecs.FlowMap(sim.solver)


def test_a_time_step_above_the_capillary_limit_is_reported():
    # water and air, 1 mm: the time step of 1 cm/s is far too long for the surface tension
    sim = lf.Simulation((4e-3, 4e-3), ref_length=1e-3, cells=16, ref_velocity=0.01, viscosity=1e-6,
                        density=1000.0, device="cpu")
    with pytest.warns(UnitsWarning, match="lattice_velocity"):
        sim.add_phase_field(density=(1.2, 1000.0), viscosity=(1.5e-5, 1e-6), surface_tension=0.072)


# ---- porous zones ---------------------------------------------------------------------------------
BED = np.array([(0, 0), (1, 0), (1, 0.5), (0, 0.5)])


def channel(refine=None):
    return lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=0.1, viscosity=0.01,
                         periodic=(True, False), collision="trt", refine=refine, device="cpu",
                         precision="double")


@pytest.mark.parametrize("refine", [None, [((0, 0), (1, 0.75), 1)]])
def test_porous_shape_is_the_solver_with_converted_values(refine):
    a, b = channel(refine), channel(refine)
    zone = a.add_geometry(BED, porosity=0.4, permeability=1e-3, forchheimer=0.5)
    dx = b.units.dx
    assert zone == b.solver.add_geometry(BED, scale=1 / dx, offset=b.origin, porosity=0.4,
                                         permeability=1e-3 / dx**2, forchheimer=0.5)
    for sim in (a, b):
        sim.set_body_force((0.01, 0.0))
        sim.run(steps=200)
    assert np.array_equal(a.velocity(), b.velocity())
    u = a.velocity()[0].mean(axis=0)
    n = len(u)
    assert u[: n // 4].mean() < 0.2 * u[5 * n // 8:].mean()                         # the bed slows the flow


def test_boundaries_come_before_a_porous_shape():
    # before 0.4.0 set_boundary erased a zone added through sim.solver without a message
    sim = channel()
    sim.add_geometry(BED, porosity=0.4, permeability=1e-3)
    with pytest.raises(RuntimeError, match="set the boundaries before"):
        sim.set_boundary("y-", "wall")
    sim = channel()
    sim.solver.add_geometry(BED, scale=32, offset=sim.origin, porosity=0.4, permeability=1.0)
    with pytest.raises(RuntimeError, match="set the boundaries before"):
        sim.set_boundary("y-", "wall")
    assert (sim.solver.geometry >= 128).any()


def test_errors_of_a_porous_shape():
    sim = channel()
    with pytest.raises(ValueError, match=r"permeability \(m\^2\)"):
        sim.add_geometry(BED, porosity=0.4)
    with pytest.raises(ValueError, match="porosity"):
        sim.add_geometry(BED, permeability=1e-3)
    with pytest.raises(ValueError):
        sim.add_geometry(BED, porosity=0.4, permeability=1e-3, velocity=(0.1, 0))
