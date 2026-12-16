"""Simulation.add_scalar with a background gradient and a source
(docs/units-guide.md, docs/source-sponge-guide.md): the same fields, bit for
bit, as the calls of set_scalar_source that they stand for; the whole field
scalar(i, total=True); the conversion to lattice units with a cell size and
a time step that are not 1."""
import numpy as np
import pytest

import lattiflow

G = (0.0, 40.0)             # background gradient, K/m
BETA = 2.0e-3               # expansion, 1/K


def box(source_call=None, **scalar):
    """A doubly periodic box of 0.2 m x 0.1 m in SI units (dx = 6.25 mm,
    dt = 15.625 ms), driven along x, with a buoyant scalar. ``source_call``:
    arguments of set_scalar_source, called where add_scalar sets its source
    (right after the scalar is added)."""
    sim = lattiflow.Simulation(x=(-0.1, 0.1), y=(0.0, 0.1), length=0.1, cells=16, velocity=0.02,
                               viscosity=2.0e-5, density=1000.0, device="cpu")
    sim.set_body_force(acceleration=(1.0e-3, 0.0))
    t = sim.add_scalar(1.0e-5, buoyancy=(0.0, 9.81 * BETA), **scalar)
    if source_call is not None:
        sim.set_scalar_source(t, **source_call)
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    sim.set_scalar(0.2 * np.sin(2 * np.pi * x / 0.2) * np.cos(2 * np.pi * y / 0.1), t)
    return sim, t


def same(a, b, t):
    a.run(steps=200), b.run(steps=200)
    assert np.abs(a.velocity()[1]).max() > 1e-5 and np.abs(a.scalar(t)).max() > 0.05
    return np.array_equal(a.scalar(t), b.scalar(t)) and np.array_equal(a.velocity(), b.velocity())


def test_background_gradient_is_the_velocity_term_of_the_source():
    (a, t), (b, _) = box(background_gradient=G), box(dict(velocity=(-G[0], -G[1])))
    assert same(a, b, t)
    (c, _) = box()                       # and it does something: without it the field differs
    c.run(steps=200)
    assert np.abs(c.scalar(t) - a.scalar(t)).max() > 1e-3


def test_source_number_and_array():
    (a, t), (b, _) = box(source=0.05), box(dict(rate=0.05))
    assert same(a, b, t)
    q = 0.05 * np.random.default_rng(1).random(a.shape)
    (a, t), (b, _) = box(source=q), box(dict(field=q))
    assert same(a, b, t)
    (a, t), (b, _) = box(background_gradient=G, source=q), \
        box(dict(velocity=(-G[0], -G[1]), field=q))
    assert same(a, b, t)


def test_total_adds_the_background():
    sim, t = box(background_gradient=(15.0, 40.0))
    sim.run(steps=50)
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    whole = sim.scalar(t, total=True)
    assert np.array_equal(whole, sim.scalar(t) + 15.0 * x + 40.0 * y)
    assert x[0, 0] == -0.1 + 0.1 / 32 and y[0, 0] == 0.1 / 32     # the coordinates of the domain
    assert np.ptp(whole) > 5.0                       # 15 K/m x 0.2 m + 40 K/m x 0.1 m and more
    plain, t = box()
    assert np.array_equal(plain.scalar(t, total=True), plain.scalar(t))   # no background


def test_conversion_to_lattice_units():
    """Against the Solver in lattice units, with the numbers worked out
    here: dx = 0.1 / 16 m, dt = 0.05 dx / 0.02 s."""
    dx = 0.1 / 16
    dt = 0.05 * dx / 0.02
    sim, t = box(background_gradient=G, source=0.05)
    s = lattiflow.Solver((32, 16), tau=sim.units.tau, device="cpu")
    s.body_force = sim.solver.body_force
    i = s.add_scalar(1.0e-5 * dt / dx**2, expansion=1.0)
    s.gravity = sim.solver.gravity
    # per step: rate dt; the term -G . u with u = u_lattice dx / dt, times dt: -G dx
    s.set_scalar_source(i, rate=0.05 * dt, velocity=(-G[0] * dx, -G[1] * dx))
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    s.set_scalar(0.2 * np.sin(2 * np.pi * x / 0.2) * np.cos(2 * np.pi * y / 0.1), i)
    sim.run(steps=200), s.run(200)
    assert np.array_equal(sim.solver.scalar(t), s.scalar(i))
    assert np.array_equal(sim.solver.velocity(), s.velocity())
    assert np.abs(s.scalar(i)).max() > 0.05


def test_set_scalar_source_keeps_the_background_and_replaces_the_source():
    # a later call replaces the rate 0.05 and keeps the term of the background
    (a, t), (b, _) = box(dict(rate=0.02, velocity=(3.0, 0.0)), background_gradient=G,
                         source=0.05), \
        box(dict(rate=0.02, velocity=(3.0 - G[0], -G[1])))
    assert same(a, b, t)
    (a, t), (b, _) = box({}, background_gradient=G, source=0.05), box(background_gradient=G)
    assert same(a, b, t)                                        # the defaults remove the source


def test_print_names_the_background_and_the_source():
    sim, t = box(background_gradient=G, source=0.05)
    text = str(sim)
    assert "scalar 0: the perturbation about a background with gradient (0.0, 40.0) per m; " \
        "source: uniform rate 0.05" in text
    sim.set_scalar_source(t)
    assert str(sim).endswith("scalar 0: the perturbation about a background with gradient "
                             "(0.0, 40.0) per m")
    plain, t = box()
    assert "scalar" not in str(plain)                           # as before
    plain.set_scalar_source(t, field=np.ones(plain.shape))
    assert str(plain).endswith("scalar 0: source: a rate per cell")


def test_errors():
    with pytest.raises(ValueError, match="background_gradient must be 2 finite numbers"):
        box(background_gradient=(0.0, 1.0, 0.0))
    with pytest.raises(ValueError, match=r"source must be a number or an array of shape "
                                         r"\(32, 16\)"):
        box(source=np.zeros((4, 4)))
    refined = lattiflow.Simulation(x=(0.0, 0.2), y=(0.0, 0.1), length=0.1, cells=16,
                                   velocity=0.02, viscosity=2.0e-5, density=1000.0,
                                   device="cpu", refine=[])
    assert refined.add_scalar(1.0e-5) == 0


def test_background_on_a_refined_grid_without_boxes_is_the_uniform_run():
    """refine=[] with a background gradient and a source gives the fields of the uniform run."""
    def run(**kw):
        sim = lattiflow.Simulation(x=(0.0, 0.2), y=(0.0, 0.1), length=0.1, cells=16,
                                   velocity=0.02, viscosity=2.0e-5, density=1000.0,
                                   device="cpu", **kw)
        t = sim.add_scalar(1.0e-5, buoyancy=(0.0, 0.5), background_gradient=G, source=0.05)
        x, y = sim.coordinates()
        sim.set_scalar(0.1 * np.sin(2 * np.pi * x[:, None] / 0.2) * np.ones_like(y)[None, :], t)
        sim.run(steps=40)
        return sim.scalar(t), sim.scalar(t, total=True), sim.velocity()
    for a, b in zip(run(), run(refine=[])):
        assert np.abs(a - b).max() < 1.0e-12 * max(1.0, np.abs(a).max())
