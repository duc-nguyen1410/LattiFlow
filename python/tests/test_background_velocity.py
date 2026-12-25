"""background_velocity of Simulation: start, holding force, perturbation, sponge, inlet."""
import numpy as np
import pytest

import lattiflow

pytestmark = pytest.mark.filterwarnings("ignore")

BAND = [((0.0, -2.0), (8.0, 2.0), 1)]


def shear(x, z):
    return np.tanh(z), 0.0


def layer(background=shear, refine=None, **options):
    sim = lattiflow.Simulation(x=(0, 8), y=(-8, 8), length=1.0, cells=8, velocity=1.0,
                               viscosity=0.05, density=1.0, periodic=(True, False),
                               refine=refine, background_velocity=background,
                               device="cpu", **options)
    sim.set_boundary("y-", "free_slip")
    sim.set_boundary("y+", "free_slip")
    return sim


@pytest.mark.parametrize("refine", [None, BAND])
def test_shear_layer_is_held(refine):
    sim = layer(refine=refine)
    assert np.abs(sim.velocity(total=False)).max() < 2e-4      # starts from the profile
    sim.run(4.0)
    held = np.abs(sim.velocity(total=False)).max()
    free = layer(background=None)
    x, z = free.coordinates()
    free.set_velocity(shear)
    free.run(4.0)
    smoothed = np.abs(free.velocity()[0] - np.tanh(z)).max()
    assert smoothed > 0.05
    assert held < 0.05 * smoothed


def test_perturbation_comes_on_top():
    sim = layer()
    sim.set_velocity(lambda x, z: (0.0 * x, 0.01 * np.cos(np.pi * x / 4)), total=False)
    x, z = np.meshgrid(*sim.coordinates(), indexing="ij")
    assert np.allclose(sim.velocity(total=False)[1], 0.01 * np.cos(np.pi * x / 4), atol=1e-4)
    assert np.allclose(sim.velocity()[0], np.tanh(z), atol=1e-4)


def test_perturbation_on_level_0_of_a_refined_grid():
    sim = layer(refine=BAND)
    assert sim.velocity(0, total=False).shape == sim.velocity(0).shape
    assert np.abs(sim.velocity(0, total=False)).max() < 2e-4


@pytest.mark.parametrize("refine", [None, [((0.0, -4.0), (8.0, 4.0), 1)]])
def test_no_perturbation_inside_a_body(refine):
    sim = layer(background=(0.3, 0.0), refine=refine)
    sim.add_geometry(lattiflow.circle((4.0, 0.0), 1.0))
    sim.run(steps=1)
    x, z = np.meshgrid(*sim.coordinates(), indexing="ij")
    inside = np.hypot(x - 4, z) < 0.8
    assert (sim.velocity(total=False)[:, inside] == 0).all()


def test_sponge_pulls_to_the_background():
    sim = layer()
    sim.set_velocity(lambda x, z: (0.2 + 0.0 * x, 0.0), total=False)
    x, z = np.meshgrid(*sim.coordinates(), indexing="ij")
    sim.set_sponge(np.where(z > 4, 2.0, 0.0))
    sim.run(3.0)
    u = sim.velocity(total=False)[0]
    assert np.abs(u[z > 6]).max() < 0.01
    assert u[z < 0].mean() == pytest.approx(0.2, abs=0.01)


def test_uniform_and_linear_profiles_need_no_force():
    assert not layer(background=(0.3, 0.0))._hold
    assert not layer(background=lambda x, z: (0.1 * z, 0.0))._hold
    assert layer()._hold


@pytest.mark.parametrize("refine", [None, BAND])
def test_sponge_on_a_scalar_with_a_curved_background(refine):
    """The sponge acts on the scalar in its layer only, and the flow is held."""
    sim = layer(refine=refine)
    sim.add_scalar(0.01)
    sim.set_scalar(1.0)
    z = np.meshgrid(*(sim.coordinates(level=0) if refine else sim.coordinates()), indexing="ij")[1]
    sim.set_sponge(np.where(z > 4, 2.0, 0.0), scalars=[0.0])
    sim.run(3.0)
    c = sim.scalar(0)
    z = np.meshgrid(*sim.coordinates(), indexing="ij")[1]
    assert c[z > 6].max() == pytest.approx(np.exp(-6.0), rel=0.01)   # exp(-rate t)
    assert np.abs(c[z < 0] - 1.0).max() < 1e-6
    assert np.abs(sim.velocity(total=False)).max() < 2e-3


def test_user_force_adds_to_the_holding_force():
    sim = layer()
    sim.set_body_force_field(acceleration=lambda x, z: (0.01 + 0.0 * x, 0.0))
    sim.set_velocity((0.0, 0.0), total=False)
    sim.run(4.0)
    x, z = np.meshgrid(*sim.coordinates(), indexing="ij")
    assert sim.velocity(total=False)[0].mean() == pytest.approx(0.04, rel=1e-3)
    sim.set_body_force_field()     # the holding force stays
    sim.run(4.0)
    assert np.abs(sim.velocity(total=False)[0] - 0.04).max() < 2e-3


@pytest.mark.parametrize("kind", ["velocity", "inlet"])
def test_inlet_takes_the_background(kind):
    sim = lattiflow.Simulation(x=(0, 4), y=(-2, 2), length=1.0, cells=8, velocity=1.0,
                               viscosity=0.05, density=1.0, periodic=(False, False),
                               background_velocity=lambda x, z: (1 + 0.2 * z, 0.0), device="cpu")
    sim.set_boundary("x-", kind)
    sim.set_boundary("x+", "pressure")
    sim.set_boundary("y-", "wall", velocity=(0.6, 0.0))
    sim.set_boundary("y+", "wall", velocity=(1.4, 0.0))
    sim.run(4.0)
    assert np.abs(sim.velocity(total=False)).max() < 0.02


def _couette(**kw):
    return lattiflow.Simulation(x=(0, 1), y=(-1, 1), ref_length=1.0, cells=8, ref_velocity=1.0,
                                viscosity=0.05, periodic=(True, False), device="cpu",
                                background_velocity=lambda x, y: (y, 0.0 * y), **kw)


def test_wall_of_the_fluctuation():
    """total=False: the wall carries the background, so the fluctuation is zero on it
    (plane Couette flow in fluctuation form); a velocity given comes on top."""
    a, b, c = _couette(), _couette(), _couette()
    for face, speed in (("y-", -1.0), ("y+", 1.0)):
        a.set_boundary(face, "wall", total=False)
        b.set_boundary(face, "wall", velocity=(speed, 0.0))
        c.set_boundary(face, "wall", velocity=(0.1, 0.0), total=False)
    for sim in (a, b):
        sim.run(2.0)
    assert np.array_equal(a.velocity(), b.velocity())
    assert np.abs(a.velocity(total=False)).max() < 1e-10
    c.run(40.0)    # both walls 0.1 faster: the whole fluctuation becomes 0.1
    assert np.abs(c.velocity(total=False)[0] - 0.1).max() < 1e-3


def test_fluctuation_as_an_array():
    sim = _couette()
    du = 0.01 * np.random.default_rng(0).standard_normal((2, *sim.shape))
    sim.set_velocity(du, total=False)
    assert np.abs(sim.velocity(total=False) - du).max() < 1e-12
    assert np.abs(sim.velocity()[0] - du[0] - sim.coordinates()[1]).max() < 1e-12


def test_wall_of_the_fluctuation_errors():
    sim = lattiflow.Simulation(x=(0, 4), y=(-1, 1), ref_length=1.0, cells=8, ref_velocity=1.0,
                               viscosity=0.05, periodic=(False, False), device="cpu",
                               background_velocity=lambda x, y: (y, 0.0 * y))
    with pytest.raises(ValueError, match="varies along"):
        sim.set_boundary("x-", "wall", total=False)
    with pytest.raises(ValueError, match="wall"):
        sim.set_boundary("x+", "pressure", total=False)
    plain = lattiflow.Simulation(x=(0, 1), y=(-1, 1), ref_length=1.0, cells=8, ref_velocity=1.0,
                                 viscosity=0.05, periodic=(True, False), device="cpu")
    with pytest.raises(ValueError, match="background_velocity"):
        plain.set_boundary("y-", "wall", total=False)


def test_errors():
    with pytest.raises(ValueError, match="background_velocity"):
        layer(background=(1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="components"):
        layer(background=lambda x, z: (np.tanh(z),))
    with pytest.raises(ValueError, match="background_velocity"):
        layer(background=None).set_velocity((0.1, 0.0), total=False)
