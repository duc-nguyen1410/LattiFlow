"""Simulation.add_noise: size, seed, no divergence, walls, levels, what stays."""
import numpy as np
import pytest

import lattiflow

pytestmark = pytest.mark.filterwarnings("ignore")

BOX = [((0.0, 1.0), (4.0, 3.0), 1)]


def box(refine=None, periodic=(True, False), size=(4.0, 4.0), scalars=0, **options):
    sim = lattiflow.Simulation(size=size, length=1.0, cells=16, velocity=1.0, viscosity=0.05,
                               density=1.0, periodic=periodic, refine=refine, device="cpu", **options)
    for _ in range(scalars):
        sim.add_scalar(0.05)
    return sim


def rms(a):
    return np.sqrt((a**2).mean())


def test_size_and_seed():
    runs = []
    for seed in (1, 1, 2):
        sim = box(scalars=2)
        sim.add_noise(velocity=0.01, scalars=[0.1, 0.2], seed=seed)
        runs.append((sim.velocity(), sim.scalar(0), sim.scalar(1)))
    u, a, b = runs[0]
    assert rms(np.sqrt((u**2).sum(0))) == pytest.approx(0.01, rel=1e-3)
    assert rms(a) == pytest.approx(0.1, rel=1e-6) and rms(b) == pytest.approx(0.2, rel=1e-6)
    assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 0.2       # each scalar its own noise
    assert all(np.array_equal(p, q) for p, q in zip(runs[0], runs[1]))
    assert not np.allclose(runs[0][0], runs[2][0])


@pytest.mark.parametrize("size", [(4.0, 4.0), (2.0, 2.0, 2.0)])
def test_velocity_noise_has_no_divergence(size):
    sim = box(size=size, periodic=(True,) * len(size))
    sim.add_noise(velocity=0.01)
    u = sim.velocity()
    div = sum(np.roll(c, -1, i) - np.roll(c, 1, i) for i, c in enumerate(u))
    assert np.abs(div).max() < 1e-12
    assert np.abs(u.mean(axis=tuple(range(1, u.ndim)))).max() < 1e-12


def test_fades_at_walls_and_keeps_the_start():
    sim = box(scalars=1)
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    sim.set_velocity(np.stack([0.1 * y, 0.0 * y]))
    sim.set_scalar(y, 0)
    sim.add_noise(velocity=0.01, scalars=0.01)
    du, dc = sim.velocity() - np.stack([0.1 * y, 0.0 * y]), sim.scalar(0) - y
    assert rms(dc) == pytest.approx(0.01, rel=1e-6)
    assert rms(np.sqrt((du**2).sum(0))) == pytest.approx(0.01, rel=1e-3)
    assert np.abs(du[:, :, 0]).max() < 1e-3 and np.abs(dc[:, 0]).max() < 2e-3
    untouched = box(scalars=1)
    untouched.add_noise(scalars=0.01)
    assert np.abs(untouched.velocity()).max() < 1e-12


def test_same_noise_on_every_level():
    plain, fine = box(scalars=1), box(refine=BOX, scalars=1)
    for sim in (plain, fine):
        sim.set_scalar(1.0, 0)
        sim.add_noise(velocity=0.01, scalars=0.1, seed=3)
    # level 0 against the uniform grid: equal outside the box; inside, where the fine
    # cells are averaged, the interpolation takes a little off
    coarse = fine.level_map(level=0) == 0
    assert 0.2 < coarse.mean() < 0.8
    for a, b in ((plain.velocity(), fine.velocity(level=0)),
                 ((plain.scalar(0) - 1)[None], (fine.scalar(0, level=0) - 1)[None])):
        assert np.abs((a - b)[:, coarse]).max() < 1e-12
        assert rms((a - b)[:, ~coarse]) < 0.15 * rms(a[:, ~coarse])
    c = fine.scalar(0) - 1                                          # no jump at a level edge
    edge = [np.abs(np.diff(c, axis=1))[:, j].max() for j in (31, 95)]
    assert max(edge) < 2 * np.abs(np.diff(plain.scalar(0), axis=1)).max()
    fine.run(steps=20)
    assert np.isfinite(fine.velocity()).all()


def test_body_force_and_levels_add_nothing_else():
    for refine in (None, BOX):
        sim = box(refine=refine)
        sim.set_body_force(acceleration=(1.0, 0.0))
        before = sim.velocity().mean(axis=(1, 2))
        sim.add_noise(velocity=0.01)
        assert np.abs(sim.velocity().mean(axis=(1, 2)) - before).max() < 1e-4


@pytest.mark.parametrize("refine", [None, BOX])
def test_scalar_without_noise_keeps_its_values(refine):
    sim = box(refine=refine, scalars=1)
    x, y = np.meshgrid(*sim.coordinates(0), indexing="ij")
    sim.set_scalar(y, 0)
    before = sim.scalar(0)
    sim.add_noise(velocity=0.01)
    assert np.abs(sim.scalar(0) - before).max() < 1e-12


def test_starts_little_sound():
    sim = box(periodic=(True, True))
    sim.add_noise(velocity=0.01)
    sim.run(steps=40)
    swirl = rms(sim.pressure()) / (1.0 * 0.01**2)
    other = box(periodic=(True, True))
    other.set_velocity(0.01 / np.sqrt(2) * np.random.default_rng(0).standard_normal((2, *other.shape)))
    other.run(steps=40)
    assert swirl < 0.1 * rms(other.pressure()) / (1.0 * 0.01**2)


def test_errors():
    with pytest.raises(ValueError, match="one entry per scalar"):
        box(scalars=2).add_noise(scalars=[0.1])
    with pytest.raises(ValueError, match="one entry per scalar"):
        box().add_noise(scalars=0.1)
    with pytest.raises(ValueError, match=">= 0"):
        box().add_noise(velocity=-0.1)
