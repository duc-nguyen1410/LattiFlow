"""Reactions of scalars (set_reaction): formulas recorded from Python and ready laws."""
import math

import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def solver(device, shape=(16, 8), n=1, precision="double", velocity=(0.02, -0.01), D=0.02):
    s = lf.Solver(shape, tau=0.8, device=device, precision=precision)
    s.set_uniform(1.0, velocity + (0.0,) * (len(shape) - 2))
    for _ in range(n):
        s.add_scalar(D)
    return s


def logistic(c0, rt):
    return c0 * np.exp(rt) / (1 - c0 + c0 * np.exp(rt))


@pytest.mark.parametrize("shape", [(6, 4), (4, 4, 4)])
def test_logistic_is_second_order(device, shape):
    errors = []
    for steps in (20, 40, 80):
        r = 4.0 / steps
        s = solver(device, shape)
        s.set_scalar(0.1)
        s.set_reaction(0, lambda c0: r * c0 * (1 - c0))
        np.testing.assert_allclose(s.scalar(), 0.1, rtol=0, atol=1e-14)  # no jump
        s.run(steps)
        c = s.scalar()
        assert np.ptp(c) < 1e-13
        errors.append(abs(c.flat[0] - logistic(0.1, 4.0)))
    assert errors[2] < 1e-4
    assert math.log2(errors[0] / errors[1]) > 1.85 and math.log2(errors[1] / errors[2]) > 1.9


def test_order_of_calls(device):
    """Value first or reaction first: the same run."""
    x = np.arange(16)[:, None] * np.ones((1, 8))
    start = 0.5 + 0.2 * np.sin(2 * np.pi * x / 16)
    out = []
    for first in (True, False):
        s = solver(device)
        if first:
            s.set_scalar(start)
        s.set_reaction(0, lambda c0: 0.01 * c0 * (1 - c0))
        if not first:
            s.set_scalar(start)
        s.run(50)
        out.append(s.scalar())
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-13)


def test_decay_of_a_wave(device):
    """A linear decay is exp(-k t) times the run without it, up to second order."""
    errors = []
    for n in (16, 32):
        x = np.arange(n)[:, None] * np.ones((1, 4))
        steps, k = n * n // 4, 1.0 / (n * n // 4)
        runs = []
        for react in (False, True):
            s = solver(device, (n, 4), velocity=(0.32 / n, 0.0), D=0.05)
            s.set_scalar(1.0 + 0.5 * np.sin(2 * np.pi * x / n))
            if react:
                s.set_reaction(0, lf.reactions.decay(k))
            s.run(steps)
            runs.append(s.scalar())
        errors.append(np.abs(runs[1] - math.exp(-1.0) * runs[0]).max())
    assert errors[0] < 2e-3 and errors[1] < errors[0] / 3.5


@pytest.mark.parametrize("precision", ["double", "single"])
def test_laws_are_their_formulas(device, precision):
    laws = [
        (lf.reactions.decay(0.01), lambda c0: -0.01 * c0),
        (lf.reactions.logistic(0.02, 2.0), lambda c0: 0.02 * c0 * (1 - c0 / 2.0)),
        (lf.reactions.michaelis_menten(0.01, 0.3), lambda c0: -0.01 * c0 / (0.3 + c0)),
        (lf.reactions.second_order(-0.02, "c0", 1), lambda c0, c1: -0.02 * c0 * c1),
    ]
    y = np.arange(8)[None, :] * np.ones((16, 1))
    for law, formula in laws:
        out = []
        for reaction in (law, formula):
            s = solver(device, n=2, precision=precision)
            s.set_scalar(1.0 + 0.3 * np.cos(2 * np.pi * y / 8), 0)
            s.set_scalar(0.7, 1)
            s.set_reaction(0, reaction)
            s.run(60)
            out.append(s.scalar(0))
        assert np.abs(out[0] - 1.0).max() > 0.05
        np.testing.assert_allclose(out[0], out[1], rtol=0, atol=1e-13 if precision == "double" else 2e-5)


def test_two_reactants_and_product(device):
    """a + b -> p with rate k a b: a + p and b + p are kept, and the exact a(t)."""
    s = solver(device, n=3)
    for i, v in enumerate((1.0, 0.5, 0.0)):
        s.set_scalar(v, i)
    k, steps = 0.01, 200
    s.set_reaction(0, lambda c0, c1: -k * c0 * c1)
    s.set_reaction(1, lf.reactions.second_order(-k, 0, 1))
    s.set_reaction(2, lf.reactions.second_order(k, "c0", "c1"))
    s.run(steps)
    a, b, p = (s.scalar(i) for i in range(3))
    np.testing.assert_allclose(a + p, 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b + p, 0.5, rtol=0, atol=1e-12)
    e = math.exp(-0.5 * k * steps)  # a0 - b0 = 0.5
    np.testing.assert_allclose(b, 0.25 * e / (1 - 0.5 * e) , rtol=1e-4)
    assert s.total_scalar(2) == pytest.approx(p.sum(), rel=1e-12)


def test_with_the_other_sources(device):
    """dC/dt = q - k C - s (C - 2) by rate, reaction and sponge: the steady value 2. Two evaluations of
    the reaction leave an error of second order in the time step."""
    errors = []
    for dt in (1.0, 0.5):
        s = solver(device)
        s.set_scalar(1.0)
        s.set_reaction(0, lf.reactions.decay(0.01 * dt))
        s.set_scalar_source(0, rate=0.02 * dt)
        s.set_sponge(np.full(s.shape, 0.03 * dt), velocity=(0.02, -0.01), scalars=[2.0])
        np.testing.assert_allclose(s.scalar(), 1.0, rtol=0, atol=1e-13)
        s.run(int(1500 / dt))
        assert np.ptp(s.scalar()) < 1e-12
        errors.append(abs(s.scalar().flat[0] - 2.0))
    assert errors[0] < 1e-4 and errors[1] < errors[0] / 3.8


def test_change_and_remove(device):
    s = solver(device, n=2)
    s.set_scalar(0.4, 0)
    s.set_scalar(0.6, 1)
    s.set_reaction(0, lambda c0, c1: 0.1 * c1)
    s.run(3)
    before = s.scalar(0)
    s.set_reaction(0, lambda c0, c1: -0.2 * c0)
    np.testing.assert_allclose(s.scalar(0), before, rtol=0, atol=1e-13)
    s.set_scalar(0.9, 1)  # a scalar that the formula reads
    np.testing.assert_allclose(s.scalar(0), before, rtol=0, atol=1e-13)
    s.set_reaction(0, None)
    np.testing.assert_allclose(s.scalar(0), before, rtol=0, atol=1e-13)
    s.run(5)
    np.testing.assert_allclose(s.scalar(0), before, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.scalar(1), 0.9, rtol=0, atol=1e-13)


def test_checkpoint(device, tmp_path):
    x = np.arange(16)[:, None] * np.ones((1, 8))

    def new():
        s = solver(device)
        s.set_scalar(0.5 + 0.2 * np.sin(2 * np.pi * x / 16))
        s.set_reaction(0, lambda c0: 0.05 * np.exp(-c0) * c0)
        return s

    a, b = new(), new()
    a.run(40)
    b.run(17)
    b.save_checkpoint(str(tmp_path / "c.lfc"))
    c = new()
    c.load_checkpoint(str(tmp_path / "c.lfc"))
    c.run(23)
    np.testing.assert_array_equal(a.scalar(), c.scalar())


def test_every_operation(device):
    """One step from rest at a uniform value: C grows by the rate, up to its change in the step."""
    f = {
        "arith": lambda c, x, y: (c + 2) * 3 - 1 / c + 2 ** c - c ** 1.5 + c ** 2 - (-c),
        "functions": lambda c, x, y: np.exp(-c) + np.log(c) + np.sqrt(c) + np.sin(c) * np.cos(c)
        + np.tanh(c) + np.abs(c - 1) + np.square(c + 1),
        "choice": lambda c, x, y: np.where(c > 0.2, np.minimum(c, 0.25), 9.0)
        + np.where(c <= 0.2, 9.0, np.maximum(c, 0.5)) + (c >= 0.3) + (c < 0.3),
        "position": lambda c, x, y: 0.1 * x - 0.3 * y,
    }
    xi, yi = np.meshgrid(np.arange(16.0), np.arange(8.0), indexing="ij")
    for name, g in f.items():
        s = solver(device, velocity=(0.0, 0.0), D=1e-9)
        s.set_scalar(0.3)
        s.set_reaction(0, lambda c0, x, y: 1e-7 * g(c0, x, y))
        s.run(1)
        want = g(np.float64(0.3), xi, yi) * np.ones(s.shape)
        inner = (slice(1, -1), slice(1, -1))  # the position jumps at the periodic edges
        np.testing.assert_allclose(((s.scalar() - 0.3) / 1e-7)[inner], want[inner], rtol=0, atol=2e-5,
                                   err_msg=name)


def test_units_names_and_walls(device):
    """Simulation: SI units, names, position in metres with wall layers."""
    sim = lf.Simulation((2.0, 1.0), cells=16, ref_length=1.0, ref_velocity=1.0, viscosity=0.05,
                        periodic=(False, False), device=device)
    sim.add_scalar(0.02, name="food")
    sim.add_scalar(0.02, name="cells")
    sim.set_scalar(1.0, "food")
    sim.set_scalar(0.2, "cells")
    sim.set_reaction("cells", lambda cells, food: 0.5 * cells * food)
    sim.set_reaction("food", lambda x, y: 0.1 * x + 0.01 * y)
    assert "reaction: a formula" in repr(sim) + str(sim)
    steps = 40
    sim.run(steps=steps)
    t = steps * sim.units.dt
    x, y = np.meshgrid(*sim.coordinates(), indexing="ij")
    rate = 0.1 * x + 0.01 * y
    food = 1.0 + rate * t
    inner = (slice(4, -4), slice(4, -4))  # away from the walls a linear profile does not diffuse
    np.testing.assert_allclose(sim["food"][inner], food[inner], rtol=0, atol=2e-4 * t)
    np.testing.assert_allclose(sim["cells"][inner], (0.2 * np.exp(0.5 * (t + rate * t * t / 2)))[inner], rtol=1e-3)
    sim.set_reaction("cells", lf.reactions.logistic(2.0))
    assert "logistic(r=2, capacity=1)" in repr(sim) + str(sim)


def test_errors():
    s = solver("cpu")
    for f, error, text in (
            (lambda c0: 1.0 if c0 > 0 else 0.0, TypeError, "np.where"),
            (lambda c0: math.exp(c0), TypeError, "np.exp"),
            (lambda c0: np.arctan(c0), TypeError, "arctan"),
            (lambda c0: c0 * np.ones(3), TypeError, "array"),
            (lambda c0: np.where(c0 == 1, 0, 1), TypeError, "=="),
            (lambda T: T, ValueError, "'T'"),
            (lambda c0: float("nan") * c0, ValueError, "finite"),
            (3.0, TypeError, "function")):
        with pytest.raises(error, match=text):
            s.set_reaction(0, f)
    with pytest.raises(ValueError, match="at most 64"):
        s.set_reaction(0, lambda c0: sum(c0 * k for k in range(1, 30)))
    with pytest.raises(ValueError, match="nested"):
        s.set_reaction(0, lambda c0: 1 + (2 + (3 + (4 + (5 + (6 + (7 + (8 + (9 + c0)))))))))
    with pytest.raises(IndexError):
        s.set_reaction(1, lambda c0: c0)
    s.set_scalar(1.0)
    s.run(3)
    np.testing.assert_allclose(s.scalar(), 1.0, rtol=0, atol=1e-13)  # none of them was set
    s.set_reaction(0, lambda c0: 0.1 * c0)
    with pytest.raises(RuntimeError, match="reaction"):
        s.add_scalar(0.01, scheme="weno5")
    f = solver("cpu", n=0)
    f.add_scalar(0.01, scheme="weno5")
    with pytest.raises(RuntimeError, match="finite-volume"):
        f.set_reaction(0, lambda c0: c0)


def test_not_supported_yet():
    from lattiflow import ecs
    s = solver("cpu")
    s.set_reaction(0, lambda c0: 0.1 * c0)
    with pytest.raises(NotImplementedError, match="set_reaction"):
        ecs.FlowMap(s)
    sim = lf.Simulation((1.0, 1.0), cells=32, ref_length=1.0, ref_velocity=1.0, viscosity=0.05,
                        refine=[((0.25, 0.25), (0.75, 0.75), 1)], device="cpu")
    sim.add_scalar(0.01, name="c")
    with pytest.raises(NotImplementedError, match="refined"):
        sim.set_reaction("c", lambda c: c)
