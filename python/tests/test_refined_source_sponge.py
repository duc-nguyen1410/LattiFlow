"""Scalar source terms and sponge layers of RefinedSolver through the Python API."""
import numpy as np
import pytest

import lattiflow


def own(sim, field, level):
    """Values of the cells that `level` owns (each cell at its own resolution)."""
    return field[..., sim.level_map(level) == level]


def test_constant_and_velocity_source_one_level():
    s = lattiflow.RefinedSolver((32, 16), device="cpu")
    a = s.add_scalar(0.05)
    b = s.add_scalar(0.02)
    s.build()
    s.set_uniform(1.0, (0.02, -0.01))
    s.set_scalar_source(a, rate=1e-3)
    s.set_scalar_source(b, velocity=(0.5, 0.25))
    s.set_scalar(0.5, a)
    s.set_scalar(0.5, b)
    s.run(200)
    np.testing.assert_allclose(s.scalar(a), 0.5 + 200 * 1e-3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(s.scalar(b), 0.5 + 200 * (0.5 * 0.02 - 0.25 * 0.01), rtol=0, atol=1e-12)
    assert s.total_scalar(a) == pytest.approx(32 * 16 * 0.7, abs=1e-9)


def regular_and_refined(shape, refine=()):
    """The same channel on Solver and on RefinedSolver: walls in the bottom and top rows."""
    reg = lattiflow.Solver(shape, tau=0.8, device="cpu")
    ref = lattiflow.RefinedSolver(shape, tau=0.8, device="cpu")
    for s in (reg, ref):
        assert s.add_boundary("wall", scalar=0.0) == 1
        s.add_scalar(0.05)
        s.add_scalar(0.02)
    ids = np.zeros(shape, np.uint8)
    ids[:, 0] = ids[:, -1] = 1
    reg.geometry = ids
    ref.build(lambda x, y: ((y < 1) | (y > shape[1] - 1)).astype(np.uint8), refine=refine)
    return reg, ref


def test_one_level_equals_solver_with_arrays():
    # every kind of input of Solver, given as the same arrays on the level-0 grid
    shape = (64, 32)
    reg, ref = regular_and_refined(shape)
    x, y = np.meshgrid(np.arange(64) + 0.5, np.arange(32) + 0.5, indexing="ij")
    rate = lattiflow.sponge_ramp(shape, {"x+": 12}, rate=0.05)
    target = np.zeros((2,) + shape)
    target[0] = 0.01 * y / 32
    q = 2e-4 * np.exp(-((x - 20) ** 2 + (y - 16) ** 2) / 18)
    for s in (reg, ref):
        s.body_force = (2e-6, 0.0)
        s.set_sponge(rate, velocity=target, scalars=[0.2, 0.1 + 0.01 * y])
        s.set_scalar_source(0, rate=1e-5, velocity=(0.05, -0.02), field=q)
        s.set_uniform(1.0, (0.005, 0.0))
        s.set_scalar(0.3, 0)
        s.set_scalar(0.4, 1)
        s.set_scalar_source(1, rate=-2e-5)
        s.run(150)
        s.set_scalar_source(0, rate=3e-5)        # replaces the source of scalar 0
        s.run(150)
    np.testing.assert_allclose(ref.velocity(0), reg.velocity(), rtol=0, atol=1e-12 * 0.01)
    np.testing.assert_allclose(ref.scalar(0, 0), reg.scalar(0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ref.scalar(1, 0), reg.scalar(1), rtol=0, atol=1e-12)


def test_function_input_equals_array_input_one_level():
    def build(as_function):
        s = lattiflow.RefinedSolver((32, 32), device="cpu")
        s.add_scalar(0.05)
        s.build()
        rate = lambda x, y: 0.02 + 0.001 * x                                    # noqa: E731
        ut = lambda x, y: (0.01 * np.sin(2 * np.pi * y / 32), 0.0 * x)          # noqa: E731
        ct = lambda x, y: 0.5 + 0.01 * y                                        # noqa: E731
        q = lambda x, y: 1e-4 * np.cos(2 * np.pi * x / 32)                      # noqa: E731
        if as_function:
            s.set_sponge(rate, velocity=ut, scalars=[ct])
            s.set_scalar_source(0, field=q)
        else:
            x, y = np.meshgrid(np.arange(32) + 0.5, np.arange(32) + 0.5, indexing="ij")
            s.set_sponge(rate(x, y), velocity=np.array(ut(x, y)), scalars=[ct(x, y)])
            s.set_scalar_source(0, field=q(x, y))
        s.run(40)
        return s

    a, b = build(True), build(False)
    np.testing.assert_allclose(a.velocity(), b.velocity(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(a.scalar(), b.scalar(), rtol=0, atol=1e-14)
    assert np.abs(a.velocity()[0]).max() > 1e-3          # the sponge drives the flow


def two_levels():
    """Periodic box 64 x 32, the left half on level 1."""
    s = lattiflow.RefinedSolver((64, 32), tau=0.8, device="cpu")
    s.add_scalar(0.05)
    s.add_scalar(0.02)
    s.build(refine=[((0, 0), (32, 32), 1)])
    assert s.num_levels == 2
    return s


@pytest.mark.parametrize("force", [False, True])
def test_two_levels_force_and_source_balanced_by_the_sponge(force):
    # u = ut + F / sigma and C = Ct + Q / sigma: steady and uniform on both
    # levels only if force, source and rate are scaled alike per level.
    # Without a force the scalars start exactly steady. With one, set_scalar
    # starts them with a flux that lacks the half sponge force (as on Solver),
    # which leaves a transient at the interface: 2e-9 of C after 200 steps.
    s = two_levels()
    sigma, f, ut = 0.02, np.array([1e-5, -5e-6]) * force, np.array([0.01, 0.005])
    u = ut + f / sigma
    g = np.array([0.02, 0.01])
    c0, c1 = 0.3 + 1e-4 / sigma, -0.1 + g @ u / sigma
    s.body_force = f
    s.set_sponge(np.full(s.shape, sigma), velocity=ut, scalars=[0.3, -0.1])
    s.set_scalar_source(0, rate=1e-4)
    s.set_scalar_source(1, velocity=g)
    s.set_uniform(1.0, u)
    s.set_scalar(c0, 0)
    s.set_scalar(c1, 1)
    s.run(200)
    for level in (0, 1):
        v = own(s, s.velocity(level), level)
        np.testing.assert_allclose(v[0], u[0], rtol=1e-12)
        np.testing.assert_allclose(v[1], u[1], rtol=1e-12)
        np.testing.assert_allclose(own(s, s.scalar(0, level), level), c0, rtol=1e-8 if force else 1e-12)
        np.testing.assert_allclose(own(s, s.scalar(1, level), level), c1, rtol=1e-8 if force else 1e-12)


def test_two_levels_uniform_source_and_sponge_rates():
    # away from the interface (x = 0 and 32): the exact factors of each level
    s = two_levels()
    r, q, ut, u0, ct, c0, n = 0.05, 1e-3, 0.01, 0.03, 0.2, 1.0, 8
    s.set_sponge(lambda x, y: r + 0 * x, velocity=(ut, 0.0), scalars=[ct, None])
    s.set_scalar_source(1, rate=q)
    s.set_uniform(1.0, (u0, 0.0))
    s.set_scalar(c0, 0)
    s.set_scalar(c0, 1)
    s.run(n)
    factor = [((1 - r / 2) / (1 + r / 2)) ** n, ((1 - r / 4) / (1 + r / 4)) ** (2 * n)]
    for level, x in ((0, slice(44, 52)), (1, slice(24, 40))):    # 12 level-0 cells from the interface
        np.testing.assert_allclose(s.velocity(level)[0, x], ut + (u0 - ut) * factor[level], rtol=1e-12)
        np.testing.assert_allclose(s.scalar(0, level)[x], ct + (c0 - ct) * factor[level], rtol=1e-12)
        np.testing.assert_allclose(s.scalar(1, level)[x], c0 + q * n, rtol=1e-12)   # not relaxed
    # both are exp(-r t) to second order in r
    assert factor[0] == pytest.approx(np.exp(-r * n), rel=r**2 / 12 * r * n * 1.01)
    assert abs(factor[1] / np.exp(-r * n) - 1) < abs(factor[0] / np.exp(-r * n) - 1) / 3.9


def test_two_levels_source_parabola_across_the_interface():
    # uniform source between two walls at C = 0 (wall planes y = 1 and 31):
    # C = q / (2 D) (y - 1) (31 - y); the lower half is refined, so the
    # interface lies in the middle of the profile
    shape, D, H = (32, 32), 1.0 / 6.0, 30.0
    q0 = 8 * D / H**2
    errors = []
    for refine, field in (((), np.full(shape, q0)), ([((0, 0), (32, 16), 1)], np.full(shape, q0)),
                          ([((0, 0), (32, 16), 1)], lambda x, y: q0 + 0 * x)):
        s = lattiflow.RefinedSolver(shape, device="cpu")
        w = s.add_boundary("wall", scalar=0.0)
        s.add_scalar(D)
        s.build(lambda x, y: np.where((y < 1) | (y > 31), w, 0).astype(np.uint8), refine=refine)
        s.set_scalar_source(0, field=field)
        s.run(int(12 * H * H / (np.pi**2 * D)))
        e = 0.0
        for level in range(s.num_levels):
            y = (np.arange(32 << level) + 0.5) / (1 << level)
            exact = np.broadcast_to(q0 / (2 * D) * (y - 1) * (31 - y), (32 << level, 32 << level))
            mine = s.level_map(level) == level
            mine[:, : 1 << level] = mine[:, -(1 << level):] = False        # wall cells
            e = max(e, np.abs(s.scalar(0, level) - exact)[mine].max())
        errors.append(e)
    print("parabola errors (one level, two levels array, two levels function):", errors)
    assert errors[0] < 5e-4                             # one level: 3.7e-4 of C_max (half-way walls)
    # two levels: 6.8e-3. The level coupling carries C and its flux, not the
    # second moments of the scalar populations, so a profile with curvature at
    # the interface has an error there (a linear profile has none).
    assert errors[1] < 1e-2
    assert errors[2] == pytest.approx(errors[1], rel=1e-9)   # function input == array input



def test_two_levels_sponge_ramp_array_is_interpolated():
    # an array on the level-0 grid: level-0 cells get their value, finer cells
    # the value interpolated between the level-0 cell centres. A uniform flow
    # relaxed to rest in a ramp across the interface: the decay per cell
    # follows the local rate on both levels (first steps, before the cells mix)
    s = lattiflow.RefinedSolver((64, 32), tau=0.8, device="cpu")
    s.build(refine=[((32, 0), (64, 32), 1)])            # the layer x+ lies in the refined half
    rate = lattiflow.sponge_ramp(s.shape, {"x+": 16}, rate=0.1)
    s.set_sponge(rate)
    s.set_uniform(1.0, (0.0, 0.02))                     # along y: stays uniform in y
    s.run(1)
    v = s.velocity(1)[1, :, 5]                          # fine cells along x
    xf = (np.arange(128) + 0.5) / 2
    sig = np.interp(xf - 0.5, np.arange(64), rate[:, 0])
    expect = 0.02 * ((1 - sig / 4) / (1 + sig / 4)) ** 2
    np.testing.assert_allclose(v[100:126], expect[100:126], rtol=2e-4)   # inside the layer: 3.4e-5
    assert v[127] < 0.02 * 0.93 and v[70] == pytest.approx(0.02, rel=1e-12)


def test_sponge_constant_targets_and_removal():
    s = lattiflow.RefinedSolver((32, 16), device="cpu")
    s.add_scalar(0.05)
    s.add_scalar(0.05)
    s.build()
    sigma = 0.1
    s.set_sponge(np.full(s.shape, sigma), velocity=(0.01, 0.0), scalars=[0.25, None])
    s.set_uniform(1.0, (0.05, 0.02))
    s.set_scalar(1.0, 0)
    s.set_scalar(1.0, 1)
    s.run(50)
    f = ((1 - sigma / 2) / (1 + sigma / 2)) ** 50
    np.testing.assert_allclose(s.velocity()[0], 0.01 + 0.04 * f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.scalar(0), 0.25 + 0.75 * f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.scalar(1), 1.0, rtol=0, atol=1e-13)   # None: not relaxed
    s.set_sponge(None)                                                # remove it
    u = s.velocity().copy()
    s.run(20)
    # the flow keeps the last half step of the sponge force, then stays as it is
    np.testing.assert_allclose(s.velocity()[0], u[0] - 0.5 * sigma * 0.04 * f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.velocity()[1], u[1] - 0.5 * sigma * 0.02 * f, rtol=0, atol=1e-13)
    np.testing.assert_allclose(s.scalar(0), 0.25 + 0.75 * f, rtol=0, atol=1e-13)


def test_checkpoint_with_source_and_sponge(tmp_path):
    def build():
        s = lattiflow.RefinedSolver((64, 32), device="cpu")
        s.add_scalar(0.03, expansion=1.0)
        s.build(refine=[((16, 0), (48, 16), 1)])
        s.gravity = (0.0, -1e-4)
        s.set_scalar_source(0, rate=1e-4, velocity=(0.0, -0.01),
                            field=lambda x, y: 1e-4 * np.exp(-((x - 16) ** 2 + (y - 16) ** 2) / 20))
        s.set_sponge(lattiflow.sponge_ramp(s.shape, {"x+": 24}, rate=0.1), velocity=(0.01, 0.0),
                     scalars=[0.0])
        return s

    a = build()
    a.set_uniform(1.0, (0.02, 0.0))
    a.set_scalar(lambda x, y: 0.1 * np.cos(2 * np.pi * x / 64))
    a.run(30)
    a.save_checkpoint(tmp_path / "state.lfc")
    saved = a.scalar().copy()
    a.run(30)
    b = build()                      # the source and the sponge are set by the script again
    b.load_checkpoint(tmp_path / "state.lfc")
    np.testing.assert_array_equal(b.scalar(), saved)
    b.run(30)
    np.testing.assert_array_equal(a.scalar(), b.scalar())
    np.testing.assert_array_equal(a.velocity(), b.velocity())
    np.testing.assert_array_equal(a.density(), b.density())


def test_errors():
    s = lattiflow.RefinedSolver((32, 32), device="cpu")
    s.add_scalar(0.05)
    with pytest.raises(RuntimeError, match="build"):
        s.set_sponge(np.full(s.shape, 0.1))
    with pytest.raises(RuntimeError, match="build"):
        s.set_scalar_source(0, rate=1.0)
    s.build()
    with pytest.raises(ValueError, match="shape"):
        s.set_scalar_source(0, field=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="shape"):
        s.set_sponge(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="shape"):
        s.set_sponge(np.full(s.shape, 0.1), velocity=np.zeros((2, 3, 3)))
    with pytest.raises(ValueError, match="below 2"):
        s.set_sponge(np.full(s.shape, 2.0))
    with pytest.raises(ValueError, match="below 2"):
        s.set_sponge(lambda x, y: -0.1 + 0 * x)
    with pytest.raises(ValueError, match="one entry per scalar"):
        s.set_sponge(np.full(s.shape, 0.1), scalars=[0.0, 0.0])
    s.set_sponge(np.full(s.shape, 0.1), scalars=[0.0])
    from lattiflow import ecs
    with pytest.raises(NotImplementedError, match="sponge"):
        ecs.FlowMap(s)


def test_sponge_with_ibm_body_raises():
    s = lattiflow.RefinedSolver((64, 32), device="cpu")
    s.add_geometry(lattiflow.circle((16.0, 16.0), 4.0), velocity=(0.01, 0.0))
    s.build()
    s.set_sponge(lattiflow.sponge_ramp(s.shape, {"x+": 8}, rate=0.1))
    with pytest.raises(RuntimeError, match="sponge"):
        s.run(1)
