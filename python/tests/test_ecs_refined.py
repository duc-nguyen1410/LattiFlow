"""lattiflow.ecs on refined grids: the state of the flow map is complete, its
norms and means are over volume, Newton, Arnoldi and continuation work as on a
uniform grid, symmetries are exact or refused."""
import numpy as np
import pytest

import lattiflow
from lattiflow import ecs

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])
BOXES = {1: [], 2: [((16, 16), (48, 48), 1)],
         3: [((16, 16), (48, 48), 1), ((24, 24), (40, 40), 2)]}


def _closed(levels, scalar=False, refine=None, uniform=False, tau=0.8, device="cpu"):
    """64 x 64, walls at y = 0 and 63, periodic in x, vortices at the start."""
    s = lattiflow.Solver((64, 64), tau=tau, device=device,
                         **({} if uniform else {"refine": BOXES[levels] if refine is None else refine}))
    wall = s.add_boundary("wall")
    ids = np.zeros((64, 64), np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    if scalar:
        s.add_scalar(0.05, expansion=0.1)
        s.gravity = (0.0, -1e-3)
    k = 2 * np.pi / 64
    x, y = np.indices((64, 64)) + 0.5
    s.set_fields(1.0, np.array([0.03 * np.sin(k * y), 0.02 * np.sin(k * x)]))
    if scalar:
        s.set_scalar(np.cos(k * x))
    return s


def _cavity(refine, lid=0.05, n=32, tau=0.8):
    """Lid-driven cavity; returns the solver and the id of the lid."""
    s = lattiflow.Solver((n, n), tau=tau, device="cpu", refine=refine)
    wall, top = s.add_boundary("wall"), s.add_boundary("wall", velocity=(lid, 0.0))
    ids = np.zeros((n, n), np.uint8)
    ids[0] = ids[-1] = ids[:, 0] = wall
    ids[:, -1] = top
    s.geometry = ids
    return s, top


@pytest.mark.parametrize("scalar", [False, True])
def test_no_refinement_equals_solver(scalar):
    a, b = _closed(1, scalar, uniform=True), _closed(1, scalar)
    assert isinstance(b, lattiflow.RefinedSolver)
    fa, fb = ecs.FlowMap(a), ecs.FlowMap(b)
    assert fa.size() == fb.size() and fa.closed and fb.closed
    x = fa.state()
    assert np.allclose(fb.state(), x, rtol=0, atol=1e-14)
    assert np.allclose(fb(x, 21), fa(x, 21), rtol=0, atol=1e-13)
    assert abs(fb.mass(x) / fa.mass(x) - 1) < 1e-13
    for op in (lambda f: f.project(x), lambda f: f.shift(x, 0.7, 0), lambda f: f.reflect(x, 1)):
        assert np.allclose(op(fb), op(fa), rtol=0, atol=1e-13)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [2, 3])
@pytest.mark.parametrize("scalar", [False, True])
def test_state_is_complete(levels, scalar, device):
    s = _closed(levels, scalar, device=device)
    s.run(30)
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    # the cells of every level that it solves, once each, and the interface records
    owner = s.level_map()
    cells = sum((owner == L).sum() / 4 ** (levels - 1 - L) for L in range(levels)) - 2 * 64
    q = 9 + (s.num_scalars and 5)
    records = sum(s.interface_records(L).size for L in range(levels))
    assert records > 0
    assert fmap.size() == cells * q + records
    assert abs(fmap.mass(x) / (64 * 62) - 1) < 1e-3  # density 1 times the volume
    for n in (1, 2, 5, 20):
        s.run(n)
        y = fmap.state()
        assert np.abs(fmap(x, n) - y).max() < 1e-13  # restart = uninterrupted run
        z = x
        for _ in range(n):
            z = fmap(z, 1)
        assert np.abs(z - y).max() < 1e-13
        s.set_populations(s.populations())  # something else in between leaves no trace
        fmap.set_state(y)
        x = y


def test_project_and_norm_are_over_volume():
    s = _closed(3)
    s.run(10)
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    v = fmap.project(np.random.default_rng(0).standard_normal(x.size))
    assert abs(fmap.mass(v)) < 1e-10
    assert np.allclose(fmap.project(v), v, rtol=0, atol=1e-12)
    # a projected perturbation leaves the mass of the solver unchanged
    m = s.mass()
    fmap.set_state(x + 1e-3 * v)
    assert abs(s.mass() / m - 1) < 1e-12
    # squared norm of the flow part = integral of sum f^2 over the fluid volume
    fmap.set_state(x)
    f = s.populations()[fmap.active]
    assert abs(np.sum(x[:fmap.n_flow] ** 2) / (np.sum(f**2) / 16) - 1) < 1e-12


def test_newton_finds_the_steady_cavity():
    s, _ = _cavity([((0, 16), (32, 32), 1)])
    s.run(300)
    fmap = ecs.FlowMap(s)
    r = ecs.newton(fmap, fmap.state(), steps=101, tol=1e-10, max_iter=10, krylov_dim=40)
    assert r.success, r.history
    u = s.velocity()
    s.run(1000)  # steady: running on changes nothing
    assert np.abs(s.velocity() - u).max() < 1e-7
    assert np.abs(u).max() > 0.02
    late, _ = _cavity([((0, 16), (32, 32), 1)])
    late.run(6000)
    assert np.abs(late.velocity() - u).max() < 1e-5  # the state that time stepping ends in


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("refine", [[], [((0, 0), (32, 16), 1)]])
def test_stability_gives_the_viscous_decay_rate(refine, device):
    # fluid at rest between walls at distance H: slowest mode sin(pi y / H), rate -nu (pi / H)^2
    s = lattiflow.Solver((32, 32), tau=0.8, device=device, refine=refine)
    wall = s.add_boundary("wall")
    ids = np.zeros((32, 32), np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    fmap = ecs.FlowMap(s)
    st = ecs.stability(fmap, fmap.state(), steps=501, n=40, nconv=4, nmodes=4, tol=1e-6)
    rate = -s.viscosity * (np.pi / 30) ** 2
    # the sound wave across the gap decays at almost the same rate, but it oscillates
    steady = np.abs(st.growth_rate[:4].imag) < 1e-8
    assert abs(st.growth_rate[:4][steady][0].real / rate - 1) < 5e-3
    density = ecs.density_fraction(fmap, fmap.state(), st.modes)
    assert density[steady][0] < 1e-3
    assert np.all(np.abs(density[~steady] - 0.5) < 0.05)


def test_odd_even_modes_of_a_finer_level_are_left_out():
    # every cell on level 1: the neutral odd-even modes change sign twice per level-0 step
    s = lattiflow.Solver((32, 32), tau=0.8, device="cpu", refine=[((0, 0), (32, 32), 1)])
    wall = s.add_boundary("wall")
    ids = np.zeros((32, 32), np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    kept = ecs.stability(fmap, x, 101, n=40, nconv=2, nmodes=2, tol=1e-6, drop_odd_even=False)
    assert abs(kept.multiplier[0] - 1) < 1e-5 and fmap.fine_odd_even(kept.modes[:, 0])
    st = ecs.stability(fmap, x, 101, n=40, nconv=2, nmodes=2, tol=1e-6)
    assert st.odd_even > 0 and not any(fmap.fine_odd_even(m) for m in st.modes.T)
    assert abs(st.growth_rate[0].real / (-s.viscosity * (np.pi / 30) ** 2) - 1) < 5e-3


def test_continuation_in_the_lid_velocity():
    s, top = _cavity([((0, 16), (32, 32), 1)], lid=0.02)
    s.run(500)
    fmap = ecs.FlowMap(s)
    branch = ecs.continuation(fmap, lambda U: s.update_boundary(top, "wall", velocity=(U, 0.0)),
                              fmap.state(), mu0=0.02, dmu=0.01, steps=51, n_points=3,
                              mu_ref=0.05, ds_max=0.5, guess_error_min=1e-6, guess_error_max=1.0,
                              tol=1e-8, krylov_dim=25)
    assert len(branch) == 3 and all(p.residual < 1e-8 for p in branch)
    assert all(b.mu > a.mu for a, b in zip(branch, branch[1:]))
    direct, _ = _cavity([((0, 16), (32, 32), 1)], lid=branch[-1].mu)
    direct.run(6000)
    assert np.abs(direct.velocity() - s.velocity()).max() < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scalar", [False, True])
def test_reflection_of_a_symmetric_layout(scalar, device):
    s = _closed(3, scalar, device=device)
    s.run(25)
    fmap = ecs.FlowMap(s)
    x = fmap.xp.asarray(fmap.state())
    for axis in (0, 1) if not scalar else (0,):  # gravity breaks the symmetry in y
        R = lambda v: fmap.reflect(v, axis)
        assert bool((R(R(x)) == x).all())
        assert abs(R(x) - x).max() > 1e-3
        assert abs(fmap(R(x), 20) - R(fmap(x, 20))).max() < 1e-13


def test_reflection_across_walls_with_different_ids():
    s = lattiflow.Solver((64, 64), tau=0.8, device="cpu", refine=BOXES[3])
    ids = np.zeros((64, 64), np.uint8)
    ids[:, 0], ids[:, -1] = [s.add_boundary("wall", velocity=(u, 0.0)) for u in (-0.05, 0.05)]
    s.geometry = ids
    x, y = np.indices((64, 64)) + 0.5
    s.set_fields(1.0, np.array([0.03 * np.sin(np.pi * y / 16 + 1), 0.02 * np.sin(np.pi * x / 32 + 1)]))
    s.run(25)
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    with pytest.raises(ValueError, match="geometry"):
        fmap.reflect(x, 1)
    R = lambda v: fmap.reflect(fmap.reflect(v, 1, same_boundaries=False), 0)  # noqa: E731  half a turn
    assert np.abs(R(x) - x).max() > 1e-3
    assert np.abs(fmap(R(x), 20) - R(fmap(x, 20))).max() < 1e-13


def test_shift_along_a_uniform_axis():
    s = _closed(2, refine=[((0, 0), (64, 32), 1)], scalar=True)
    s.run(25)
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    S = lambda v: fmap.shift(v, 3, 0)
    fmap.set_state(S(x))
    moved = s.velocity()
    fmap.set_state(x)
    assert np.allclose(moved, np.roll(s.velocity(), -6, axis=1), rtol=0, atol=1e-13)
    assert np.abs(fmap(S(x), 20) - S(fmap(x, 20))).max() < 1e-13  # shift and flow map commute
    d = (fmap.shift(x, 1e-4, 0) - fmap.shift(x, -1e-4, 0)) / 2e-4
    assert np.abs(fmap.shift_derivative(x, 0) - d).max() < 1e-8
    with pytest.raises(ValueError, match="geometry"):
        fmap.shift(x, 1.0, 1)


def test_symmetries_that_the_layout_breaks_are_refused():
    fmap = ecs.FlowMap(_closed(2))
    with pytest.raises(ValueError, match="refinement"):
        fmap.shift(fmap.state(), 1.0, 0)
    fmap = ecs.FlowMap(_closed(2, refine=[((0, 16), (32, 48), 1)]))
    with pytest.raises(ValueError, match="refined blocks"):
        fmap.reflect(fmap.state(), 0)
    assert ecs.neutral_basis(fmap, fmap.state(), 11) == []


def test_calls_that_need_the_adjoint_are_refused():
    fmap = ecs.FlowMap(_closed(2))
    x = fmap.state()
    for call in (lambda: ecs.tangent(fmap, x, x, 3), lambda: ecs.vector_jacobian(fmap, x, x, 3),
                 lambda: ecs.optimal_perturbation(fmap, x, 3)):
        with pytest.raises(NotImplementedError, match="refined grid"):
            call()


def test_open_and_unsupported_cases():
    def channel(outlet):
        s = lattiflow.Solver((64, 32), tau=0.8, device="cpu", refine=[((16, 0), (48, 32), 1)])
        wall, inlet = s.add_boundary("wall"), s.add_boundary("velocity", velocity=(0.02, 0.0))
        out = s.add_boundary(outlet)
        ids = np.zeros((64, 32), np.uint8)
        ids[:, 0] = ids[:, -1] = wall
        ids[0, 1:-1], ids[-1, 1:-1] = inlet, out
        s.geometry = ids
        return s
    fmap = ecs.FlowMap(channel("pressure"))
    assert not fmap.closed
    x = fmap.state()
    assert np.array_equal(fmap.project(x), x)
    with pytest.raises(NotImplementedError, match="outflow"):
        ecs.FlowMap(channel("outflow"))


def test_interface_records_shape_is_checked():
    s = _closed(2)
    s.run(1)
    with pytest.raises(ValueError, match="set_interface_records"):
        s.set_interface_records(np.zeros(3), 0)


@pytest.mark.parametrize("levels", [2, 3])
def test_state_is_complete_with_a_background_gradient(levels):
    # a scalar source (the background gradient) keeps a value per cell that depends on the flow
    s = _closed(levels, scalar=True)
    s.set_scalar_source(0, velocity=(0.0, -2e-2))
    s.run(20)
    fmap = ecs.FlowMap(s)
    x = fmap.state()
    s.run(12)
    direct = fmap.state()
    a = fmap(x, 12)
    s.run(7)
    b = fmap(x, 12)
    assert np.array_equal(a, b)
    change = np.abs(direct - x).max()
    assert change > 1e-4
    assert np.abs(a - direct).max() < 1e-9 * change


@pytest.mark.parametrize("refine", [None, [((0.25, 0.25), (0.75, 0.75), 1)]])
def test_a_simulation_is_used_as_its_solver(refine):
    """FlowMap(sim) is FlowMap(sim.solver), on a regular and on a refined grid."""
    sim = lattiflow.Simulation((1.0, 1.0), ref_length=1.0, cells=64, ref_velocity=1.0, viscosity=0.01,
                               periodic=(True, True), refine=refine, device="cpu")
    a, b = ecs.FlowMap(sim), ecs.FlowMap(sim.solver)
    assert type(a) is type(b) and a.solver is sim.solver
    np.testing.assert_array_equal(a.state(), b.state())
