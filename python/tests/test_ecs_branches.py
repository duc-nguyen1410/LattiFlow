"""lattiflow.ecs: bifurcations along a branch, the step to the new branch, symmetries of a state."""
import pickle

import numpy as np
import pytest

pytest.importorskip("scipy")
import lattiflow as lf  # noqa: E402
from lattiflow import ecs  # noqa: E402

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
CRITICAL, OMEGA = 2.0, 2 * np.pi / 60  # parameter of the bifurcations, and rotation per step at the Hopf point


class TwoCells:
    """Stand-in for a Solver: two cells with one value each, and a bifurcation at mu = 2 where the
    growth rate g = 0.02 (mu - 2) per step is zero.

    pitchfork: the difference d of the cells, d -> d exp(g - c d²); new states d = ± sqrt(g / c)
    transcritical: the mean 1 + s, s -> s exp(g - s); new state s = g
    hopf: z = (x0 - 1) + i (x1 - 1), z -> z exp(g - c |z|² + i OMEGA); an orbit |z| = sqrt(g / c)"""
    device, num_scalars, _open_ids = "cpu", 0, set()

    def __init__(self, kind, c=1.0):
        self.kind, self.c, self.mu = kind, c, 1.0
        self.geometry = np.zeros((2, 1), np.uint8)
        self.x = np.ones(2)

    def populations(self, field=-1):
        return self.x[:, None, None].copy()

    def set_populations(self, f, field=-1):
        self.x = np.array(f[:, 0, 0])

    def run(self, steps):
        g = 0.02 * (self.mu - CRITICAL)
        s, d = (self.x[0] + self.x[1]) / 2 - 1, (self.x[0] - self.x[1]) / 2
        z = complex(*(self.x - 1))
        for _ in range(int(steps)):
            if self.kind == "pitchfork":
                s, d = 0.9 * s, d * np.exp(g - self.c * d * d)
            elif self.kind == "transcritical":
                s, d = s * np.exp(g - s), 0.9 * d
            else:
                z *= np.exp(g - self.c * abs(z) ** 2 + 1j * OMEGA)
        self.x = 1 + (np.array([z.real, z.imag]) if self.kind == "hopf" else np.array([s + d, s - d]))


NEWTON = dict(tol=1e-12, krylov_dim=4, krylov_dim_min=1, gmres_min_error=0.0)


def old_branch(kind, c=1.0, **kw):
    s = TwoCells(kind, c)
    fmap = ecs.FlowMap(s, gpu_arrays=False, closed=False)
    set_mu = lambda mu: setattr(s, "mu", mu)
    branch = ecs.continuation(fmap, set_mu, np.ones(2), 1.0, 0.3, 5, mu_end=3.0, n_points=30, ds_max=0.2,
                              compute_stability=True, stability_kw=dict(n=2, nconv=2, nmodes=2), **NEWTON, **kw)
    return s, fmap, set_mu, branch


@pytest.mark.parametrize("kind", ["pitchfork", "transcritical", "hopf"])
@pytest.mark.parametrize("refine", [True, False])
def test_the_kind_and_the_place(kind, refine):
    s, fmap, set_mu, branch = old_branch(kind)
    assert len(branch) >= 6
    b, = ecs.bifurcations(branch, refine=refine)
    assert b.kind == kind and b.bracket[0] < CRITICAL < b.bracket[1]
    assert b.mu == pytest.approx(CRITICAL, abs=1e-5)        # the growth rate is a straight line in mu
    assert abs(b.growth_rate.real) < 1e-6 and np.linalg.norm(b.mode) == pytest.approx(1.0)
    np.testing.assert_allclose(b.x, 1.0, atol=1e-9)
    if kind == "hopf":
        assert b.period == pytest.approx(60.0, rel=1e-5)
    else:
        assert b.period is None
        assert np.sign(b.mode[0] * b.mode[1]) == (-1 if kind == "pitchfork" else 1)
    assert s.mu == branch[-1].mu                            # the solver is left at the end of the branch
    assert ecs.bifurcations(list(branch))[0].kind == ("hopf" if kind == "hopf" else "steady")
    assert [p.mu for p in pickle.loads(pickle.dumps(branch))] == [p.mu for p in branch]


@pytest.mark.parametrize("c", [1.0, -1.0])                  # towards larger and towards smaller mu
def test_the_branch_of_a_pitchfork(c):
    s, fmap, set_mu, branch = old_branch("pitchfork", c)
    b, = ecs.bifurcations(branch)
    found = [ecs.switch_branch(fmap, set_mu, b, amplitude=a, change=0.05, **NEWTON) for a in (1e-3, -1e-3)]
    for p in found:
        d = (p.x[0] - p.x[1]) / 2
        assert c * d * d == pytest.approx(0.02 * (p.mu - CRITICAL), rel=1e-6)
        assert c * (p.mu - CRITICAL) >= 0.05 * CRITICAL and p.residual < 1e-11
    assert ecs.symmetry_distance(fmap, found[0].x, found[1].x) < 1e-6   # the other one mirrored
    assert ecs.symmetry_distance(fmap, found[0].x, b.x) > 1e-2
    new = ecs.continuation(fmap, set_mu, found[0].x, found[0].mu, found[0].mu - b.mu, 5, n_points=4, **NEWTON)
    assert len(new) == 4 and abs(new[-1].x[0] - new[-1].x[1]) > abs(found[0].x[0] - found[0].x[1])


def test_the_branch_of_a_transcritical_bifurcation():
    s, fmap, set_mu, branch = old_branch("transcritical")
    b, = ecs.bifurcations(branch)
    sides = []
    for a in (1e-3, -1e-3):
        p = ecs.switch_branch(fmap, set_mu, b, amplitude=a, **NEWTON)
        assert p.x[0] - 1 == pytest.approx(0.02 * (p.mu - CRITICAL), rel=1e-5) and p.x[0] == pytest.approx(p.x[1])
        sides.append(np.sign(p.mu - CRITICAL))
    assert sorted(sides) == [-1, 1]


@pytest.mark.parametrize("c", [1.0, -1.0])
def test_the_orbits_of_a_hopf_bifurcation(c):
    s, fmap, set_mu, branch = old_branch("hopf", c)
    b, = ecs.bifurcations(branch)
    p = ecs.switch_branch(fmap, set_mu, b, **NEWTON)
    assert p.period == pytest.approx(60.0, rel=1e-4)
    # 1e-2: the flow map of a period that is no whole number of steps is interpolated
    assert c * ((p.x - 1) ** 2).sum() == pytest.approx(0.02 * (p.mu - CRITICAL), rel=1e-2)
    assert c * (p.mu - CRITICAL) >= 0.01 * CRITICAL


def test_a_fold():
    """x0 += 0.2 (mu - 1 - (x0 - 3)²): the branch turns back at mu = 1, x0 = 3."""
    class Fold(TwoCells):
        def run(self, steps):
            for _ in range(int(steps)):
                self.x = np.array([self.x[0] + 0.2 * (self.mu - 1 - (self.x[0] - 3) ** 2),
                                   self.x[1] + 0.2 * (self.x[0] - self.x[1])])
    s = Fold("fold")
    fmap = ecs.FlowMap(s, gpu_arrays=False, closed=False)
    set_mu = lambda mu: setattr(s, "mu", mu)
    branch = ecs.continuation(fmap, set_mu, np.array([4.0, 4.0]), 2.0, -0.2, 5, n_points=30, arclength=True, mu_end=2.1,
                              compute_stability=True, stability_kw=dict(n=2, nconv=2, nmodes=2), **NEWTON)
    b, = ecs.bifurcations(branch)                            # the crossing of its mode is not a second one
    assert b.kind == "fold" and b.mu == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(b.x, 3.0, atol=5e-3)
    np.testing.assert_allclose(abs(b.mode), 2 ** -0.5, atol=1e-2)
    with pytest.raises(ValueError, match="no other branch"):
        ecs.switch_branch(fmap, set_mu, b)


def convection(device, H=16):
    """Rayleigh-Benard convection, Pr 1, in a box 2 H x H periodic in x, at rest; and its set_param."""
    s = lf.Solver((2 * H, H + 2), tau=0.8, device=device, precision="double")
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
    s.set_scalar(np.tile(1 - (np.arange(H + 2) - 0.5) / H, (2 * H, 1)))
    return s, lambda ra: setattr(s, "gravity", (0.0, -ra * s.viscosity**2 / H**3))


@pytest.mark.parametrize("device", DEVICES)
def test_onset_of_convection_and_the_rolls(device):
    """The onset is at Ra 1707.76 for rolls of wavelength 2.016 H (here 2 H, 1707.9); with 16 cells
    docs/ecs-guide.md section 5.4 has 1718.39. Then the branch of the rolls, against time stepping."""
    s, set_ra = convection(device)
    set_ra(1600.0)
    fmap, steps = ecs.FlowMap(s), int(0.2 * 16**2 / s.viscosity) | 1
    x0 = fmap.state()
    newton = dict(tol=1e-10 * np.linalg.norm(x0), krylov_dim=40)
    branch = ecs.continuation(fmap, set_ra, x0, 1600.0, 100.0, steps, mu_end=1850.0, compute_stability=True,
                              stability_kw=dict(n=40, tol=1e-7, nconv=2, nmodes=3), **newton)
    b, = ecs.bifurcations(branch)
    assert b.kind == "pitchfork" and b.mu == pytest.approx(1718.39, rel=2e-4)
    p = ecs.switch_branch(fmap, set_ra, b, **newton)
    assert 1.01 * b.mu <= p.mu < 1.1 * b.mu and p.residual < newton["tol"]
    at_rest = ecs.find_symmetries(fmap, b.x)
    rolls = ecs.find_symmetries(fmap, p.x)                 # leaves the solver at p.x
    assert any(R.mirrors == (0,) for R in rolls)            # about the centre of a roll, wherever that is
    assert len(at_rest) > len(rolls)
    u = np.abs(s.velocity()).max()
    s.run(40 * steps)                                       # a steady state, and a stable one
    assert np.abs(s.velocity()).max() == pytest.approx(u, rel=1e-6)
    R = next(R for R in rolls if R.mirrors == (0,))
    again = ecs.newton(fmap, p.x, steps, symmetry=[R, R], **newton)  # with the symmetry imposed
    assert again.success and ecs.symmetry_distance(fmap, p.x, again.x) < 1e-6


def test_symmetries_of_a_state():
    """A field with known symmetries: mirror about x = 5.25, mirror of y, and the two together."""
    s = lf.Solver((16, 12), tau=0.8, device="cpu", precision="double")
    k, m = 2 * np.pi / 16, 2 * np.pi / 12
    x, y = np.meshgrid(np.arange(16) + 0.5, np.arange(12) + 0.5, indexing="ij")
    rho = 1 + 1e-3 * (np.cos(k * (x - 5.25)) + 0.4 * np.cos(2 * k * (x - 5.25)) + 0.3 * np.cos(2 * m * (y - 6)))
    s.set_fields(rho, (0.0, 0.0))
    fmap = ecs.FlowMap(s)
    found = ecs.find_symmetries(fmap, fmap.state())
    kinds = {(R.mirrors, tuple(round(a, 3) for a in R.shifts.values())) for R in found}
    assert (((), (0.0, 6.0))) in kinds or ((), (6.0,)) in kinds            # half the length of y
    assert {R.mirrors for R in found} == {(), (0,), (1,), (0, 1)}
    R = next(R for R in found if R.mirrors == (0,))
    assert R.shifts[0] == pytest.approx(16 - 2 * 5.25, abs=1e-6)    # the mirror of the grid is at x = 8
    assert "mirror x" in repr(R) and R.distance < 1e-6
    for a in (0.1, 0.3, 0.49, 3.3):                         # also less than half a cell
        shifted = fmap.shift(fmap.state(), a, 0)
        assert ecs.symmetry_distance(fmap, fmap.state(), shifted) < 1e-9
    for a in (-0.25, -0.2, 0.1):                            # the plane beside the middle of the box, x = 8
        found = ecs.find_symmetries(fmap, fmap.shift(fmap.state(), 5.25 - 8 + a, 0))
        assert {R.mirrors for R in found} == {(), (0,), (1,), (0, 1)}
        s.set_fields(rho, (0.0, 0.0))
    s.set_fields(rho + 1e-4 * np.sin(3 * k * x + 0.3) * (np.sin(m * y) + np.cos(2 * m * y + 1)), (0.0, 0.0))
    assert not ecs.find_symmetries(fmap, fmap.state())


def test_the_rolls_on_a_refined_grid():
    """The same onset with a finer layer at the hot plate, for rolls of wavelength 64 / 30 = 2.13 h."""
    H, device = 16, DEVICES[-1]
    s = lf.Solver((4 * H, 2 * H), tau=0.8, device=device, precision="double", refine=[((0, 0), (4 * H, H), 1)])
    hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((4 * H, 2 * H), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    s.geometry = ids
    h = 2 * H - 2
    s.add_scalar(s.viscosity, expansion=1.0, reference=0.5)
    s.set_scalar(lambda x, y: np.clip(1 - (y - 1) / h, 0, 1))
    set_ra = lambda ra: setattr(s, "gravity", (0.0, -ra * s.viscosity**2 / h**3))
    set_ra(1650.0)
    s.run(1)
    fmap, steps = ecs.FlowMap(s), 401
    x0 = fmap.state()
    newton = dict(tol=1e-8 * np.linalg.norm(x0), krylov_dim=30)
    branch = ecs.continuation(fmap, set_ra, x0, 1650.0, 120.0, steps, n_points=2, compute_stability=True,
                              stability_kw=dict(n=30, tol=1e-5, nconv=1, nmodes=3), **newton)
    b, = ecs.bifurcations(branch, tol=1e-3)
    assert b.kind == "pitchfork" and 1700 < b.mu < 1725       # 1707.76 for the best wavelength, 2.016 h
    p = ecs.switch_branch(fmap, set_ra, b, **newton)
    assert p.mu > b.mu and p.residual < newton["tol"]
    assert any(R.mirrors == (0,) for R in ecs.find_symmetries(fmap, b.x))


def test_symmetries_that_do_not_commute():
    s = lf.Solver((16, 12), tau=0.8, device="cpu", precision="double")
    fmap = ecs.FlowMap(s)
    mirror = ecs.Symmetry(fmap, (0,))
    quarter = ecs.Symmetry(fmap, (0,), {0: 4.0})
    with pytest.raises(ValueError, match="commute"):
        ecs.newton(fmap, fmap.state(), 5, symmetry=[mirror, quarter])
    with pytest.raises(ValueError, match="commute"):
        ecs.stability(fmap, fmap.state(), 5, symmetry=[mirror, ecs.Symmetry(fmap, (), {0: 2.0})])
