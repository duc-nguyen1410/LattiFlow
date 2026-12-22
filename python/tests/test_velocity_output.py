"""Reported velocity with a body force. The solvers store post-collision
populations f*, whose momentum is j* = j + F (Guo forcing), so the velocity is
u = (j* - F/2) / rho. Test case: a body force pushing against walls, whose
steady state is hydrostatic (u = 0 exactly)."""
import numpy as np
import pytest

import lattiflow

G = 1e-4  # body force towards the walls


def _hydrostatic(cls, porous):
    nx, ny = 32, 16
    s = getattr(lattiflow, cls)((nx, ny), tau=0.8, device="cpu")
    wall = s.add_boundary("wall")
    fluid = s.add_porous(0.5, 4.0) if porous else 0
    ids = np.full((nx, ny), fluid, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    if cls == "Solver":
        s.geometry = ids
    else:
        s.build(geometry=lambda x, y: ids[x.astype(int), y.astype(int)])
    s.body_force = (0.0, G)
    return s


@pytest.mark.parametrize("cls", ["Solver", "RefinedSolver"])
@pytest.mark.parametrize("porous", [False, True])
def test_hydrostatic_velocity_is_zero(cls, porous):
    s = _hydrostatic(cls, porous)
    s.run(20000)
    u0 = s.velocity()
    s.run(1)
    u = 0.5 * (u0 + s.velocity())  # averages out the odd-even (period-2) mode
    assert np.max(np.abs(u)) < 1e-3 * G


# ---- initial state, force changes and probes (bug batch A7, A10, A11) --------
F = (2e-5, -1e-5)
U0 = (0.01, 0.02)


def _periodic(cls, refine=False):
    s = getattr(lattiflow, cls)((32, 32), tau=0.8, device="cpu", precision="double")
    if cls == "RefinedSolver":
        s.build(geometry=lambda x, y: np.zeros(x.shape, np.uint8),
                refine=[((8, 8), (24, 24), 1)] if refine else ())
    s.body_force = F
    return s


def _levels(s):
    if isinstance(s, lattiflow.RefinedSolver):
        return [s.velocity(L) for L in range(s.num_levels)]
    return [s.velocity()]


@pytest.mark.parametrize("cls", ["Solver", "RefinedSolver"])
def test_set_uniform_with_force_reports_u0(cls):
    """A7: set_uniform stores f^eq(u0 + F/2rho), so velocity() reads u0 at once
    and after n steps of a uniform force u0 + n F (was u0 - F/2, u0 + (n - 1/2) F)."""
    s = _periodic(cls, refine=True)
    s.set_uniform(1.0, U0)
    for u in _levels(s):
        assert np.abs(u - np.reshape(U0, (2, 1, 1))).max() < 1e-15
    if cls == "Solver":
        s.run(10)
        exact = np.reshape(U0, (2, 1, 1)) + 10 * np.reshape(F, (2, 1, 1))
        assert np.abs(s.velocity() - exact).max() < 1e-15


def test_set_fields_with_force_reports_u():
    s = _periodic("Solver")
    rng = np.random.default_rng(1)
    u = 0.01 * rng.standard_normal((2, 32, 32))
    s.set_fields(1.0 + 0.01 * rng.standard_normal((32, 32)), u)
    assert np.abs(s.velocity() - u).max() < 1e-15


@pytest.mark.parametrize("forchheimer", [0.0, None])
def test_set_uniform_and_fields_report_u_in_porous_cells(forchheimer):
    """Issue 15: a porous cell stores the momentum of a collision whose velocity was u,
    j* = rho u (1 - a - b |u|) + eps F/2 (forcing.hpp), so velocity() reads u
    (was (u - eps F/2rho) / (1 - a - b |u|))."""
    s = _periodic("Solver")
    ids = np.zeros((32, 32), np.uint8)
    ids[8:20, 4:28] = s.add_porous(0.6, 5.0, forchheimer)
    s.geometry = ids
    s.set_uniform(1.0, U0)
    assert np.abs(s.velocity() - np.reshape(U0, (2, 1, 1))).max() < 1e-15
    rng = np.random.default_rng(1)
    u = 0.01 * rng.standard_normal((2, 32, 32))
    s.set_fields(1.0 + 0.01 * rng.standard_normal((32, 32)), u)
    assert np.abs(s.velocity() - u).max() < 1e-15


@pytest.mark.parametrize("forchheimer", [0.0, None])
def test_refined_set_uniform_reports_u0_in_porous_cells(forchheimer):
    """Issue 15 on the refined solver: a porous zone on the fine level, plain fluid on both."""
    s = lattiflow.RefinedSolver((32, 32), tau=0.8, device="cpu", precision="double")
    ids = np.zeros((32, 32), np.uint8)
    ids[2:12, 2:12] = s.add_porous(0.6, 5.0, forchheimer)
    s.build(geometry=lambda x, y: ids[x.astype(int), y.astype(int)], refine=[((0, 0), (16, 16), 1)])
    assert s.num_levels == 2
    s.body_force = F
    s.set_uniform(1.0, U0)
    for u in _levels(s):
        assert np.abs(u - np.reshape(U0, (2, 1, 1))).max() < 1e-15


def test_set_uniform_and_fields_report_u_in_brinkman_cells():
    """Issue 15 with a Brinkman field: j* = rho u (1 - alpha/2) + F/2
    (was read as (u - F/2rho) / (1 - alpha/2))."""
    s = _periodic("Solver")
    alpha = np.zeros((32, 32))
    alpha[8:20, 4:28] = 0.5
    s.set_brinkman(alpha)
    s.set_uniform(1.0, U0)
    assert np.abs(s.velocity() - np.reshape(U0, (2, 1, 1))).max() < 1e-15
    rng = np.random.default_rng(1)
    u = 0.01 * rng.standard_normal((2, 32, 32))
    s.set_fields(1.0 + 0.01 * rng.standard_normal((32, 32)), u)
    assert np.abs(s.velocity() - u).max() < 1e-15


def test_refined_set_uniform_and_fields_report_u_in_brinkman_cells():
    """The same on two levels, with the field across the level interface."""
    s = _periodic("RefinedSolver", True)
    alpha = np.zeros((32, 32))
    alpha[4:20, 4:28] = 0.5
    s.set_brinkman(alpha)
    s.set_uniform(1.0, U0)
    for u in _levels(s):
        assert np.abs(u - np.reshape(U0, (2, 1, 1))).max() < 1e-15
    s.set_fields(1.01, lambda x, y: (0.01 * np.sin(x), 0.01 * np.cos(y)))
    x, y = np.meshgrid(*2 * [(np.arange(64) + 0.5) / 2], indexing="ij")
    fine = s.level_map() == 1
    exact = np.array([0.01 * np.sin(x), 0.01 * np.cos(y)])
    assert np.abs(s.velocity() - exact)[:, fine].max() < 1e-15


def test_velocity_uses_force_of_last_step():
    """A10: changing body_force after a run does not change velocity()."""
    s = _periodic("Solver")
    s.set_uniform(1.0, U0)
    s.run(5)
    u, rho = s.velocity(), s.density()
    s.body_force = (1e-3, 1e-3)
    assert np.array_equal(s.velocity(), u) and np.array_equal(s.density(), rho)
    s.run(1)  # the next step uses the new force G: u + (F + G)/(2 rho) (Guo, uniform box)
    du = (np.reshape(F, (2, 1, 1)) + 1e-3) / (2 * rho)
    assert np.abs(s.velocity() - u - du).max() < 1e-15


@pytest.mark.parametrize("refine", [False, True])
def test_refined_velocity_uses_force_of_last_step(refine):
    """A10 on the refined solver: every level view, density() and probe()."""
    s = _periodic("RefinedSolver", refine)
    s.set_uniform(1.0, U0)
    s.run(5)
    cells = [(3, 4), (16, 16), (20, 9)]
    u, rho, p = _levels(s), s.density(), s.probe(cells)["velocity"]
    s.body_force = (1e-3, 1e-3)
    assert all(np.array_equal(a, b) for a, b in zip(_levels(s), u))
    assert np.array_equal(s.density(), rho) and np.array_equal(s.probe(cells)["velocity"], p)
    if not refine:  # one level: the next step is the uniform solver's
        s.run(1)
        du = (np.reshape(F, (2, 1, 1)) + 1e-3) / (2 * rho)
        assert np.abs(s.velocity() - u[0] - du).max() < 1e-15


def test_refined_velocity_uses_buoyancy_of_last_step():
    """Gravity and the expansion coefficient changed after a run do not change velocity()."""
    s = lattiflow.RefinedSolver((32, 32), tau=0.8, device="cpu", precision="double")
    s.build(geometry=lambda x, y: np.zeros(x.shape, np.uint8), refine=[((8, 8), (24, 24), 1)])
    s.gravity = (0.0, -1e-4)
    s.add_scalar(0.05, expansion=1.0)
    s.set_scalar(lambda x, y: 0.5 + 0.1 * np.sin(2 * np.pi * x / 32))
    s.set_uniform(1.0, (0.0, 0.0))
    s.run(5)
    u = _levels(s)
    s.gravity = (0.0, -1e-2)
    s.set_buoyancy(0, 3.0, 0.5)
    assert all(np.array_equal(a, b) for a, b in zip(_levels(s), u))


@pytest.mark.parametrize("uniform", [True, False])
def test_refined_set_scalar_keeps_the_flow(uniform):
    """Issue 14: setting a passive scalar between runs does not change the flow, nor
    another scalar (set_scalar derived the interface records of the flow and of every
    scalar again from the stored populations). Half of the domain is refined."""
    def start():
        s = lattiflow.RefinedSolver((64, 32), tau=0.8, device="cpu", precision="double")
        wall = s.add_boundary("wall")
        s.build(geometry=lambda x, y: np.where((y < 1) | (y > 31), wall, 0).astype(np.uint8),
                refine=[((0, 0), (32, 32), 1)])
        s.body_force = F
        s.add_scalar(0.05)
        s.add_scalar(0.03)
        s.set_scalar(lambda x, y: 0.5 + 0.1 * np.sin(2 * np.pi * x / 64), 1)
        s.set_uniform(1.0, U0)
        s.run(50)
        return s

    a, b = start(), start()
    u = _levels(a)
    a.body_force = (1e-3, 1e-3)  # a force changed before set_scalar must not matter either
    if uniform:
        a.set_scalar(0.3)
    else:
        a.set_scalar(lambda x, y: 0.5 + 0.1 * np.sin(2 * np.pi * x / 64))
    assert all(np.array_equal(v, w) for v, w in zip(_levels(a), u))
    a.body_force = F
    a.run(20)
    b.run(20)
    assert all(np.array_equal(v, w) for v, w in zip(_levels(a), _levels(b)))
    assert np.array_equal(a.density(), b.density())
    assert np.array_equal(a.scalar(1), b.scalar(1))


def test_probe_matches_velocity_with_brinkman():
    """A11: probe() applies the Brinkman correction as velocity() does."""
    s = lattiflow.Solver((16, 12), tau=0.8, device="cpu", precision="double")
    wall = s.add_boundary("wall")
    ids = np.zeros((16, 12), np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.body_force = (1e-5, 0.0)
    alpha = np.zeros((16, 12))
    alpha[6:10, 3:9] = 0.5
    s.set_brinkman(alpha)
    s.run(200)
    cells = [(7, 5), (2, 5), (8, 0)]  # inside the Brinkman zone, fluid, wall
    p, u = s.probe(cells), s.velocity()
    for k, (x, y) in enumerate(cells):
        assert np.array_equal(p["velocity"][:, k], u[:, x, y])
    rec = s.run_probes(4, cells, every=2)
    assert np.array_equal(rec["velocity"][-1], np.stack([s.velocity()[:, x, y] for x, y in cells], 1))


@pytest.mark.parametrize("cls", ["Solver", "RefinedSolver"])
def test_run_seconds_positive(cls):
    """A4: the run timer is monotonic (steady_clock), never negative."""
    s = _periodic(cls)
    for _ in range(20):
        s.run(2)
        assert s.run_seconds > 0 and s.mlups > 0


# ---- a force that changes during a run (issues 13 and 14) ----------------------
def _wave(*x):
    """A force (or velocity) that varies in space, as a function of position."""
    k = 2 * np.pi / 32
    return 1e-5 * np.sin(k * x[1]), 2e-5 * np.sin(k * x[0])


def _set_force(s, kind):
    grid = np.meshgrid(*[np.arange(32) + 0.5] * 2, indexing="ij")
    if kind == "body_force":
        s.body_force = F
    elif kind == "field":
        s.set_body_force_field(np.stack(_wave(*grid)))
    elif kind == "sponge":
        s.set_sponge(0.02 * (grid[0] > 20), velocity=(0.05, 0.0))
    elif kind == "scalar":
        s.set_scalar(1.0 + 0.1 * np.sin(2 * np.pi * grid[0] / 32))


@pytest.mark.parametrize("refine", [None, False, True])
@pytest.mark.parametrize("kind", ["body_force", "field", "sponge"])
def test_set_scalar_uses_the_stored_velocity(refine, kind):
    """Issue 14: a scalar set after a run starts with the flux of the velocity that
    velocity() gives, whatever force is set for the next step."""
    out = []
    for order in (("force", "scalar"), ("scalar", "force")):
        s = _periodic("Solver" if refine is None else "RefinedSolver", bool(refine))
        s.add_scalar(0.05)
        s.set_uniform(1.0, (0.05, 0.0))
        s.run(20)
        for step in order:
            if step == "scalar":
                _set_force(s, "scalar")
            elif kind == "body_force":
                s.body_force = (1e-3, 0.0)
            else:
                _set_force(s, kind)
        s.run(1)
        out.append(s.scalar(0))
    assert np.abs(out[0] - out[1]).max() < 1e-14


@pytest.mark.parametrize("kind", ["body_force", "field"])
def test_changed_force_starts_at_the_same_time_on_every_level(kind):
    """Issue 13: in a uniform box the step after a change of the force F -> G gains
    (F + G)/2 on every level, as on one level, and G in every later step."""
    G = np.array([1e-3, 5e-4])
    s = _periodic("RefinedSolver", True)
    s.set_uniform(1.0, U0)
    s.run(5)
    u = s.velocity()
    if kind == "body_force":
        s.body_force = tuple(G)
    else:
        s.set_body_force_field(np.ones((2, 32, 32)) * (G - F).reshape(2, 1, 1))
    for n in range(1, 11):
        s.run(1)
        du = (np.array(F) + G) / 2 + (n - 1) * G
        assert np.abs(s.velocity() - u - du.reshape(2, 1, 1)).max() < 1e-14


@pytest.mark.parametrize("name, refine", [("Solver", False), ("RefinedSolver", False), ("RefinedSolver", True)])
def test_velocity_uses_tau_and_brinkman_of_last_step(name, refine):
    """Issue 10: a new tau (porous cells) or Brinkman field does not change the velocity
    of the last step, and the run goes on as before."""
    ids = np.zeros((32, 32), np.uint8)

    def porous():
        s = getattr(lattiflow, name)((32, 32), device="cpu")
        ids[8:20, 4:28] = s.add_porous(0.6, 2.0)
        if name == "Solver":
            s.geometry = ids
        else:
            s.build(geometry=lambda x, y: ids[x.astype(int), y.astype(int)],
                    refine=[((4, 0), (24, 32), 1)] if refine else [])
        return s

    def brinkman():
        s = _periodic(name, refine)
        s.set_brinkman(np.where(ids > 0, 0.3, 0.0))
        return s

    def views(s):
        cells = [(3, 4), (10, 10), (18, 20)]
        return (_levels(s) if name != "Solver" else [s.velocity()]) + [s.probe(cells)["velocity"]]

    for make, change in ((porous, lambda s: s.set_tau(0.9)),
                         (brinkman, lambda s: s.set_brinkman(np.where(ids > 0, 0.1, 0.0)))):
        a, b = make(), make()
        for s in (a, b):
            s.body_force = F
            s.set_uniform(1.0, U0)
            s.run(5)
        u = views(a)
        change(a)
        change(b)
        assert all(np.array_equal(x, y) for x, y in zip(views(a), u))
        a.run(3)
        b.run(3)
        assert np.array_equal(a.velocity(), b.velocity())
        assert not np.array_equal(views(a)[0], u[0])
