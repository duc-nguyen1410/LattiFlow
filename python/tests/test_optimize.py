"""The optimizers' loop (continuation, warnings, limits) on a stand-in solver,
the derivative by the design with a real one, and sums of objectives. The adjoint itself
is tested in test_adjoint.py."""

import numpy as np
import pytest

import lattiflow
from lattiflow import adjoint as adj
from lattiflow import heat, optimize
from lattiflow import shape as sh


class Stub:
    """A flow that is always steady, with J = 1 and no gradient: the design never changes."""

    shape, num_scalars = (8, 8), 1

    def __init__(self, converged=True):
        self.converged, self.steps = converged, 0

    def velocity(self):
        return np.ones((2, 8, 8))

    def scalar(self, i):
        return np.ones((8, 8))

    def run(self, n):
        self.steps += n

    def set_brinkman(self, alpha):
        pass

    def set_diffusivity_field(self, d, s):
        pass

    def objective(self, obj):
        return 1.0

    def adjoint(self, obj, tolerance):
        z = np.zeros((8, 8))
        return dict(objective=1.0, gradient=z, diffusivity_gradient=[z], steps=1,
                    residual=0.5, converged=self.converged)


def flow(sim, **kw):
    return optimize.topology_optimize(sim, None, np.ones((8, 8), bool), 0.5, 1.0, verbose=False,
                                      move=1e-9, **kw)


def heat_(sim, **kw):
    return heat.heat_topology_optimize(sim, None, np.ones((8, 8), bool), 0.5, 1.0, d_fluid=0.1,
                                       d_solid=0.2, verbose=False, move=1e-9, **kw)


@pytest.mark.parametrize("optimizer", [flow, heat_])
def test_step_continuation_is_finished(optimizer):
    r = optimizer(Stub(), iterations=20, beta=lambda it: 1.0 if it < 5 else 8.0)
    assert [h["beta"] for h in r.history] == [1.0] * 5 + [8.0]


@pytest.mark.parametrize("optimizer", [flow, heat_])
def test_unconverged_adjoint_warns(optimizer):
    with pytest.warns(UserWarning, match="adjoint did not converge"):
        r = optimizer(Stub(converged=False), iterations=1)
    assert r.history[0]["adjoint_residual"] == 0.5


@pytest.mark.parametrize("optimizer", [flow, heat_])
def test_no_iterations_is_an_error(optimizer):
    with pytest.raises(ValueError, match="iterations"):
        optimizer(Stub(), iterations=0)


@pytest.mark.parametrize("steady", [optimize.steady, heat.steady_coupled])
def test_steady_returns_the_steps_it_ran(steady):
    class Unsteady(Stub):
        def velocity(self):
            return np.full((2, 8, 8), 1.0 + self.steps)

    sim = Unsteady()
    assert steady(sim, chunk=500, max_steps=750) == sim.steps == 500


@pytest.mark.parametrize("optimizer", ["flow", "heat"])
def test_derivative_by_the_design(optimizer, monkeypatch):
    """dJ/d(design) as the optimizer gives it to the MMA, so with the filter, the projection and the interpolation
    of the drag and of the conductivity, against central differences of J, for two cells."""
    seen, update = [], optimize.MMA.update
    monkeypatch.setattr(optimize.MMA, "update",
                        lambda self, x, f, df, *a: seen.append(df) or update(self, x, f, df, *a))
    shape, heated = (16, 10), optimizer == "heat"
    design = np.zeros(shape, bool)
    design[5:11, 2:8] = True
    weight = np.random.default_rng(3).random(shape)

    def run(x0):
        s = lattiflow.Solver(shape, tau=0.8, precision="double")
        wall, hot = s.add_boundary("wall", scalar=0.0), s.add_boundary("wall", scalar=1.0)
        ids = np.zeros(shape, np.uint8)
        ids[:, 0], ids[:, -1] = hot, wall
        ids[0, 1:-1] = s.add_boundary("velocity", velocity=(0.02, 0.0), scalar=0.0)
        ids[-1, 1:-1] = s.add_boundary("pressure")
        s.geometry = ids
        kw = dict(filter_radius=1.8, beta=2.0, iterations=1, x0=x0, steady_tol=1e-13, adjoint_tol=1e-12, verbose=False)
        if heated:
            s.add_scalar(0.05)
            r = heat.heat_topology_optimize(s, adj.Objective(scalar=weight[None]), design, 0.5, 0.2, d_fluid=0.05,
                                            d_solid=0.15, **kw)
        else:
            r = optimize.topology_optimize(s, adj.dissipation(), design, 0.5, 0.2, **kw)
        return r.history[0]["J"]

    x = 0.3 + 0.5 * np.random.default_rng(5).random(shape)
    J = run(x)
    dJ = np.zeros(shape)
    dJ[design] = seen[0] * abs(J)                        # the optimizer divides by the first |J|
    for cell in ((5, 2), (7, 4)):                        # a corner of the design cells, and one inside
        h = np.zeros(shape)
        h[cell] = 1e-3
        exact = (run(x + h) - run(x - h)) / 2e-3
        assert dJ[cell] == pytest.approx(exact, rel=1e-4)


def test_sum_with_one_velocity_target():
    a = adj.Objective(c=np.ones((8, 8)), u_target=np.ones((2, 8, 8)))
    b = adj.Objective(c=np.ones((8, 8)))
    for p, q in ((a, b), (b, a)):
        with pytest.raises(ValueError, match="u_target"):
            p + q
    assert (a + adj.Objective(a=np.ones((8, 8)))).u_target is a.u_target


def test_shape_refuses_scalar_terms():
    sim = lattiflow.Solver((8, 8), tau=0.8)
    for obj in (adj.Objective(flux_id=1, flux_scale=1.0), adj.Objective(scalar=np.ones((1, 8, 8)))):
        for call in (sh.objective, sh.adjoint):
            with pytest.raises(ValueError, match="scalar"):
                call(sim, obj)
