"""Tests of the reference state (Solver.set_reference, Simulation.set_reference_state): the
populations are then read and set as the difference from a stored state, which
lattiflow.ecs takes as it is; and of two fixes of lattiflow.ecs that plane Couette
flow needed (a trial state that the time stepping cannot take; the mirror across
walls with different boundary ids)."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import ecs


DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])


def couette(collision, device="cpu", nx=6, cells=8):
    """Plane Couette flow in 2D: walls at y = -1, 1 moving at -1, +1, Re = 20."""
    d = 2.0 / cells
    sim = lf.Simulation(x=(0, nx * d), y=(-1, 1), ref_length=2.0, cells=cells, ref_velocity=1.0,
                        viscosity=1 / 20, periodic=(True, False), device=device, collision=collision)
    sim.set_boundary("y-", "wall", velocity=(-1.0, 0.0))
    sim.set_boundary("y+", "wall", velocity=(1.0, 0.0))
    return sim


def settle(sim):
    """Step to the laminar state (to round-off: it never becomes stationary to the last bit)."""
    sim.solver.run(20000)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["mrt", "trt"])
def test_reference_makes_laminar_flow_an_exact_fixed_point(collision, device):
    sim = couette(collision, device)
    settle(sim)
    sim.set_reference_state()                    # the discrete laminar state, not its equilibrium
    fmap = ecs.FlowMap(sim.solver)
    x = fmap.state()
    assert not x.any()                           # h = 0 exactly
    assert not fmap(x, 11).any()                 # and it stays 0 exactly
    assert np.abs(sim.velocity()[0] - sim.coordinates()[1]).max() < 1e-3   # outputs: the total flow
    # a small h comes back to round-off
    h = 1e-3 * np.random.default_rng(0).standard_normal(x.size)
    fmap.set_state(h)
    assert np.abs(fmap.state() - h).max() < 1e-15
    # without the reference the laminar state moves by round-off
    fmap.set_state(x)
    sim.set_reference_state(remove=True)
    fmap = ecs.FlowMap(sim.solver)
    x = fmap.state()
    assert 0 < np.abs(fmap(x, 11) - x).max() < 1e-12


def test_without_reference_nothing_changes():
    sim = couette("trt")
    s = sim.solver
    s.run(20)
    core = s._c.populations(-1).reshape(*s.shape, -1)
    f = s.populations()
    assert np.array_equal(f, core)               # the populations of the core, bit for bit
    s.set_populations(f)
    assert np.array_equal(s._c.populations(-1).reshape(*s.shape, -1), core)
    # a reference, then its removal: as before
    s.set_reference(f)
    assert not s.populations().any()
    s.set_populations(np.zeros_like(f))
    assert np.array_equal(s._c.populations(-1).reshape(*s.shape, -1), core)
    s.set_reference(f)
    s.run(3)                                     # f is not a steady state
    with pytest.raises(RuntimeError, match="not steady"):
        s.populations()
    s.set_reference(None)
    s.set_populations(f)
    assert np.array_equal(s.populations(), core)
    with pytest.raises(ValueError):
        s.set_reference(f[..., :-1])


@pytest.mark.parametrize("change", [lambda sim: setattr(sim.solver, "body_force", (1e-4, 0.0)),
                                    lambda sim: sim.solver.set_tau(0.9),
                                    lambda sim: sim.set_boundary("y-", "wall", velocity=(0.0, 0.0))])
def test_a_reference_of_other_equations_is_reported(change):
    sim = couette("trt")
    settle(sim)
    sim.set_reference_state()
    fmap = ecs.FlowMap(sim.solver)
    x = fmap.state()
    assert not fmap(x, 11).any()
    change(sim)
    with pytest.raises(RuntimeError, match="not steady"):
        fmap(x, 11)


def test_no_reference_is_left_after_an_error():
    sim = couette("trt")
    sim.add_scalar(0.01, scheme="weno5")         # has no populations
    with pytest.raises(ValueError, match="no populations"):
        sim.set_reference_state()
    sim.run(steps=3)
    assert sim.solver.populations().any()


def test_newton_is_the_same_with_and_without_reference():
    # plane Couette flow from rest, with the state as it is and as the difference from laminar flow
    def history(reference):
        sim = couette("trt")
        if reference:
            settle(sim)
            sim.set_reference_state()
            sim.set_velocity((0.0, 0.0))
        fmap = ecs.FlowMap(sim.solver)
        r = ecs.newton(fmap, fmap.state(), 51, tol=1e-8, max_iter=6, krylov_dim=30, krylov_dim_min=5,
                       trust_radius=1e3, eps=1e-7)   # the same step for both: the default is relative to |x|
        assert r.success
        return np.array(r.history), sim.velocity()

    (h0, u0), (h1, u1) = history(False), history(True)
    # the same iterates; the Jacobian is a finite difference with a step of 1e-7, so
    # round-off (1e-16) shows in the residuals at a relative 1e-9
    assert len(h0) == len(h1), (h0, h1)
    assert np.allclose(h0, h1, rtol=1e-6, atol=1e-8 * h0[0]), (h0, h1)
    assert np.abs(u0 - u1).max() < 1e-7             # both converged to 1e-8 only


def test_tangent_with_reference():
    sim = couette("trt")
    settle(sim)
    fmap = ecs.FlowMap(sim.solver)
    x = fmap.state()
    v = np.random.default_rng(1).standard_normal(x.size)
    jv = ecs.tangent(fmap, x, v, 7)
    sim.set_reference_state()
    fmap = ecs.FlowMap(sim.solver)               # made after the reference: its state is h
    assert np.allclose(ecs.tangent(fmap, np.zeros_like(x), v, 7), jv, rtol=1e-12, atol=1e-14)
    fd = ecs.jacobian_vector(fmap, np.zeros_like(x), v, 7, eps=1e-6)
    assert np.abs(fd - jv).max() < 1e-5 * np.abs(jv).max(), np.abs(fd - jv).max()


def test_trial_state_that_fails_is_a_failed_step():
    # the residual is not a number for steps longer than 0.1: the step must be shortened
    A, b = -np.eye(3), np.array([1.0, 2.0, 2.0])
    Q, H, k, beta, w, res_sq = ecs.gmres_hookstep(lambda v: A @ v, b, 3, radius=10.0)

    def evaluate(dx):
        n = np.nan if np.linalg.norm(dx) > 0.1 else np.linalg.norm(b - A @ dx)
        return n, None

    dx, error, radius, _ = ecs.trust_region_step(Q, H, k, beta, w, res_sq, 10.0, np.linalg.norm(b),
                                                 evaluate, 1e-6, 10.0)
    assert np.linalg.norm(dx) <= 0.1
    assert np.isfinite(evaluate(dx)[0]) and evaluate(dx)[0] < np.linalg.norm(b)
    # never a number: no step at all
    dx, *_ = ecs.trust_region_step(Q, H, k, beta, w, res_sq, 10.0, np.linalg.norm(b),
                                   lambda dx: (np.nan if dx.any() else np.linalg.norm(b), None), 1e-3, 10.0)
    assert not dx.any()


def test_reflect_across_walls_with_different_ids():
    sim = couette("trt")
    sim.solver.run(50)
    fmap = ecs.FlowMap(sim.solver)
    x = fmap.state() + 1e-4 * np.random.default_rng(2).standard_normal(fmap.size())
    with pytest.raises(ValueError):
        fmap.reflect(x, 1)                                    # the default asks for the same ids
    R = lambda v: fmap.reflect(fmap.reflect(v, 0), 1, same_boundaries=False)   # x -> -x, y -> -y
    assert np.array_equal(R(R(x)), x)
    assert np.abs(fmap(R(x), 9) - R(fmap(x, 9))).max() < 1e-13
