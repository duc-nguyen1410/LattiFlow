"""Derived fields, reductions, averages and statistics of a refined grid, with
the calls of ``Solver`` (docs/algorithms/refined_output.md). The kernels are
tested in tests/test_refined_post.cpp; here the Python calls: the same names,
arguments and results as on ``Solver``, and ``level=``."""
import inspect

import numpy as np
import pytest

import lattiflow
from lattiflow import post

N = 32
BOX = [((0, 0), (16, 16), 1)]      # one of the four 16 x 16 blocks of level 0


def convection(refine, steps=60):
    """A heated periodic channel (walls on y) with a square in it."""
    s = lattiflow.Solver((N, N), tau=0.7, device="cpu", refine=refine)
    hot = s.add_boundary("wall", scalar=1.0)
    cold = s.add_boundary("wall", scalar=0.0)
    ids = np.zeros((N, N), np.uint8)
    ids[:, 0], ids[:, -1] = hot, cold
    ids[14:18, 14:18] = cold
    s.geometry = ids
    s.add_scalar(0.05, expansion=1.0, reference=0.5)
    s.gravity = (0.0, -1e-4)
    s.body_force = (1e-5, 0.0)
    s.set_uniform(1.0, (0.03, 0.01))
    s.set_scalar(0.4)
    s.run(steps)
    s.start_averaging(("velocity", "scalar:0"), every=2)
    s.run(20)
    return s


def same(a, b, tol=1e-12):
    """Equal to ``tol`` relative to the largest value (arrays, floats, tuples, dicts)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, tuple):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.allclose(a, b, rtol=0, equal_nan=True,
                                              atol=tol * np.nanmax(np.abs(b), initial=1e-300))


# every call, with the arguments of Solver
CALLS = {
    "derived": lambda s: s.derived("vorticity", dx=0.1),
    "grad": lambda s: s.grad("scalar", 0.1),
    "div": lambda s: s.div(),
    "curl": lambda s: s.curl(),
    "laplacian": lambda s: s.laplacian("velocity"),
    "vorticity": lambda s: s.vorticity(),
    "strain_rate": lambda s: s.strain_rate(),
    "dissipation": lambda s: s.dissipation(),
    "q_criterion": lambda s: s.q_criterion(),
    "liutex": lambda s: s.liutex(),
    "liutex_magnitude": lambda s: s.liutex_magnitude(),
    "omega_criterion": lambda s: s.omega_criterion(),
    "liutex_omega": lambda s: s.liutex_omega(),
    "delta_criterion": lambda s: s.delta_criterion(),
    "stream_function": lambda s: s.stream_function(),
    "wall_shear_stress": lambda s: s.wall_shear_stress(),
    "thermal_dissipation": lambda s: s.thermal_dissipation(0),
    "integrate": lambda s: s.integrate("velocity", dx=0.5, region=((2, 3), (20, None))),
    "mean": lambda s: s.mean("vorticity", region=np.arange(N * N).reshape(N, N) % 2),
    "norm": lambda s: (s.norm("velocity"), s.norm("velocity", 1), s.norm("velocity", np.inf)),
    "rms": lambda s: s.rms("velocity"),
    "max": lambda s: s.max("vorticity"),
    "min": lambda s: s.min("scalar:0"),
    "plane_average": lambda s: s.plane_average("velocity", axis=0),
    "surface_integral": lambda s: s.surface_integral("velocity", 0, 3),
    "flux_through": lambda s: s.flux_through(0, 3),
    "kinetic_energy": lambda s: s.kinetic_energy(),
    "enstrophy": lambda s: s.enstrophy(),
    "reynolds_number": lambda s: s.reynolds_number(30.0),
    "nusselt": lambda s: s.nusselt(),
    "sherwood": lambda s: s.sherwood(0, 1),
    "buoyancy_flux": lambda s: s.buoyancy_flux(),
    "time_average": lambda s: s.time_average("velocity"),
    "time_rms": lambda s: s.time_rms("scalar:0"),
    "time_covariance": lambda s: s.time_covariance("velocity", "scalar:0"),
    "reynolds_stress": lambda s: s.reynolds_stress(),
    "fft": lambda s: np.abs(s.fft("velocity")),
    "energy_spectrum": lambda s: s.energy_spectrum(dx=0.1),
    "scalar_spectrum": lambda s: s.scalar_spectrum(0, dx=0.1),
    "pdf": lambda s: s.pdf("scalar", bins=10),
    "joint_pdf": lambda s: s.joint_pdf("scalar", s.velocity()[0], bins=5),
    "skewness": lambda s: s.skewness("scalar"),
    "flatness": lambda s: s.flatness("scalar"),
}


def test_every_call_without_boxes_equals_the_uniform_solver():
    u, r = convection(None), convection([])
    assert u.averaging_samples == r.averaging_samples == 10
    # (the buoyancy flux is a mean of values of both signs: round-off of the larger terms)
    bad = [name for name, call in CALLS.items()
           if not same(call(r), call(u), 1e-11 if name == "buoyancy_flux" else 1e-12)]
    assert bad == []
    for name in CALLS:              # the same arguments, plus level=
        a = inspect.signature(getattr(lattiflow.Solver, name)).parameters
        b = inspect.signature(getattr(lattiflow.RefinedSolver, name)).parameters
        assert list(b) == [*a, "level"]


def test_every_call_on_each_level():
    r = convection(BOX)
    for level, n in ((0, N), (1, 2 * N), (None, 2 * N)):
        assert r.vorticity(level=level).shape == (n, n)
        assert r.grad("velocity", level=level).shape == (2, 2, n, n)
        assert r.plane_average("scalar", axis=1, level=level).shape == (n,)
        assert r.time_average(level=level).shape == (2, n, n)
        assert r.fft(level=level).shape == (2, n, n)
    # integrals are in level-0 units on every grid; here from the two grids
    for name in ("kinetic_energy", "enstrophy"):
        fine, coarse = getattr(r, name)(), getattr(r, name)(level=0)
        print(name, fine, coarse)
        assert coarse == pytest.approx(fine, rel=0.15)
    assert r.integrate("scalar") == pytest.approx(r.total_scalar(), rel=1e-13)
    assert r.integrate("scalar", level=0) == pytest.approx(
        r.integrate(r.derived("value", "scalar", level=0), level=0), rel=1e-13)
    # the value itself: velocity() where the finest level owns the cell
    own = r.level_map() == 1
    ids = r._cell_ids()
    assert np.array_equal(r.derived("value", "velocity")[:, own & (ids == 0)],
                          r.velocity()[:, own & (ids == 0)])
    # fields given as arrays are on the grid of the level
    f = np.random.default_rng(1).random((2 * N, 2 * N))
    assert r.mean(f) == pytest.approx(f[ids == 0].mean(), rel=1e-13)
    with pytest.raises(ValueError, match=r"field must have shape \(..., 32, 32\)"):
        r.mean(f, level=0)
    with pytest.raises(ValueError, match="device=True is not available on a refined grid"):
        r.vorticity(device=True)


def test_spectrum_wavenumbers_are_in_level0_units():
    s = lattiflow.Solver((N, N), tau=0.8, device="cpu", refine=BOX)
    s.add_scalar(0.05)
    s.set_scalar(lambda x, y: np.cos(2 * np.pi * 3 * x / N))
    for level in (0, 1):
        k, e = s.scalar_spectrum(dx=0.5, level=level)
        assert k[np.argmax(e)] == pytest.approx(2 * np.pi * 3 / (N * 0.5))
        assert e.sum() * k[1] == pytest.approx(0.25, rel=0.02)      # variance / 2
    assert post.periodic_axes(lattiflow._LevelGrid(s, 0)) == (0, 1)


def test_monitor_and_averages_before_the_first_step():
    s = lattiflow.Solver((N, N), tau=0.7, device="cpu", refine=BOX)
    s.start_averaging("velocity", every=5)      # before the blocks exist
    s.body_force = (1e-5, 0.0)
    ts = s.monitor(energy=s.kinetic_energy).run(20, every=10)
    assert len(ts["energy"]) >= 2 and ts["energy"][-1] > 0
    assert s.averaging_samples == 4
    s.stop_averaging()
    s.run(5)
    assert s.averaging_samples == 4
    s.reset_averaging()
    assert s.averaging_samples == 0
    with pytest.raises(ValueError, match="cannot average 'vorticity' on a refined grid"):
        s.start_averaging("vorticity")
