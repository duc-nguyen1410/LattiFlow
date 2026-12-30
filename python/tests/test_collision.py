"""Collision models (collision="bgk" | "trt" | "mrt" | "hrr", trt_lambda,
smagorinsky, hrr_sigma) through the Python API. The physics checks are in
tests/test_collision.cpp."""
import os

import numpy as np
import pytest

import lattiflow


def test_defaults_and_properties():
    s = lattiflow.Solver((8, 8), device="cpu")
    assert s.collision == "bgk"
    assert s.trt_lambda == pytest.approx(3 / 16)
    assert s.smagorinsky == 0.0
    t = lattiflow.Solver((8, 8), device="cpu", collision="TRT", trt_lambda=0.25, smagorinsky=0.1)
    assert (t.collision, t.trt_lambda, t.smagorinsky) == ("trt", 0.25, 0.1)


def test_errors():
    with pytest.raises(ValueError):
        lattiflow.Solver((8, 8), device="cpu", collision="cumulant")
    with pytest.raises(ValueError):
        lattiflow.Solver((8, 8, 8), lattice="D3Q27", device="cpu", collision="mrt")
    with pytest.raises(ValueError):
        lattiflow.Solver((8, 8), device="cpu", collision="trt", trt_lambda=0.0)
    with pytest.raises(ValueError):
        lattiflow.Solver((8, 8), device="cpu", smagorinsky=-0.1)


def poiseuille_error(collision, tau, shape=(2, 18)):
    H, G = shape[1] - 2, 1e-6
    s = lattiflow.Solver(shape, tau=tau, device="cpu", collision=collision)
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    s.geometry = ids
    s.body_force = (G,) + (0.0,) * (len(shape) - 1)
    nu = s.viscosity
    s.run(int(6 * H * H / nu))
    y = np.arange(1, H + 1) - 0.5
    exact = G / (2 * nu) * y * (H - y)
    u = s.velocity()[0][0, 1:H + 1]
    if u.ndim > 1:
        u = u[:, 0]
    return np.abs(u - exact).max() / exact.max()


@pytest.mark.parametrize("collision", ["trt", "mrt"])
def test_poiseuille_exact_for_any_tau(collision):
    # Lambda = 3/16: bounce-back walls exactly half-way, independent of tau
    for tau in (0.7, 2.0):
        assert poiseuille_error(collision, tau) < 1e-8
    assert poiseuille_error(collision, 1.5, shape=(2, 18, 2)) < 1e-8  # D3Q19


def test_bgk_wall_error_grows_with_tau():
    assert poiseuille_error("bgk", 2.0) > 10 * poiseuille_error("bgk", 0.7)


def test_les_off_is_bgk():
    out = []
    for kw in ({}, {"collision": "bgk", "smagorinsky": 0.0}):
        s = lattiflow.Solver((16, 12), tau=0.6, device="cpu", **kw)
        u = np.zeros((2, 16, 12))
        u[1] = 0.05 * np.sin(2 * np.pi * np.arange(16) / 16)[:, None]
        s.set_fields(np.ones((16, 12)), u)
        s.run(50)
        out.append(s.populations())
    assert np.array_equal(out[0], out[1])


def test_les_adds_viscosity():
    # a shear wave decays faster with the eddy viscosity of the Smagorinsky model
    amp = {}
    for cs in (0.0, 0.2):
        s = lattiflow.Solver((32, 4), tau=0.51, device="cpu", collision="trt", smagorinsky=cs)
        u = np.zeros((2, 32, 4))
        u[1] = 0.05 * np.sin(2 * np.pi * np.arange(32) / 32)[:, None]
        s.set_fields(np.ones((32, 4)), u)
        s.run(500)
        amp[cs] = np.abs(s.velocity()[1]).max()
    assert np.isfinite(amp[0.2]) and amp[0.2] < amp[0.0]


def test_hrr_properties_and_errors():
    s = lattiflow.Solver((8, 8), device="cpu", collision="hrr")
    assert (s.collision, s.hrr_sigma) == ("hrr", 0.995)
    t = lattiflow.Solver((8, 8, 8), device="cpu", collision="HRR", hrr_sigma=0.98)
    assert t.hrr_sigma == 0.98
    r = lattiflow.RefinedSolver((32, 32), device="cpu", collision="hrr")
    assert (r.collision, r.hrr_sigma) == ("hrr", 0.995)
    for kw in ({"hrr_sigma": 1.2}, {"hrr_sigma": -0.1}, {"smagorinsky": 0.1}):
        with pytest.raises(ValueError):
            lattiflow.Solver((8, 8), device="cpu", collision="hrr", **kw)


@pytest.mark.parametrize("shape", [(2, 18), (2, 18, 2)])
def test_hrr_poiseuille_second_order(shape):
    e16 = poiseuille_error("hrr", 0.8, shape)
    e32 = poiseuille_error("hrr", 0.8, shape[:1] + (34,) + shape[2:])
    assert e16 < 2e-2 and e16 / e32 > 3.5


def test_hrr_conserves_mass_and_decays_shear_wave():
    # periodic shear wave: mass exact, amplitude decays at the rate of nu
    s = lattiflow.Solver((32, 4), tau=0.8, device="cpu", collision="hrr")
    u = np.zeros((2, 32, 4))
    u[1] = 0.01 * np.sin(2 * np.pi * np.arange(32) / 32)[:, None]
    s.set_fields(np.ones((32, 4)), u)
    m0 = s.mass()
    s.run(400)
    k = 2 * np.pi / 32
    exact = 0.01 * np.exp(-s.viscosity * k * k * 400)
    assert abs(s.mass() - m0) < 1e-10 * m0
    assert abs(np.abs(s.velocity()[1]).max() - exact) < 0.01 * exact


def test_hrr_restart_is_seamless():
    # the strain comes from the populations: run(30) + run(30) == run(60)
    out = []
    for chunks in ((60,), (30, 30)):
        s = lattiflow.Solver((16, 12), tau=0.6, device="cpu", collision="hrr")
        u = np.zeros((2, 16, 12))
        u[1] = 0.05 * np.sin(2 * np.pi * np.arange(16) / 16)[:, None]
        s.set_fields(np.ones((16, 12)), u)
        for n in chunks:
            s.run(n)
        out.append(s.populations())
    assert np.array_equal(out[0], out[1])


def hrr_buoyant_run(shape, steps):
    s = lattiflow.Solver(shape, tau=0.62, device="cpu", collision="hrr")
    rng = np.random.default_rng(1)
    s.set_fields(np.ones(shape), 0.02 * rng.standard_normal((len(shape),) + tuple(shape)))
    s.add_scalar(0.03, expansion=1.0, reference=0.5)
    s.set_scalar(rng.random(shape))
    s.gravity = (0.0, -1e-3) + (0.0,) * (len(shape) - 2)
    s.run(steps)
    return s.populations()


@pytest.mark.parametrize("shape", [(96, 80), (24, 20, 16)])
def test_hrr_with_buoyant_scalar_repeats_bit_for_bit(shape):
    # The strain rate needs the neighbours' velocity, hence their buoyancy
    # force: it must not read the scalar value that the same pass writes.
    if int(os.environ.get("LATTIFLOW_NUM_THREADS", "8")) < 2:
        pytest.skip("needs more than one thread")
    first = hrr_buoyant_run(shape, 3)
    for _ in range(5):
        assert np.array_equal(hrr_buoyant_run(shape, 3), first)


@pytest.mark.parametrize("collision, tau, time", [("trt", 0.5014, 1.2), ("mrt", 0.505, 0.4)])
def test_shear_layer_near_tau_half(collision, tau, time):
    """Issue 26: a periodic tanh shear layer ended in NaN with Lambda = 3/16. The solver uses
    at most s (1/10 + 20 s), s = tau - 1/2; so does a refined solver without refinement."""
    n, U = 128, 0.04
    x, y = (np.indices((n, n)) + 0.5) / n
    ux = U * np.where(y < 0.5, np.tanh(80 * (y - 0.25)), np.tanh(80 * (0.75 - y)))
    u = np.array([ux, 0.05 * U * np.sin(2 * np.pi * (x + 0.25))])
    s = tau - 0.5

    def run(steps, cls=lattiflow.Solver, **options):
        sim = cls((n, n), tau=tau, collision=collision, device="cpu", precision="double", **options)
        if cls is lattiflow.RefinedSolver:
            sim.build(geometry=lambda x, y: np.zeros(x.shape, np.uint8))
            sim.set_populations(first)
        else:
            sim.set_fields(np.ones((n, n)), u)
        sim.run(steps)
        return sim

    sim = run(int(time * n / U))
    assert np.abs(sim.velocity()).max() < 2 * U
    bound = run(50, trt_lambda=s * (0.1 + 20 * s))
    first = run(0).populations()
    same = run(50)
    assert np.array_equal(same.velocity(), bound.velocity())
    assert np.abs(run(50, lattiflow.RefinedSolver).velocity() - same.velocity()).max() < 1e-13


@pytest.mark.parametrize("refine", [False, True])
@pytest.mark.parametrize("lattice, collision", [
    (lattice, collision) for lattice in ("D2Q9", "D3Q19", "D3Q27")
    for collision in ("bgk", "trt", "mrt", "hrr") if (lattice, collision) != ("D3Q27", "mrt")])
@pytest.mark.parametrize("device", ["cpu"] + (["gpu"] if lattiflow.gpu_available() else []))
def test_cells_away_from_walls(device, lattice, collision, refine):
    """With and without a force, different kernels run (step_cells() in step_cells.hpp): without
    one, a CPU steps the cells that have no boundary cell around them as in a periodic flow, and a
    GPU leaves out the force term. A force of 1e-30 changes nothing else: both runs agree to
    round-off, also with new walls."""
    d = 2 if lattice == "D2Q9" else 3
    shape, ux = (48, 32, 16)[:d], (0.05, 0.0, 0.0)[:d]

    def run(force):
        box = {"refine": [((8, 8, 4)[:d], (24, 24, 12)[:d], 1)]} if refine else {}
        s = lattiflow.Solver(shape, tau=0.56, lattice=lattice, collision=collision, device=device,
                             precision="double", **box)
        ids = np.zeros(shape, np.uint8)
        ids[0], ids[-1] = s.add_boundary("velocity", velocity=ux), s.add_boundary("pressure")
        ids[:, 0] = ids[:, -1] = wall = s.add_boundary("wall")
        s.geometry = ids
        s.add_geometry(lattiflow.circle((15.3, 16.2), 4.0) if d == 2 else
                       lattiflow.sphere((15.3, 16.2, 8.1), 4.0))
        s.body_force = (force, 0.0, 0.0)[:d]
        s.set_uniform(1.0, ux)
        s.run(40)
        if not refine:
            ids[30:34, 8:20] = wall
            s.geometry = ids
            s.run(40)
        return s.populations()

    f = run(0.0)
    assert np.isfinite(f).all()
    assert np.abs(run(1e-30) - f).max() < 1e-13
