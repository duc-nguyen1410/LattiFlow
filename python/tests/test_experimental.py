"""The one-time notice for experimental features (docs/feature-status.md)."""
import warnings

import numpy as np
import pytest

import lattiflow


@pytest.fixture
def fresh():
    """Forget which notices were given, and record every warning."""
    seen = set(lattiflow._experimental_seen)
    lattiflow._experimental_seen.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught
    lattiflow._experimental_seen.update(seen)


def _notices(caught):
    return [w for w in caught if issubclass(w.category, lattiflow.ExperimentalWarning)]


def test_experimental_entry_point_warns_once(fresh):
    for _ in range(3):  # the Smagorinsky LES model is experimental
        lattiflow.Solver((8, 8), device="cpu", smagorinsky=0.1)
    lattiflow.RefinedSolver((32, 32), device="cpu", smagorinsky=0.1)
    notices = _notices(fresh)
    assert len(notices) == 1
    text = str(notices[0].message)
    assert "Smagorinsky" in text
    assert "https://duc-nguyen1410.github.io/LattiFlow/feature-status.html" in text
    assert "lattiflow.ExperimentalWarning" in text  # says how to silence it
    assert notices[0].filename == __file__           # points at the user's line


def test_each_experimental_feature_has_its_own_notice(fresh):
    s = lattiflow.Solver((8, 8, 8), device="cpu", smagorinsky=0.1)
    s.add_scalar(0.05, expansion=1.0)
    s.set_buoyancy(0, 2.0)
    assert sorted(str(w.message).split(" is experimental")[0] for w in _notices(fresh)) == [
        "Buoyant convection in 3D", "The Smagorinsky LES model (smagorinsky > 0)"]


def test_stable_run_gives_no_notice(fresh):
    s = lattiflow.Solver((32, 16), tau=0.8, device="cpu", collision="trt")
    wall = s.add_boundary("wall")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, [0, -1]] = wall
    s.geometry = ids
    s.body_force = (1e-6, 0.0)
    s.add_scalar(0.05, expansion=1.0)   # buoyancy in 2D is stable
    s.gravity = (0.0, -1e-5)
    s.run(20)
    assert np.isfinite(s.velocity()).all()
    r = lattiflow.RefinedSolver((32, 32), device="cpu")
    r.build()
    r.run(2)
    assert _notices(fresh) == []


def test_notice_can_be_silenced():
    seen = set(lattiflow._experimental_seen)
    lattiflow._experimental_seen.clear()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # any warning that gets through fails the test
            warnings.simplefilter("ignore", lattiflow.ExperimentalWarning)
            lattiflow.Solver((8, 8), device="cpu", smagorinsky=0.1)
    finally:
        lattiflow._experimental_seen.update(seen)
