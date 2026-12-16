"""Refined grids: errors while building, averages after a restart, uneven padding, finer levels."""
import numpy as np
import pytest

import lattiflow

BOX = [((16, 16), (48, 48), 1)]


def test_error_while_building_can_be_caught():
    """The wall lies on a level edge: every later call gives the same error, none crashes."""
    s = lattiflow.Solver((64, 64), tau=0.6, device="cpu", refine=BOX)
    s.add_geometry(lattiflow.circle((16.0, 32.0), 6.0))
    for call in (lambda: s.run(1), lambda: s.run(1), lambda: s.velocity()):
        with pytest.raises(RuntimeError, match="touches a refinement interface"):
            call()


def test_averages_start_again_after_load_checkpoint(tmp_path):
    s = lattiflow.Solver((64, 64), tau=0.6, device="cpu", refine=BOX)
    s.set_uniform(1.0, (0.05, 0.0))
    s.start_averaging(("velocity",))
    s.run(10)
    s.save_checkpoint(tmp_path / "a.chk")
    s.run(10)
    s.load_checkpoint(tmp_path / "a.chk")
    assert s.averaging_samples == 0
    s.run(5)
    assert s.averaging_samples == 5
    assert s.time_average("velocity")[0] == pytest.approx(0.05, abs=1e-12)


def test_sponge_and_source_with_uneven_padding():
    """29 cells and the boundary layers fill two blocks: one layer below, two above."""
    s = lattiflow.Simulation(x=(0, 32), y=(0, 29), length=10.0, cells=10, velocity=1.0,
                             viscosity=0.5, density=1.0, periodic=(True, False),
                             refine=[((8, 8), (24, 20), 1)], device="cpu")
    s.add_scalar(0.5, source=np.ones(s.shape))
    s.set_sponge(s.sponge_ramp({"y+": 5.0}, 0.1))
    s.run(steps=10)
    assert s.scalar(0).mean() == pytest.approx(s.time, rel=0.05)


def test_pdf_on_a_level_finer_than_the_finest():
    s = lattiflow.Solver((32, 32), tau=0.6, device="cpu", refine=[((8, 8), (24, 24), 1)])
    s.add_scalar(0.05)
    s.set_scalar(np.random.default_rng(0).random((32, 32)), 0)
    centres, density = s.pdf("scalar:0", bins=8, range=(0.0, 1.0), level=2)
    assert np.allclose(centres, (np.arange(8) + 0.5) / 8)
    assert density.sum() / 8 == pytest.approx(1.0)
