"""Start of a run on a refined grid: the first step gives the same on every level
(known issue 25 was a kick in the cells next to a level edge)."""
import numpy as np
import pytest

import lattiflow as lf

BOXES = {"box": [((16, 16), (48, 48), 1)], "strip": [((16, 0), (48, 64), 1)],
         "three levels": [((16, 16), (48, 48), 1), ((24, 24), (40, 40), 2)]}


@pytest.mark.parametrize("collision", ["bgk", "trt", "hrr"])
@pytest.mark.parametrize("boxes", BOXES)
def test_uniform_force_from_rest(boxes, collision):
    g = 1e-6                                             # small: the rest of the error goes with g^2
    sim = lf.Solver((64, 64), tau=0.8, device="cpu", precision="double", collision=collision,
                    refine=BOXES[boxes])
    sim.body_force = (g, 0.0)
    sim.set_uniform(1.0, (0.0, 0.0))
    for n in (1, 7, 42):
        sim.run(n)
        for level in range(sim.num_levels):
            u = sim.velocity(level)
            assert np.nanmax(np.abs(u[0] - g * sim.time_step)) < 1e-6 * g * sim.time_step
            assert np.nanmax(np.abs(u[1])) < 1e-6 * g * sim.time_step


@pytest.mark.parametrize("boxes", BOXES)
def test_uniform_source_from_the_start(boxes):
    rate = 1e-3
    sim = lf.Solver((64, 64), tau=0.8, device="cpu", precision="double", refine=BOXES[boxes])
    i = sim.add_scalar(0.1)
    sim.set_scalar_source(i, rate=rate)
    sim.set_uniform(1.0, (0.05, 0.02))
    sim.set_scalar(1.0, i)
    for n in (1, 7, 42):
        sim.run(n)
        assert np.abs(sim.scalar(i) - 1 - rate * sim.time_step).max() < 1e-6 * rate * sim.time_step
