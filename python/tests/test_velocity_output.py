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
