"""Nusselt numbers with two buoyant scalars, and HRR in a porous medium."""
import numpy as np
import pytest

import lattiflow as lf

GRIDS = [pytest.param({}, id="regular"), pytest.param(dict(refine=[]), id="refined")]


@pytest.mark.parametrize("grid", GRIDS)
def test_all_forms_of_the_nusselt_number_agree(grid):
    """Steady convection driven by heat and helped by salt: dissipation_u leaves out the work of the other one."""
    Ra, Pr, ratio, Le = 5000.0, 1.0, 0.3, 2.0
    nu, kappa = (Pr / Ra) ** 0.5, (Ra * Pr) ** -0.5
    sim = lf.Simulation((2.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0, viscosity=nu, periodic=(True, False),
                        device="cpu", precision="double", **grid)
    sim.add_scalar(kappa, buoyancy=(0.0, 1.0), name="T")
    sim.add_scalar(kappa / Le, buoyancy=(0.0, ratio), name="S")
    sim.set_boundary("y-", scalar=[1.0, 1.0])
    sim.set_boundary("y+", scalar=[0.0, 0.0])
    for name in ("T", "S"):
        sim.set_scalar(lambda x, y: 1 - y + 0.05 * np.cos(np.pi * x) * np.sin(np.pi * y), name)
    sim.run(120.0)
    for name in ("T", "S"):
        nusselt = sim.nusselt(name)
        assert nusselt["volume"] > 1.5
        for form in ("wall", "dissipation_t", "dissipation_u"):
            assert nusselt[form] == pytest.approx(nusselt["volume"], rel=0.03), (name, form)


@pytest.mark.parametrize("grid", GRIDS)
def test_hrr_in_a_porous_zone(grid):
    """hrr_sigma=0 takes the strain rate from the velocities of the neighbours alone. A wave of the force in a
    medium: rho nu k^2 u + drag = force. The drag of half a step, 20 % of u here, belongs to these velocities."""
    n, nu, eps, K = 32, 0.5, 0.5, 0.625
    wave = np.tile(np.sin(2 * np.pi * (np.arange(n) + 0.5) / n), (n, 1))

    def amplitude(collision, **kw):
        s = lf.Solver((n, n), tau=3 * nu + 0.5, device="cpu", precision="double", collision=collision, **kw, **grid)
        zone = s.add_porous(eps, K, forchheimer=0.0)
        s.geometry = np.full(s.shape, zone, dtype=np.uint8)
        s.set_body_force_field(1e-5 * np.stack([wave, 0 * wave]))
        s.set_uniform()
        s.run(2000)
        return 2 * (s.velocity()[0] * wave).mean()

    assert amplitude("hrr", hrr_sigma=0.0) == pytest.approx(amplitude("trt"), rel=1e-3)
