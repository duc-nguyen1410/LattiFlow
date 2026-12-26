"""The corrected equilibrium of D3Q19 (``equilibrium="corrected"``, docs/methods.md
section 1.1) through the Python API.

With the standard second-order equilibrium D3Q19 gives, for two axes a, b and the third axis g,

    sum_i c_a^2 c_b^2 f_i^eq = rho (1/9 + (u_a^2 + u_b^2) / 3 - u_g^2 / 6),

and the Maxwell distribution rho (1/3 + u_a^2)(1/3 + u_b^2) has no term in u_g^2. The
correction removes that term and leaves mass, momentum and the momentum flux as they are. In a
shear flow along x the term lets a streak u'(y, z) drive rolls (v, w), which the Navier-Stokes
equations do not have.
"""
import numpy as np
import pytest

import lattiflow

# the velocity set in the order of the library: rest, 6 along the axes, 12 diagonals
C = np.array([(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
              (1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, 1), (1, 0, -1),
              (-1, 0, -1), (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1)], dtype=float)
RHO, U = 1.1, np.array([0.05, -0.08, 0.11])
COLLISIONS = ("bgk", "trt", "mrt", "hrr")


def equilibrium(option, rho=RHO, u=U, **kw):
    """The populations of a cell at equilibrium."""
    s = lattiflow.Solver((4, 4, 4), lattice="D3Q19", device="cpu", **option, **kw)
    s.set_uniform(rho, tuple(u))
    return s.populations()[1, 2, 3]


def fourth_moments(f):
    """sum_i c_a^2 c_b^2 f_i for (a, b, g) = (y, z, x), (x, z, y), (x, y, z)."""
    return np.array([(C[:, a] ** 2 * C[:, b] ** 2 * f).sum() for a, b in ((1, 2), (0, 2), (0, 1))])


def test_option_and_default():
    assert lattiflow.Solver((4, 4, 4), device="cpu").equilibrium == "standard"
    assert lattiflow.Solver((4, 4, 4), device="cpu", equilibrium="Corrected").equilibrium == "corrected"
    assert lattiflow.Solver((4, 4), device="cpu").equilibrium == "standard"


def test_velocity_set_order():
    f = equilibrium({})
    assert f.sum() == pytest.approx(RHO, abs=1e-15)
    assert C.T @ f == pytest.approx(RHO * U, abs=1e-15)


def test_fourth_moment_is_maxwell_to_second_order():
    pairs = np.array([U[1] ** 2 + U[2] ** 2, U[0] ** 2 + U[2] ** 2, U[0] ** 2 + U[1] ** 2])
    second = RHO * (1 / 9 + pairs / 3)                       # Maxwell without its u^4 term
    maxwell = RHO * np.array([(1 / 3 + U[a] ** 2) * (1 / 3 + U[b] ** 2) for a, b in ((1, 2), (0, 2), (0, 1))])
    standard = fourth_moments(equilibrium({}))
    corrected = fourth_moments(equilibrium({"equilibrium": "corrected"}))
    # the defect of the standard equilibrium: - rho u_g^2 / 6
    assert standard - second == pytest.approx(-RHO * U ** 2 / 6, abs=1e-15)
    assert corrected == pytest.approx(second, abs=1e-15)
    assert np.abs(corrected - maxwell).max() < RHO * (U ** 2).max() ** 2   # only the u^4 term is left


def test_mass_momentum_and_momentum_flux_unchanged():
    d = equilibrium({"equilibrium": "corrected"}) - equilibrium({})
    assert np.abs(d).max() > 1e-4                            # the option does something
    assert abs(d.sum()) < 1e-15
    assert np.abs(C.T @ d).max() < 1e-15
    assert np.abs(np.einsum("ia,ib,i->ab", C, C, d)).max() < 1e-15
    assert np.abs(np.einsum("ia,ib,ic,i->abc", C, C, C, d)).max() < 1e-15   # and the third moments


def rolls(collision, equilibrium, steps=200):
    """Kolmogorov flow u = U sin(2 pi y / ny) held by a body force, plus a streak
    u' = a cos(2 pi z / nz): rms of (v', w') / a after ``steps`` steps (0 for Navier-Stokes)."""
    nx, ny, nz, tau, u0, amp = 2, 24, 30, 0.509, 0.1, 1e-6
    y, z = np.meshgrid(np.arange(ny) + 0.5, np.arange(nz) + 0.5, indexing="ij")
    base = u0 * np.sin(2 * np.pi * y / ny)
    out = []
    for streak in (amp * np.cos(2 * np.pi * z / nz), 0.0):
        s = lattiflow.Solver((nx, ny, nz), lattice="D3Q19", tau=tau, device="cpu", collision=collision,
                             equilibrium=equilibrium)
        force = np.zeros((3, nx, ny, nz))
        force[0] = s.viscosity * (2 * np.pi / ny) ** 2 * base
        s.set_body_force_field(force)
        u = np.zeros((3, nx, ny, nz))
        u[0] = base + streak
        s.set_fields(1.0, u)
        s.run(steps)
        out.append(s.velocity())
    d = out[0] - out[1]
    return np.sqrt((d[1:] ** 2).mean()) / amp


# Measured ratios corrected / standard: 2e-6 (BGK, TRT), 1e-4 (HRR), 2e-2 (MRT). MRT and HRR do not
# relax the moments above the momentum flux as BGK does, and a part of the coupling comes back.
@pytest.mark.parametrize("collision, limit", [("bgk", 1e-5), ("trt", 1e-5), ("hrr", 1e-3), ("mrt", 5e-2)])
def test_a_streak_makes_no_rolls(collision, limit):
    standard, corrected = rolls(collision, "standard"), rolls(collision, "corrected")
    assert standard > 1e-3                                   # the defect: rolls from a pure streak
    assert corrected < limit * standard


@pytest.mark.parametrize("collision", COLLISIONS)
def test_standard_is_the_default_bit_for_bit(collision):
    f = []
    for option in ({}, {"equilibrium": "standard"}):
        s = lattiflow.Solver((6, 5, 4), lattice="D3Q19", tau=0.6, device="cpu", collision=collision, **option)
        x = np.arange(6).reshape(1, 6, 1, 1)
        u = 0.05 * np.sin(2 * np.pi * x / 6) * np.ones((3, 6, 5, 4))
        s.set_fields(1.0, u)
        s.run(20)
        f.append(s.populations())
    assert np.array_equal(f[0], f[1])


def test_not_supported_raises():
    with pytest.raises(ValueError, match="equilibrium"):
        lattiflow.Solver((4, 4, 4), device="cpu", equilibrium="maxwell")
    with pytest.raises(ValueError, match="D3Q19"):
        lattiflow.Solver((4, 4, 4), lattice="D3Q27", device="cpu", equilibrium="corrected")
    with pytest.raises(ValueError, match="D3Q19"):
        lattiflow.Solver((4, 4), device="cpu", equilibrium="corrected")
    with pytest.raises(ValueError, match="refine"):
        lattiflow.Solver((16, 16, 16), device="cpu", equilibrium="corrected", refine=[])
    s = lattiflow.Solver((8, 8, 8), device="cpu", equilibrium="corrected")
    with pytest.raises(ValueError, match="equilibrium"):
        s.add_phase_field(rho_light=1.0, rho_heavy=2.0, nu_light=0.1, nu_heavy=0.1, sigma=1e-3)
    s = lattiflow.Solver((8, 8, 8), device="cpu", equilibrium="corrected")
    s.set_uniform(1.0, (0.01, 0.0, 0.0))
    with pytest.raises((ValueError, RuntimeError), match="equilibrium"):
        s.tangent_step(np.zeros(s.populations().shape))


def test_simulation_passes_the_option():
    sim = lattiflow.Simulation(length=1.0, cells=8, size=(1.0, 1.0, 1.0), velocity=1.0, viscosity=0.1,
                               device="cpu", equilibrium="corrected")
    assert sim.solver.equilibrium == "corrected"
    with pytest.raises(ValueError, match="D3Q19"):
        lattiflow.Simulation(length=1.0, cells=8, size=(1.0, 1.0), velocity=1.0, viscosity=0.1,
                             device="cpu", equilibrium="corrected")
