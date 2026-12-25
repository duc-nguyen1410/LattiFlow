"""The force term of first order (``forcing="first_order"``, docs/methods.md section 5.1).

The force term of Guo, Zheng & Shi (2002) has a part 9 (c.u)(c.F) - 3 u.F, right for a force that
speeds the flow up. Where friction, pressure or inertia balance the force it leaves a false stress
-(tau - 1/2)(u F + F u) that grows with the square of the time step. The option leaves the part out.

The reference is a D2Q9 written out here in numpy, which shares nothing with the library.
"""
import numpy as np
import pytest

import lattiflow

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
W = np.array([4 / 9] + 4 * [1 / 9] + 4 * [1 / 36])
N = 32
K = 2 * np.pi / N
X, Y = np.meshgrid(K * (np.arange(N) + 0.5), K * (np.arange(N) + 0.5), indexing="ij")


def d2q9(f, force, tau, steps, second, trt):
    """Populations after ``steps`` steps from ``f`` (nx, ny, 9), both after a collision. ``second``:
    factor of the part 9 (c.u)(c.F) - 3 u.F of the force term (1: Guo, 0: first order)."""
    def dot(a):
        return CX[:, None, None] * a[0] + CY[:, None, None] * a[1]

    w = W[:, None, None]
    plus, minus = 1 / tau, 1 / (3 / 16 / (tau - 0.5) + 0.5) if trt else 1 / tau
    f = np.moveaxis(f, -1, 0)
    for _ in range(steps):
        f = np.array([np.roll(f[i], (CX[i], CY[i]), (0, 1)) for i in range(9)])
        rho = f.sum(0)
        u = (np.array([np.tensordot(CX, f, 1), np.tensordot(CY, f, 1)]) + force / 2) / rho
        cu, cF = dot(u), dot(force)
        d = f - w * rho * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * (u**2).sum(0))
        s = w * (3 * cF + second * (9 * cu * cF - 3 * (u * force).sum(0)))
        f = (f - plus * (d + d[OPP]) / 2 - minus * (d - d[OPP]) / 2
             + (1 - plus / 2) * (s + s[OPP]) / 2 + (1 - minus / 2) * (s - s[OPP]) / 2)
    return np.moveaxis(f, 0, -1)


def crossed_waves(a, nu):
    """Two crossed shear waves of amplitude ``a``, friction and inertia: their sum is the force that
    keeps them, an exact steady solution of the Navier-Stokes equations."""
    u = a * np.array([np.cos(2 * Y), np.cos(X)])
    friction = nu * K**2 * a * np.array([4 * np.cos(2 * Y), np.cos(X)])
    inertia = a * a * K * np.array([-2 * np.cos(X) * np.sin(2 * Y), -np.sin(X) * np.cos(2 * Y)])
    return u, friction, inertia


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt"])
@pytest.mark.parametrize("forcing, second", [("guo", 1), ("first_order", 0)])
def test_same_as_a_d2q9_written_out(collision, forcing, second, device):
    tau = 1.7
    u, friction, inertia = crossed_waves(0.05, (tau - 0.5) / 3)
    force = 1.5 * friction + inertia                          # not in balance: the flow changes
    s = lattiflow.Solver((N, N), tau=tau, device=device, collision=collision, forcing=forcing)
    s.set_body_force_field(force)
    s.set_fields(1.0, u)
    start = s.populations()
    s.run(40)
    expected = d2q9(start, force, tau, 40, second, collision == "trt")
    other = d2q9(start, force, tau, 40, 1 - second, collision == "trt")
    assert np.abs(s.populations() - expected).max() < 1e-14
    assert np.abs(s.populations() - other).max() > 1e-6       # and the part matters


def steady(forcing, viscosity, collision="trt", porous=False, reynolds=2.0):
    """rho u / viscosity of the crossed waves with the lattice viscosity ``viscosity``: the same
    physical flow, with a time step proportional to it."""
    a = reynolds * viscosity / N
    _, friction, inertia = crossed_waves(a, viscosity)
    s = lattiflow.Solver((N, N), tau=3 * viscosity + 0.5, device="cpu", collision=collision, forcing=forcing)
    if porous:                                                # a porous square, Darcy number 0.02
        zone = s.add_porous(0.6, 0.02 * N**2, forchheimer=0.0)
        s.geometry = np.where((X < np.pi) & (Y < np.pi), zone, 0)
    s.set_body_force_field(friction + inertia)
    s.run(round(15 / (viscosity * K**2)))
    return s.density() * s.velocity() / viscosity


@pytest.mark.parametrize("porous", [False, True])
def test_steady_flow_does_not_depend_on_the_time_step(porous):
    change = {}
    for forcing in ("guo", "first_order"):
        large, small = (steady(forcing, nu, porous=porous) for nu in (1 / 2, 1 / 6))
        change[forcing] = np.abs(large - small).max() / np.abs(small).max()
    print(change)
    assert change["guo"] > 5 * change["first_order"]


def waves_on(solver, a, viscosity, cells):
    """The force that keeps the crossed waves of amplitude ``a`` on a square of ``cells`` level-0 cells."""
    k = 2 * np.pi / cells
    solver.set_body_force_field(lambda x, y: (
        4 * viscosity * k**2 * a * np.cos(2 * k * y) - 2 * a * a * k * np.cos(k * x) * np.sin(2 * k * y),
        viscosity * k**2 * a * np.cos(k * x) - a * a * k * np.sin(k * x) * np.cos(2 * k * y)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
@pytest.mark.parametrize("forcing", ["guo", "first_order"])
def test_refined_solver_without_finer_blocks_is_the_regular_one(collision, forcing, device):
    options = dict(tau=1.7, device=device, collision=collision, forcing=forcing)
    refined = lattiflow.Solver((N, N), refine=[], block_size=16, **options)
    assert refined.forcing == forcing
    waves_on(refined, 0.03, 0.4, N)
    refined.run(300)
    s = lattiflow.Solver((N, N), **options)
    _, friction, inertia = crossed_waves(0.03, 0.4)
    s.set_body_force_field(friction + inertia)
    s.run(300)
    assert np.abs(s.velocity()).max() > 0.02
    assert np.abs(refined.velocity(level=0) - s.velocity()).max() < 1e-14


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision, limit", [("trt", 0.004), ("mrt", 0.1)])
def test_option_does_the_same_on_a_refined_grid(collision, limit, device):
    """What the option changes in a steady flow, with a finer box in the middle and without it. With
    TRT the coupling of the levels leaves 0.8 % of it if one conversion there forgets the option, 0.2 %
    if none does. MRT: 6 %, with Guo's term too, from its moments with fixed rates."""
    cells, nu, change = 64, 1 / 4, []                         # nu = 1/2 in the finer cells
    for boxes in ([], [((16, 16), (48, 48), 1)]):
        flow = []
        for forcing in ("guo", "first_order"):
            s = lattiflow.Solver((cells, cells), tau=3 * nu + 0.5, device=device, collision=collision,
                                 forcing=forcing, refine=boxes)
            waves_on(s, 4 * nu / cells, nu, cells)
            s.run(round(6 / (nu * (2 * np.pi / cells)**2)))
            flow.append(s.velocity(level=0) / (4 * nu / cells))
        change.append(flow[1] - flow[0])
    size = [np.sqrt((c**2).sum(axis=0).mean()) for c in (change[0], change[1] - change[0])]
    print(size)
    assert size[0] > 8e-4
    assert size[1] < limit * size[0]


@pytest.mark.parametrize("forcing", ["guo", "first_order"])
def test_drift_of_the_mean_flow_on_a_refined_grid(forcing):
    """Known issue 37: the coupling of the levels does not conserve momentum to round-off. The force has
    no mean, and yet the mean flow grows by 0.055 % of the waves in the time 3 / (nu k^2)."""
    cells, nu = 64, 1 / 4
    k, a = 2 * np.pi / cells, 4 * nu / cells
    mean = []
    for boxes in ([], [((0, 16), (64, 48), 1)]):
        s = lattiflow.Solver((cells, cells), tau=3 * nu + 0.5, device="cpu", collision="trt", forcing=forcing,
                             refine=boxes, block_size=16)
        waves_on(s, a, nu, cells)
        s.set_fields(1.0, lambda x, y: (a * np.cos(2 * k * y), a * np.cos(k * x)))
        s.run(round(3 / (nu * k**2)))
        mean.append(np.abs(s.velocity(level=0).mean(axis=(1, 2))).max() / a)
    print(mean)
    assert mean[0] < 1e-9
    assert mean[1] < 6e-4


def spectral_strain_rate(u):
    """Strain rate of a periodic velocity field, exact for the waves that the grid holds."""
    k = 2 * np.pi * np.fft.fftfreq(N)
    k[N // 2] = 0
    grad = np.array([[np.fft.ifft2(1j * ka * np.fft.fft2(ub)).real for ub in u] for ka in (k[:, None], k[None, :])])
    return (grad + grad.transpose(1, 0, 2, 3)) / 2


@pytest.mark.parametrize("device", DEVICES)
def test_strain_rate_of_the_populations(device):
    """What each option gets right: Guo a force that speeds the flow up, first order one that is balanced."""
    tau, nu = 1.7, 0.4
    error = {}
    for forcing in ("guo", "first_order"):
        s = lattiflow.Solver((8, 8), tau=tau, device=device, collision="trt", forcing=forcing)
        force = np.array([2e-4, -1e-4])                       # a uniform flow that is speeded up: no strain
        s.body_force = force
        s.set_uniform(1.0, (0.05, 0.03))
        s.run(50)
        u = s.velocity()[:, 0, 0]
        false_part = 1.5 * np.abs(np.outer(u, force) + np.outer(force, u)).max()
        speeded = np.abs(s.strain_rate("moments")).max() / false_part
        _, friction, inertia = crossed_waves(0.03, nu)        # the steady waves
        s = lattiflow.Solver((N, N), tau=tau, device=device, collision="trt", forcing=forcing)
        s.set_body_force_field(friction + inertia)
        s.run(round(15 / (nu * K**2)))
        exact = spectral_strain_rate(s.velocity())
        balanced = np.abs(s.strain_rate("moments") - exact).max() / np.abs(exact).max()
        error[forcing] = speeded, balanced
    print(error)
    assert error["guo"][0] < 1e-6 and error["first_order"][0] == pytest.approx(1, rel=0.01)
    # 1.65 % and 0.55 %; first order has 0.55 % at every viscosity: the error of the grid
    assert error["first_order"][1] < 0.5 * error["guo"][1]


def test_guo_is_the_default():
    assert lattiflow.Solver((4, 4), device="cpu").forcing == "guo"
    assert lattiflow.Solver((4, 4, 4), device="cpu", forcing="First_Order").forcing == "first_order"
    assert "forcing" in lattiflow.Solver.__doc__ and "forcing" in lattiflow.Simulation.__doc__


def test_not_supported_raises():
    with pytest.raises(ValueError, match="forcing"):
        lattiflow.Solver((4, 4), device="cpu", forcing="second_order")
    with pytest.raises(ValueError, match="forcing.*HRR"):
        lattiflow.Solver((8, 8), device="cpu", forcing="first_order", collision="hrr")
    with pytest.raises(ValueError, match="forcing.*HRR"):
        lattiflow.Solver((16, 16), device="cpu", forcing="first_order", collision="hrr", refine=[])
    s = lattiflow.Solver((8, 8), device="cpu", forcing="first_order")
    with pytest.raises(ValueError, match="forcing"):
        s.add_phase_field(rho_light=1.0, rho_heavy=2.0, nu_light=0.1, nu_heavy=0.1, sigma=1e-3)
    s = lattiflow.Solver((8, 8), device="cpu", forcing="first_order")
    s.set_uniform(1.0, (0.01, 0.0))
    with pytest.raises((ValueError, RuntimeError), match="forcing"):
        s.tangent_step(np.zeros(s.populations().shape))
    s = lattiflow.Solver((8, 8), device="cpu", forcing="first_order")
    with pytest.raises((ValueError, RuntimeError), match="forcing"):
        s.set_brinkman(np.full((8, 8), 0.01))


def test_simulation_passes_the_option():
    options = dict(length=1.0, cells=16, size=(1.0, 1.0), velocity=1.0, viscosity=0.1, device="cpu",
                   forcing="first_order")
    assert lattiflow.Simulation(**options).solver.forcing == "first_order"
    assert lattiflow.Simulation(**options, refine=[]).solver.forcing == "first_order"
