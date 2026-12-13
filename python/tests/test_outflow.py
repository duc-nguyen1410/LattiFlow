"""Convective outflow ("outflow") and moving walls that use the local density."""
import numpy as np
import pytest

import lattiflow

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])


def _pulse(kind, lattice="D2Q9", device="cpu"):
    """Reflected / incident amplitude of an acoustic pulse leaving through the outlet
    (the set-up of test_boundaries.cpp and docs/boundaries/reflection.py)."""
    nx, x0, U, eps = 600, 400, 0.05, 1e-3
    shape = (nx, 2) if lattice == "D2Q9" else (nx, 2, 2)
    s = lattiflow.Solver(shape, lattice=lattice, tau=0.6, device=device, precision="double")
    inlet, outlet = s.add_boundary("velocity", velocity=(U, 0, 0)[: len(shape)]), s.add_boundary(kind)
    ids = np.zeros(shape, np.uint8)
    ids[0], ids[-1] = inlet, outlet
    s.geometry = ids
    u = np.zeros((len(shape),) + shape)
    u[0] = U
    s.set_fields(1.0 + eps * np.exp(-((np.indices(shape)[0] - x0) / 8.0) ** 2), u)
    s.run(650)
    rho = s.density()[(slice(300, 561),) + (0,) * (len(shape) - 1)]
    return np.abs(rho - 1).max() / (0.5 * eps)


@pytest.mark.parametrize("lattice", ["D2Q9", "D3Q19", "D3Q27"])
def test_outflow_reflects_less_than_pressure(lattice):
    rp, rc = _pulse("pressure", lattice), _pulse("outflow", lattice)
    assert rp > 0.5          # anti-bounce-back sends the pulse back
    assert rc < 0.4 * rp


@pytest.mark.parametrize("device", DEVICES)
def test_outflow_channel(device):
    # Poiseuille channel, velocity inlet -> convective outflow: the same flux at every
    # section, the developed parabola, and a density that stays near 1 (none imposed)
    L, H, U = 160, 32, 0.02
    s = lattiflow.Solver((L, H + 2), tau=0.8, device=device, precision="double")
    wall, inlet, outlet = (s.add_boundary("wall"), s.add_boundary("velocity", velocity=(U, 0)),
                           s.add_boundary("outflow"))
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0, 1:-1], ids[-1, 1:-1] = inlet, outlet
    s.geometry = ids
    s.set_uniform(1.0, (U, 0))
    s.run(60000)
    rho, u = s.density()[1:-1, 1:-1], s.velocity()[0, 1:-1, 1:-1]
    q = (rho * u).sum(axis=1)
    assert np.ptp(q) / (U * H) < 1e-3
    assert abs(q[0] / (U * H) - 1) < 2e-2
    assert abs(u[-20, H // 2 - 1: H // 2 + 1].mean() / (q[-20] / H) - 1.5) < 2e-2
    assert abs(rho[-1].mean() - 1) < 1e-3
    # Whole channel: centreline / section mean = 1.5 (Poiseuille). Developed part
    # (2H from the inlet to H before the outlet): measured 2.0e-3 (the lattice
    # profile). Near the outlet the zero-gradient ghost of the diagonal links takes
    # f*_i from the neighbouring row, which in a sheared outlet flow adds a
    # transverse force ~ du/dy towards the centreline (outflow guide, "Known
    # limitation"): measured 1.0e-2 in the next H/2 columns and 0.160 in the last H/2 at the outlet
    # (the pressure outlet: 2.6e-3 and 0.030). Bounds pin these values.
    r = u[:, H // 2 - 1: H // 2 + 1].mean(axis=1) / u.mean(axis=1) - 1.5
    n = len(r)  # interior columns
    assert np.abs(r[2 * H:n - H]).max() < 5e-3
    assert np.abs(r[n - H:n - H // 2]).max() < 2e-2
    assert np.abs(r[n - H // 2:]).max() < 0.2


def test_outflow_scalar_leaves():
    # the scalar's Auto boundary at an outflow is Outflow: a dyed stream passes through
    s = lattiflow.Solver((80, 18), tau=0.7, device="cpu")
    wall = s.add_boundary("wall")
    inlet = s.add_boundary("velocity", velocity=(0.05, 0), scalar=1.0)
    outlet = s.add_boundary("outflow")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    ids[0, 1:-1], ids[-1, 1:-1] = inlet, outlet
    s.geometry = ids
    s.set_uniform(1.0, (0.05, 0))
    s.add_scalar(0.05)
    s.run(8000)
    c = s.scalar()[1:-1, 1:-1]
    assert np.isfinite(c).all() and abs(c[-1].mean() - 1) < 0.02


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("box", ["inside", "at_outlet"])
def test_refined_outflow(device, box):
    # refined channel with an obstacle; the level-1 box is either inside the domain
    # or reaches the outflow face (ghost cells on a level interface)
    NX, NY, U = 128, 48, 0.04
    s = lattiflow.RefinedSolver((NX, NY), tau=0.6, device=device, precision="double")
    wall, inlet, outlet = (s.add_boundary("wall"), s.add_boundary("velocity", velocity=(U, 0)),
                           s.add_boundary("outflow"))

    def geometry(x, y):
        ids = np.zeros(x.shape, np.uint8)
        ids[(y < 1) | (y > NY - 1)] = wall
        ids[x < 1] = inlet
        ids[x > NX - 1] = outlet
        ids[(x - 32) ** 2 + (y - 24.5) ** 2 <= 25] = wall
        return ids

    hi = 80 if box == "inside" else NX
    s.build(geometry=geometry, refine=[((16, 0), (hi, 32), 1)])
    s.set_uniform(1.0, (U, 0))
    s.run(12000)
    rho, u = s.density(0), s.velocity(0)[0]
    q = (rho * u)[:, 1:-1].sum(axis=1)
    assert np.isfinite(q).all()
    H = NY - 2
    for x in (100, NX - 3):
        assert abs(q[x] / (U * H) - 1) < 1e-2, (x, q[x] / (U * H))
    assert abs(rho[NX - 2, 1:-1].mean() - 1) < 2e-3


@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_refined_outflow_3d(lattice):
    N, U = 32, 0.04
    s = lattiflow.RefinedSolver((2 * N, N, N), lattice=lattice, tau=0.6, device="cpu",
                                precision="double")
    inlet, outlet = s.add_boundary("velocity", velocity=(U, 0, 0)), s.add_boundary("outflow")

    def geometry(x, y, z):
        ids = np.zeros(x.shape, np.uint8)
        ids[x < 1] = inlet
        ids[x > 2 * N - 1] = outlet
        return ids

    s.build(geometry=geometry, refine=[((16, 0, 0), (2 * N, 16, 16), 1)])
    s.set_uniform(1.0, (U, 0, 0))
    s.run(400)
    u = s.velocity(0)[0]
    assert np.isfinite(u).all()
    assert np.abs(u[1:-1] / U - 1).max() < 1e-3   # plug flow passes the outlet unchanged


def _stratified_couette(solver, U=0.05, Fy=-6.25e-4):
    """Moving top wall over a fluid whose density varies about +-3 % across the
    gap (body force). Returns max |u - u_exact| / U, the exact profile being
    du/dy ~ 1 / rho(y) (uniform shear stress), with the walls at y = 1/2, H + 1/2."""
    u, rho = solver()
    H = len(u)
    y = np.arange(1, H + 1)
    b, a = np.polyfit(y, rho, 1)
    F = lambda yy: np.log(a + b * yy) / b                      # int dy / rho
    exact = U * (F(y) - F(0.5)) / (F(H + 0.5) - F(0.5))
    return np.abs(u - exact).max() / U


@pytest.mark.parametrize("device", DEVICES)
def test_moving_wall_uses_local_density(device):
    U, Fy, H = 0.05, -6.25e-4, 32

    def uniform():
        s = lattiflow.Solver((4, H + 2), tau=0.8, device=device, precision="double")
        wall, lid = s.add_boundary("wall"), s.add_boundary("wall", velocity=(U, 0))
        ids = np.zeros(s.shape, np.uint8)
        ids[:, 0], ids[:, -1] = wall, lid
        s.geometry = ids
        s.body_force = (0.0, Fy)
        s.run(25000)
        return s.velocity()[0, 0, 1:-1], s.density()[0, 1:-1]

    def refined():  # same gap: rows 0 and 33 of a 16 x 48 level-0 grid are walls
        s = lattiflow.RefinedSolver((16, 48), tau=0.8, device=device, precision="double")
        wall, lid = s.add_boundary("wall"), s.add_boundary("wall", velocity=(U, 0))
        s.build(geometry=lambda x, y: np.where(y < 1, wall, np.where(y > H + 1, lid, 0)))
        s.set_uniform(1.0, (0, 0))
        s.body_force = (0.0, Fy)
        s.run(25000)
        return s.velocity(0)[0, 0, 1:H + 1], s.density(0)[0, 1:H + 1]

    assert _stratified_couette(uniform, U, Fy) < 2e-3
    assert _stratified_couette(refined, U, Fy) < 2e-3


def test_static_wall_ignores_density():
    # a wall at rest bounces back exactly, whatever its density (bit-identical)
    out = []
    for dens in (1.0, 1.3):
        s = lattiflow.Solver((24, 18), tau=0.7, device="cpu", precision="double")
        wall = s.add_boundary("wall", density=dens)
        ids = np.zeros(s.shape, np.uint8)
        ids[:, 0] = ids[:, -1] = wall
        s.geometry = ids
        s.body_force = (1e-5, 0)
        s.run(300)
        out.append(s.velocity())
    assert (out[0] == out[1]).all()
