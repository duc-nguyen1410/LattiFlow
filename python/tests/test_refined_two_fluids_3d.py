"""Two fluids on a refined grid in 3D: the cases of test_refined_two_fluids.py that touch each part of the
kernels once. The references are the regular solver, the finest level everywhere ("whole"), and the same case
in 2D, repeated along z."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
W = 4.0  # width of the interface in cells of the finest level
both_schemes = pytest.mark.parametrize("scheme", ["lattice", "weno5"])


def centres(shape, level):
    """Cell centres of the uniform grid of ``level`` in level-0 units."""
    return np.meshgrid(*[(np.arange(n << level) + 0.5) / 2**level for n in shape], indexing="ij")


def on_blocks_of(s, a):
    """The field a of the uniform grid as the refined grid s would show it: its mean over each cell."""
    M, out = (a.shape[-1] // s.shape[-1]).bit_length() - 1, np.empty_like(a)
    levels = np.broadcast_to(s.level_map(), a.shape)
    for L in range(M + 1):
        r = 2 ** (M - L)
        split = a.shape[:-3] + tuple(k for n in a.shape[-3:] for k in (n // r, r))
        mean = a.reshape(split).mean((-5, -3, -1))
        out[levels == L] = mean.repeat(r, -3).repeat(r, -2).repeat(r, -1)[levels == L]
    return out


def make(shape, level, refine, fluids, phi, scheme, pressure=None, gravity=(0.0, 0.0, 0.0), walls=False,
         follow=False, angle=None, **options):
    """A refined solver, or with refine=None the regular one on the uniform grid of ``level``. The fluids (rho_light,
    rho_heavy, nu_light, nu_heavy, sigma, mobility) and the gravity are those of the finest cells; walls: one level-0
    cell at the lower and the upper side of the last axis; angle: contact angle of the lower one."""
    up = 1 if refine is None else 2**level
    s = lf.Solver([n << level for n in shape] if refine is None else shape, refine=refine, **options)
    if walls:
        lower, upper = s.add_boundary("wall", contact_angle=angle), s.add_boundary("wall")

        def ids(*x):
            return np.where(x[-1] < 1, lower, np.where(x[-1] > shape[-1] - 1, upper, 0))

        s.geometry = ids(*centres(shape, level)) if refine is None else ids
    set_fluids(s, up, fluids, gravity, scheme)
    if follow:
        s.set_adaptive_refinement(max_level=level, every=8)
    if refine is None:
        x = centres(shape, level)
        s.set_phase(phi(*x), None if pressure is None else pressure(*x))
    else:
        s.set_phase(phi, pressure)
    return s


def set_fluids(s, up, fluids, gravity, scheme):
    rho_l, rho_h, nu_l, nu_h, sigma, mobility = fluids
    s.add_phase_field(rho_l, rho_h, nu_l / up, nu_h / up, sigma / up, W, mobility / up, scheme=scheme)
    s.gravity = [g * up for g in gravity]


def ball(centre, radius, level, inside=1.0):
    """phi of a drop (``inside`` 1: of heavy fluid; 0: a bubble); lengths in level-0 units."""
    def phi(*x):
        r = np.sqrt(sum((a - c) ** 2 for a, c in zip(x, centre))) - radius
        return 0.5 + (0.5 - inside) * np.tanh(2 * r * 2**level / W)
    return phi


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, collision, level", [("D3Q19", "bgk", 0), ("D3Q19", "trt", 1), ("D3Q19", "mrt", 1),
                                                       ("D3Q27", "bgk", 1), ("D3Q27", "trt", 0)])
def test_one_level_is_the_regular_solver(scheme, lattice, collision, level, device):
    """All blocks on one level: a drop, then surface tension, gravity, a force and a moving wall start."""
    shape, up = (16, 16, 32), 2**level
    fluids = (1.0, 10.0, 0.05, 0.05, 0.0, 0.02)
    refine = [((0, 0, 0), shape, 1)] if level else []
    runs = [make(shape, level, r, fluids, ball((7.0, 8.0, 14.0), 5.0, level), scheme, walls=True, lattice=lattice,
                 collision=collision, device=device) for r in (None, refine)]
    for s, u in zip(runs, (1, up)):
        s.run(0)
        set_fluids(s, u, fluids[:4] + (2e-3, 0.02), (1e-6, 2e-6, -2e-5), scheme)
        s.body_force = [2e-6 * u, 0.0, 0.0]
        s.update_boundary(1, "wall", velocity=(0.02, 0.01, 0.0))
        s.run(20 * up // u)
    uniform, refined = runs
    assert set(np.unique(refined.level_map())) == {level}
    for name, size in (("phase", 1.0), ("density", 10.0), ("velocity", 0.02), ("pressure", 1e-2)):
        a, b = getattr(uniform, name)(), getattr(refined, name)()
        assert np.abs(a - b).max() < 1e-12 * size, name
    assert np.abs(uniform.velocity()).max() > 0.01


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_a_case_that_does_not_change_along_z(scheme, lattice, device):
    """A drop of 2D that starts to fall, repeated along z: every plane is the result of 2D, since the populations
    summed over z are those of D2Q9. D3Q19 has a small error of its own at the edge of a level (1e-6 of the speed), and
    the lattice scheme lets rounding grow where phi is almost 0 or 1, on the regular grid too (5e-9 after 400 steps)."""
    shape, level, up = (64, 96), 1, 2
    fluids, g = (1.0, 10.0, 0.05, 0.05, 1e-3, 0.02), (1e-5, -2e-5)
    boxes = [((16, 16), (48, 64), level)]
    flat = make(shape, level, boxes, fluids, ball((31.0, 42.0), 7.0, level), scheme, gravity=g, walls=True,
                device=device, collision="bgk")
    deep = lf.Solver(shape + (16,), refine=[(lo + (0,), hi + (16,), L) for lo, hi, L in boxes], lattice=lattice,
                     device=device, collision="bgk")
    wall = deep.add_boundary("wall")
    deep.geometry = lambda x, y, z: np.where((y < 1) | (y > shape[1] - 1), wall, 0)
    set_fluids(deep, up, fluids, g + (0.0,), scheme)
    deep.set_phase(lambda x, y, z: ball((31.0, 42.0), 7.0, level)(x, y))
    for s in (flat, deep):
        s.run(120)
    u, v = flat.velocity(), deep.velocity()
    error = np.abs(v[:2] - u[..., None]).max() / np.abs(u).max(), np.abs(deep.phase() - flat.phase()[..., None]).max()
    print(scheme, lattice, "error of u and phi", error, "w", np.abs(v[2]).max(), "largest speed", np.abs(u).max())
    assert set(np.unique(deep.level_map())) == {0, 1} and np.abs(u).max() > 1e-3
    limit = 1e-5 if lattice == "D3Q19" else 1e-7 if scheme == "lattice" else 1e-11
    assert max(error) < limit and np.abs(v[2]).max() < 1e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scheme, inside, collision", [("lattice", 1.0, "bgk"), ("weno5", 0.0, "trt"),
                                                       ("lattice", 0.0, "mrt")])
def test_drop_and_bubble_at_rest(scheme, inside, collision, device):
    """The jump of the pressure, 2 sigma / R, the shape and the spurious currents are those of the regular
    solver on the uniform grid of the finest level."""
    shape, level, up, radius, sigma = (48, 48, 48), 1, 2, 12.0, 1e-3
    start = ball((16.0,) * 3, radius / up, level, inside)
    p0 = 2 * sigma / radius

    def pressure(*x):
        return p0 * np.abs(start(*x) - (1 - inside))

    x = centres(shape, level)
    r = np.sqrt(sum((a - 16) ** 2 for a in x)) * up
    jump, speed, phase = [], [], []
    for refine in (None, [((0,) * 3, (32,) * 3, level)]):
        s = make(shape, level, refine, (1.0, 100.0, 0.1, 0.05, sigma, 0.02), start, scheme, pressure,
                 device=device, collision=collision)
        jump.append([])
        for _ in range(2):
            s.run(50 if refine else 50 * up)
            p = s.pressure() / p0
            jump[-1].append(p[r < radius - 6].mean() - p[(r > radius + 6) & (r < radius + 12)].mean())
        speed.append(np.sqrt((s.velocity() ** 2).sum(0)).max())
        phase.append(s.phase())
    error, dphi = np.abs(np.subtract(*jump)).max(), np.abs(np.subtract(*phase)).max()
    print(inside, collision, "jump", jump[0][-1], "error", error, "speed", speed, "phi", dphi)
    assert set(np.unique(s.level_map())) == {0, 1}
    assert error < 0.02 and speed[1] < 1.5 * speed[0] and dphi < 5e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice, phase, collision", [("D3Q19", 0.0, "bgk"), ("D3Q19", 1.0, "trt"),
                                                       ("D3Q19", 1.0, "mrt"), ("D3Q27", 1.0, "trt")])
def test_one_fluid_through_the_levels(lattice, phase, collision, device):
    """One of the fluids alone between two walls, one of them moving, with a force along x and a pressure gradient
    against gravity: the flow of the uniform grid on both levels."""
    shape, level = (16, 16, 48), 1
    runs = [make(shape, level, r, (1.0, 5.0, 0.4, 0.2, 1e-3, 0.02), lambda x, y, z: 0 * x + phase, "lattice", walls=True,
                 device=device, lattice=lattice, collision=collision) for r in (None, [((0, 0, 16), (16, 16, 32), 1)])]
    for s, u in zip(runs, (1, 2)):
        s.update_boundary(1, "wall", velocity=(0.0, 0.01, 0.0))
        s.body_force = [4e-6 * u, 0.0, 0.0]
        s.gravity = [0.0, 0.0, -1e-7 * u]
        s.run(800 // u)
    uniform, refined = runs
    assert set(np.unique(refined.level_map())) == {0, 1}
    a, b = uniform.velocity(), refined.velocity()
    error = np.abs(on_blocks_of(refined, a) - b).max() / np.abs(a).max()
    print(lattice, phase, collision, "error", error, "largest speed", np.abs(a).max((1, 2, 3)))
    assert error < 2e-3


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
def test_the_amount_of_each_fluid_stays(scheme, device):
    """A bubble that starts to rise in a box: the sum of phi over all cells, and the mass."""
    shape, level, up, g = (32, 32, 64), 1, 2, 2e-5
    s = make(shape, level, [((4, 4, 4), (28, 28, 48), 1)], (1.0, 10.0, 0.02, 0.02, 1e-3, 0.02),
             ball((16.0, 16.0, 20.0), 6.0, level, 0.0), scheme,
             lambda x, y, z: g * up * 10.0 * (shape[2] - 1 - z), (0.0, 0.0, -g), walls=True, device=device)
    z = centres(shape, level)[2]
    fluid = (z > 1) & (z < shape[2] - 1)
    light, mass = np.sum(1 - s.phase()[fluid]), s.mass()
    assert abs(mass / ((10 * fluid.sum() - 9 * light) / up**3) - 1) < 1e-12
    for steps in (8, 80):
        s.run(steps)
        assert abs(np.sum(1 - s.phase()[fluid]) / light - 1) < 1e-11
        assert abs(s.mass() / mass - 1) < 1e-12
    assert np.abs(s.velocity()[2]).max() > 1e-3


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
def test_blocks_follow_a_falling_drop(scheme, device):
    """The whole periodic box falls with the same acceleration in both fluids, and the drop with it, through the
    sides of the box along x and z: the speed is gravity times time, but for a sound wave of about one step of
    gravity from the start; the drop stays round, the blocks go along."""
    shape, level, up, g, steps = (64, 16, 64), 1, 2, (1.1e-4, 0.0, -9e-5), 500
    runs = [make(shape, level, r, (1.0, 100.0, 0.05, 0.05, 1e-3, 0.02), ball((58.0, 8.0, 6.0), 4.0, level), scheme,
                 gravity=g, follow=r is not None, device=device) for r in (None, [])]
    first, volume = runs[1].level_map().copy(), np.sum(1 - runs[1].phase())
    for s, u in zip(runs, (1, up)):
        s.run(steps // u)  # 14 and 11 cells of the finest level
    uniform, refined = runs
    report = refined._c.adaptive_report()
    error = np.abs(refined.velocity() - steps * np.array(g).reshape(3, 1, 1, 1)).max() / max(g)
    print(report, "error of u in steps of gravity", error, "of phi",
          np.abs(uniform.phase() - refined.phase()).max(), "blocks", np.bincount([b[0] for b in refined.blocks]))
    assert set(np.unique(first)) == {0, 1}
    assert report["changes"] > 2 and (first != refined.level_map()).mean() > 0.1
    assert error < 1.5 and np.abs(uniform.phase() - refined.phase()).max() < 0.01
    assert abs(np.sum(1 - refined.phase()) / volume - 1) < 1e-10  # a block that becomes one fluid loses the tail of phi


def test_the_first_blocks_see_every_interface():
    """A drop smaller than a cell of level 0, and a layer whose sharp edges lie between two blocks, one of them at the
    two ends of a periodic side."""
    def solver(phi, level):
        s = lf.Solver((32, 32, 32), refine=[], device="cpu", collision="trt")
        s.add_phase_field(1.0, 10.0, 0.05 / 2**level, 0.05 / 2**level, 1e-3 / 2**level, W, 0.02 / 2**level)
        s.set_adaptive_refinement(max_level=level, every=1)
        s.set_phase(phi)
        return s

    levels = solver(ball((20.0, 4.0, 12.0), 0.8, 3), 3).level_map(0)
    assert (levels[19:21, 3:5, 11:13] == 3).all() and (levels == 3).mean() < 0.1
    for axis in range(3):
        s = solver(lambda *x: (x[axis] < 16.0) * 1.0, 1)
        assert (np.moveaxis(s.level_map(0), axis, 0)[[0, 15, 16, 31]] == 1).all() and s.phase().mean() == 0.5
    s.run(8)
    assert s.phase().mean() == pytest.approx(0.5, abs=1e-12)


def test_the_limit_of_the_mobility_is_that_of_the_finest_level():
    s = lf.Solver((16, 16, 16), refine=[((0, 0, 0), (16, 16, 16), 1)], device="cpu")
    s.add_phase_field(1.0, 10.0, 0.02, 0.02, 1e-3, W, 0.2, scheme="weno5")
    s.set_phase(ball((8.0, 8.0, 8.0), 4.0, 1))
    with pytest.raises(RuntimeError, match="mobility < 0.1875"):
        s.run(1)


# ---- Simulation --------------------------------------------------------------------------------------
@both_schemes
@pytest.mark.parametrize("device", DEVICES)
def test_a_bubble_in_si_units(scheme, device):
    """A bubble that rises between two walls, with blocks that follow it: the start is at rest, and the speed, the shape
    and the pressure are those of the uniform grid of the finest level."""
    sims = []
    for up, refine in ((2, None), (1, [])):
        sim = lf.Simulation((2.0, 2.0, 4.0), ref_length=1.0, cells=16 * up, ref_velocity=1.0, viscosity=0.02,
                            lattice_velocity=0.04, periodic=(True, True, False), collision="trt", device=device,
                            precision="double", refine=refine)
        sim.add_phase_field(density=(1.0, 10.0), surface_tension=0.5, scheme=scheme)
        sim.set_gravity((0.0, 0.0, -1.0))
        if refine == []:
            sim.set_adaptive_refinement(max_level=1)
        sim.set_phase(distance=lambda x, y, z: np.sqrt((x - 1) ** 2 + (y - 1) ** 2 + (z - 1.2) ** 2) - 0.5)
        sims.append(sim)
    uniform, refined = sims
    p0 = [sim.pressure() for sim in sims]
    assert set(np.unique(refined.level_map())) == {0, 1}
    assert np.abs(on_blocks_of(refined, p0[0]) - p0[1]).max() < 1e-9 * np.ptp(p0[0])
    for sim in sims:
        sim.run(time=0.25)
    w = on_blocks_of(refined, uniform.velocity())
    error = np.abs(w - refined.velocity()).max() / np.abs(w).max()
    dphi = np.abs(uniform.phase() - refined.phase()).max()
    dp = np.abs(on_blocks_of(refined, uniform.pressure()) - refined.pressure()).max() / np.ptp(p0[0])
    print(scheme, "largest speed", np.abs(w).max(), "error of u", error, "of phi", dphi, "of p", dp)
    assert np.abs(w[2]).max() > 0.1 and error < 0.03 and dphi < 0.03 and dp < 0.01


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
def test_a_drop_that_spreads_on_a_wall(scheme, device):
    """Half a ball on a wall with a contact angle of 60 degrees: fixed and adaptive blocks give the regular solver."""
    shape, fluids = (32, 32, 32), (1.0, 1.0, 0.05, 0.05, 0.01, 0.05)
    start = ball((16.0, 16.0, 1.0), 6.0, 1)
    phi = {}
    for name, refine, angle in (("regular", None, 60), ("fixed", [((0, 0, 0), (32, 32, 16), 1)], 60),
                                ("adaptive", [], 60), ("90 degrees", None, 90)):
        s = make(shape, 1, refine, fluids, start, scheme, walls=True, follow=name == "adaptive", angle=angle,
                 device=device)
        s.run(150 if refine is not None else 300)
        phi[name] = s.phase()[:, :, 2:-2]  # without the walls
        if refine is not None:
            assert set(np.unique(s.level_map())) == {0, 1}
    spread = np.abs(phi["90 degrees"] - phi["regular"]).max()
    errors = [np.abs(phi[name] - phi["regular"]).max() for name in ("fixed", "adaptive")]
    print(scheme, "change by the angle", spread, "error of phi", errors)
    assert spread > 0.2
    assert max(errors) < 0.001
