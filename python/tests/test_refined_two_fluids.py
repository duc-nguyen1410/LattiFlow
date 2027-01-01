"""Two fluids on a refined grid: the interface on the finest level, one fluid in every coarser block
(``RefinedSolver.add_phase_field`` and ``set_adaptive_refinement``, ``Simulation``). The reference is the
regular solver on the uniform grid with the cells of the finest level; where the flow in time is compared,
it is the finest level everywhere ("whole"). Both give the same numbers from the same start, but the regular
solver starts forces half a time step late, and that is a small sound wave."""
import warnings

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import runner
from lattiflow.units import UnitsWarning

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
W = 4.0  # width of the interface in cells of the finest level
PHASE = {"scheme": "lattice"}  # of the phase field of every test
both_schemes = pytest.mark.parametrize("scheme", ["lattice", "weno5"], indirect=True)


@pytest.fixture
def scheme(request, monkeypatch):
    """The phase moved by populations and by finite volumes."""
    monkeypatch.setitem(PHASE, "scheme", request.param)
    return request.param


def centres(shape, level):
    """Cell centres of the uniform grid of ``level`` in level-0 units."""
    return np.meshgrid(*[(np.arange(n << level) + 0.5) / 2**level for n in shape], indexing="ij")


def own_centres(s):
    """The centre of the cell that owns each cell of the finest grid, which shows its values."""
    h = 0.5 ** s.level_map()
    return [(np.floor(x / h) + 0.5) * h for x in centres(s.shape, s.num_levels - 1)]


def on_blocks_of(s, a):
    """The field a of the uniform grid as the refined grid s would show it: its mean over each cell."""
    M, out = (a.shape[-1] // s.shape[-1]).bit_length() - 1, np.empty_like(a)
    levels = np.broadcast_to(s.level_map(), a.shape)
    for L in range(M + 1):
        r = 2 ** (M - L)
        mean = a.reshape(a.shape[:-2] + (a.shape[-2] // r, r, a.shape[-1] // r, r)).mean((-3, -1))
        out[levels == L] = mean.repeat(r, -2).repeat(r, -1)[levels == L]
    return out


def two_fluids(s, up, fluids, gravity=(0.0, 0.0)):
    """The fluids (rho_light, rho_heavy, nu_light, nu_heavy, sigma, mobility) and the gravity of the
    uniform grid; ``up``: its cells per cell of level 0 of ``s`` (1: the uniform grid itself)."""
    rho_l, rho_h, nu_l, nu_h, sigma, mobility = fluids
    s.add_phase_field(rho_l, rho_h, nu_l / up, nu_h / up, sigma / up, W, mobility / up, **PHASE)
    s.gravity = [g * up for g in gravity]


def both(shape, level, refine, fluids, phi, pressure=None, gravity=(0.0, 0.0), walls=False, follow=False,
         whole=False, device="cpu", collision="trt"):
    """The case on the uniform grid of ``level`` (whole: on the refined grid with this level everywhere)
    and on the refined grid. phi, pressure: functions of the position in level-0 units; walls: one
    level-0 cell at the lower and the upper side; follow: the blocks follow the interface."""
    if whole:
        uniform = lf.Solver(shape, device=device, collision=collision, refine=[((0, 0), shape, level)])
    else:
        uniform = lf.Solver([n << level for n in shape], device=device, collision=collision)
    refined = lf.Solver(shape, device=device, collision=collision, refine=refine)
    x, y = centres(shape, level)
    for s, up in ((uniform, 2**level if whole else 1), (refined, 2**level)):
        if walls:
            wall = s.add_boundary("wall")

            def ids(x, y, wall=wall):
                return np.where((y < 1) | (y > shape[1] - 1), wall, 0)

            s.geometry = ids(x, y) if up == 1 else ids
        two_fluids(s, up, fluids, gravity)
        if s is refined and follow:
            s.set_adaptive_refinement(max_level=level, every=8)
        if s is uniform and not whole:
            s.set_phase(phi(x, y), None if pressure is None else pressure(x, y))
        else:
            s.set_phase(phi, pressure)
    return uniform, refined


def drop(centre, radius, level, inside=1.0):
    """phi of a drop (``inside`` 1: of heavy fluid; 0: a bubble); lengths in level-0 units."""
    def phi(x, y):
        r = np.hypot(x - centre[0], y - centre[1]) - radius
        return 0.5 + (0.5 - inside) * np.tanh(2 * r * 2**level / W)
    return phi


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
@pytest.mark.parametrize("level", [0, 1])
def test_one_level_is_the_regular_solver(scheme, level, collision, device):
    """All blocks on one level: level 0 alone, or level 1 in the whole domain. The start states are
    the same without forces only; then the surface tension, the gravity and the wall start. (Later on
    round-off grows at the centre of the drop, where grad phi, hence the normal, is round-off too.)"""
    shape, up = (32, 48), 2**level
    refine = [((0, 0), shape, 1)] if level else []
    fluids = (1.0, 10.0, 0.05, 0.05, 0.0, 0.02)
    uniform, refined = both(shape, level, refine, fluids, drop((15.0, 20.0), 8.0, level), walls=True,
                            device=device, collision=collision)
    for s, u in ((uniform, 1), (refined, up)):
        s.run(0)
        two_fluids(s, u, fluids[:4] + (2e-3, 0.02), (1e-6, -2e-5))
        s.body_force = [2e-6 * u, 0.0]
        s.update_boundary(1, "wall", velocity=(0.02, 0.0))
        s.run(30 * up // u)
    assert set(np.unique(refined.level_map())) == {level}
    for name, size in (("phase", 1.0), ("density", 10.0), ("velocity", 0.02), ("pressure", 1e-2)):
        a, b = getattr(uniform, name)(), getattr(refined, name)()
        assert np.abs(a - b).max() < 1e-12 * size, name
    assert np.hypot(*uniform.velocity()).max() > 0.01


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ratio, collision", [(10.0, "bgk"), (1000.0, "trt"), (1000.0, "mrt")])
def test_layers_at_rest(scheme, ratio, collision, device):
    """Heavy fluid below light fluid under gravity, levels 2, 1 and 0 from the interface: nothing
    moves, and the pressure is that of the weight above on every level."""
    shape, level, y0, g = (16, 160), 2, 80.0, 1e-6
    refine = [((0, 72), (16, 88), level)]
    up = 2**level

    def phi(x, y):
        return 0.5 - 0.5 * np.tanh(2 * (y - y0) * up / W)

    def pressure(x, y):
        d = y - y0
        below = 0.5 * (d - W / (2 * up) * np.log(np.cosh(2 * d * up / W)))  # integral of phi
        return -g * up * (d + (ratio - 1) * below)

    fluids = (1.0, ratio, 0.02, 0.02, 1e-3, 0.02)
    uniform, refined = both(shape, level, refine, fluids, phi, pressure, (0.0, -g), walls=True,
                            device=device, collision=collision)
    assert set(np.unique(refined.level_map())) == {0, 1, 2}
    speed, error = [], []
    for s in (uniform, refined):
        s.run(2000 if s is uniform else 2000 // up)
        x, y = centres(shape, level) if s is uniform else own_centres(s)
        inside, p = (y > 1) & (y < shape[1] - 1), pressure(x, y)
        speed.append(np.hypot(*s.velocity()).max())
        error.append(np.abs(s.pressure() - p)[inside].max() / np.ptp(p[inside]))
    print(ratio, collision, "speed", speed, "pressure", error)
    assert speed[1] < 1.1 * speed[0] + 1e-12 and error[1] < 1.1 * error[0] + 1e-9


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
def test_moving_walls_drag_two_layers(scheme, device):
    """Both walls start to move, in blocks of level 0; the shear reaches the interface on level 1."""
    shape, level, y0 = (16, 64), 1, 32.0
    whole, refined = both(shape, level, [((0, 24), (16, 40), level)], (1.0, 10.0, 0.1, 0.02, 1e-3, 0.02),
                          lambda x, y: 0.5 - 0.5 * np.tanh(2 * (y - y0) * 2**level / W), walls=True,
                          whole=True, device=device)
    for s in (whole, refined):
        s.update_boundary(1, "wall", velocity=(0.02, 0.0))
        s.run(2000)
    u = on_blocks_of(refined, whole.velocity()[0])
    error = np.abs(refined.velocity()[0] - u)[:, 2:-2].max()
    print("moving walls: slowest", u[:, 2:-2].min(), "largest difference", error)
    assert u[:, 2:-2].min() < 1e-4 and error < 1e-4


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("level, inside, collision", [(1, 1.0, "bgk"), (1, 0.0, "mrt"), (2, 0.0, "trt")])
def test_drop_and_bubble_at_rest(scheme, level, inside, collision, device):
    """The jump of the pressure, the shape and the spurious currents are those of the finest level
    everywhere, at 20 times: the jump of the bubble swings for a long time (sound). At the end the jump
    is that of the regular solver on the fine cells."""
    shape, radius, sigma, up = (80, 80), 16.0, 1e-3, 2**level
    lo, hi = 40 - 32 / up, 40 + 32 / up
    refine = [((lo, lo), (hi, hi), level)]
    fluids = (1.0, 100.0, 0.1, 0.05, sigma, 0.02)
    start = drop((40.0, 40.0), radius / up, level, inside)
    case = (shape, level, refine, fluids, start,  # with the jump of a sharp interface
            lambda x, y: sigma / radius * np.abs(start(x, y) - (1 - inside)))
    whole, refined = both(*case, whole=True, device=device, collision=collision)
    regular = both(*case, device=device, collision=collision)[0]
    x, y = centres(shape, level)
    r = np.hypot(x - 40, y - 40) * up
    jump, speed = [[], [], []], []
    for k, s in enumerate((whole, refined, regular)):
        for _ in range(20):
            s.run(100 if s is regular else 100 // up)
            p = s.pressure() * radius / sigma
            jump[k].append(p[r < radius - 8].mean() - p[(r > radius + 8) & (r < 2 * radius)].mean())
        speed.append(np.hypot(*s.velocity()).max())
    phi = np.abs(whole.phase() - refined.phase()).max()
    error = np.abs(np.subtract(*jump[:2])).max()
    print(level, inside, collision, "jump", jump[0][-1], "from", min(jump[0]), "to", max(jump[0]), "error", error,
          "speed", speed, "phi", phi, "regular solver", jump[2][-4:])
    assert set(np.unique(refined.level_map())) == set(range(level + 1))
    assert error < 0.02 and speed[1] < 1.2 * speed[0] and phi < 5e-3
    assert jump[1][-1] == pytest.approx(jump[2][-1], abs=0.03)
    assert inside == 0.0 or jump[1][-1] == pytest.approx(1, abs=0.03)  # Laplace


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
def test_the_volume_of_each_fluid_stays(scheme, device):
    """A bubble that starts to rise in a box: the sum of phi over all cells, and the mass."""
    shape, level, up = (64, 96), 1, 2
    fluids = (1.0, 10.0, 0.02, 0.02, 1e-3, 0.02)
    refined = both(shape, level, [((8, 8), (56, 72), 1)], fluids, drop((32.0, 32.0), 8.0, level, 0.0),
                   lambda x, y: 2e-5 * up * 10.0 * (shape[1] - 1 - y), (0.0, -2e-5), walls=True,
                   device=device)[1]
    y = centres(shape, level)[1]
    fluid = (y > 1) & (y < shape[1] - 1)
    light, mass = np.sum(1 - refined.phase()[fluid]), refined.mass()
    assert abs(mass / ((10 * fluid.sum() - 9 * light) / up**2) - 1) < 1e-12
    for steps in (8, 160, 400):
        refined.run(steps)
        assert abs(np.sum(1 - refined.phase()[fluid]) / light - 1) < 1e-11
        assert abs(refined.mass() / mass - 1) < 1e-12
    assert np.abs(refined.velocity()[1]).max() > 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("phase, collision", [(0.0, "bgk"), (1.0, "trt"), (1.0, "mrt")])
def test_one_fluid_through_the_levels(phase, collision, device):
    """One of the fluids alone, driven by a force between two walls, one of them moving, and across
    the periodic direction by another force: the flow of the uniform grid on every level."""
    shape, level, up = (16, 80), 2, 4
    uniform, refined = both(shape, level, [((0, 36), (16, 44), 2)], (1.0, 5.0, 0.4, 0.2, 1e-3, 0.02),
                            lambda x, y: 0 * x + phase, walls=True, device=device, collision=collision)
    for s, u in ((uniform, 1), (refined, up)):
        s.update_boundary(1, "wall", velocity=(0.01, 0.0))
        s.body_force = [2e-6 * u, 0.0]
        s.gravity = [0.0, -1e-7 * u]
        s.run(4000 // u)
    assert set(np.unique(refined.level_map())) == {0, 1, 2}
    a, b = uniform.velocity(), refined.velocity()
    error = np.abs(on_blocks_of(refined, a) - b).max() / np.abs(a).max()
    print(phase, collision, "error", error, "largest speed", np.abs(a).max())
    assert error < 1e-3


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
def test_blocks_follow_a_falling_drop(scheme, collision, device):
    """The whole periodic box falls with the same acceleration in both fluids, and the drop with it,
    through the sides of the box: the flow stays uniform, the drop round, the blocks go along."""
    shape, level, up, g = (32, 32), 2, 4, (3.2e-6, -1.6e-6)
    uniform, refined = both(shape, level, [], (1.0, 100.0, 0.05, 0.05, 1e-3, 0.02),
                            drop((20.0, 6.0), 2.0, level), gravity=g, follow=True, device=device,
                            collision=collision)
    first, volume = refined.level_map().copy(), np.sum(1 - refined.phase())
    for s, u in ((uniform, 1), (refined, up)):
        s.run(6000 // u)  # 58 and 29 cells
    report = refined._c.adaptive_report()
    a, b = uniform.velocity(), refined.velocity()
    print(collision, report, "u", a.mean((1, 2)), "error of u", np.abs(a - b).max(), "of phi",
          np.abs(uniform.phase() - refined.phase()).max(), "blocks", np.bincount([l for l, _, _ in refined.blocks]))
    assert report["changes"] > 5 and (first != refined.level_map()).mean() > 0.3
    assert (np.abs(a.mean((1, 2)) / g - 6000) < 0.6).all()  # time steps
    assert np.abs(a - b).max() < 3e-6 and np.abs(uniform.phase() - refined.phase()).max() < 0.01
    assert abs(np.sum(1 - refined.phase()) / volume - 1) < 1e-11


def test_the_first_blocks_see_every_interface():
    """A drop smaller than a cell of level 0 and between two cell centres, and layers with a sharp edge,
    one of them between the two ends of a periodic side."""
    def solver(phi, level):
        s = lf.Solver((64, 64), refine=[], device="cpu", collision="trt")
        s.add_phase_field(1.0, 10.0, 0.05 / 2**level, 0.05 / 2**level, 1e-3 / 2**level, W, 0.02 / 2**level)
        s.set_adaptive_refinement(max_level=level, every=1)
        s.set_phase(phi)
        return s

    s = solver(drop((20.0, 36.0), 0.4, 4), 4)
    levels, volume = s.level_map(0), s.phase().sum() / 4**4
    assert volume == pytest.approx(np.pi * 0.4**2, rel=0.1)
    assert (levels[19:21, 35:37] == 4).all() and levels[:16].max() < 4
    s = solver(lambda x, y: (y < 32.0) * 1.0, 1)
    assert (s.level_map(0)[:, [0, 31, 32, 63]] == 1).all() and s.phase().mean() == 0.5
    s.run(8)
    assert s.phase().mean() == pytest.approx(0.5, abs=1e-12) and s.phase()[0, 0] < 0.99
    with pytest.raises(ValueError, match="no interface"):
        solver(lambda x, y: 0 * x, 1).run(1)


def layer(lo, hi, level):
    """phi of a layer of heavy fluid at lo < y < hi; lengths in level-0 units."""
    return lambda x, y: 0.5 + 0.5 * np.tanh(2 * np.minimum(y - lo, hi - y) * 2**level / W)


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("what, follow, most", [("gravity", False, 1e-9), ("gravity", True, 0.01),
                                                ("body_force", False, 2e-3)])
def test_a_force_that_changes_acts_at_the_same_time_on_every_level(scheme, what, follow, most, device):
    """A force G cos(w t), set before every step of level 0: in a step each level gains the mean of the
    old and the new value. Two fluids that fall together have the velocity of this sum everywhere, also
    where the blocks follow the interface. A force per volume drives them apart: as on the finest level
    everywhere."""
    shape, level, G = (16, 96), 2, 1e-3 if follow else 1e-5
    fluids, phi = (1.0, 10.0, 0.05, 0.05, 0.0, 0.02), layer(40.0, 56.0, level)
    runs = both(shape, level, [] if follow else [((0, 36), (16, 60), level)], fluids, phi, follow=follow,
                whole=True, device=device)
    down, sum_ = int(follow), 0.0

    def force(n):
        return [G * np.cos(2 * np.pi * n / 400) * (a == down) for a in range(2)]

    for s in runs:
        setattr(s, what, force(0))
        s.set_phase(phi)
    for n in range(1, 201):
        for s in runs:
            setattr(s, what, force(n))
            s.run(1)
        sum_ += (force(n - 1)[down] + force(n)[down]) / 2
    whole, refined = [s.velocity()[down] for s in runs]
    levels = runs[1].level_map()
    assert set(np.unique(levels)) == {0, 1, 2}
    if what == "gravity":
        assert np.abs(whole - sum_).max() < 0.01 * G
        whole = whole * 0 + sum_
    error = [np.abs(refined - on_blocks_of(runs[1], whole))[levels == L].max() / G for L in range(3)]
    print(what, follow, "velocity", sum_, "error on each level over the force", error)
    assert np.max(error) < most


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
def test_the_outputs_are_those_of_the_last_step(scheme, device):
    """A call between two steps changes no output, as on the uniform grid: only the velocity in the cells
    of a wall and the density of new fluids are those of the call."""
    shape, level = (32, 64), 1
    fluids, new = (1.0, 10.0, 0.05, 0.05, 1e-3, 0.02), (2.0, 5.0, 0.02, 0.1, 2e-3, 0.02)
    runs = both(shape, level, [((8, 20), (24, 44), level)], fluids, drop((16.0, 32.0), 5.0, level),
                gravity=(0.0, -1e-5), walls=True, device=device)
    assert set(np.unique(runs[1].level_map())) == {0, 1}
    for s, up in zip(runs, (1, 2**level)):
        y = centres(shape, level)[1] if up == 1 else own_centres(s)[1]
        inside = (y > 1) & (y < shape[1] - 1)
        s.body_force = (1e-6 * up, 0.0)
        s.run(40 // up)
        before = {name: getattr(s, name)() for name in ("velocity", "pressure", "phase", "density")}
        for call in (lambda: setattr(s, "gravity", (1e-4, 1e-4)), lambda: setattr(s, "body_force", (1e-4, 0.0)),
                     lambda: s.update_boundary(1, "wall", velocity=(0.02, 0.0)),
                     lambda: two_fluids(s, up, new, (2e-4, 0.0))):
            call()
            for name in ("velocity", "pressure", "phase"):
                assert np.array_equal(getattr(s, name)()[..., inside], before[name][..., inside]), name
        assert np.all(s.velocity()[0][~inside] == 0.02)
        assert np.abs(s.density() - (2.0 + 3.0 * np.clip(s.phase(), 0, 1))).max() < 1e-14
        s.run(1)
        assert not np.array_equal(s.velocity()[..., inside], before["velocity"][..., inside])


@pytest.mark.parametrize("device", DEVICES)
def test_a_constant_pressure_at_the_start(device):
    """The finest level ends 8 of its cells from the interface, where phi is 3e-4: a third of the density
    of the light fluid. A coarser block holds this fluid alone, with the given pressure, and so do the
    records of the finest level: in the first step nothing moves on level 0."""
    shape, level, p = (16, 64), 1, 0.01
    s = both(shape, level, [((0, 16), (16, 48), level)], (1.0, 1000.0, 0.1, 0.1, 0.0, 0.02),
             layer(20.0, 44.0, level), lambda x, y: 0 * x + p, device=device)[1]
    levels = s.level_map()
    assert set(np.unique(levels)) == {0, 1} and np.abs(s.pressure() / p - 1).max() < 1e-12
    s.run(1)
    v = np.abs(s.velocity()[1])
    print("largest velocity on level 0 and 1", [v[levels == L].max() for L in (0, 1)])
    assert v[levels == 0].max() < 1e-15


# ---- Simulation --------------------------------------------------------------------------------------
def simulations(size, level, distance, gravity=(0.0, 0.0), force=(0.0, 0.0), periodic=(True, True),
                boxes=(), device="cpu", collision="trt"):
    """A case with 16 * 2**level cells per metre: on the uniform grid, and on a refined grid with
    these boxes or, without boxes, with blocks that follow the interface."""
    out = []
    for up, refine in ((2**level, None), (1, list(boxes))):
        sim = lf.Simulation(size, ref_length=1.0, cells=16 * up, ref_velocity=1.0, viscosity=0.02,
                            lattice_velocity=0.02, periodic=periodic, collision=collision, device=device,
                            precision="double", refine=refine)
        sim.add_phase_field(density=(1.0, 10.0), surface_tension=0.5, **PHASE)
        sim.set_gravity(gravity)
        sim.set_body_force(pressure_gradient=force)
        if refine == []:
            sim.set_adaptive_refinement(max_level=level)
        sim.set_phase(distance=distance)
        out.append(sim)
    return out


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["bubble", "layers"])
def test_the_start_is_as_quiet_as_on_the_uniform_grid(scheme, case, device):
    """The pressure of the fluids at rest is computed on the grid of the finest level: a bubble without
    gravity and layers under gravity start without sound waves on the blocks too."""
    if case == "bubble":
        sims = simulations((6.0, 6.0), 2, lambda x, y: np.hypot(x - 3, y - 3) - 0.4, device=device)
    else:
        sims = simulations((1.0, 8.0), 2, lambda x, y: 4.0 - y, (0.0, -1.0), periodic=(True, False),
                           device=device)
    start = [sim.pressure() for sim in sims]
    size = np.ptp(start[0])
    assert np.abs(on_blocks_of(sims[1], start[0]) - start[1]).max() < 1e-9 * size
    speed, change = [0.0, 0.0], [0.0, 0.0]
    for k, (sim, up) in enumerate(zip(sims, (4, 1))):
        for _ in range(50):
            sim.run(steps=2 * up)
            speed[k] = np.maximum(speed[k], np.abs(sim.velocity()).max())
            change[k] = np.maximum(change[k], np.abs(sim.pressure() - start[k]).max() / size)
    print(case, "largest speed", speed, "largest change of the pressure", change, "blocks",
          np.bincount([l for l, _, _ in sims[1].blocks]))
    assert set(np.unique(sims[1].level_map())) == {0, 1, 2}
    assert speed[1] < 1.1 * speed[0] < 0.01 and change[1] < 1.1 * change[0]


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
def test_layers_fall_through_the_levels(scheme, collision, device):
    """Two layers in a periodic box fall, half of their weight carried by a uniform force, so there is a
    pressure gradient in each of them. The blocks go along and disturb neither the speed, which is
    nearly the same everywhere, nor the pressure. phi differs by 0.027: the layers are 0.1 cells apart
    after a way of 64, by the light fluid that keep_light() gives back (0.09 %)."""
    g, size = 4.0, (1.0, 8.0)
    case = size, 2, lambda x, y: np.abs(y - 4.0) - 2.0, (0.0, -g), (0.0, 0.25 * g * 11.0)
    whole = simulations(*case, boxes=[((0.0, 0.0), size, 2)], device=device, collision=collision)[1]
    moving = simulations(*case, device=device, collision=collision)[1]
    first = moving.level_map().copy()
    for sim in (whole, moving):
        sim.run(time=1.0)
    report = moving.solver._c.adaptive_report()
    v, p = whole.velocity()[1], whole.pressure()
    dv, dp = (np.abs(on_blocks_of(moving, a) - b).max() for a, b in ((v, moving.velocity()[1]), (p, moving.pressure())))
    dphi = np.abs(whole.phase() - moving.phase()).max()
    print(collision, report, "v", v.min(), v.max(), "error", dv / np.abs(v).max(), "of p", dp / np.ptp(p), "phi", dphi)
    assert set(np.unique(whole.level_map())) == {2} and set(np.unique(first)) == {0, 1, 2}
    assert report["changes"] > 3 and (first != moving.level_map()).mean() > 0.2
    assert v.mean() == pytest.approx(-0.5 * g, rel=0.05)
    assert dv < 2e-3 * np.abs(v).max() and dp < 5e-3 * np.ptp(p) and dphi < 0.05
    assert abs(np.sum(1 - moving.phase()) / np.sum(1 - whole.phase()) - 1) < 1e-11


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("level", [1, 2])
def test_a_level_gets_its_first_blocks_and_loses_them(scheme, level, device):
    """A thin layer falls in a low box by one block of level 0: at the start and at the end every block
    of level 0 is split, in between one row of them is not. With one level more than level 0 the finest
    level covers everything then, and the amount of each fluid is still that of the start."""
    size = (1.0, 4.0)
    case = size, level, lambda x, y: np.abs(y - 2.0) - 0.5, (0.0, -4.0), (0.0, 0.5 * 4.0 * 7.75)
    whole = simulations(*case, boxes=[((0.0, 0.0), size, level)], device=device)[1]
    moving = simulations(*case, device=device)[1]
    levels, light = [set(np.unique(moving.level_map()))], [np.sum(1 - moving.phase())]
    for _ in range(4):
        moving.run(time=0.25)  # 200 steps: the amounts are corrected every 8 steps
        levels.append(set(np.unique(moving.level_map())))
        light.append(np.sum(1 - moving.phase()))
    whole.run(time=1.0)
    v = whole.velocity()[1]
    error = np.abs(on_blocks_of(moving, v) - moving.velocity()[1]).max() / np.abs(v).max()
    print("levels", levels, "velocity", v.mean(), "error", error, "light fluid", np.array(light) / light[0] - 1)
    assert levels[0] == levels[-1] == set(range(1, level + 1)) and set(range(level + 1)) in levels
    assert v.mean() == pytest.approx(-2.0, rel=0.05) and error < 2e-3
    assert np.abs(np.array(light) / light[0] - 1).max() < 1e-11


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("phase", [0, 1])
@pytest.mark.parametrize("collision", ["trt", "mrt"])
def test_each_fluid_alone_flows_as_in_the_solver_of_one_fluid(collision, phase, device):
    """Two walls start to move, at tau = 0.510 and 0.519. A single coarse block lies between finer ones, so
    the shear layer at one wall crosses the edges of a level. With Lambda as given on the finest level
    the flow became NaN."""
    boxes = [((0.0, 0.0), (3.0, 2.0), 1), ((0.0, 2.0), (1.0, 3.0), 1), ((2.0, 2.0), (3.0, 3.0), 1)]
    flows = []
    for two in (False, True):
        sim = lf.Simulation(size=(3.0, 3.0), ref_length=1.0, cells=16, ref_velocity=1.0, viscosity=0.01,
                            lattice_velocity=0.02, periodic=(True, False), collision=collision, device=device,
                            refine=boxes)
        sim.set_boundary("y-", "wall", velocity=(-1.0, 0.0))
        sim.set_boundary("y+", "wall", velocity=(1.0, 0.0))
        if two:
            sim.add_phase_field(density=(1.0, 10.0), surface_tension=0.5)
            sim.set_phase(distance=lambda x, y: 0 * x + 100.0 * (2 * phase - 1))
        sim.run(time=0.5)
        flows.append(np.array(sim.velocity()))
    one, two = flows
    print("one fluid: largest", np.abs(one).max((1, 2)), "difference", np.abs(two - one).max())
    assert np.abs(two - one).max() < 0.01


def dam_break(reynolds, device):
    """A column of water, 1 wide and 2 high, beside air in a box 8 x 3; finest cells 1/32."""
    sim = lf.Simulation((8.0, 3.0), ref_length=1.0, cells=16, ref_velocity=1.0, lattice_velocity=0.02, viscosity=1 / reynolds,
                        collision="trt", periodic=(False, False), refine=[], device=device)
    sim.add_phase_field(density=(1.2, 1000.0), viscosity=(15 / reynolds, 1 / reynolds), surface_tension=1.12, scheme="weno5")
    sim.set_gravity((0.0, -0.5))
    sim.set_adaptive_refinement(max_level=1)
    sim.set_phase(distance=lambda x, y: np.minimum(1.0 - x, 2.0 - y))
    return sim


@pytest.mark.parametrize("device", DEVICES)
def test_a_dam_breaks_on_adaptive_blocks(device):
    """With the limit of Lambda for one fluid the air became NaN at time 0.6, on a regular grid it does not."""
    sim = dam_break(1000.0, device)
    sim.run(time=1.0)
    speed = np.hypot(*sim.velocity()).max()
    print("largest speed", speed)
    assert speed < 3.0  # sqrt(2 g h) = 1.4


@pytest.mark.parametrize("device", DEVICES)
def test_a_run_that_fails_says_so(device):
    sim = dam_break(1e5, device)
    with pytest.raises(RuntimeError, match="not finite"):
        sim.run(time=2.5)


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
def test_a_box_may_end_at_the_walls(scheme, device):
    """An upright layer of light fluid between two walls rises. The fixed box ends at the walls, so the
    solid cells behind them lie in coarser blocks, and the interface touches those."""
    size = (4.0, 1.0)
    whole, refined = [simulations(size, 2, lambda x, y: np.abs(x - 2.0) - 0.5, (0.0, -0.5), periodic=(True, False),
                                  boxes=[box], device=device)[1]
                      for box in (((0.0, 0.0), size, 2), ((1.0, 0.0), (3.0, 1.0), 2))]
    for sim in (whole, refined):
        sim.run(time=0.4)
    u = on_blocks_of(refined, whole.velocity())
    error = np.abs(u - refined.velocity()).max() / np.abs(u).max()
    print("walls: largest speed", np.abs(u).max(), "error", error, "blocks", len(refined.blocks))
    assert set(np.unique(refined.level_map())) == {1, 2}
    assert np.abs(u).max() > 0.05 and error < 0.02


BUBBLE = dict(size=(1.0, 2.0), ref_length=0.5, cells=16, ref_velocity=0.7, viscosity=0.01, density=100.0,
              lattice_velocity=0.02, periodic=(True, False), collision="trt", device="cpu", precision="double")


def surface(x, y):
    return np.hypot(x - 0.5, y - 0.5) - 0.25


def test_the_order_of_the_calls_does_not_matter():
    """What counts in cells (interface, mobility, start pressure) belongs to the finest level, also if
    set_adaptive_refinement() comes last, was called before with another level, or the blocks were made
    before there were two fluids."""
    calls = dict(fluids=lambda s: s.add_phase_field(density=(100, 1000), surface_tension=24.5),
                 gravity=lambda s: s.set_gravity((0, -0.98)),
                 follow=lambda s: s.set_adaptive_refinement(max_level=2),
                 phase=lambda s: s.set_phase(distance=surface),
                 follow3=lambda s: s.set_adaptive_refinement(max_level=3), look=repr)
    seen = []
    for order in ("fluids gravity follow phase", "follow fluids phase gravity", "fluids phase gravity follow",
                  "follow3 follow look fluids gravity look phase"):
        sim = lf.Simulation(**BUBBLE, refine=[])
        for name in order.split():
            calls[name](sim)
        dx, dt = sim.units.dx / 4, sim.units.dt / 4
        assert sim._fluids["width"] == pytest.approx(4 * dx) and "4 cells on the finest level" in repr(sim)
        assert sim._fluids["mobility"] == pytest.approx(0.02 * dx**2 / dt)
        sim.run(steps=5)
        seen.append(np.stack([sim.phase(), sim.pressure(), *sim.velocity()]))
    assert all(np.array_equal(seen[0], other) for other in seen[1:])
    assert sim.phase(level=0).shape == sim.shape and sim["phi"].shape == (128, 256)


def test_the_limits_are_those_of_the_finest_level():
    """The time step and the viscosity are checked at the start of the run, when the finest level is
    known. The capillary limit of the time step falls faster than the time step from level to level."""
    def sim(level, sigma, **options):
        sim = lf.Simulation(**{**BUBBLE, **options}, refine=[])
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # nothing before the run
            sim.add_phase_field(density=(100, 2000), surface_tension=sigma)
            sim.set_phase(distance=surface)
            sim.set_adaptive_refinement(max_level=level)
        return sim

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim(1, 500.0).run(steps=1)
        sim(3, 24.5, collision="bgk").run(steps=1)  # viscosity 0.07 on level 3
    with pytest.warns(UnitsWarning, match="capillary limit"):
        sim(3, 500.0).run(steps=1)
    with pytest.warns(UnitsWarning, match="capillary limit"):
        runner.Runner(sim(3, 500.0), stop_step=1, progress=None).run()
    with pytest.warns(UnitsWarning, match="'bgk' is unstable"):
        sim(1, 24.5, collision="bgk").run(steps=1)  # 0.02 on level 1


@pytest.mark.parametrize("last", ["phase", "force"])
def test_a_force_in_time_from_the_first_step(last):
    """A force given as a function of time acts from the first run on, and the start pressure is in balance
    with its value at t = 0. One that stays the same is the constant force."""
    seen = []
    for force in ((300.0, 0.0), lambda t: (300.0, 0.0)):
        sim = lf.Simulation(**BUBBLE, refine=[])
        sim.add_phase_field(density=(100, 1000), surface_tension=24.5)
        sim.set_adaptive_refinement(max_level=1)
        if last == "force":
            sim.set_phase(distance=surface)
        sim.set_body_force(pressure_gradient=force)
        if last == "phase":
            sim.set_phase(distance=surface)
        start = sim.pressure()
        sim.run(steps=40)
        seen.append((start, *sim.velocity()))
    assert np.abs(seen[0][1]).max() > 1e-3
    assert all(np.array_equal(a, b) for a, b in zip(*seen))


@both_schemes
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("angle", [90, 60])
def test_a_drop_on_a_plate(scheme, angle, device):
    """A plate of ``add_geometry(method="staircase")``: on one level the regular solver, and with blocks that follow the
    drop the finest level everywhere, although coarse blocks lie beside the plate."""
    plate, fluids = np.array([(10.2, -3.0), (86.2, -3.0), (86.2, 9.1), (10.2, 9.1)]), (1.0, 10.0, 0.05, 0.05, 2e-3, 0.02)

    def add(s, scale=1):
        s.add_geometry(scale * plate, method="staircase", contact_angle=angle)
        return s
    shape, phi, x = (96, 64), drop((48.0, 14.0), 7.0, 0), centres((96, 64), 0)
    pair = [add(lf.Solver(shape, device=device, collision="trt", **more)) for more in ({}, dict(refine=[]))]
    for s, start in zip(pair, (phi(*x), phi)):
        two_fluids(s, 1, fluids[:4] + (0.0, 0.02))
        s.set_phase(start)
        s.run(0)                                        # then the forces start (see the top of the file)
        two_fluids(s, 1, fluids, (1e-6, -2e-5))
        s.run(30)
    for name, size in (("phase", 1.0), ("velocity", 0.01)):
        assert np.abs(getattr(pair[0], name)() - getattr(pair[1], name)()).max() < 1e-12 * size, name
    whole, follow = [add(lf.Solver(shape, device=device, collision="trt", refine=boxes)) for boxes in ([((0, 0), shape, 1)], [])]
    for s in (whole, follow):
        two_fluids(s, 2, fluids, (2e-6, -2e-5))
        if s is follow:
            s.set_adaptive_refinement(max_level=1, every=8)
        s.set_phase(drop((48.0, 14.0), 7.0, 1))
        s.run(100)
    assert 0 < (follow.level_map() == 1).mean() < 0.7
    assert np.abs(on_blocks_of(follow, whole.phase()) - follow.phase()).max() < 5e-5
    u = whole.velocity()
    assert np.abs(on_blocks_of(follow, u) - follow.velocity()).max() < 1e-3 * np.abs(u).max()


@pytest.mark.parametrize("last", ["body", "fluids"])
def test_a_body_in_a_simulation(last):
    """In metres and seconds, in either order of the calls: as the regular grid with the cells of the finest level."""
    square, out = [(0.76, -0.1), (1.24, -0.1), (1.24, 0.41), (0.76, 0.41)], []
    for cells, refine in ((64, None), (32, [])):
        sim = lf.Simulation((2.0, 2.0), ref_length=1.0, cells=cells, ref_velocity=1.0, viscosity=0.02, density=1000.0,
                            periodic=(True, False), device="cpu", refine=refine)
        calls = [lambda: sim.add_phase_field(density=(100, 1000), viscosity=0.02, surface_tension=24.5),
                 lambda: sim.add_geometry(square, method="staircase", contact_angle=60)]
        for call in calls if last == "body" else calls[::-1]:
            call()
        if refine is not None:
            sim.set_adaptive_refinement(max_level=1)
        sim.set_phase(distance=lambda x, y: 0.3 - np.hypot(x - 1.0, y - 0.65))
        sim.run(time=0.25)
        out.append((sim.phase(), sim.phase() * sim.velocity()))
    assert out[0][0].sum() == pytest.approx(out[1][0].sum(), rel=1e-9)
    assert np.abs(out[0][0] - out[1][0]).max() < 5e-3        # the regular grid starts the forces half a step late


def test_simulation_names_what_does_not_work():
    fluids = dict(density=(100, 1000), surface_tension=24.5)
    square = [(0.4, 1.4), (0.6, 1.4), (0.6, 1.6), (0.4, 1.6)]

    def sim(*calls):
        sim = lf.Simulation(**BUBBLE, refine=[])
        for call in calls:
            call(sim)
        return sim

    def two(s):
        s.add_phase_field(**fluids)

    def body(s):
        s.add_geometry(square)

    def rule(s):
        s.set_adaptive_refinement(vorticity=0.1)

    for calls, error, text in (((two, rule), ValueError, "vorticity has no effect"),
                               ((rule, two), ValueError, "vorticity has no effect"),
                               ((two, body), RuntimeError, 'method="staircase"'),
                               ((body, two), RuntimeError, 'method="staircase"')):
        with pytest.raises(error, match=text):
            sim(*calls)
    s = sim(two, lambda s: s.set_adaptive_refinement(max_level=2))
    with pytest.raises(ValueError, match="cells of the finest level"):
        s.set_phase(phi=np.zeros(s.shape))
    s.set_phase(distance=lambda x, y: y + 5.0)
    with pytest.raises(ValueError, match="no interface"):
        s.run(steps=1)


def test_vtk_files_hold_the_pressure_of_two_fluids(tmp_path):
    from test_vtk import read_vti
    sims = simulations((4.0, 4.0), 1, lambda x, y: np.hypot(x - 1, y - 1) - 0.4)
    for sim in sims:
        sim.run(steps=4)
        path = sim.solver.write_vtk(tmp_path / f"two{sim.levels}", fields=("density", "pressure"), precision="double")
        for lv in range(sim.levels):
            file = path if sim.levels == 1 else tmp_path / f"two2/level_{lv}.vti"
            corner = []
            data, (nx, ny, _), _ = read_vti(file, corner)
            x0, y0 = (corner[0], corner[2]) if sim.levels > 1 else (0, 0)
            box = np.s_[x0:x0 + nx, y0:y0 + ny]
            level = (lv,) if sim.levels > 1 else ()
            own = data["vtkGhostType"][..., 0] == 0 if sim.levels > 1 else np.ones((nx, ny), bool)
            for name, values in (("pressure", sim.solver.pressure(*level)), ("density", sim.solver.density(*level))):
                assert np.array_equal(data[name][..., 0][own], values[box][own]) and values[box][own].any()


def test_what_does_not_work_is_named():
    box = [((16, 16), (48, 48), 1)]

    def solver(refine=box, **kw):
        s = lf.Solver((64, 64), refine=refine, device="cpu", **kw)
        s.add_phase_field(1.0, 10.0, 0.02, 0.02, 1e-3)
        return s

    phi = drop((32.0, 32.0), 6.0, 1)
    s = solver()
    assert s.has_phase_field
    s.set_phase(np.zeros((64, 64)))
    with pytest.raises(TypeError, match="functions"):
        s.run(1)
    s.set_phase(drop((32.0, 32.0), 15.0, 1))
    with pytest.raises(ValueError, match="block of level 0 at .* refine there"):
        s.run(1)
    s.set_phase(lambda x, y: (x < 16.0) * 1.0)  # a step between two blocks of level 0
    with pytest.raises(ValueError, match="refine there"):
        s.run(1)
    s.set_phase(phi)
    s.run(8)
    with pytest.raises(ValueError, match="rho_light must be > 0"):
        s.add_phase_field(-1.0, 10.0, 0.02, 0.02, 1e-3)
    for call in (lambda: s.set_uniform(1.0), lambda: s.probe([(1, 1)]), lambda: s.save_checkpoint("none"),
                 lambda: s.start_averaging(), lambda: s.boundary_force(1), lambda: s._c.rebuild([])):
        with pytest.raises(RuntimeError, match="phase field|two fluids"):
            call()

    def scalar(s):
        s.add_scalar(0.01)

    def body(s):
        s.add_geometry([(2, 2), (6, 2), (6, 6), (2, 6)], method="ibm")

    def outlet(s):
        s.geometry = np.where(np.arange(64)[:, None] == 0, s.add_boundary("pressure"), 0) * np.ones((1, 64), int)

    def force(s):
        s.set_body_force_field(lambda x, y: (0 * x, 0 * x + 1e-6))

    for change, name in ((scalar, "scalars"), (body, "immersed"), (outlet, "a pressure boundary"),
                         (force, "body force per cell")):
        s = solver([])
        s.set_phase(drop((32.0, 32.0), 10.0, 0))
        with pytest.raises(RuntimeError, match=name + ".*cannot be combined with two fluids"):
            change(s)
            s.run(1)  # a body is kept until the blocks are built
    s = solver([])
    s.set_adaptive_refinement(0.1, 0.05)
    s.set_phase(phi)
    with pytest.raises(ValueError, match="vorticity and velocity have no effect"):
        s.run(1)
    s = lf.Solver((64, 64), refine=[], device="cpu")
    s.set_adaptive_refinement(max_level=1)
    with pytest.raises(ValueError, match="vorticity and velocity must be > 0"):
        s.run(1)
    with pytest.raises(RuntimeError, match="Smagorinsky"):
        solver([], smagorinsky=0.1)
    with pytest.raises(ValueError, match="first-order force term.*use forcing=.guo"):
        solver([], forcing="first_order")


def test_an_interface_at_the_edge_of_the_finest_level_stops_the_run():
    """A bubble that rises out of the refined region."""
    refined = both((64, 96), 1, [((16, 16), (48, 48), 1)], (1.0, 10.0, 0.02, 0.02, 1e-4, 0.02),
                   drop((32.0, 32.0), 8.0, 1, 0.0), lambda x, y: 2e-4 * 10.0 * (95 - y), (0.0, -1e-4),
                   walls=True)[1]
    with pytest.raises(RuntimeError, match="edge of the finest level.*larger region"):
        refined.run(4000)


def test_the_limit_of_the_mobility_is_that_of_the_finest_level():
    s = lf.Solver((32, 32), refine=[((0, 0), (32, 32), 1)], device="cpu")
    s.add_phase_field(1.0, 10.0, 0.02, 0.02, 1e-3, W, 0.3, scheme="weno5")
    s.set_phase(drop((16.0, 16.0), 5.0, 1))
    with pytest.raises(RuntimeError, match="mobility < 0.1875"):
        s.run(1)
