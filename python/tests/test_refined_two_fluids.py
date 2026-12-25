"""Two fluids on a refined grid: the interface on the finest level, one fluid in every coarser block
(``RefinedSolver.add_phase_field``). The reference is the regular solver on the uniform grid with
the cells of the finest level."""
import numpy as np
import pytest

import lattiflow as lf

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
W = 4.0  # width of the interface in cells of the finest level


def centres(shape, level):
    """Cell centres of the uniform grid of ``level`` in level-0 units."""
    return np.meshgrid(*[(np.arange(n << level) + 0.5) / 2**level for n in shape], indexing="ij")


def own_centres(s):
    """The centre of the cell that owns each cell of the finest grid, which shows its values."""
    h = 0.5 ** s.level_map()
    return [(np.floor(x / h) + 0.5) * h for x in centres(s.shape, s.num_levels - 1)]


def on_blocks_of(s, a):
    """The field a of the uniform grid as the refined solver s would show it: its mean over each cell."""
    M, out = s.num_levels - 1, np.empty_like(a)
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
    s.add_phase_field(rho_l, rho_h, nu_l / up, nu_h / up, sigma / up, W, mobility / up)
    s.gravity = [g * up for g in gravity]


def both(shape, level, refine, fluids, phi, pressure=None, gravity=(0.0, 0.0), walls=False, follow=None,
         device="cpu", collision="trt"):
    """The case on the uniform grid of ``level`` and on the refined grid. phi, pressure: functions of
    the position in level-0 units; walls: one level-0 cell at the lower and the upper side; follow:
    max_level and margin of follow()."""
    uniform = lf.Solver([n << level for n in shape], device=device, collision=collision)
    refined = lf.Solver(shape, device=device, collision=collision, refine=refine)
    x, y = centres(shape, level)
    for s, up in ((uniform, 1), (refined, 2**level)):
        if walls:
            wall = s.add_boundary("wall")

            def ids(x, y, wall=wall):
                return np.where((y < 1) | (y > shape[1] - 1), wall, 0)

            s.geometry = ids(x, y) if up == 1 else ids
        two_fluids(s, up, fluids, gravity)
        if s is refined and follow:
            s.follow(max_level=follow[0], margin=follow[1], every=8)
        if s is uniform:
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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
@pytest.mark.parametrize("level", [0, 1])
def test_one_level_is_the_regular_solver(level, collision, device):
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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
@pytest.mark.parametrize("ratio", [10.0, 1000.0])
def test_layers_at_rest(ratio, collision, device):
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


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
@pytest.mark.parametrize("level, inside", [(1, 1.0), (2, 0.0)])
def test_drop_and_bubble_at_rest(level, inside, collision, device):
    """The jump of the pressure, the shape and the spurious currents are those of the uniform grid."""
    shape, radius, sigma, up = (80, 80), 16.0, 1e-3, 2**level
    lo, hi = 40 - 32 / up, 40 + 32 / up
    refine = [((lo, lo), (hi, hi), level)]
    fluids = (1.0, 100.0, 0.1, 0.05, sigma, 0.02)
    start = drop((40.0, 40.0), radius / up, level, inside)
    uniform, refined = both(shape, level, refine, fluids, start,  # with the jump of a sharp interface
                            lambda x, y: sigma / radius * np.abs(start(x, y) - (1 - inside)),
                            device=device, collision=collision)
    x, y = centres(shape, level)
    r = np.hypot(x - 40, y - 40) * up
    got = []
    for s in (uniform, refined):
        s.run(4000 if s is uniform else 4000 // up)
        p, phi = s.pressure(), s.phase()
        got.append((p[r < radius - 8].mean() - p[(r > radius + 8) & (r < 2 * radius)].mean(),
                    np.hypot(*s.velocity()).max(), phi))
    print(level, inside, collision, "jump", [a[0] * radius / sigma for a in got],
          "speed", [a[1] for a in got], "phi", np.abs(got[0][2] - got[1][2]).max())
    assert abs(got[1][0] / got[0][0] - 1) < 2e-3
    assert got[1][1] < 1.2 * got[0][1]
    assert np.abs(got[0][2] - got[1][2]).max() < 5e-3


@pytest.mark.parametrize("device", DEVICES)
def test_the_volume_of_each_fluid_stays(device):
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
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
@pytest.mark.parametrize("phase", [0.0, 1.0])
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
        s.run(16000 // u)
    assert set(np.unique(refined.level_map())) == {0, 1, 2}
    a, b = uniform.velocity(), refined.velocity()
    error = np.abs(on_blocks_of(refined, a) - b).max() / np.abs(a).max()
    print(phase, collision, "error", error, "largest speed", np.abs(a).max())
    assert error < 1e-3


def light_fluid(s, shape):
    """Volume of the light fluid between the walls, in cells of level 0."""
    y = centres(shape, s.num_levels - 1)[1]
    return np.sum((1 - s.phase())[(y > 1) & (y < shape[1] - 1)]) / 4 ** (s.num_levels - 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
def test_blocks_follow_a_falling_drop(collision, device):
    """The whole periodic box falls with the same acceleration in both fluids, and the drop with it,
    through the sides of the box: the flow stays uniform, the drop round, the blocks go along."""
    shape, level, up, g = (64, 64), 2, 4, (1.6e-6, -0.8e-6)
    uniform, refined = both(shape, level, [], (1.0, 100.0, 0.05, 0.05, 1e-3, 0.02),
                            drop((40.0, 12.0), 4.0, level), gravity=g, follow=(level, 12.0), device=device,
                            collision=collision)
    first, volume = refined.level_map().copy(), np.sum(1 - refined.phase())
    for s, u in ((uniform, 1), (refined, up)):
        s.run(12000 // u)  # 115 and 58 cells
    report = refined._c.follow_report()
    a, b = uniform.velocity(), refined.velocity()
    print(collision, report, "u", a.mean((1, 2)), "error of u", np.abs(a - b).max(), "of phi",
          np.abs(uniform.phase() - refined.phase()).max(), "blocks", np.bincount([l for l, _, _ in refined.blocks]))
    assert report["changes"] > 5 and (first != refined.level_map()).mean() > 0.3
    assert np.abs(a.mean((1, 2)) - 12000 * np.array(g)).max() < 1e-6
    assert np.abs(a - b).max() < 1e-4 and np.abs(uniform.phase() - refined.phase()).max() < 0.02
    assert abs(np.sum(1 - refined.phase()) / volume - 1) < 1e-11


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("collision", ["bgk", "trt", "mrt"])
def test_new_blocks_do_not_move_a_fluid_at_rest(collision, device):
    """Layers at rest under gravity while blocks are made and removed: the pressure of each cell is
    the weight above it before and after."""
    shape, level, up, y0, g = (16, 160), 2, 4, 80.0, 1e-6

    def phi(x, y):
        return 0.5 - 0.5 * np.tanh(2 * (y - y0) * up / W)

    def pressure(x, y):
        d = y - y0
        return -g * up * (d + 99 * 0.5 * (d - W / (2 * up) * np.log(np.cosh(2 * d * up / W))))

    def solver():
        return both(shape, level, [], (1.0, 100.0, 0.02, 0.02, 1e-3, 0.02), phi, pressure, (0.0, -g), walls=True,
                    follow=(level, 12.0), device=device, collision=collision)[1]

    still, moved = solver(), solver()
    still.run(64)
    moved.run(8)
    made = [len(moved.blocks)]
    for margin in (60.0, 12.0, 140.0, 8.0, 30.0, 12.0, 12.0):
        moved._c.follow(0.0, 0.0, 8, level, margin)  # follow() itself is given before the first step
        moved.run(8)
        made.append(len(moved.blocks))
    print(collision, "blocks", made, "speed", np.abs(still.velocity()).max())
    assert len(set(made)) > 3 and made[-1] == made[0]
    assert np.abs(still.velocity() - moved.velocity()).max() < 2e-2 * np.abs(still.velocity()).max()
    d = np.abs(still.pressure() - moved.pressure()).max()
    assert d < 1e-3 * np.abs(still.pressure() - pressure(*own_centres(still))).max()
    assert abs(light_fluid(moved, shape) / light_fluid(still, shape) - 1) < 1e-12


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

    for change, name in ((scalar, "scalars"), (body, "immersed"), (outlet, "Pressure boundaries"),
                         (force, "force per cell")):
        s = solver([])
        change(s)
        s.set_phase(drop((32.0, 32.0), 10.0, 0))
        with pytest.raises(RuntimeError, match=name + ".*cannot be combined with a phase field"):
            s.run(1)
    s = solver([], smagorinsky=0.1)
    with pytest.raises(RuntimeError, match="Smagorinsky"):
        s.run(1)
    with pytest.raises(ValueError, match="3D"):
        lf.Solver((16, 16, 16), refine=[], device="cpu").add_phase_field(1.0, 10.0, 0.02, 0.02, 1e-3)


def test_an_interface_at_the_edge_of_the_finest_level_stops_the_run():
    """A bubble that rises out of the refined region."""
    refined = both((64, 96), 1, [((16, 16), (48, 48), 1)], (1.0, 10.0, 0.02, 0.02, 1e-4, 0.02),
                   drop((32.0, 32.0), 8.0, 1, 0.0), lambda x, y: 2e-4 * 10.0 * (95 - y), (0.0, -1e-4),
                   walls=True)[1]
    with pytest.raises(RuntimeError, match="edge of the finest level.*larger region"):
        refined.run(4000)
