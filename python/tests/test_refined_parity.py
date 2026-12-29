"""Features of Solver on a 2:1 refined grid, each against Solver or theory: inlets
that vary in time, pressure inlets, and the Strouhal number of a wake."""
import numpy as np
import pytest

import lattiflow as lf
from lattiflow import post

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
NX, NY = 64, 16
H = NY - 2


def _parabola(y, U=0.04):
    return np.where((y > 1) & (y < H + 1), 4 * U * (y - 1) * (H + 1 - y) / H**2, 0.0)


def _channel(refined, device, inlet, outlet):
    """Channel along x; refined: a level-1 band across it, x = 16 to 48."""
    s = (lf.RefinedSolver if refined else lf.Solver)((NX, NY), tau=0.8, device=device,
                                                     precision="double")
    wall, i, o = s.add_boundary("wall"), s.add_boundary(**inlet), s.add_boundary(**outlet)

    def geometry(x, y):
        return np.where((y < 1) | (y > NY - 1), wall,
                        np.where(x < 1, i, np.where(x > NX - 1, o, 0)))

    if refined:
        s.build(geometry=geometry, refine=[((16, 0), (48, NY), 1)])
        assert s.num_levels == 2
    else:
        x, y = np.meshgrid(np.arange(NX) + 0.5, np.arange(NY) + 0.5, indexing="ij")
        s.geometry = geometry(x, y).astype(np.uint8)
    return s


def _flux(s):
    """Mass flux through each column of level-0 cells."""
    level = (0,) if isinstance(s, lf.RefinedSolver) else ()
    return (s.density(*level) * s.velocity(*level)[0])[1:-1, 1:-1].sum(axis=1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("outlet", ["pressure", "pressure_extrapolated"])
def test_time_varying_inlet(device, outlet):
    T = 1000

    def amplitude(t):
        return 1 + 0.5 * np.sin(2 * np.pi * t / T)

    ends = (dict(kind="velocity", velocity=lambda x, y: (_parabola(y), 0 * y),
                 amplitude=amplitude), dict(kind=outlet))
    a, b = _channel(False, device, *ends), _channel(True, device, *ends)
    a.run(T)
    b.run(T)
    ratio = []
    for _ in range(8):
        a.run(T // 8)
        b.run(T // 8)
        fa, fb = _flux(a), _flux(b)
        ratio.append(fb[0] / amplitude(b.time_step - 1))
        assert np.abs(fb - fa).max() / fa.max() < 3e-3    # measured 1.3e-3, all columns
    assert np.ptp(ratio) / np.max(ratio) < 1e-2           # flux / a(t) stays constant: 5.7e-3
    assert abs(ratio[0] / _parabola(np.arange(NY) + 0.5).sum() - 1) < 1e-2    # 4.6e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["pressure", "pressure_extrapolated"])
def test_pressure_inlet(device, kind):
    ends = dict(kind=kind, density=1.003), dict(kind=kind, density=1.0)
    a, b = _channel(False, device, *ends), _channel(True, device, *ends)
    a.run(20000)
    b.run(20000)
    fa, fb = _flux(a), _flux(b)
    assert fb.min() > 0 and np.ptp(fb) / fb.mean() < 1e-4    # the same flux everywhere: 1.7e-5
    assert abs(fb.mean() / fa.mean() - 1) < 4e-3             # measured 1.7e-3


@pytest.mark.skipif(not lf.gpu_available(), reason="24000 steps of a wake: GPU only")
def test_strouhal_of_a_refined_wake():
    # cylinder of 8 level-0 cells, Re = 100, wake at level 1; a cross-flow starts the shedding.
    # Solver at the resolution of level 1 everywhere gives 0.1729 (blockage 1/12).
    U, D, nx, ny = 0.08, 8, 192, 96
    s = lf.RefinedSolver((nx, ny), tau=0.5 + 3 * U * D / 100, device="gpu", precision="double",
                         collision="mrt")
    cyl, inlet, outlet = (s.add_boundary("wall"), s.add_boundary("velocity", velocity=(U, 0)),
                          s.add_boundary("pressure"))
    s.build(geometry=lambda x, y: np.where(
        x < 1, inlet, np.where(x > nx - 1, outlet, np.where(
            (x - 48) ** 2 + (y - ny / 2 - 0.5) ** 2 <= (D / 2) ** 2, cyl, 0))),
        refine=[((32, 32), (128, 64), 1)])
    s.set_uniform(1.0, (U, 0.2 * U))
    s.run(12000)
    probe = (2 * (48 + 3 * D), ny)    # 3 D behind the cylinder, level-1 cells
    v = s.run_probes(12000, [probe], every=20, level=1)["velocity"][:, 1, 0]
    assert v.std() / U > 0.4          # it sheds: measured 0.51
    assert abs(post.strouhal(v, 20, D, U) / 0.1729 - 1) < 0.02    # measured 0.1720


def _finger_rate(refine, device, RaS, Le, steps):
    """Growth rate of the mode cos(2 pi x / 64) in a layer that is warm and salty on top
    (density ratio 2, Pr = 1, height 30 cells): the salt-finger case of test_convection.cpp."""
    nx, ny, nu, R = 64, 32, 0.1, 2.0
    h, kS = ny - 2, nu / Le
    g = RaS * nu * kS / h**3
    s = (lf.RefinedSolver if refine else lf.Solver)((nx, ny), tau=0.5 + 3 * nu, device=device,
                                                    precision="double")
    s.add_scalar(nu, expansion=R * g, reference=0.5)
    s.add_scalar(kS, expansion=-g, reference=0.5)
    bottom = s.add_boundary("wall", scalar=(0.0, 0.0))
    top = s.add_boundary("wall", scalar=(1.0, 1.0))
    s.gravity = (0, -1)
    x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")

    def geometry(x, y):
        return np.where(y < 1, bottom, np.where(y > ny - 1, top, 0))

    def start(x, y):
        z = np.clip((y - 1) / h, 0, 1)
        return z + 1e-4 * np.cos(2 * np.pi * x / nx) * np.sin(np.pi * z)

    if refine:
        s.build(geometry=geometry, refine=refine)
        assert s.num_levels == 2
    else:
        s.geometry = geometry(x, y).astype(np.uint8)
    for i in (0, 1):
        s.set_scalar(start if refine else start(x, y), i)
    mode, a = np.cos(2 * np.pi * x / nx) * np.sin(np.pi * (y - 1) / h), []
    for _ in range(2):
        s.run(steps // 2)
        a.append(abs((s.velocity(*((0,) if refine else ()))[1] * mode).mean()))
    return np.log(a[1] / a[0]) / (steps // 2)


@pytest.mark.parametrize("device", DEVICES)
def test_salt_fingers(device):
    # onset at Ra_S = 3415.5 for Le = 4 (theory); equal diffusivities never grow
    box = [((0, 0), (64, 16), 1)]    # the level interface crosses the fingers
    for ra, le, steps in ((4600, 4.0, 12000), (2700, 4.0, 12000), (4600, 1.0, 3000)):
        a, b = (_finger_rate(r, device, ra, le, steps) for r in (None, box))
        assert (b > 0) == (ra > 3415.5 and le > 1)
        assert abs(b / a - 1) < 0.06, (ra, le, a, b)    # measured +4.9 %, -4.1 % and +0.4 %


# ---- finite-volume scalars ------------------------------------------------------------------------

every_scheme = pytest.mark.parametrize("scheme", ["weno5", "fv"])


def _heat_and_salt(refined, collision, scheme):
    """Lattice heat and finite-volume salt, both buoyant, between a resting and a moving wall."""
    nx, ny = 64, 48
    s = (lf.RefinedSolver if refined else lf.Solver)((nx, ny), tau=0.55, collision=collision,
                                                     device="cpu", precision="double")
    s.add_scalar(0.02, expansion=1.0, reference=0.5)
    s.add_scalar(1e-4, expansion=-0.7, reference=0.5, scheme=scheme)
    s.add_scalar(0.125, scheme=scheme)          # makes the window of Solver one step long
    lo = s.add_boundary("wall", scalar=(0.0, 0.0, 0.2))
    hi = s.add_boundary("wall", velocity=(0.03, 0.0), scalar=(1.0, 1.0, 0.7))
    s.gravity = (0.0, -2e-4)

    def ids(x, y):
        return np.where(y < 1, lo, np.where(y > ny - 1, hi, 0))

    def start(x, y):
        return (np.clip((y - 1) / (ny - 2), 0, 1)
                + 0.1 * np.sin(2 * np.pi * x / nx) * np.sin(np.pi * y / ny))

    x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")
    if refined:
        s.build(geometry=ids)
    else:
        s.geometry = ids(x, y).astype(np.uint8)
    for i in range(3):
        s.set_scalar(start if refined else start(x, y), i)
    s.set_uniform(1.0, (0.0, 0.0))
    s.set_scalar_source(1, rate=1e-6, velocity=(0.0, 1e-3))
    s.run(200)
    return s


@pytest.mark.parametrize("collision", ["bgk", "hrr"])
@every_scheme
def test_fv_one_level_equals_solver(collision, scheme):
    a, b = (_heat_and_salt(refined, collision, scheme) for refined in (False, True))
    assert np.abs(a.velocity() - b.velocity()).max() < 1e-13
    for i in range(3):
        assert np.abs(a.scalar(i) - b.scalar(i)).max() < 1e-13


def _box(levels, scheme):
    """A buoyant blob in a closed box with refinement boxes that it crosses."""
    n = 64
    s = lf.RefinedSolver((n, n), tau=0.53, device="cpu", precision="double")
    s.add_scalar(1e-3, expansion=1.0, scheme=scheme)
    s.gravity = (0.0, -2e-5)
    w = s.add_boundary("wall", scalar_bc="zero_flux")
    s.build(geometry=lambda x, y: np.where((x < 1) | (x > n - 1) | (y < 1) | (y > n - 1), w, 0),
            refine=[((16, 16), (48, 48), 1), ((24, 24), (40, 40), 2)][:levels])
    s.set_scalar(lambda x, y: np.exp(-((x - 24) ** 2 + (y - 14) ** 2) / 30.0))
    return s


@pytest.mark.parametrize("levels", [1, 2])
@every_scheme
def test_fv_total_is_kept_across_level_edges(levels, scheme):
    """The total is the sum of rho C. The levels exchange exact amounts of rho C, but the
    mass of the flow itself changes a little at the edges, and the total with it."""
    s = _box(levels, scheme)
    total = s.total_scalar()
    s.run(1500)
    assert np.abs(s.velocity(0)).max() > 1e-3
    assert abs(s.total_scalar() / total - 1) < 1e-5
    assert s.scalar(0, level=0).min() > -1e-3


@every_scheme
def test_fv_checkpoint_restart(tmp_path, scheme):
    a = _box(2, scheme)
    a.run(60)
    a.save_checkpoint(str(tmp_path / "s.lfc"))
    a.run(40)
    b = _box(2, scheme)
    b.load_checkpoint(str(tmp_path / "s.lfc"))
    b.run(40)
    assert np.array_equal(a.scalar(0), b.scalar(0))
    assert np.array_equal(a.velocity(), b.velocity())


@pytest.mark.parametrize("layout", ["wall plane", "square"])
@every_scheme
def test_fv_total_with_a_wall_on_a_level_edge(layout, scheme):
    """The fine cells behind the edge are solid: nothing may be exchanged through it."""
    n = 64
    s = lf.RefinedSolver((n, n), tau=0.53, device="cpu", precision="double")
    s.add_scalar(1e-2, expansion=1.0, scheme=scheme)
    s.gravity = (0.0, -2e-5)                        # towards the wall plane from the coarse side
    w = s.add_boundary("wall", scalar_bc="zero_flux")
    if layout == "wall plane":                      # one plane, periodic: coarse fluid at y = 63 meets it
        ids, box = (lambda x, y: np.where(y < 1, w, 0)), ((0, 0), (n, 32))
    else:
        def ids(x, y):
            solid = (x > 16) & (x < 24) & (y > 16) & (y < 24)
            return np.where(solid | (x < 1) | (x > n - 1) | (y < 1) | (y > n - 1), w, 0)
        box = ((16, 16), (48, 48))
    s.build(geometry=ids, refine=[(*box, 1)])
    x0, y0 = (32, 60) if layout == "wall plane" else (13, 20)
    s.set_scalar(lambda x, y: np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / 8.0))
    total = s.total_scalar()
    s.run(1000)
    assert abs(s.total_scalar() / total - 1) < 1e-5        # follows the mass of the flow at the edge


@pytest.mark.parametrize("body", ["square", "circle"])
@pytest.mark.parametrize("dim", [2, 3])
@every_scheme
def test_fv_constant_stays_constant(body, dim, scheme):
    """Inlet, outflow, free slip and a body on 3 levels (2 in 3D): C = 1 stays to round-off."""
    n, d = ((64, 48), 2) if dim == 2 else ((32, 32, 32), 1)
    r, c = (6.0, (24.0, 24.0)) if dim == 2 else (4.0, (14.0, 16.0, 16.0))
    s = lf.RefinedSolver(n, tau=0.53, device="cpu", precision="double")
    s.add_scalar(1e-3, scheme=scheme)
    inlet = s.add_boundary("velocity", velocity=(0.05, 0.0, 0.0)[:dim], scalar=1.0)
    out, slip = s.add_boundary("outflow"), s.add_boundary("free_slip")
    wall = s.add_boundary("wall", scalar_bc="zero_flux")

    def ids(*x):
        a = np.where((x[1] < 1) | (x[1] > n[1] - 1), slip, 0)
        a = np.where(x[0] < 1, inlet, np.where(x[0] > n[0] - 1, out, a))
        inside = np.all([abs(x[k] - c[k]) < r for k in range(dim)], axis=0)
        return np.where(inside, wall, a) if body == "square" else a

    if body == "circle":
        s.add_geometry(lf.circle(centre=c, radius=r) if dim == 2 else lf.sphere(centre=c, radius=r))
    lo, hi = tuple(int(v - r - 4) for v in c), tuple(int(v + r + 4) for v in c)
    near = tuple(int(v - r - 2) for v in c), tuple(int(v + r + 2) for v in c)
    s.build(geometry=ids, refine=[(lo, hi, 1), (*near, 2)][:d])
    s.set_uniform(1.0, (0.05, 0.0, 0.0)[:dim])
    s.set_scalar(1.0, 0)
    s.run(300 if dim == 2 else 60)
    for level in range(s.num_levels):
        v = s.scalar(0, level=level)
        fluid = np.isfinite(v) & (v != 0)
        assert np.abs(v[fluid] - 1).max() < 1e-12


@pytest.mark.parametrize("refined", [False, True])
@every_scheme
def test_fv_fixed_value_on_pressure_boundaries(refined, scheme):
    """Salt 1 comes in through a pressure inlet and leaves through an outlet with the value 0."""
    nx, ny = 64, 32
    s = (lf.RefinedSolver if refined else lf.Solver)((nx, ny), tau=0.8, device="cpu", precision="double")
    s.add_scalar(1e-4, scheme=scheme)
    a = s.add_boundary("pressure", density=1.01, scalar=1.0, scalar_bc="value")
    b = s.add_boundary("pressure", density=0.99, scalar=0.0, scalar_bc="value")
    f = s.add_boundary("free_slip")

    def ids(x, y):
        return np.where(x < 1, a, np.where(x > nx - 1, b, np.where((y < 1) | (y > ny - 1), f, 0)))

    x, y = np.meshgrid(np.arange(nx) + 0.5, np.arange(ny) + 0.5, indexing="ij")
    if refined:
        s.build(geometry=ids, refine=[((16, 0), (48, 32), 1)])
    else:
        s.geometry = ids(x, y).astype(np.uint8)
    s.set_scalar(0.0, 0)
    s.set_uniform(1.0, (0.05, 0.0))
    s.run(3000)
    c = (s.scalar(0, level=0) if refined else s.scalar(0))[1:-1, 1:-1]
    assert abs(c[:-4].mean() - 1) < 0.05            # it came in, and did not pile up at the outlet
    assert c.max() < 1.05


@every_scheme
def test_fv_box_over_the_whole_domain(scheme):
    """Level 0 has no blocks then: buoyancy and sponge must act all the same."""
    s = lf.RefinedSolver((32, 32), tau=0.6, device="cpu", precision="double")
    s.add_scalar(1e-3, expansion=1.0, scheme=scheme)
    s.add_scalar(1e-2)
    s.gravity = (0.0, -1e-4)
    s.build(refine=[((0, 0), (32, 32), 1)])
    s.set_scalar(lambda x, y: np.sin(2 * np.pi * x / 32), 0)
    s.set_scalar(1.0, 1)
    s.set_sponge(lambda x, y: np.full(np.shape(x), 0.01), scalars=[np.nan, 0.0])
    s.run(100)
    assert np.abs(s.velocity()[1]).max() > 1e-4
    assert abs(s.scalar(1).mean() - np.exp(-1)) < 0.01


@every_scheme
def test_fv_checkpoint_with_another_buoyancy(tmp_path, scheme):
    a = _box(1, scheme)
    a.run(50)
    a.save_checkpoint(str(tmp_path / "s.lfc"))
    b = _box(1, scheme)
    b.set_buoyancy(0, 3.0)
    b.load_checkpoint(str(tmp_path / "s.lfc"))
    assert np.array_equal(a.velocity(), b.velocity())      # that of the file, with its force
    b.run(1)                                               # one step of three times the force at most
    assert np.abs(a.velocity() - b.velocity()).max() < 2 * 3 * 2e-5


@pytest.mark.parametrize("refined", [False, True])
@every_scheme
def test_fv_refuses_too_strong_a_sponge(refined, scheme):
    s = (lf.RefinedSolver if refined else lf.Solver)((32, 32), device="cpu", precision="double")
    s.add_scalar(0.12, scheme=scheme)
    if refined:
        s.build()
    rate = (lambda x, y: np.full(np.shape(x), 1.9)) if refined else np.full((32, 32), 1.9)
    s.set_sponge(rate, scalars=[0.0])
    with pytest.raises(RuntimeError, match="too strong"):
        s.run(1)


def test_speed_after_a_refused_run():
    """The steps of a run that stops with an error do not count for the next one."""
    s = lf.RefinedSolver((32, 32), device="cpu", precision="double")
    s.add_scalar(0.12, scheme="weno5")
    s.build()
    s.set_sponge(lambda x, y: np.full(np.shape(x), 1.9), scalars=[0.0])
    with pytest.raises(RuntimeError, match="too strong"):
        s.run(100)
    s.set_sponge(lambda x, y: np.full(np.shape(x), 0.1), scalars=[0.0])
    s.run(10)
    assert s.mlups * 1e6 * s.run_seconds == pytest.approx(10 * 32 * 32)


@every_scheme
def test_check_gives_no_relaxation_time_advice_for_finite_volumes(scheme):
    s = lf.RefinedSolver((32, 32), device="cpu", precision="double")
    s.add_scalar(1e-6, scheme=scheme)
    s.build()
    assert "tau_s" not in str(lf.check(s))
