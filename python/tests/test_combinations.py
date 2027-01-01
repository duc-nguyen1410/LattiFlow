"""combinations.py: every pair of the features in NAMES is tried on both grids, in 2D and in 3D, against the table
and against the solver. That a pair works means here: 2 steps in 2D, 1 step in 3D and a finite velocity. It does not
say that the result is right. The features in ELSEWHERE are not tried."""
import warnings

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import combinations as co

DEVICES = ["cpu"] + (["gpu"] if lf.gpu_available() else [])
N = 64
SHAPE = {2: (N, N), 3: (32, 32, 16)}
SQUARE = np.array([(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)])
CONFIG = {"hrr": dict(collision="hrr"), "mrt": dict(collision="mrt"), "les": dict(smagorinsky=0.17),
          "first_order": dict(forcing="first_order")}


def boundary(kind, **kw):
    def use(s):
        s.add_boundary(kind, **kw)
    return use


def body(i, j, moves=False, **kw):
    """A square, in 3D a sphere, at one of four places; those with j = 0 are in the refined box of build()."""
    def use(s):
        if moves:
            kw["velocity"] = (0.001, 0.0, 0.0)[:s.dim]
        if s.dim == 2:
            s.add_geometry(SQUARE, offset=(10 + 22 * i, 10 + 22 * j), **kw)
        else:
            s.add_geometry(lf.sphere(radius=2.0, subdivisions=2), offset=(8 + 16 * i, 8 + 16 * j, 8), **kw)
    return use


def timed_force(s):
    """A force of the time, as Simulation.set_body_force() gives it to the solver."""
    lf._set_timed(s, "body force", 1,
                  lambda step, every: setattr(s, "body_force", (1e-7 * step, 0.0, 0.0)[:s.dim]))


def ice(s):
    """Ice in the upper quarter of the last axis; on a refined grid in the middle of the refined blocks."""
    share, n = np.zeros(s.shape), s.shape[-1]
    share[..., slice(n * 5 // 8, n * 7 // 8) if hasattr(s, "_follow") else slice(n * 3 // 4, n)] = 1.0
    s.add_ice(share, s.add_scalar(0.05), latent_heat=1.0)


def flat_ice(s):
    """Flat ice at the last face of the last axis, a wall that build() has put there."""
    s.add_flat_ice(s.ice_wall, s.add_scalar(0.05), latent_heat=100.0)


SWITCH = {
    "scalars": lambda s: s.add_scalar(0.05),
    "fv": lambda s: s.add_scalar(0.04, scheme="weno5"),
    "finer": lambda s: s.add_scalar(0.01, scheme="weno5", finer=2),
    "reaction": lambda s: s.set_reaction(s.add_scalar(0.05), lambda c0: -0.01 * c0),
    "source": lambda s: s.set_scalar_source(s.add_scalar(0.05), rate=1e-4),
    "two_fluids": lambda s: s.add_phase_field(1.0, 10.0, 0.1, 0.1, 1e-3),
    "viscosity": lambda s: s.set_viscosity(lambda x: 0.1 + 0.0 * x),
    "force_field": lambda s: s.set_body_force_field(np.full((s.dim, *s.shape), 1e-7)),
    "sponge": lambda s: s.set_sponge(np.full(s.shape, 0.01)),
    "drag": lambda s: s.set_drag(0.01),
    "drag_per_axis": lambda s: s.set_drag((0.01, 0.0, 0.0)[:s.dim]),
    "rotation": lambda s: s.set_rotation(0.01),
    "brinkman": lambda s: s.set_brinkman(np.full(s.shape, 0.01)),
    "immersed": body(0, 0, moves=True),
    "interpolated": body(0, 1),
    "porous": body(1, 1, porosity=0.5, permeability=1.0),
    "moving_porous": body(1, 0, moves=True, porosity=0.5, permeability=1.0),
    "inlet": boundary("velocity", velocity=(0.001, 0.0, 0.0)),
    "pressure": boundary("pressure"),
    "pressure_extrapolated": boundary("pressure_extrapolated"),
    "outflow": boundary("outflow"),
    "zero_gradient": boundary("zero_gradient"),
    "slip": boundary("free_slip"),
    "profile": boundary("velocity", velocity=lambda x, *y: (0.001 + 0.0 * x,) + (0.0 * x,) * len(y)),
    "averages": lambda s: s.start_averaging("velocity", every=1),
    "particles": lambda s: s.add_particles(np.full((1, s.dim), 4.5)),
    "grains": lambda s: s.add_particles(np.full((1, s.dim), 4.5), diameter=0.1, density=2.0),
    "ice": ice,
    "flat_ice": flat_ice,
    "timed": timed_force,
    "force_formula": lambda s: s.set_body_force_field(
        lf.formula(lambda x: (1e-7 + 0.0 * x, 0.0 * x, 0.0 * x)[:s.dim])),
    "adaptive": lambda s: s.set_adaptive_refinement(vorticity=0.01, velocity=0.1, max_level=1, every=1),
}
FACES = {"inlet", "pressure", "pressure_extrapolated", "outflow", "zero_gradient", "slip", "profile"}
NAMES = [*CONFIG, *SWITCH]
ELSEWHERE = {"corrected", "planes", "buoyancy_field", "sponge_scalar", "moving", "ecs"}


def build(grid, keys, dim=2, device="cpu"):
    """A solver with the features ``keys``, switched on in this order."""
    config = {k: v for key in keys for k, v in CONFIG.get(key, {}).items()}
    if grid == "refined":
        config["refine"] = [((0, 0), (48, 48), 1)] if dim == 2 else [((0, 0, 0), (32, 16, 16), 1)]
        if "ice" in keys:  # its surface must be on the finest level
            config["refine"] = [((0,) * (dim - 1) + (16 if dim == 2 else 0,), SHAPE[dim], 1)]
    s = lf.Solver(SHAPE[dim], tau=0.8, device=device, precision="double", **config)
    if (FACES | {"flat_ice"}) & set(keys):  # the ids 1 and 2: the faces of x
        ids = np.zeros(s.shape, dtype=np.uint8)
        for n, key in enumerate([k for k in keys if k in FACES], 1):
            SWITCH[key](s)
            ids[0 if n == 1 else -1] = n
        if "flat_ice" in keys:
            s.ice_wall = ids[..., -1] = s.add_boundary("wall")
        s.geometry = ids
    for key in keys:
        if key == "adaptive" and "two_fluids" in keys:  # the blocks follow the interface: no limit of the vorticity
            s.set_adaptive_refinement(max_level=1)
        elif key == "reaction" and {"fv", "finer"} & set(keys):  # beside such a scalar only one of its kind can react
            s.set_reaction(s.add_scalar(0.04, scheme="weno5"), lambda c0: -0.01 * c0)
        elif key in SWITCH and key not in FACES:
            SWITCH[key](s)
    return s


def run(s):
    if s.has_phase_field:
        if getattr(s, "_follow", None):  # the blocks need an interface to follow
            s.set_phase(lambda x, y: 0.5 + 0.5 * np.tanh(np.abs(x - 32) - 12))
        else:
            s.set_phase(np.full(s.shape, 1.0) if not hasattr(s, "_follow") else (lambda x, y: 1.0 + 0.0 * x))
    else:
        s.set_uniform(1.0, (0.001, 0.0, 0.0))
    s.run(4 - s.dim)
    assert np.isfinite(s.velocity()).all()


def row(grid, a, b, dim):
    """The rows of the table that hold for the pair; a feature brings those that it implies."""
    implied = {"fv": {"scalars"}, "finer": {"fv", "scalars"}, "profile": {"inlet"}, "reaction": {"scalars"}, "source": {"scalars"}, "drag_per_axis": {"drag"},
               "force_formula": {"force_field"}, "grains": {"particles"}}
    one, two = {a} | implied.get(a, set()), {b} | implied.get(b, set())
    return [r for r in co.NOT_TOGETHER if r[2] in ("", grid, f"{dim}D")
            and ((r[0] in one and r[1] in two) or (r[1] in one and r[0] in two))]


def test_the_table_is_complete():
    keys = {k for r in co.NOT_TOGETHER for k in r[:2]}
    assert keys <= set(co.FEATURES) and set(co.FEATURES) == set(NAMES) | ELSEWHERE
    assert len({frozenset(r[:2]) for r in co.NOT_TOGETHER}) == len(co.NOT_TOGETHER)
    assert co.table().count("\n") == len(co.NOT_TOGETHER) + 1


@pytest.mark.parametrize("grid", ["regular", "refined"])
@pytest.mark.parametrize("key", NAMES)
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("device", DEVICES)
def test_every_pair(device, dim, grid, key, monkeypatch):
    """A "no" is an error at the call, in both orders, and the solver refuses it too; a "yes" runs.
    (The constructor refuses a pair of its own arguments with a ValueError.)"""
    wrong = []
    for other in NAMES[NAMES.index(key) + 1:]:
        if CONFIG.get(key, {}).keys() & CONFIG.get(other, {}).keys() or {key, other} == {"drag", "drag_per_axis"}:
            continue
        if (grid == "regular" and "adaptive" in (key, other)) or (
                (grid, dim) == ("refined", 3) and "two_fluids" in (key, other)):  # not there at all
            continue
        if "ice" in (key, other) and {key, other} & ({"scalars", "fv", "finer"} | ({"source", "reaction", "flat_ice"} if grid == "refined" else set())):
            continue  # no scalars but the temperature and the salt (test_ice.py, test_flat_ice.py)
        no = row(grid, key, other, dim)
        for keys in ([key, other], [other, key]):
            try:
                s = build(grid, keys, dim, device)
                found = None
                run(s)
            except Exception as e:  # noqa: BLE001
                found = e
            if no and not isinstance(found, (co.NotTogether, ValueError)):
                wrong.append(f"{keys}: in the table, but {found!r:.150}")
            if not no and found is not None:
                wrong.append(f"{keys}: not in the table, but {found!r:.150}")
        if no and not {key, other} <= co.LAYER:  # without the check of the table: the compiled solver
            with monkeypatch.context() as m:     # (Python gives the parts of LAYER to it as one)
                m.setattr(co, "adding", lambda *a, **k: None)
                try:
                    run(build(grid, [key, other], dim, device))
                    wrong.append(f"{key}, {other}: in the table, but it runs")
                except (RuntimeError, ValueError, NotImplementedError):  # another one is a mistake, not a refusal
                    pass
    assert not wrong, "\n" + "\n".join(wrong)


def test_the_error_names_the_reason_and_a_way_out():
    s = lf.Solver((N, N), tau=0.8, device="cpu", collision="hrr")
    with pytest.raises(ValueError, match='collision="hrr" cannot be combined with two fluids.*Way out: use .*trt'):
        s.add_phase_field(1.0, 10.0, 0.1, 0.1, 1e-3)
    assert not s.has_phase_field and not co.conflicts(s)
    s.set_uniform()
    s.run(1)  # a refused call changes nothing


def test_a_removed_feature_no_longer_counts():
    s = lf.Solver((N, N), tau=0.8, device="cpu")
    s.set_drag(0.01)
    with pytest.raises(co.NotTogether):
        s.set_sponge(np.full((N, N), 0.01))
    s.set_drag(None)
    s.set_sponge(np.full((N, N), 0.01))
    s.set_sponge(None)
    s.add_geometry(SQUARE, offset=10.0, velocity=(0.001, 0.0))


def test_simulation_gives_the_same_error():
    sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=N, ref_velocity=0.1, viscosity=1e-3,
                        periodic=(True, True), device="cpu", smagorinsky=0.17)
    with pytest.raises(co.NotTogether, match="Smagorinsky.*two fluids"):
        sim.add_phase_field(density=(1.0, 10.0), viscosity=(1e-3, 1e-3), surface_tension=1e-3)


def test_check_lists_a_conflict(monkeypatch):
    s = lf.Solver((N, N), tau=0.8, device="cpu")
    s.set_drag(0.01)
    monkeypatch.setattr(co, "adding", lambda *a, **k: None)
    s.add_geometry(SQUARE, offset=10.0, velocity=(0.001, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [f.check for f in lf.check(s)].count("combination") == 1


def test_averages_and_adaptive_refinement():
    s = lf.Solver((N, N), tau=0.8, device="cpu", refine=[])
    s.start_averaging("velocity", every=1)  # kept until the blocks are built: refused at the start of the run
    s.set_adaptive_refinement(vorticity=0.01, velocity=0.1, max_level=1, every=1)
    with pytest.raises(co.NotTogether, match="fixed boxes"):
        s.run(1)
