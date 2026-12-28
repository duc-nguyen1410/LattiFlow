"""combinations.py: every pair of features is tried on both grids, against the table and against the solver."""
import warnings

import numpy as np
import pytest

import lattiflow as lf
from lattiflow import combinations as co

N = 64
SQUARE = np.array([(0.0, 0.0), (6.0, 0.0), (6.0, 6.0), (0.0, 6.0)])
CONFIG = {"hrr": dict(collision="hrr"), "mrt": dict(collision="mrt"), "les": dict(smagorinsky=0.17),
          "first_order": dict(forcing="first_order")}


def boundary(kind, **kw):
    def use(s):
        s.add_boundary(kind, **kw)
    return use


SWITCH = {
    "scalars": lambda s: s.add_scalar(0.05),
    "fv": lambda s: s.add_scalar(0.05, scheme="weno5"),
    "reaction": lambda s: s.set_reaction(s.add_scalar(0.05), lambda c0: -0.01 * c0),
    "source": lambda s: s.set_scalar_source(s.add_scalar(0.05), rate=1e-4),
    "two_fluids": lambda s: s.add_phase_field(1.0, 10.0, 0.1, 0.1, 1e-3),
    "viscosity": lambda s: s.set_viscosity(lambda x: 0.1 + 0.0 * x),
    "force_field": lambda s: s.set_body_force_field(np.full((2, N, N), 1e-7)),
    "sponge": lambda s: s.set_sponge(np.full((N, N), 0.01)),
    "drag": lambda s: s.set_drag(0.01),
    "drag_per_axis": lambda s: s.set_drag((0.01, 0.0)),
    "rotation": lambda s: s.set_rotation(0.01),
    "brinkman": lambda s: s.set_brinkman(np.full((N, N), 0.01)),
    "immersed": lambda s: s.add_geometry(SQUARE, offset=(10, 10), velocity=(0.001, 0.0)),
    "interpolated": lambda s: s.add_geometry(SQUARE, offset=(10, 32)),
    "porous": lambda s: s.add_geometry(SQUARE, offset=(32, 10), porosity=0.5, permeability=1.0),
    "moving_porous": lambda s: s.add_geometry(SQUARE, offset=(32, 32), porosity=0.5, permeability=1.0, velocity=(0.001, 0.0)),
    "pressure": boundary("pressure"),
    "pressure_extrapolated": boundary("pressure_extrapolated"),
    "outflow": boundary("outflow"),
    "zero_gradient": boundary("zero_gradient"),
    "slip": boundary("free_slip"),
    "profile": boundary("velocity", velocity=lambda x, y: (0.001 + 0.0 * x, 0.0 * x)),
    "averages": lambda s: s.start_averaging("velocity", every=1),
}
FACES = {"pressure", "pressure_extrapolated", "outflow", "zero_gradient", "slip", "profile"}
NAMES = [*CONFIG, *SWITCH]
ELSEWHERE = {"corrected", "planes", "timed", "force_formula", "buoyancy_field", "sponge_scalar", "ecs", "adaptive"}


def build(grid, keys):
    """A solver with the features ``keys``, switched on in this order."""
    config = {k: v for key in keys for k, v in CONFIG.get(key, {}).items()}
    if grid == "refined":
        config["refine"] = [((0, 0), (48, 48), 1)]
    s = lf.Solver((N, N), tau=0.8, device="cpu", precision="double", **config)
    if FACES & set(keys):  # the ids 1 and 2: the faces of x
        ids = np.zeros((N, N), dtype=np.uint8)
        for n, key in enumerate([k for k in keys if k in FACES], 1):
            SWITCH[key](s)
            ids[0 if n == 1 else -1] = n
        s.geometry = ids
    for key in keys:
        if key in SWITCH and key not in FACES:
            SWITCH[key](s)
    return s


def run(s):
    if s.has_phase_field:
        s.set_phase(np.full((N, N), 1.0) if not hasattr(s, "_follow") else (lambda x, y: 1.0 + 0.0 * x))
    else:
        s.set_uniform(1.0, (0.001, 0.0))
    s.run(2)
    assert np.isfinite(s.velocity()).all()


def row(grid, a, b):
    """The rows of the table that hold for the pair; a feature brings those that it implies."""
    implied = {"fv": {"scalars"}, "reaction": {"scalars"}, "source": {"scalars"}, "drag_per_axis": {"drag"}}
    one, two = {a} | implied.get(a, set()), {b} | implied.get(b, set())
    return [r for r in co.NOT_TOGETHER if r[2] in ("", grid, "2D")
            and ((r[0] in one and r[1] in two) or (r[1] in one and r[0] in two))]


def test_the_table_is_complete():
    keys = {k for r in co.NOT_TOGETHER for k in r[:2]}
    assert keys <= set(co.FEATURES) and set(co.FEATURES) == set(NAMES) | ELSEWHERE
    assert len({frozenset(r[:2]) for r in co.NOT_TOGETHER}) == len(co.NOT_TOGETHER)
    assert co.table().count("\n") == len(co.NOT_TOGETHER) + 1


@pytest.mark.parametrize("grid", ["regular", "refined"])
@pytest.mark.parametrize("key", NAMES)
def test_every_pair(grid, key, monkeypatch):
    """A "no" is an error at the call, in both orders, and the solver refuses it too; a "yes" runs.
    (The constructor refuses a pair of its own arguments with a ValueError.)"""
    wrong = []
    for other in NAMES[NAMES.index(key) + 1:]:
        if CONFIG.get(key, {}).keys() & CONFIG.get(other, {}).keys() or {key, other} == {"drag", "drag_per_axis"}:
            continue
        no = row(grid, key, other)
        for keys in ([key, other], [other, key]):
            try:
                s = build(grid, keys)
                found = None
                run(s)
            except Exception as e:  # noqa: BLE001
                found = e
            if no and not isinstance(found, (co.NotTogether, ValueError)):
                wrong.append(f"{keys}: in the table, but {found!r:.150}")
            if not no and found is not None:
                wrong.append(f"{keys}: not in the table, but {found!r:.150}")
        if no:  # without the check of the table: the compiled solver
            with monkeypatch.context() as m:
                m.setattr(co, "adding", lambda *a, **k: None)
                try:
                    run(build(grid, [key, other]))
                    if not {key, other} <= co.LAYER:  # Python gives these to the solver as one
                        wrong.append(f"{key}, {other}: in the table, but it runs")
                except Exception:  # noqa: BLE001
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
