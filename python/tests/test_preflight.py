"""Preflight checks (lattiflow.check, docs/user-guide/preflight.md): each check
triggered and not triggered, on Solver, RefinedSolver and Simulation."""
import numpy as np
import pytest

import lattiflow
from lattiflow.preflight import Finding, Report


def channel(shape=(32, 16), **options):
    """Periodic in x, walls on y."""
    sim = lattiflow.Solver(shape, device="cpu", **options)
    wall = sim.add_boundary("wall")
    ids = np.zeros(sim.shape, dtype=np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    sim.geometry = ids
    return sim


def found(report, name):
    return [f for f in report if f.check == name]


def levels(report, name):
    return [f.level for f in found(report, name)]


def test_clean_setup_gives_only_the_memory_note(capsys):
    sim = channel(tau=0.6)
    report = lattiflow.check(sim)
    assert isinstance(report, Report) and all(isinstance(f, Finding) for f in report)
    assert [f.check for f in report] == ["memory"]
    assert capsys.readouterr().out == ""            # prints nothing by itself
    assert sim.time_step == 0                        # and runs nothing


def test_two_fluids_have_their_own_viscosities():
    sim = channel(tau=0.5001)
    assert found(lattiflow.check(sim), "tau")
    sim.add_phase_field(rho_light=1.0, rho_heavy=10.0, nu_light=0.1, nu_heavy=0.1, sigma=1e-3)
    assert not found(lattiflow.check(sim), "tau")


def test_show_and_print(capsys):
    sim = channel(tau=0.505)
    report = lattiflow.check(sim, show=True)
    out = capsys.readouterr().out
    assert out.rstrip("\n") == str(report)
    assert out.startswith("Preflight: 1 warning(s), 1 note(s)")
    assert "[tau]" in out and "fix:" in out


@pytest.mark.parametrize("tau, options, expected", [
    (0.505, {}, ["warning"]),                        # below 0.51, plain BGK
    (0.505, {"collision": "trt"}, ["note"]),         # below 0.51, another collision model
    (0.53, {}, ["note"]),                            # 0.51 .. 0.55, plain BGK
    (0.53, {"collision": "trt"}, []),
    (0.55, {}, []),
    (1.0, {}, []),
    (1.2, {}, ["note"]),                             # above 1
    (2.5, {}, ["warning"]),                          # above 2
])
def test_tau(tau, options, expected):
    report = lattiflow.check(channel(tau=tau, **options))
    assert levels(report, "tau") == expected
    for f in found(report, "tau"):
        assert f.value == pytest.approx(tau) and f.fix


@pytest.mark.parametrize("speed, expected", [
    (0.05, []),                                      # Mach 0.087
    (0.06, ["note"]),                                # Mach 0.104
    (0.17, ["note"]),                                # Mach 0.294
    (0.18, ["warning"]),                             # Mach 0.312
])
def test_mach_of_the_velocity_field(speed, expected):
    sim = channel()
    sim.set_uniform(1.0, (speed, 0.0))
    report = lattiflow.check(sim)
    assert levels(report, "mach") == expected
    for f in found(report, "mach"):
        assert f.value == pytest.approx(speed * 3 ** 0.5, rel=1e-6)


def test_mach_of_a_velocity_boundary():
    sim = lattiflow.Solver((32, 16), device="cpu")
    wall = sim.add_boundary("wall")
    inlet = sim.add_boundary("velocity", velocity=(0.2, 0.0))
    outlet = sim.add_boundary("pressure")
    ids = np.zeros(sim.shape, dtype=np.uint8)
    ids[0], ids[-1] = inlet, outlet
    ids[:, 0] = ids[:, -1] = wall
    sim.geometry = ids                               # the fluid is at rest
    f, = found(lattiflow.check(sim), "mach")
    assert f.level == "warning" and f.value == pytest.approx(0.2 * 3 ** 0.5, rel=1e-6)


def test_memory_and_cell_updates():
    sim = channel(precision="double")
    sim.add_scalar(0.1)
    report = lattiflow.check(sim)
    f, = found(report, "memory")
    single = lattiflow._core.single_precision_available()
    assert f.level == "note" and f.value == sim.memory_bytes and ("single" in f.fix) == single
    assert f"on the cpu ({lattiflow._core.num_threads()} threads)" in f.message
    assert f.value > 2 * 32 * 16 * 9 * 8             # more than the populations: the scalar
    assert found(report, "updates") == []            # only with steps
    f, = found(lattiflow.check(sim, steps=1000), "updates")
    assert f.level == "note" and f.value == 1000 * 32 * 16
    if single:
        f, = found(lattiflow.check(channel(precision="single")), "memory")
        assert f.fix == ""


def test_grid():
    assert found(lattiflow.check(channel((32, 10))), "grid") == []   # 8 fluid cells across y
    f, = found(lattiflow.check(channel((32, 9))), "grid")            # 7
    assert f.level == "note" and f.value == 7 and " y " in f.message
    # a thin periodic axis is not reported
    sim = lattiflow.Solver((4, 16), device="cpu")
    assert found(lattiflow.check(sim), "grid") == []


def test_simulation():
    def build(cells):
        return lattiflow.Simulation(size=(4e-3, 1e-3), length=1e-3, cells=cells, velocity=0.01,
                                    viscosity=1e-6, density=1000.0, periodic=(True, False),
                                    device="cpu")
    sim = build(16)                                  # tau = 0.74
    report = lattiflow.check(sim, steps=10)
    assert [f.check for f in report] == ["memory", "updates"]
    assert report[1].value == 10 * sim.solver.num_cells
    sim.set_velocity((0.02, 0.0))                    # twice the reference: lattice speed 0.1
    assert levels(lattiflow.check(sim), "mach") == ["note"]
    f, = found(lattiflow.check(build(6)), "grid")    # 6 fluid cells between the walls
    assert f.value == 6


def test_refined_solver():
    sim = lattiflow.RefinedSolver((32, 32), tau=0.8, device="cpu")
    assert lattiflow.check(sim, steps=5) == []       # before build(): tau only, and it is fine
    wall = sim.add_boundary("wall")
    sim.build(geometry=lambda x, y: np.where((y < 1) | (y > 31), wall, 0),
              refine=[((8, 8), (24, 24), 1)])        # every block goes to level 1
    report = lattiflow.check(sim, steps=5)
    assert [f.check for f in report] == ["tau", "memory", "updates"]
    tau, memory, updates = report
    assert tau.level == "note" and tau.value == pytest.approx(sim.tau(1)) and tau.value > 1
    assert memory.value == sim.memory_bytes
    assert updates.value == 5 * 2 * sim.num_cells    # level-1 cells: two updates per step
    sim.set_uniform(1.0, (0.2, 0.0))
    assert levels(lattiflow.check(sim), "mach") == ["warning"]

    low = lattiflow.RefinedSolver((32, 32), tau=0.505, device="cpu")
    assert levels(lattiflow.check(low), "tau") == ["warning"]


def scalar_levels(diffusivity, shape=(32, 16)):
    sim = channel(shape, tau=0.6)
    sim.add_scalar(diffusivity)
    report = lattiflow.check(sim)
    for f in found(report, "scalar"):
        assert f.value == pytest.approx(diffusivity) and f.fix and "scalar 0" in f.message
    return levels(report, "scalar")


@pytest.mark.parametrize("tau_s, expected", [
    (0.505, ["warning"]),                            # below 0.51
    (0.53, ["note"]),                                # 0.51 .. 0.55
    (0.56, []),
    (0.98, []),                                      # the most accurate value
    (1.19, []),
    (1.21, ["note"]),                                # above 1.2: error of a 32-cell wave above 1 %
    (1.74, ["note"]),
    (1.76, ["warning"]),                             # above 1.75: above 5 %
])
def test_scalar_diffusivity(tau_s, expected):
    # tau_s = 1/2 + D / c_s^2 with c_s^2 = 1/3 in 2D and 1/4 in 3D
    assert scalar_levels((tau_s - 0.5) / 3) == expected
    assert scalar_levels((tau_s - 0.5) / 4, shape=(16, 16, 8)) == expected


def test_scalar_diffusivity_messages_and_several_scalars():
    sim = channel(tau=0.6)
    sim.add_scalar(0.16)                             # fine
    sim.add_scalar(0.5)                              # too large
    sim.add_scalar(0.001)                            # too small
    report = lattiflow.check(sim)
    assert [f.check for f in report] == ["scalar", "scalar", "memory"]
    large, small = found(report, "scalar")
    assert large.level == "warning" and large.value == pytest.approx(0.5)
    assert "scalar 1" in large.message and "above 0.417" in large.message
    assert "tau_s = 2" in large.message and "5 %" in large.message
    assert "lower the lattice velocity" in large.fix and "fewer cells" in large.fix
    assert small.level == "warning" and small.value == pytest.approx(0.001)
    assert "scalar 2" in small.message and "below 0.00333" in small.message
    assert "more cells" in small.fix and "higher lattice velocity" in small.fix
    assert 'scheme="fv"' in small.fix and 'scheme="fv"' not in large.fix


def test_scalar_diffusivity_of_a_simulation():
    def build(lattice_velocity):
        sim = lattiflow.Simulation(size=(4e-3, 1e-3), length=1e-3, cells=16, velocity=0.01,
                                   viscosity=1e-6, density=1000.0, periodic=(True, False),
                                   lattice_velocity=lattice_velocity, device="cpu")
        sim.add_scalar(2.0e-6)                       # m^2/s
        return sim
    assert found(lattiflow.check(build(0.05)), "scalar") == []        # D = 0.16
    f, = found(lattiflow.check(build(0.09)), "scalar")                # D = 0.288
    assert f.level == "note" and f.value == pytest.approx(0.288)


def test_scalar_diffusivity_on_a_refined_grid():
    # tau_s - 1/2 doubles with each level: 0.92 on level 0 and 1.34 on level 1
    sim = lattiflow.RefinedSolver((32, 32), tau=0.6, device="cpu")
    sim.add_scalar(0.14)
    assert found(lattiflow.check(sim), "scalar") == []                # before build(): level 0
    wall = sim.add_boundary("wall")
    sim.build(geometry=lambda x, y: np.where((y < 1) | (y > 31), wall, 0),
              refine=[((8, 8), (24, 24), 1)])
    f, = found(lattiflow.check(sim), "scalar")
    assert f.level == "note" and f.value == pytest.approx(0.14)
    assert "tau_s = 1.34 on the finest level (1)" in f.message and "above 0.117" in f.message


@pytest.mark.parametrize("scheme", ["weno5", "fv"])
def test_finite_volume_scalar_has_no_relaxation_time(scheme):
    sim = channel((32, 16), tau=0.6)
    sim.add_scalar(1e-5, scheme=scheme)
    assert levels(lattiflow.check(sim), "scalar") == []
    sim.add_scalar(1e-5)                             # a lattice scalar beside it
    assert levels(lattiflow.check(sim), "scalar") == ["warning"]


@pytest.mark.parametrize("kind, tau, expected", [
    ("pressure", 0.512, ["warning"]), ("outlet", 0.512, ["warning"]), ("pressure", 0.55, []),
    ("pressure_extrapolated", 0.512, []), ("outflow", 0.512, [])])
def test_pressure_outlet_near_tau_half(kind, tau, expected):
    """Known issue 23."""
    def face(sim):
        inlet, outlet = sim.add_boundary("velocity", (0.05, 0)), sim.add_boundary(kind)
        ids = np.zeros(sim.shape, np.uint8)
        ids[0], ids[-1] = inlet, outlet
        return ids

    sim = lattiflow.Solver((32, 32), tau=tau, device="cpu")
    sim.geometry = face(sim)
    assert levels(lattiflow.check(sim), "outlet") == expected
    fine = lattiflow.RefinedSolver((32, 32), tau=tau, device="cpu")
    ids = face(fine)
    fine.build(geometry=lambda x, y: ids[x.astype(int), y.astype(int)])
    assert levels(lattiflow.check(fine), "outlet") == expected


def waves(sim, cells, a):
    """Two crossed shear waves of amplitude ``a`` in a periodic square of ``cells`` level-0 cells."""
    k = 2 * np.pi / cells
    u = lambda x, y: (a * np.cos(2 * k * y), a * np.cos(k * x))
    sim.set_fields(1.0, u if isinstance(sim, lattiflow.RefinedSolver) else np.array(u(*(np.indices(sim.shape) + 0.5))))
    return sim


def stirred(nu, a=None, **options):
    """The waves of amplitude ``a`` (default: Reynolds number 2), with a force that differs from cell to cell."""
    sim = lattiflow.Solver((32, 32), tau=3 * nu + 0.5, device="cpu", **options)
    sim.set_body_force_field(np.ones((2, 32, 32)))
    return waves(sim, 32, nu / 16 if a is None else a)


@pytest.mark.parametrize("nu, options, expected", [
    (1 / 2, dict(collision="trt"), ["note"]), (1 / 2, dict(), ["note"]), (1 / 2, dict(collision="hrr"), ["note"]),
    (1 / 2, dict(collision="trt", forcing="first_order"), []),
    (1 / 6.1, dict(collision="trt"), [])])           # tau below 1: the grid counts for more
def test_false_stress_of_the_force_term(nu, options, expected):
    report = lattiflow.check(stirred(nu, **options))
    assert levels(report, "force") == expected
    if expected:
        (f,) = found(report, "force")
        # 3 nu U k: U = sqrt(2) a, and k^2 = rms(lap u) / rms(u) = sqrt(17 / 2) K^2 for waves of 2 K and K
        a, k = nu / 16, (17 / 2)**0.25 * 2 * np.pi / 32
        assert f.value == pytest.approx(3 * nu * 2**0.5 * a * k, rel=0.03)
        assert "forcing='first_order'" in f.fix and "collision='trt'" in f.fix


@pytest.mark.parametrize("size, expected", [(0.8e-3, []), (1.2e-3, ["note"])])
def test_false_stress_below_the_limit_is_not_reported(size, expected):
    a = size / (3 / 2 * 2**0.5 * (17 / 2)**0.25 * 2 * np.pi / 32)
    assert levels(lattiflow.check(stirred(1 / 2, a, collision="trt")), "force") == expected


def test_false_stress_needs_a_force_that_differs_from_place_to_place():
    sim = waves(lattiflow.Solver((32, 32), tau=2.0, device="cpu", collision="trt"), 32, 0.03)
    assert levels(lattiflow.check(sim), "force") == []       # no force
    sim.body_force = (1e-4, 0.0)                             # the same everywhere
    assert levels(lattiflow.check(sim), "force") == []
    sim.set_body_force_field(np.ones((2, 32, 32)))
    assert levels(lattiflow.check(sim), "force") == ["note"]
    sim.set_body_force_field(None)
    assert levels(lattiflow.check(sim), "force") == []
    sim.gravity = (0.0, -1e-4)                               # buoyancy
    sim.add_scalar(0.1, expansion=1.0)
    assert levels(lattiflow.check(sim), "force") == ["note"]
    sim.set_uniform(1.0, (0.0, 0.0))                         # at rest
    assert levels(lattiflow.check(sim), "force") == []


def test_parallel_flow_has_no_false_stress():
    sim = channel((16, 34), tau=2.0, collision="trt")        # the gradient is across the flow
    sim.set_body_force_field(np.ones((2, 16, 34)))
    sim.set_fields(1.0, 0.1 * np.array([np.sin(np.pi * (np.indices(sim.shape)[1] - 0.5) / 32), np.zeros(sim.shape)]))
    assert levels(lattiflow.check(sim), "force") == []


def test_false_stress_is_the_same_on_a_refined_grid():
    values = []
    for boxes in ([], [((16, 16), (48, 48), 1)]):
        sim = lattiflow.RefinedSolver((64, 64), tau=2.0, device="cpu", collision="trt")
        sim.build(refine=boxes)
        sim.set_body_force_field(np.ones((2, 64, 64)))
        (f,) = found(lattiflow.check(waves(sim, 64, 0.03)), "force")
        values.append(f.value)
    assert values[1] == pytest.approx(values[0], rel=0.01)
