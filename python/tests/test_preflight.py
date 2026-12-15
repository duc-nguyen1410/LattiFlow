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
    assert f.level == "note" and f.value == sim.memory_bytes and "single" in f.fix
    assert f"on the cpu ({lattiflow._core.num_threads()} threads)" in f.message
    assert f.value > 2 * 32 * 16 * 9 * 8             # more than the populations: the scalar
    assert found(report, "updates") == []            # only with steps
    f, = found(lattiflow.check(sim, steps=1000), "updates")
    assert f.level == "note" and f.value == 1000 * 32 * 16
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
