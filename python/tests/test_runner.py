"""lattiflow.runner: schedules, the run loop, callbacks, output, checkpoints and pickup
(docs/user-guide/running.md). Small grids, at most a few hundred steps."""
import math
import os
import re
import warnings

import numpy as np
import pytest

import lattiflow
from lattiflow import runner
from lattiflow.runner import AtSteps, AtTimes, EverySteps, EveryTime, EveryWallTime, Runner

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])


def channel(device="cpu"):
    s = lattiflow.Solver((32, 18), tau=0.8, device=device, precision="double")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("wall")
    s.geometry = ids
    s.body_force = (1e-5, 0)
    return s


def pulsed_inlet(device="cpu"):
    # an inlet amplitude that depends on the time step and a convective outflow
    s = lattiflow.Solver((40, 18), tau=0.6, device=device, precision="double")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("wall")
    ids[0, 1:-1] = s.add_boundary("velocity", velocity=(0.04, 0),
                                  amplitude=lambda t: 1.0 + 0.3 * np.sin(0.2 * t))
    ids[-1, 1:-1] = s.add_boundary("outflow")
    s.geometry = ids
    s.set_uniform(1.0, (0.04, 0))
    return s


def refined(device="cpu"):
    s = lattiflow.RefinedSolver((64, 32), tau=0.7, device=device)
    wall = s.add_boundary("wall")
    s.build(geometry=lambda x, y: np.where(
                (y < 1) | (y > 31) | (np.hypot(x - 30.0, y - 15.0) < 3.0), wall, 0),
            refine=[((16, 8), (48, 24), 1)])
    s.body_force = (2e-5, 0)
    return s


def physical(device="cpu"):
    s = lattiflow.Simulation(size=(0.04, 0.02), length=0.02, cells=16, velocity=0.1,
                             viscosity=1e-4, density=1000.0, periodic=(True, False), device=device)
    s.set_body_force(acceleration=(0.5, 0.0))
    return s


def state(sim):
    s = getattr(sim, "solver", sim)
    if isinstance(s, lattiflow.RefinedSolver):
        return [f(level=L) for L in range(s.num_levels) for f in (s.density, s.velocity)]
    return [s.populations(), s.density(), s.velocity()]


def same(a, b):
    for x, y in zip(state(a), state(b), strict=True):
        np.testing.assert_array_equal(x, y)


def fired(schedule, stop_step, sim=None):
    """The steps at which a callback on `schedule` is called in a run to stop_step."""
    steps = []
    run = Runner(sim or channel(), stop_step=stop_step, progress=None)
    run.add_callback(lambda r: steps.append(r.step), schedule)
    run.run()
    assert run.step == stop_step and run.stop_reason == "stop_step"
    return steps


# ---- schedules -----------------------------------------------------------------------
def test_schedules_fire_at_the_expected_steps():
    assert fired(EverySteps(7), 50) == [7, 14, 21, 28, 35, 42, 49]
    assert fired(EverySteps(10), 50) == [10, 20, 30, 40, 50]          # also at the last step
    assert fired(AtSteps([30, 3, 4, 3, 99]), 50) == [3, 4, 30]
    assert fired(EveryTime(2.5), 21) == [3, 5, 8, 10, 13, 15, 18, 20]  # first step at or after
    assert fired(EveryTime(4), 21) == [4, 8, 12, 16, 20]
    assert fired(EveryTime(0.5), 4) == [1, 2, 3, 4]                    # at most once per step
    assert fired(AtTimes([3.2, 10, 10.5, 0.0]), 21) == [4, 10, 11]


def test_time_schedules_on_a_simulation_use_seconds():
    sim = physical()
    dt = sim.units.dt
    assert fired(EveryTime(2.5 * dt), 21, sim) == [3, 5, 8, 10, 13, 15, 18, 20]
    assert fired(AtTimes([3.2 * dt, 40 * dt]), 45, physical()) == [4, 40]
    steps, times = [], []
    run = Runner(physical(), stop_time=30.5 * dt, progress=None)
    run.add_callback(lambda r: (steps.append(r.step), times.append(r.time)), EveryTime(7 * dt))
    run.run()
    assert steps == [7, 14, 21, 28] and times == [s * dt for s in steps]
    assert run.step == 31 and run.stop_reason == "stop_time" and run.time == run.sim.time


@pytest.mark.parametrize("interval,dt,expected", [
    (0.1, 0.001, lambda k: 100 * k),                 # 0.1 / 0.001 is not exact in binary
    (0.3, 0.1, lambda k: 3 * k),
    (1.0 / 3.0, 1.0 / 30000.0, lambda k: 10000 * k),
    (2.5, 1.0, lambda k: math.ceil(2.5 * k)),
    (math.pi, 1.0, lambda k: math.ceil(math.pi * k)),
])
def test_time_schedule_does_not_drift(interval, dt, expected):
    schedule, step = EveryTime(interval), 0
    for k in range(1, 5001):
        step = schedule.next_step(step, dt)
        assert step == expected(k)
    # from any step in between, the same next step (what a pickup relies on)
    assert schedule.next_step(expected(4000) - 1, dt) == expected(4000)
    assert schedule.next_step(expected(4000), dt) == expected(4001)


def test_wall_time_schedule():
    # an interval shorter than one step: due after every piece, and every piece is one step
    assert fired(EveryWallTime(1e-9), 12) == list(range(1, 13))
    assert fired(EveryWallTime(3600), 12) == []


def test_schedule_arguments_and_reprs():
    assert repr(EverySteps(100)) == "EverySteps(100)"
    assert repr(EveryTime(0.25)) == "EveryTime(0.25)"
    assert repr(EveryWallTime(600)) == "EveryWallTime(600)"
    assert repr(AtSteps([30, 10])) == "AtSteps([10, 30])"
    assert repr(AtTimes([2, 0.5])) == "AtTimes([0.5, 2])"
    for bad in (lambda: EverySteps(0), lambda: EveryTime(0.0), lambda: EveryWallTime(-1)):
        with pytest.raises(ValueError):
            bad()


# ---- the loop ------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("make", [channel, pulsed_inlet, refined, physical])
def test_pieces_give_the_same_bits_as_one_run(make, device):
    a = make(device)
    getattr(a, "solver", a).run(150)
    b = make(device)
    run = Runner(b, stop_step=150, progress=None, check=EverySteps(40))
    run.add_callback(lambda r: None, EverySteps(7))
    run.add_callback(lambda r: None, EveryTime(4.5 * run.dt))
    run.add_callback(lambda r: None, AtSteps([1, 2, 149]))
    assert run.run() is run
    assert run.step == 150
    same(a, b)
    assert 0 < run.solver_seconds <= run.wall_seconds


def test_nothing_attached_is_one_call_of_run():
    sim = channel()
    calls = []
    plain = sim.run
    sim.run = lambda n: (calls.append(n), plain(n))[1]
    Runner(sim, stop_step=137, progress=None, check=None).run()
    assert calls == [137]
    Runner(sim, stop_step=1337, progress=None).run()      # the default check: every 1000 steps
    assert calls == [137, 863, 337]


def test_callbacks_in_order_and_stop_from_a_callback():
    calls = []
    run = Runner(channel(), stop_step=100, progress=None)
    run.add_callback(lambda r: calls.append(("a", r.step)), EverySteps(20))
    run.add_callback(lambda r: r.step == 40 and r.stop("converged"), EverySteps(10), name="stopper")
    run.add_callback(lambda r: calls.append(("b", r.step)), EverySteps(20))
    run.add_callback(lambda r: calls.append(("c", r.step)), AtSteps([20]))
    run.run()
    # stopped at step 40; what was due at that step after the stopper was still called
    assert calls == [("a", 20), ("b", 20), ("c", 20), ("a", 40), ("b", 40)]
    assert run.step == 40 and run.stop_reason == "converged"
    run.stop_step = 60                                   # a later run goes on from there
    run.run()
    assert run.step == 60 and calls[-2:] == [("a", 60), ("b", 60)]


def test_stop_criteria():
    with pytest.raises(ValueError, match="stop_step, stop_time or wall_time_limit"):
        Runner(channel()).run()
    run = Runner(channel(), stop_step=50, stop_time=30.2, progress=None).run()
    assert run.step == 31 and run.stop_reason == "stop_time"
    run = Runner(channel(), stop_step=20, stop_time=30.2, progress=None).run()
    assert run.step == 20 and run.stop_reason == "stop_step"
    with pytest.raises(TypeError, match="schedule"):
        run.add_callback(print, 100)


def test_wall_time_limit_stops_and_leaves_a_checkpoint(tmp_path):
    sim = channel()
    run = Runner(sim, stop_step=10**9, wall_time_limit=0.05, progress=None)
    run.add_checkpointer(tmp_path / "state", EverySteps(10**9))
    run.run()
    assert run.stop_reason == "wall_time_limit"
    assert 0 < run.step < 10**9 and 0.05 <= run.wall_seconds < 5
    files = run.checkpoints()
    assert files == [str(tmp_path / f"state_{run.step:08d}.chk")]
    again = channel()
    again.load_checkpoint(files[0])
    assert again.time_step == sim.time_step
    same(sim, again)
    # without any other stop criterion
    run = Runner(channel(), wall_time_limit=0.02, progress=None).run()
    assert run.stop_reason == "wall_time_limit" and run.step > 0


def unstable():
    # the populations overflow soon after the start, in single precision after some 60 steps,
    # in double precision after some 470: its largest number is much larger
    single = lattiflow._core.single_precision_available()
    s = lattiflow.Solver((32, 32), tau=0.5005, device="cpu", precision="single" if single else "double")
    x, y = np.indices(s.shape) * (2 * np.pi / 32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # the notice for a fast velocity
        s.set_fields(np.ones(s.shape), 0.4 * np.stack([np.sin(3 * y), np.sin(3 * x)]))
    return s


def test_blow_up_is_caught_and_names_the_step(tmp_path):
    # find the step at which the mass stops being finite, step by step
    ref, bad = unstable(), 0
    while math.isfinite(ref.mass()):
        ref.run(1)
        bad += 1
        assert bad < 1000, "this set-up was meant to blow up"
    first_check = -(-bad // 10) * 10
    run = Runner(unstable(), stop_step=1000, progress=None, check=EverySteps(10))
    run.add_checkpointer(tmp_path / "state", EverySteps(10))
    with pytest.raises(FloatingPointError, match=rf"blown up.* at step {first_check} "
                                                 rf"\(it was finite at step {first_check - 10}\)"):
        run.run()
    # no checkpoint of the state that blew up
    assert run.checkpoints() and all(f"{first_check:08d}" not in p for p in run.checkpoints())
    # without the scheduled check the run still ends in the error, at the last step
    with pytest.raises(FloatingPointError, match="at step 1000"):
        Runner(unstable(), stop_step=1000, progress=None, check=EverySteps(10**6)).run()
    assert Runner(unstable(), stop_step=1000, progress=None, check=None).run().step == 1000


def test_progress_lines(capsys):
    Runner(channel(), stop_step=30, progress=None).run()
    assert capsys.readouterr().out == ""
    Runner(channel(), stop_step=30, progress=1e-9).run()      # a line after every step
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 30
    for line in lines:      # the line of examples/progress.py
        assert re.fullmatch(r"step \d+/30 \( *\d+ %\)   *\d+ MLUPS  passed  *\d+ s  left  *\d+ s",
                            line)
    assert lines[-1].startswith("step 30/30 (100 %)")
    Runner(channel(), stop_step=30).run()                      # default: every 2 s, and at the end
    assert capsys.readouterr().out.startswith("step 30/30 (100 %)")


# ---- output --------------------------------------------------------------------------
def test_vtk_series_on_a_schedule(tmp_path):
    series = lattiflow.VtkSeries(tmp_path / "flow", fields=("density", "velocity"))
    run = Runner(channel(), stop_step=70, progress=None)
    run.add_output(series, EverySteps(20))
    run.run()
    assert len(series) == 3
    assert sorted(p.name for p in tmp_path.glob("*.vti")) == [
        "flow_000020.vti", "flow_000040.vti", "flow_000060.vti"]
    assert os.path.exists(series.pvd_path)
    series = lattiflow.VtkSeries(tmp_path / "si")
    run = Runner(physical(), stop_step=20, progress=None)   # a Simulation: its solver is written
    run.add_output(series, EverySteps(10))
    run.run()
    assert len(series) == 2


def test_npz_series_fields_slices_and_functions(tmp_path):
    ref = channel()
    line = runner.NpzSeries(tmp_path / "out" / "line", ["density", "velocity"], index=(5,))
    row = runner.NpzSeries(tmp_path / "row", "velocity", index=(slice(None), 9))
    probe = runner.NpzSeries(tmp_path / "probe", {
        "u": lambda sim: sim.velocity()[0, 5, 9], "mass": lambda sim: sim.mass(),
        "rho": "density"}, index=(5, 9))
    run = Runner(channel(), stop_step=35, progress=None)
    run.add_output(line, EverySteps(10))
    run.add_output(row, AtSteps([10]))
    run.add_output(probe, EverySteps(5))
    run.run()
    assert [os.path.basename(p) for p in line.paths] == [f"line_{s:08d}.npz" for s in (10, 20, 30)]
    assert len(line) == 3 and len(row) == 1 and len(probe) == 7
    for step, path in zip((10, 20, 30), line.paths):
        ref.run(10)
        with np.load(path) as f:
            assert f["step"] == step and f["time"] == step
            np.testing.assert_array_equal(f["density"], ref.density()[5])
            np.testing.assert_array_equal(f["velocity"], ref.velocity()[:, 5])
            if step == 10:
                with np.load(row.paths[0]) as g:
                    np.testing.assert_array_equal(g["velocity"], ref.velocity()[:, :, 9])
    data = runner.load_npz(tmp_path / "probe")           # a point probe as a time series
    np.testing.assert_array_equal(data["step"], np.arange(5, 40, 5))
    assert data["u"].shape == data["rho"].shape == data["mass"].shape == (7,)
    assert data["u"][-1] == run.sim.velocity()[0, 5, 9]
    assert data["rho"][-1] == run.sim.density()[5, 9]
    assert np.all(np.diff(data["u"]) > 0)                # the flow speeds up under the force
    assert repr(line) == (f"NpzSeries('{tmp_path / 'out' / 'line'}', "
                          "fields=['density', 'velocity'], index=(5,))")
    with pytest.raises(FileNotFoundError):
        runner.load_npz(tmp_path / "missing")


def test_npz_series_on_a_simulation_and_a_refined_solver(tmp_path):
    sim = physical()
    run = Runner(sim, stop_step=20, progress=None)
    run.add_output(runner.NpzSeries(tmp_path / "si", ["velocity", "pressure"], index=(3,)),
                   EveryTime(10 * sim.units.dt))
    run.run()
    data = runner.load_npz(tmp_path / "si")
    np.testing.assert_array_equal(data["step"], [10, 20])
    np.testing.assert_array_equal(data["time"], [10 * sim.units.dt, 20 * sim.units.dt])
    np.testing.assert_array_equal(data["velocity"][-1], sim.velocity()[:, 3])   # m/s
    assert data["pressure"].shape == (2, sim.shape[1])
    fine = refined()
    run = Runner(fine, stop_step=10, progress=None)
    run.add_output(runner.NpzSeries(tmp_path / "fine", ["density"], index=(slice(None), 30)),
                   EverySteps(10))
    run.run()
    data = runner.load_npz(tmp_path / "fine")
    np.testing.assert_array_equal(data["density"][0], fine.density()[:, 30])     # the finest grid
    # its coordinates, in level-0 cells: level-0 cell i is centred on i
    np.testing.assert_array_equal(data["x"], (np.arange(128) + 0.5) / 2 - 0.5)
    np.testing.assert_array_equal(data["y"], (np.arange(64) + 0.5) / 2 - 0.5)


def test_npz_series_takes_the_names_of_scalars(tmp_path):
    sim = physical()
    sim.add_scalar(0.01, name="T")
    sim.set_scalar(lambda x, y: x, "T")
    runner.NpzSeries(tmp_path / "s", ["T", "density"]).write(sim)
    np.testing.assert_array_equal(runner.load_npz(tmp_path / "s")["T"][0], sim.scalar("T"))
    with pytest.raises(AttributeError, match="salt"):
        runner.NpzSeries(tmp_path / "s", ["salt"]).write(sim)


# ---- checkpoints and pickup ------------------------------------------------------------
def names(run):
    return [os.path.basename(p) for p in run.checkpoints()]


def test_checkpoint_rotation(tmp_path):
    run = Runner(channel(), stop_step=55, progress=None)
    seen = []
    run.add_checkpointer(tmp_path / "chk" / "state", EverySteps(10))
    run.add_callback(lambda r: seen.append(names(r)), EverySteps(10))   # before the one of its step
    run.run()
    assert seen == [[], ["state_00000010.chk"], ["state_00000010.chk", "state_00000020.chk"],
                    ["state_00000020.chk", "state_00000030.chk"],
                    ["state_00000030.chk", "state_00000040.chk"]]
    assert names(run) == ["state_00000050.chk", "state_00000055.chk"]   # and one at the end
    assert sorted(os.listdir(tmp_path / "chk")) == names(run)           # no temporary file left
    one = Runner(channel(), stop_step=30, progress=None)
    one.add_checkpointer(tmp_path / "one", EverySteps(10), keep=1)
    one.run()
    assert names(one) == ["one_00000030.chk"]
    with pytest.raises(ValueError, match="keep"):
        one.add_checkpointer(tmp_path / "one", EverySteps(10), keep=0)


def test_write_checkpoint_without_a_checkpointer():
    run = Runner(channel(), stop_step=10, progress=None)
    with pytest.raises(ValueError, match="add_checkpointer"):
        run.write_checkpoint()


def test_job_that_dies_while_writing_leaves_the_earlier_files(tmp_path):
    sim = channel()
    run = Runner(sim, stop_step=100, progress=None)
    run.add_checkpointer(tmp_path / "state", EverySteps(10))
    save = sim.save_checkpoint

    def dies(path):                       # at step 40: half a file, then the job is gone
        save(path)
        if sim.time_step == 40:
            data = open(path, "rb").read()
            open(path, "wb").write(data[: len(data) // 2])
            raise KeyboardInterrupt
    sim.save_checkpoint = dies
    with pytest.raises(KeyboardInterrupt):
        run.run()
    assert names(run) == ["state_00000020.chk", "state_00000030.chk"]   # both complete
    assert (tmp_path / "state_00000040.chk.tmp").exists()
    again = channel()
    run = Runner(again, stop_step=50, progress=None)
    run.add_checkpointer(tmp_path / "state", EverySteps(10))
    steps = []
    run.add_callback(lambda r: steps.append(r.step), EverySteps(5))
    run.run(pickup=True)
    assert steps == [35, 40, 45, 50]                                    # went on from step 30
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state_00000040.chk",
                                                          "state_00000050.chk"]
    ref = channel()
    ref.run(50)
    same(ref, again)


def test_pickup_skips_an_incomplete_newest_file_and_refuses_a_wrong_one(tmp_path):
    run = Runner(channel(), stop_step=30, progress=None)
    run.add_checkpointer(tmp_path / "state", EverySteps(10))
    run.run()
    newest = tmp_path / "state_00000030.chk"
    newest.write_bytes(newest.read_bytes()[: newest.stat().st_size // 2])
    again = channel()
    run = Runner(again, stop_step=30, progress=None)
    run.add_checkpointer(tmp_path / "state", EverySteps(10))
    assert run._pickup() and again.time_step == 20
    other = lattiflow.Solver((30, 18), tau=0.8, device="cpu")          # another grid: an error
    run = Runner(other, stop_step=30, progress=None)
    run.add_checkpointer(tmp_path / "state", EverySteps(10))
    newest.unlink()
    with pytest.raises(RuntimeError, match="nx is 32 in the file but 30"):
        run.run(pickup=True)
    with pytest.raises(ValueError, match="add_checkpointer"):
        Runner(channel(), stop_step=30).run(pickup=True)


def attach(sim, folder, log):
    """A runner with every kind of step-based schedule; `log` gets (name, step)."""
    run = Runner(sim, stop_step=120, progress=None)
    run.add_callback(lambda r: log.append(("every", r.step)), EverySteps(25))
    run.add_callback(lambda r: log.append(("time", r.step)), EveryTime(17.5 * run.dt))
    run.add_callback(lambda r: log.append(("at", r.step)), AtSteps([3, 41, 77, 119]))
    index = (slice(None), 9) if not isinstance(sim, lattiflow.Simulation) else (slice(None), 5)
    run.add_output(runner.NpzSeries(folder / "line", ["density", "velocity"], index=index),
                   EverySteps(15))
    run.add_checkpointer(folder / "state", EverySteps(40))
    return run


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("make", [channel, pulsed_inlet, refined, physical])
def test_pickup_continues_bit_for_bit_with_the_same_output_steps(tmp_path, make, device):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    a, log_a = make(device), []
    attach(a, tmp_path / "a", log_a).run(pickup=True)       # no file: a fresh start
    assert getattr(a, "solver", a).time_step == 120

    class Killed(Exception):
        pass

    def kill(run):
        raise Killed

    b, log_b = make(device), []
    run = attach(b, tmp_path / "b", log_b)
    run.add_callback(kill, AtSteps([70]))                   # the job dies at step 70
    with pytest.raises(Killed):
        run.run(pickup=True)
    assert names(run) == ["state_00000040.chk"]
    before = [e for e in log_b if e[1] <= 40]

    c, log_c = make(device), []                             # the same script again
    run = attach(c, tmp_path / "b", log_c)
    run.run(pickup=True)
    assert run.step == 120 and min(s for _, s in log_c) > 40
    assert before + log_c == log_a                          # the same events at the same steps
    same(a, c)
    assert names(run) == ["state_00000080.chk", "state_00000120.chk"]
    da, dc = runner.load_npz(tmp_path / "a" / "line"), runner.load_npz(tmp_path / "b" / "line")
    np.testing.assert_array_equal(da["step"], np.arange(15, 121, 15))
    for key in da:
        np.testing.assert_array_equal(da[key], dc[key])

    run.stop_step = 130                                     # the finished run, taken further
    run.run(pickup=True)
    getattr(a, "solver", a).run(10)
    same(a, c)


# ---- repr ----------------------------------------------------------------------------
def test_runner_repr(tmp_path):
    sim = channel()
    run = Runner(sim, stop_step=500, wall_time_limit=3600)

    def record(run):
        pass

    run.add_callback(record, EverySteps(20))
    run.add_callback(lambda r: None, EveryTime(2.5), name="probe")
    run.add_output(runner.NpzSeries("line", ["density"]), AtSteps([10, 20]))
    run.add_checkpointer("state", EveryWallTime(600), keep=3)
    assert repr(run).splitlines() == [
        f"lattiflow.runner.Runner(stop_step=500, wall_time_limit=3600) at step 0 of {sim!r}",
        "  record: EverySteps(20)",
        "  probe: EveryTime(2.5)",
        "  NpzSeries('line', fields=['density']): AtSteps([10, 20])",
        "  checkpointer 'state', keep 3: EveryWallTime(600)",
        "  check: EverySteps(1000)",
        "  progress: EveryWallTime(2)",
    ]
    assert repr(Runner(sim, stop_time=2.5, progress=None, check=None)) == (
        f"lattiflow.runner.Runner(stop_time=2.5) at step 0 of {sim!r}")


def test_snapshot_files_hold_the_coordinates_and_plot_without_the_simulation(tmp_path):
    """A plot in the coordinates of the domain needs only the files."""
    sim = lattiflow.Simulation(x=(-0.01, 0.03), y=(-0.01, 0.01), length=0.02, cells=16,
                               velocity=0.1, viscosity=1e-4, density=1000.0,
                               periodic=(True, False), device="cpu")
    sim.set_body_force(acceleration=(0.5, 0.0))
    run = Runner(sim, stop_step=20, progress=None)
    run.add_output(runner.NpzSeries(tmp_path / "full", ["velocity"]), EverySteps(10))
    run.run()
    x, y = sim.coordinates()
    del sim, run
    data = runner.load_npz(tmp_path / "full")
    np.testing.assert_array_equal(data["x"], x)          # once, not one copy per snapshot
    np.testing.assert_array_equal(data["y"], y)
    assert data["velocity"].shape == (2, 2, len(x), len(y))
    pytest.importorskip("matplotlib").use("Agg")
    from lattiflow import viz
    for plot in (viz.plot_speed, viz.plot_vorticity, viz.plot_streamlines):
        fig, ax = plot(data["velocity"][-1], x=data["x"], y=data["y"])
        assert np.allclose(ax.get_xlim(), (-0.01, 0.03)) and np.allclose(ax.get_ylim(), (-0.01, 0.01))
    fig, ax = viz.plot_scalar(data["velocity"][-1, 0], x=data["x"], y=data["y"])
    assert np.allclose(ax.get_xlim(), (-0.01, 0.03))
    with pytest.raises(ValueError):
        viz.plot_speed(data["velocity"][-1], x=data["x"])
    # a Solver: the coordinates are the cell numbers
    s = channel()
    out = runner.NpzSeries(tmp_path / "cells", ["density"])
    out.write(s)
    np.testing.assert_array_equal(runner.load_npz(tmp_path / "cells")["x"], np.arange(s.shape[0]))
