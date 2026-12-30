"""Checkpoint and restart: save_checkpoint() / load_checkpoint().

Every case: run n steps, save, run m more steps (the reference). A new solver,
set up the same way, loads the file and runs the m steps. Right after the load
and after the m steps, populations and reported fields equal those of the run
that was not interrupted: max |difference| exactly 0. (tests/test_checkpoint.cpp
has the 2D and D3Q19 cases and more in C++; D3Q27 and the refined solver in
3D are tested here only.)
"""
import numpy as np
import pytest

import lattiflow

DEVICES = ["cpu"] + (["gpu"] if lattiflow.gpu_available() else [])


def flow_state(s):
    out = [s.populations(), s.density(), s.velocity()]
    for i in range(s.num_scalars):
        out += [s.populations(i), s.scalar(i)]
    return out


def restart(make, tmp_path, n, m, state=flow_state, tol=0.0):
    """Largest difference between the restarted and the uninterrupted run."""
    path = tmp_path / "state.chk"
    a = make()
    if n:                                        # run(0) already works out the shear rate of the state
        a.run(n)
    a.save_checkpoint(path)
    saved = state(a)
    b = make()
    b.load_checkpoint(path)
    assert b.time_step == n
    for x, y in zip(saved, state(b), strict=True):
        np.testing.assert_array_equal(x, y)      # the loaded state is the saved one
    b.save_checkpoint(tmp_path / "again.chk")    # and saves the same bytes
    assert path.read_bytes() == (tmp_path / "again.chk").read_bytes()
    a.run(m)
    b.run(m)
    assert a.time_step == b.time_step == n + m
    ref = state(a)
    assert any(np.shape(x) != np.shape(y) or np.any(np.asarray(x) != np.asarray(y))
               for x, y in zip(saved, ref))      # the m steps changed the state
    diff = np.max([np.abs(np.asarray(x, float) - np.asarray(y, float)).max(initial=0.0)
                   for x, y in zip(ref, state(b), strict=True)])
    assert diff <= tol
    return a, b


def walls(s, **kw):
    wall = s.add_boundary("wall", **kw)
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = wall
    return ids


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("lattice,shape", [("D2Q9", (24, 14)), ("D3Q19", (12, 10, 8))])
def test_body_force(tmp_path, device, lattice, shape):
    def make():
        s = lattiflow.Solver(shape, lattice=lattice, tau=0.8, device=device, precision="double")
        s.geometry = walls(s)
        s.body_force = (1e-5, 0, 2e-6)[: len(shape)]
        return s

    restart(make, tmp_path, 40, 30)


def wavy(shape):
    """An uneven number per cell between 0 and 1."""
    x, y = np.indices(shape)
    return 0.5 + 0.5 * np.sin(2 * np.pi * x / shape[0]) * np.cos(0.4 * y)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [0, 20])
@pytest.mark.parametrize("options, use", [
    ({}, lambda s: s.add_geometry(lattiflow.circle((12.3, 7.2), 3.0), porosity=0.5, permeability=1.0,
                                  forchheimer=0.3)),
    ({"smagorinsky": 0.17}, lambda s: None),
    ({}, lambda s: s.set_brinkman(0.05 * wavy(s.shape))),
    ({}, lambda s: s.set_body_force_field(1e-5 * np.stack([wavy(s.shape), -wavy(s.shape)]))),
    ({"collision": "mrt"}, lambda s: None),
    ({}, lambda s: s.set_viscosity(lambda shear_rate: 0.02 + 0.1 / (1 + 2000 * shear_rate)))],
    ids=["porous", "smagorinsky", "brinkman", "force_field", "mrt", "viscosity"])
def test_one_model(tmp_path, device, n, options, use):
    # n = 0: the state as set_fields() gives it
    def make():
        s = lattiflow.Solver((24, 14), tau=0.6, device=device, precision="double", **options)
        s.geometry = walls(s)
        use(s)
        s.body_force = (1e-5, 0)
        s.set_fields(1.0 + 1e-3 * wavy(s.shape), 0.03 * np.stack([wavy(s.shape), 0.5 - wavy(s.shape)]))
        return s

    restart(make, tmp_path, n, 10)


@pytest.mark.parametrize("device", DEVICES)
def test_inlet_in_time_and_convective_outflow(tmp_path, device):
    # the outflow keeps its ghost populations from step to step; the inlet
    # amplitude is a function of the time step, which the file brings back
    def make():
        s = lattiflow.Solver((48, 18), tau=0.6, device=device, precision="double")
        ids = walls(s)
        inlet = s.add_boundary("velocity", velocity=(0.04, 0),
                               amplitude=lambda t: 1.0 + 0.3 * np.sin(0.2 * t))
        ids[0, 1:-1], ids[-1, 1:-1] = inlet, s.add_boundary("outflow")
        s.geometry = ids
        s.set_uniform(1.0, (0.04, 0))
        return s

    restart(make, tmp_path, 70, 50)


@pytest.mark.parametrize("device", DEVICES)
def test_scalar_with_buoyancy(tmp_path, device):
    def make():
        s = lattiflow.Solver((24, 13), tau=0.6, device=device, precision="double")
        hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
        ids = np.zeros(s.shape, np.uint8)
        ids[:, 0], ids[:, -1] = hot, cold
        s.geometry = ids
        s.add_scalar(0.05, expansion=1.0, reference=0.5)
        x, y = np.indices(s.shape)
        s.set_scalar(1.0 - y / 12 + 0.05 * np.sin(2 * np.pi * x / 24))
        s.gravity = (0.0, -1e-3)
        return s

    restart(make, tmp_path, 50, 50)


@pytest.mark.parametrize("scheme", ["lattice", "weno5"])
@pytest.mark.parametrize("device", DEVICES)
def test_phase_field(tmp_path, device, scheme):
    def make():
        s = lattiflow.Solver((32, 28), tau=0.8, device=device, precision="double")
        s.add_phase_field(1.0, 10.0, 0.1, 0.1, 5e-3, 4.0, 0.02, scheme)
        x, y = np.indices(s.shape)
        s.set_phase(0.5 - 0.5 * np.tanh(2 * (np.hypot((x - 15.5) / 1.4, y - 13.5) - 6.0) / 4.0))
        return s

    restart(make, tmp_path, 30, 30, state=lambda s: flow_state(s) + [s.phase(), s.pressure()])


def test_running_averages(tmp_path):
    # saved between two samples; the solver that loads does not start the
    # averaging itself: the file brings the settings and the sums
    started = []

    def make():
        s = lattiflow.Solver((24, 14), tau=0.8, device="cpu", precision="double")
        s.geometry = walls(s)
        s.body_force = (1e-5, 0)
        if not started:
            s.start_averaging(["velocity", "density"], every=3)
            started.append(s)
        return s

    def state(s):
        out = flow_state(s) + [np.array(s.averaging_samples)]
        if s.averaging_samples:
            out += [s.time_average("velocity"), s.time_average("density"),
                    s.time_covariance("velocity", "density")]
        return out

    a, b = restart(make, tmp_path, 20, 25, state=state)
    assert a.averaging_samples == b.averaging_samples == 15


def test_spring_mounted_cylinder(tmp_path):
    # The markers add their forces to the grid in parallel, so the last bits of
    # an IBM run can change from run to run with several threads: compare to
    # round-off here (tests/test_checkpoint.cpp checks 0 with one thread).
    ids = []

    def make():
        s = lattiflow.Solver((56, 48), tau=0.6, device="cpu", precision="double")
        ids[:] = [s.add_geometry(lattiflow.circle((18.3, 24.6), 5.0), velocity=(0, 0.004),
                                 spring=dict(mass_ratio=3.0, reduced_velocity=5.0, U=0.03, D=10,
                                             dof="y"))]
        s.body_force = (2e-5, 0)
        return s

    def state(s):
        h = s.body_history(ids[0])
        return flow_state(s) + [s.body_position(ids[0]), s.body_velocity(ids[0]),
                                *s.boundary_force(ids[0]), h["displacement"], h["velocity"],
                                h["force"]]

    a, b = restart(make, tmp_path, 40, 40, state=state, tol=1e-10)
    assert len(b.body_history(ids[0])["force"]) == 80   # the history goes on from the file


def refined_channel(device="cpu", shape=(64, 32)):
    s = lattiflow.RefinedSolver(shape, tau=0.7, device=device)
    hot, cold, obstacle = (s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0),
                           s.add_boundary("wall"))
    s.add_scalar(0.05, expansion=1.0, reference=0.5)
    s.build(geometry=lambda x, y: np.where(y < 1, hot, np.where(
                y > 31, cold, np.where(np.hypot(x - 30.0, y - 15.0) < 3.0, obstacle, 0))),
            refine=[((16, 8), (48, 24), 1)])
    s.set_scalar(0.5)
    s.body_force = (2e-5, 0)
    s.gravity = (0.0, -1e-3)
    return s


@pytest.mark.parametrize("device", DEVICES)
def test_refined_two_levels(tmp_path, device):
    def state(s):
        assert s.num_levels == 2
        return [f(level=L) for L in (0, 1) for f in (s.density, s.velocity, s.scalar)]

    restart(lambda: refined_channel(device), tmp_path, 20, 20, state=state)


def test_d3q27_scalar_and_body_force(tmp_path):
    def make():
        s = lattiflow.Solver((12, 10, 8), lattice="D3Q27", tau=0.8, device="cpu",
                             precision="double")
        s.geometry = walls(s)
        s.add_scalar(0.05)
        x, y, z = np.indices(s.shape)
        s.set_scalar(1.0 - y / 9 + 0.05 * np.sin(2 * np.pi * x / 12) * np.cos(2 * np.pi * z / 8))
        s.body_force = (1e-5, 0, 2e-6)
        return s

    a, b = restart(make, tmp_path, 40, 30)
    assert a.lattice == b.lattice == "D3Q27" and a.populations().shape[-1] == 27


def refined_channel_3d(lattice, scalar):
    # 2 x 2 x 1 blocks of 16 cells; the box refines the two blocks with x < 16,
    # so the flow (periodic in x and z, walls in y) crosses the coarse-fine
    # interfaces at x = 16 and x = 0, and the wake of a sphere in the coarse
    # half passes through them
    s = lattiflow.RefinedSolver((32, 32, 16), lattice=lattice, tau=0.7, device="cpu",
                                precision="double")
    if scalar:
        hot, cold = s.add_boundary("wall", scalar=1.0), s.add_boundary("wall", scalar=0.0)
        s.add_scalar(0.05)
    else:
        hot, cold = s.add_boundary("wall"), s.add_boundary("wall")
    obstacle = s.add_boundary("wall")
    s.build(geometry=lambda x, y, z: np.where(y < 1, hot, np.where(y > 31, cold, np.where(
                (x - 23.0) ** 2 + (y - 15.0) ** 2 + (z - 7.0) ** 2 < 9.0, obstacle, 0))),
            refine=[((2, 2, 2), (14, 30, 14), 1)])
    if scalar:
        s.set_scalar(lambda x, y, z: 1.0 - y / 32 + 0.05 * np.sin(2 * np.pi * x / 32)
                     * np.cos(2 * np.pi * z / 16))
    s.body_force = (2e-5, 0, 5e-6)
    return s


@pytest.mark.parametrize("lattice,scalar", [("D3Q19", False), ("D3Q27", False), ("D3Q19", True)])
def test_refined_3d_two_levels(tmp_path, lattice, scalar):
    q = int(lattice[3:])

    def state(s):
        # populations of the cells each block owns (the halo cells are rebuilt
        # from the other level every step), then the reported fields
        out = []
        for L in (0, 1):
            for field in (-1, *range(s.num_scalars)):
                f = np.from_dlpack(s.device_array("populations", L, field))
                out.append(f[:, 1:-1, 1:-1, 1:-1].copy())
            out += [s.density(level=L), s.velocity(level=L)]
            out += [s.scalar(i, level=L) for i in range(s.num_scalars)]
        return out

    a, b = restart(lambda: refined_channel_3d(lattice, scalar), tmp_path, 20, 20, state=state)
    assert a.lattice == b.lattice == lattice and b.num_scalars == int(scalar)
    assert b.num_levels == 2
    assert sum(level == 1 for level, _, _ in b.blocks) == 16     # 2 blocks, 8 fine ones each
    fine = b.level_map(1)                                        # on the 64 x 64 x 32 grid
    assert fine.shape == (64, 64, 32)
    assert (fine[:32] == 1).all() and (fine[32:] == 0).all()     # interfaces at x = 16 and x = 0
    assert np.from_dlpack(b.device_array("populations", 1)).shape == (16, 18, 18, 18, q)
    assert np.abs(b.velocity(level=1)[0][:32]).max() > 1e-5      # the fine half is not at rest


@pytest.mark.skipif(not lattiflow.gpu_available(), reason="needs a GPU")
@pytest.mark.parametrize("source,target", [("gpu", "cpu"), ("cpu", "gpu")])
def test_file_moves_between_cpu_and_gpu(tmp_path, source, target):
    # A file written on one device loads on the other: the same populations,
    # and saved again the same bytes. (The steps after it differ in the last
    # bits between the devices, so only the loaded state is compared.)
    def channel(device):
        s = lattiflow.Solver((12, 10, 8), lattice="D3Q19", tau=0.8, device=device,
                             precision="double")
        s.geometry = walls(s)
        s.add_scalar(0.05)
        s.body_force = (1e-5, 0, 2e-6)
        return s

    for make in (channel, refined_channel):
        a = make(source)
        a.run(20)
        a.save_checkpoint(tmp_path / "state.chk")
        b = make(target)
        b.load_checkpoint(tmp_path / "state.chk")
        if make is channel:
            np.testing.assert_array_equal(a.populations(), b.populations())
            np.testing.assert_array_equal(a.populations(0), b.populations(0))
        else:                                   # fields: each device sums in its own order
            for L in (0, 1):
                for f, g in ((a.density, b.density), (a.velocity, b.velocity), (a.scalar, b.scalar)):
                    np.testing.assert_allclose(f(level=L), g(level=L), rtol=0, atol=1e-12)
        b.save_checkpoint(tmp_path / "again.chk")
        assert (tmp_path / "state.chk").read_bytes() == (tmp_path / "again.chk").read_bytes()
        b.run(5)
        assert b.time_step == 25 and np.isfinite(b.density()).all()


def test_file_that_does_not_fit(tmp_path):
    def make(shape=(12, 10, 8), lattice="D3Q19", precision="double"):
        return lattiflow.Solver(shape, lattice=lattice, tau=0.8, device="cpu", precision=precision)

    path = tmp_path / "state.chk"
    s = make()
    s.body_force = (1e-5, 0, 0)
    s.run(5)
    s.save_checkpoint(path)
    with pytest.raises(RuntimeError, match="nx is 12 in the file but 14"):
        make(shape=(14, 10, 8)).load_checkpoint(path)
    with pytest.raises(RuntimeError, match="lattice is D3Q19 in the file but D3Q27"):
        make(lattice="D3Q27").load_checkpoint(path)
    if lattiflow._core.single_precision_available():
        with pytest.raises(RuntimeError, match="precision is double in the file but single"):
            make(precision="single").load_checkpoint(path)
    with pytest.raises(RuntimeError, match="solver is regular in the file but refined"):
        refined_channel().load_checkpoint(path)
    with pytest.raises(RuntimeError, match="cannot open"):
        make().load_checkpoint(tmp_path / "missing.chk")
    (tmp_path / "half.chk").write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    with pytest.raises(RuntimeError, match="incomplete"):
        make().load_checkpoint(tmp_path / "half.chk")
    data = bytearray(path.read_bytes())
    data[20] = 2                                # the format version (bytes 20 to 23)
    (tmp_path / "version.chk").write_bytes(data)
    with pytest.raises(RuntimeError, match="format version is 2 in the file but 1"):
        make().load_checkpoint(tmp_path / "version.chk")
    (tmp_path / "text.chk").write_text("not a checkpoint " * 8)
    other = make()
    with pytest.raises(RuntimeError, match="not a LattiFlow checkpoint"):
        other.load_checkpoint(tmp_path / "text.chk")
    assert other.time_step == 0                 # a refused file changes nothing
    other.load_checkpoint(path)                 # and the right one still loads
    assert other.time_step == 5
    np.testing.assert_array_equal(other.populations(), s.populations())
