"""HDF5 output with an XDMF file (lattiflow.runner.H5Series, load_h5)."""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import lattiflow
from lattiflow import runner
from lattiflow.runner import AtSteps, EverySteps, Runner

h5py = pytest.importorskip("h5py")


def solver_2d():
    s = lattiflow.Solver((14, 9), tau=0.8, device="cpu", precision="double")
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("wall")
    s.geometry = ids
    s.body_force = (1e-5, 2e-6)
    return s


def solver_3d():
    s = lattiflow.Solver((8, 6, 4), tau=0.8, device="cpu", precision="double")   # nx, ny, nz differ
    ids = np.zeros(s.shape, np.uint8)
    ids[:, 0] = ids[:, -1] = s.add_boundary("wall")
    s.geometry = ids
    s.body_force = (1e-5, 2e-6, 3e-6)
    return s


def simulation_2d():
    s = lattiflow.Simulation(size=(0.04, 0.02), length=0.02, cells=8, velocity=0.1,
                             viscosity=1e-4, density=1000.0, periodic=(True, False), device="cpu")
    s.set_body_force(acceleration=(0.5, 0.0))
    return s


def simulation_3d():
    s = lattiflow.Simulation(x=(0.1, 0.14), y=(-0.01, 0.01), z=(0.0, 0.015), length=0.02, cells=8,
                             velocity=0.1, viscosity=1e-4, density=1000.0,
                             periodic=(True, False, True), device="cpu")
    s.set_body_force(acceleration=(0.5, 0.0, 0.2))
    return s


MAKERS = [solver_2d, solver_3d, simulation_2d, simulation_3d]


def run_with(sim, writers, stop_step=20, every=10):
    run = Runner(sim, stop_step=stop_step, progress=None)
    for writer in writers:
        run.add_output(writer, EverySteps(every))
    return run.run()


@pytest.mark.parametrize("make", MAKERS)
def test_written_fields_are_the_getters_bit_for_bit(tmp_path, make):
    sim, ref = make(), make()
    dim, shape = len(sim.shape), sim.shape
    zyx = (1,) * (3 - dim) + shape[::-1]                     # a 2D grid is stored as one layer
    series = runner.H5Series(tmp_path / "out" / "flow")      # the folder is made
    run = run_with(sim, [series])
    assert series.path == str(tmp_path / "out" / "flow.h5") and len(series) == 2
    assert sorted(os.listdir(tmp_path / "out")) == ["flow.h5", "flow.xdmf"]
    physical = isinstance(sim, lattiflow.Simulation)
    with h5py.File(series.path, "r") as f:
        assert sorted(f) == sorted(["step_00000010", "step_00000020"] + list("xyz"[:dim]))
        for step in (10, 20):
            ref.run(steps=10) if physical else ref.run(10)
            group = f[f"step_{step:08d}"]
            assert group.attrs["step"] == step
            assert group.attrs["time"] == step * run.dt
            assert sorted(group) == ["density", "velocity"]
            rho, u = group["density"], group["velocity"]
            assert rho.shape == zyx and u.shape == zyx + (3,)
            assert rho.dtype == u.dtype == np.float64
            assert rho.attrs["kind"] == "scalar" and u.attrs["kind"] == "vector"
            # dataset[k, j, i] is the cell (i, j, k); the components are the last axis
            np.testing.assert_array_equal(rho[()].reshape(shape[::-1]), ref.density().T)
            np.testing.assert_array_equal(u[()].reshape(shape[::-1] + (3,))[..., :dim],
                                          ref.velocity().T)
            if dim == 2:
                assert not u[()][..., 2].any()               # the third component
            assert np.abs(u[()]).max() > 0
        coordinates = sim.coordinates() if physical else [np.arange(n, dtype=float) for n in shape]
        for name, c in zip("xyz", coordinates):
            np.testing.assert_array_equal(f[name][()], c)
        if physical:                                         # SI values: m/s, kg/m3
            assert 990 < f["step_00000020/density"][()].mean() < 1010
            last = f["step_00000020/velocity"][()].reshape(shape[::-1] + (3,))
            np.testing.assert_array_equal(last[..., :dim], sim.velocity().T)


@pytest.mark.parametrize("make", MAKERS)
def test_attributes(tmp_path, make):
    sim = make()
    run_with(sim, [runner.H5Series(tmp_path / "flow.h5")], stop_step=10)   # ".h5" may be given
    physical = isinstance(sim, lattiflow.Simulation)
    solver = sim.solver if physical else sim
    dim = len(sim.shape)
    with h5py.File(tmp_path / "flow.h5", "r") as f:
        a = dict(f.attrs)
    assert sorted(a) == ["axis_order", "dt", "lattice", "lattiflow_version", "origin", "precision",
                         "shape", "spacing", "units"]
    assert a["lattiflow_version"] == lattiflow.__version__
    assert a["lattice"] == solver.lattice == ("D2Q9" if dim == 2 else "D3Q19")
    assert a["precision"] == "double" and a["axis_order"] == "zyx"
    assert tuple(a["shape"]) == sim.shape
    if physical:
        assert a["units"] == "SI" and a["dt"] == sim.units.dt
        np.testing.assert_array_equal(a["spacing"], [sim.units.dx] * dim)
        np.testing.assert_array_equal(a["origin"], [c[0] for c in sim.coordinates()])
        np.testing.assert_allclose(a["origin"], np.array(sim.lower) + 0.5 * sim.units.dx,
                                   rtol=0, atol=1e-15)
    else:
        assert a["units"] == "lattice" and a["dt"] == 1.0
        np.testing.assert_array_equal(a["spacing"], [1.0] * dim)
        np.testing.assert_array_equal(a["origin"], [0.0] * dim)


@pytest.mark.parametrize("make", MAKERS)
def test_load_h5_gives_what_load_npz_gives(tmp_path, make):
    fields = {"density": "density", "velocity": "velocity",
              "mass": lambda sim: getattr(sim, "solver", sim).mass(),
              "column": lambda sim: sim.density()[2]}
    run_with(make(), [runner.NpzSeries(tmp_path / "npz", fields),
                      runner.H5Series(tmp_path / "h5", fields)], stop_step=30)
    a, b = runner.load_npz(tmp_path / "npz"), runner.load_h5(tmp_path / "h5")
    assert list(a) == list(b)
    assert "x" in a and "y" in a and a["mass"].shape == (3,)
    for key in a:
        assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype, key
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(b["step"], [10, 20, 30])
    c = runner.load_h5(tmp_path / "h5.h5")                   # with the extension
    assert all(np.array_equal(b[key], c[key]) for key in b)
    with h5py.File(tmp_path / "h5.h5", "r") as f:
        assert f["step_00000010/mass"].attrs["kind"] == "other" and f["step_00000010/mass"].shape == ()
        assert f["step_00000010/column"].attrs["kind"] == "other"


def test_compression_gives_the_same_data(tmp_path):
    plain = runner.H5Series(tmp_path / "plain", ["density", "velocity", "populations"])
    packed = runner.H5Series(tmp_path / "packed", ["density", "velocity", "populations"],
                             compression="gzip")
    run_with(solver_3d(), [plain, packed])
    a, b = runner.load_h5(tmp_path / "plain"), runner.load_h5(tmp_path / "packed")
    assert list(a) == list(b)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    with h5py.File(plain.path, "r") as f, h5py.File(packed.path, "r") as g:
        assert f["step_00000010/velocity"].compression is None
        assert g["step_00000010/velocity"].compression == "gzip"
        assert g["step_00000010/density"].compression == "gzip"
    assert os.path.getsize(packed.path) < os.path.getsize(plain.path)
    assert repr(packed) == (f"H5Series('{tmp_path / 'packed'}', "
                            "fields=['density', 'velocity', 'populations'], compression='gzip')")
    with pytest.raises(ValueError, match="compression"):
        runner.H5Series(tmp_path / "x", compression="lzf")


def numbers(text):
    return [float(v) for v in text.split()]


@pytest.mark.parametrize("make", MAKERS)
def test_xdmf_describes_what_is_stored(tmp_path, make):
    sim = make()
    dim, shape = len(sim.shape), sim.shape
    zyx = (1,) * (3 - dim) + shape[::-1]
    fields = {"density": "density", "velocity": "velocity",
              "cells": lambda sim: np.full(sim.shape, 7, np.uint8 if dim == 2 else np.int32),
              "mass": lambda sim: getattr(sim, "solver", sim).mass()}
    series = runner.H5Series(tmp_path / "flow", fields)
    run = run_with(sim, [series], stop_step=30)
    root = ET.parse(series.xdmf_path).getroot()              # well-formed XML
    assert root.tag == "Xdmf" and root.attrib["Version"] == "3.0"
    (domain,) = list(root)
    (collection,) = list(domain)
    assert collection.attrib == {"Name": "lattiflow", "GridType": "Collection",
                                 "CollectionType": "Temporal"}
    grids = list(collection)
    assert [g.attrib["Name"] for g in grids] == [f"step_{s:08d}" for s in (10, 20, 30)]
    with h5py.File(series.path, "r") as f:
        origin, spacing = f.attrs["origin"], f.attrs["spacing"]
        for step, grid in zip((10, 20, 30), grids):
            assert grid.attrib["GridType"] == "Uniform"
            assert float(grid.find("Time").attrib["Value"]) == step * run.dt
            topology, geometry = grid.find("Topology"), grid.find("Geometry")
            assert topology.attrib["TopologyType"] == "3DCoRectMesh"
            # nodes, listed as Z Y X: one more than the cells; a 2D grid is one cell thick
            assert topology.attrib["Dimensions"].split() == [str(n + 1) for n in zyx]
            assert geometry.attrib["GeometryType"] == "ORIGIN_DXDYDZ"
            corner, widths = geometry.findall("DataItem")
            for item in (corner, widths):
                assert item.attrib["Format"] == "XML" and item.attrib["Dimensions"] == "3"
            np.testing.assert_array_equal(numbers(widths.text)[3 - dim:], spacing[::-1])
            np.testing.assert_array_equal(numbers(corner.text)[3 - dim:],
                                          (origin - 0.5 * spacing)[::-1])
            if dim == 2:                                     # the layer is centred on z = 0
                assert numbers(widths.text)[0] == spacing[0]
                assert numbers(corner.text)[0] == -0.5 * spacing[0]
            attributes = grid.findall("Attribute")
            assert [a.attrib["Name"] for a in attributes] == ["density", "velocity", "cells"]
            for attribute in attributes:                     # "mass" is not a field on the grid
                assert attribute.attrib["Center"] == "Cell"
                (item,) = attribute.findall("DataItem")
                assert item.attrib["Format"] == "HDF"
                file_name, _, path = item.text.strip().partition(":")
                assert file_name == "flow.h5" and os.path.exists(tmp_path / file_name)
                assert path == f"/step_{step:08d}/{attribute.attrib['Name']}"
                dataset = f[path]                            # the dataset exists
                assert tuple(int(n) for n in item.attrib["Dimensions"].split()) == dataset.shape
                assert int(item.attrib["Precision"]) == dataset.dtype.itemsize
                assert item.attrib["NumberType"] == {
                    "f": "Float", "i": "Int", "u": "UChar"}[dataset.dtype.kind]
                vector = attribute.attrib["AttributeType"] == "Vector"
                assert vector == (attribute.attrib["Name"] == "velocity")
                nodes = tuple(int(n) for n in topology.attrib["Dimensions"].split())
                assert dataset.shape == tuple(n - 1 for n in nodes) + ((3,) if vector else ())
    assert len(shape) == len(set(shape))                     # no two axes of the same length


class Killed(Exception):
    pass


def kill(run):
    raise Killed


def attach(sim, folder, compression=None):
    run = Runner(sim, stop_step=120, progress=None)
    run.add_output(runner.H5Series(folder / "flow", ["density", "velocity"],
                                   compression=compression), EverySteps(15))
    run.add_checkpointer(folder / "state", EverySteps(40))
    return run


@pytest.mark.parametrize("compression", [None, "gzip"])
@pytest.mark.parametrize("make", [solver_2d, simulation_3d])
def test_pickup_appends_and_gives_the_snapshots_of_one_run(tmp_path, make, compression):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    attach(make(), tmp_path / "a", compression).run(pickup=True)       # one run
    run = attach(make(), tmp_path / "b", compression)
    run.add_callback(kill, AtSteps([70]))                    # the job dies at step 70, after the
    with pytest.raises(Killed):                              # snapshots of steps 45 and 60
        run.run(pickup=True)
    np.testing.assert_array_equal(runner.load_h5(tmp_path / "b" / "flow")["step"],
                                  [15, 30, 45, 60])
    run = attach(make(), tmp_path / "b", compression)        # the same script again: from step 40
    run.run(pickup=True)
    assert run.step == 120
    a, b = runner.load_h5(tmp_path / "a" / "flow"), runner.load_h5(tmp_path / "b" / "flow")
    np.testing.assert_array_equal(b["step"], np.arange(15, 121, 15))    # no step twice
    assert list(a) == list(b)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    with h5py.File(tmp_path / "b" / "flow.h5", "r") as f:
        assert len([k for k in f if k.startswith("step_")]) == 8
    with open(tmp_path / "a" / "flow.xdmf") as f, open(tmp_path / "b" / "flow.xdmf") as g:
        assert f.read() == g.read()                          # every snapshot of both jobs


def refined_2d():
    s = lattiflow.RefinedSolver((64, 32), tau=0.7, device="cpu", precision="double")
    wall = s.add_boundary("wall")
    s.build(geometry=lambda x, y: np.where((y < 1) | (y > 31), wall, 0),
            refine=[((16, 8), (48, 24), 1)])
    s.body_force = (2e-5, 1e-6)
    return s


def refined_3d():
    s = lattiflow.RefinedSolver((32, 16, 16), tau=0.7, device="cpu", precision="double")
    wall = s.add_boundary("wall")
    s.build(geometry=lambda x, y, z: np.where((y < 1) | (y > 15), wall, 0),
            refine=[((0, 0, 0), (16, 16, 16), 1)])
    s.body_force = (2e-5, 1e-6, 3e-6)
    return s


@pytest.mark.parametrize("make", [refined_2d, refined_3d])
def test_refined_solver_on_the_finest_grid(tmp_path, make):
    sim = make()
    dim, fine = sim.dim, tuple(2 * n for n in sim.shape)
    assert sim.num_levels == 2 and set(np.unique(sim.level_map())) == {0, 1}
    fields = {"density": "density", "velocity": "velocity", "level": "level_map",
              "coarse": lambda s: s.density(0)}
    run_with(sim, [runner.H5Series(tmp_path / "flow", fields),
                   runner.NpzSeries(tmp_path / "flow", fields)], stop_step=10, every=5)
    a, b = runner.load_h5(tmp_path / "flow"), runner.load_npz(tmp_path / "flow")
    assert list(a) == list(b) == ["step", "time", "density", "velocity", "level", "coarse",
                                  *"xyz"[:dim]]
    for name in a:                                           # the same arrays, bit for bit
        assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape
        np.testing.assert_array_equal(a[name], b[name])
    np.testing.assert_array_equal(a["density"][-1], sim.density())
    np.testing.assert_array_equal(a["velocity"][-1], sim.velocity())
    assert a["velocity"].shape == (2, dim) + fine and a["coarse"].shape == (2,) + sim.shape
    for name, n in zip("xyz", fine):                         # level-0 cell i is centred on i
        np.testing.assert_array_equal(a[name], (np.arange(n) + 0.5) / 2 - 0.5)
    with h5py.File(tmp_path / "flow.h5", "r") as f:
        assert tuple(f.attrs["shape"]) == fine and f.attrs["units"] == "lattice"
        np.testing.assert_array_equal(f.attrs["spacing"], [0.5] * dim)
        np.testing.assert_array_equal(f.attrs["origin"], [-0.25] * dim)
        group = f["step_00000010"]
        assert [group[k].attrs["kind"] for k in group] == ["scalar", "vector", "scalar", "other"]
        assert group["density"].shape == (1,) * (3 - dim) + fine[::-1]
    # the XDMF file: one uniform grid of the finest cells, from the corner of the domain
    grids = ET.parse(tmp_path / "flow.xdmf").getroot().findall("./Domain/Grid/Grid")
    assert len(grids) == 2
    nodes = [n + 1 for n in fine[::-1]]
    assert grids[0].find("Topology").get("Dimensions").split() == \
        [str(n) for n in ([2] if dim == 2 else []) + nodes]
    corner, spacing = [[float(v) for v in item.text.split()]
                       for item in grids[0].findall("Geometry/DataItem")]
    assert spacing == [0.5] * 3 and corner == [-0.25 if dim == 2 else -0.5, -0.5, -0.5]
    assert [a.get("Name") for a in grids[0].findall("Attribute")] == ["density", "velocity",
                                                                      "level"]


def test_a_file_of_another_run_is_refused(tmp_path):
    run_with(solver_2d(), [runner.H5Series(tmp_path / "flow")], stop_step=10)
    other = lattiflow.Solver((14, 10), tau=0.8, device="cpu")
    with pytest.raises(ValueError, match="holds another run.*shape"):
        runner.H5Series(tmp_path / "flow").write(other)
    with pytest.raises(FileNotFoundError):
        runner.load_h5(tmp_path / "missing")
    assert runner.load_h5(tmp_path / "flow")["time"].tolist() == [10.0]   # default: the step


def test_without_h5py_the_error_says_what_to_install(tmp_path, monkeypatch):
    run_with(solver_2d(), [runner.H5Series(tmp_path / "flow")], stop_step=10)
    monkeypatch.setitem(sys.modules, "h5py", None)           # "import h5py" now fails
    for call in (lambda: runner.H5Series(tmp_path / "new"),
                 lambda: runner.load_h5(tmp_path / "flow")):
        with pytest.raises(ImportError, match=r'pip install "lattiflow\[io\]"'):
            call()
    assert not os.path.exists(tmp_path / "new.h5")
