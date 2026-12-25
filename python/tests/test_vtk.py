"""VTK output: files are read back with a small NumPy parser and with VTK's
own XML reader (the one ParaView uses) and compared with the solver arrays."""
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import lattiflow

try:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
except ImportError:  # pragma: no cover
    vtk = None


def make_state(shape, precision="double"):
    s = lattiflow.Solver(shape, tau=0.7, device="cpu", precision=precision)
    grids = np.indices(shape)
    u = np.zeros((len(shape),) + shape)
    u[0] = 0.02 * np.sin(2 * np.pi * grids[1] / shape[1])
    u[1] = 0.01 * np.cos(2 * np.pi * grids[0] / shape[0])
    s.set_fields(1.0 + 0.001 * grids[0], u)
    wall = s.add_boundary("wall")
    ids = np.zeros(shape, dtype=np.uint8)
    ids[:, 0] = wall
    s.geometry = ids
    s.run(5)
    return s


def read_vti(path, extent=None):
    """Minimal reader for LattiFlow's .vti files (appended raw, UInt64 headers).
    Point data, or cell data (refined solver); `extent` (list) receives the
    WholeExtent."""
    raw = open(path, "rb").read()
    start = raw.index(b'<AppendedData encoding="raw">')
    header = raw[:start].decode()
    data0 = raw.index(b"_", start) + 1
    ext = [int(v) for v in re.search(r'WholeExtent="([^"]+)"', header).group(1).split()]
    if extent is not None:
        extent[:] = ext
    npts = [ext[2 * k + 1] - ext[2 * k] + 1 for k in range(3)]
    cells = "<CellData Scalars" in header or re.search(r"<CellData>\s*<DataArray", header)
    nx, ny, nz = [max(n - 1, 1) for n in npts] if cells else npts
    dtypes = {"Float32": np.float32, "Float64": np.float64, "UInt8": np.uint8}
    out = {}
    for m in re.finditer(r'<DataArray type="(\w+)" Name="(\w+)" NumberOfComponents="(\d)" '
                         r'format="appended" offset="(\d+)"/>', header):
        typ, name, ncomp, off = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        pos = data0 + off
        nbytes = int(np.frombuffer(raw, np.uint64, 1, pos)[0])
        arr = np.frombuffer(raw, dtypes[typ], nbytes // np.dtype(dtypes[typ]).itemsize, pos + 8)
        arr = arr.reshape((nz, ny, nx, ncomp)).transpose(2, 1, 0, 3)  # -> [x, y, z, c]
        out[name] = arr[..., 0] if ncomp == 1 else np.moveaxis(arr, -1, 0)
    time = float(re.search(r'Name="TimeValue"[^>]*>([^<]+)<', header).group(1))
    return out, (nx, ny, nz), time


@pytest.mark.parametrize("shape", [(12, 8), (6, 5, 4)])
def test_vti_roundtrip_matches_solver(tmp_path, shape):
    s = make_state(shape)
    path = s.write_vtk(tmp_path / "state", fields=("density", "velocity", "pressure", "cell_id"),
                       precision="double")
    assert path.endswith("state.vti")
    arrays, dims, time = read_vti(path)
    full = shape if len(shape) == 3 else shape + (1,)
    assert dims == full
    assert time == s.time_step == 5
    rho = s.density().reshape(full)
    np.testing.assert_array_equal(arrays["density"], rho)
    np.testing.assert_allclose(arrays["pressure"], (rho - 1) / 3, rtol=0, atol=1e-15)
    u = s.velocity().reshape((s.dim,) + full)
    np.testing.assert_array_equal(arrays["velocity"][: s.dim], u)
    if s.dim == 2:
        np.testing.assert_array_equal(arrays["velocity"][2], 0.0)
    np.testing.assert_array_equal(arrays["cell_id"], s.geometry.reshape(full))


def test_single_precision_output_and_field_selection(tmp_path):
    s = make_state((10, 6))
    path = s.write_vtk(tmp_path / "small.vti", fields="density")  # default: Float32
    arrays, _, _ = read_vti(path)
    assert set(arrays) == {"density"}
    assert arrays["density"].dtype == np.float32
    np.testing.assert_allclose(arrays["density"][..., 0], s.density(), rtol=1e-7)
    with pytest.raises(ValueError):
        s.write_vtk(tmp_path / "bad", fields=("vorticity",))


@pytest.mark.skipif(vtk is None, reason="VTK Python package not installed")
@pytest.mark.parametrize("shape", [(12, 8), (6, 5, 4)])
def test_readable_by_vtk(tmp_path, shape):
    s = make_state(shape)
    path = s.write_vtk(tmp_path / "state", spacing=(0.5, 0.25, 2.0), origin=(1.0, -2.0, 3.0),
                       fields=("density", "velocity", "pressure", "cell_id"))
    r = vtk.vtkXMLImageDataReader()
    r.SetFileName(path)
    r.Update()
    img = r.GetOutput()
    full = shape if len(shape) == 3 else shape + (1,)
    assert img.GetDimensions() == full
    assert img.GetSpacing() == pytest.approx((0.5, 0.25, 2.0))
    assert img.GetOrigin() == pytest.approx((1.0, -2.0, 3.0))
    pd = img.GetPointData()
    assert pd.GetScalars().GetName() == "density"
    assert pd.GetVectors().GetName() == "velocity"
    # VTK point order is x fastest -> reshape (nz, ny, nx) and transpose.
    rho = vtk_to_numpy(pd.GetArray("density")).reshape(full[::-1]).T
    np.testing.assert_allclose(rho, s.density().reshape(full), rtol=1e-7)
    vel = vtk_to_numpy(pd.GetArray("velocity")).reshape(full[::-1] + (3,)).transpose(3, 2, 1, 0)
    np.testing.assert_allclose(vel[: s.dim], s.velocity().reshape((s.dim,) + full),
                               rtol=1e-6, atol=1e-9)
    ids = vtk_to_numpy(pd.GetArray("cell_id")).reshape(full[::-1]).T
    np.testing.assert_array_equal(ids, s.geometry.reshape(full))
    t = img.GetFieldData().GetArray("TimeValue")
    assert t.GetValue(0) == pytest.approx(s.time_step)


def test_series_writes_pvd(tmp_path):
    s = make_state((8, 8))
    series = lattiflow.VtkSeries(tmp_path / "out" / "run", dt=0.5)   # sub-directory is created
    paths = []
    for _ in range(3):
        s.run(10)
        paths.append(series.write(s))
    assert len(series) == 3
    root = ET.parse(series.pvd_path).getroot()
    entries = root.find("Collection").findall("DataSet")
    assert [float(e.get("timestep")) for e in entries] == [7.5, 12.5, 17.5]  # (5 + 10 k) * 0.5
    for e, p in zip(entries, paths):
        assert (tmp_path / "out" / e.get("file")).exists()
        assert p.endswith(e.get("file"))
    if vtk is not None:  # every file in the series opens
        for p in paths:
            r = vtk.vtkXMLImageDataReader()
            r.SetFileName(p)
            r.Update()
            assert r.GetOutput().GetNumberOfPoints() == 64


def test_error_in_the_last_flush_of_a_vti(tmp_path, file_size_limit):
    s = make_state((8, 8))
    path = tmp_path / "a.vti"
    s.write_vtk(path)
    old = path.read_bytes()
    s.run(1)
    with file_size_limit(len(old) - 10):      # only the last bytes do not fit
        with pytest.raises(RuntimeError, match=r"a\.vti"):
            s.write_vtk(path)
    assert path.read_bytes() == old
    assert os.listdir(tmp_path) == ["a.vti"]


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full (Linux)")
def test_full_disk_for_pvd_and_vtm(tmp_path):
    # the temporary file is a link to /dev/full: it opens, and every flush fails
    s = make_state((8, 8))
    series = lattiflow.VtkSeries(tmp_path / "run")
    series.write(s)
    old = (tmp_path / "run.pvd").read_bytes()
    s.run(1)
    (tmp_path / "run.pvd.tmp").symlink_to("/dev/full")
    with pytest.raises(RuntimeError, match=r"run\.pvd"):
        series.write(s)
    assert (tmp_path / "run.pvd").read_bytes() == old
    assert not os.path.lexists(tmp_path / "run.pvd.tmp")

    r = lattiflow.RefinedSolver((64, 32), tau=0.7, device="cpu")
    r.build(refine=[((16, 8), (48, 24), 1)])
    (tmp_path / "r.vtm.tmp").symlink_to("/dev/full")
    with pytest.raises(RuntimeError, match=r"r\.vtm"):
        r.write_vtk(tmp_path / "r.vtm")
    assert not os.path.lexists(tmp_path / "r.vtm") and not os.path.lexists(tmp_path / "r.vtm.tmp")
