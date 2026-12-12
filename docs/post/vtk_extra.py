"""VTK output of derived fields (write_vtk(..., extra=...)): read the .vti
back with a 40-line NumPy parser and compare with sim.derived()
(docs/post-guide.md section 8).

    python docs/post/vtk_extra.py        # about 5 s; writes into a temporary folder

The file is VTK XML ImageData with raw appended data: each array is a UInt64
byte count followed by the values, x fastest, components interleaved. 2D
vectors are padded to 3 components and 2 x 2 tensors to 3 x 3 (zeros),
":" in a name becomes "_".
"""
import re
import tempfile
from pathlib import Path

import numpy as np

from common import check, device, done

TYPES = {"Float32": np.float32, "Float64": np.float64, "UInt8": np.uint8}


def read_vti(path):
    """{name: array of shape (components, nx, ny, nz)} and the point extent."""
    raw = Path(path).read_bytes()
    start = raw.index(b'<AppendedData encoding="raw">')
    head = raw[:start].decode()
    data = raw.index(b"_", start) + 1                      # the data start after "_"
    assert 'header_type="UInt64"' in head and 'byte_order="LittleEndian"' in head
    ext = [int(v) for v in re.search(r'WholeExtent="([^"]+)"', head).group(1).split()]
    n = [ext[1] - ext[0] + 1, ext[3] - ext[2] + 1, ext[5] - ext[4] + 1]
    out = {}
    for m in re.finditer(r'<DataArray type="(\w+)" Name="([^"]+)" NumberOfComponents="(\d+)" '
                         r'format="appended" offset="(\d+)"', head):
        typ, name, comp, off = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        p = data + off
        size = int(np.frombuffer(raw, np.uint64, 1, p)[0])
        a = np.frombuffer(raw, TYPES[typ], size // np.dtype(TYPES[typ]).itemsize, p + 8)
        a = a.reshape(n[2], n[1], n[0], comp)               # z, y, x, component: x fastest
        out[name] = a.transpose(3, 2, 1, 0)                  # component, x, y, z
    return out, n


def compare(sim, names, tmp, tag):
    path = sim.write_vtk(Path(tmp) / tag, fields=("density", "velocity", "cell_id"),
                         precision="double", extra=names)
    arrays, n = read_vti(path)
    worst = 0.0
    for name in names:
        ref = np.asarray(sim.derived("value", name))   # what the writer calls
        got = arrays[name.replace(":", "_")]
        dim = sim.dim
        if ref.ndim == dim:                                 # scalar
            want = ref[None]
        elif ref.ndim == dim + 1:                           # vector (dim, ...)
            want = np.concatenate([ref, np.zeros((3 - dim,) + ref.shape[1:])]) if dim == 2 else ref
        else:                                               # tensor (dim, dim, ...)
            t = np.zeros((3, 3) + ref.shape[2:])
            t[:dim, :dim] = ref
            want = t.reshape((9,) + ref.shape[2:])
        if dim == 2:
            want = want[..., None]
        e = np.abs(got - want).max() / max(np.abs(want).max(), 1e-300)
        worst = max(worst, e)
        print(f"    {tag}: {name:18s} -> '{name.replace(':', '_')}', {got.shape[0]} components, "
              f"max rel. diff {e:.1e}")
    rho = arrays["density"][0]
    e_rho = np.abs(rho - (sim.density() if sim.dim == 3 else sim.density()[..., None])).max()
    check(worst == 0.0 and e_rho == 0.0, f"(vtk) {tag}: every extra array equals sim.derived bit for bit")
    return arrays


def main():
    import lattiflow
    lattiflow.initialize(num_threads=4)
    dev = device()
    print(f"device {dev}")
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        # 2D: a channel with a random velocity, averages switched on
        sim = lattiflow.Solver((24, 18), tau=0.7, device=dev)
        ids = np.zeros(sim.shape, np.uint8)
        ids[:, 0] = ids[:, -1] = sim.add_boundary("wall")
        sim.geometry = ids
        sim.set_fields(np.ones(sim.shape), 0.02 * rng.standard_normal((2,) + sim.shape) * (ids == 0))
        sim.start_averaging(["velocity"], every=1)
        sim.run(20)
        compare(sim, ["vorticity", "q_criterion", "strain_rate", "rms:velocity", "avg:velocity",
                      "reynolds_stress", "dissipation"], tmp, "flow2d")
        # 3D
        sim = lattiflow.Solver((10, 8, 6), tau=0.7, device=dev)
        sim.set_fields(np.ones(sim.shape), 0.02 * rng.standard_normal((3,) + sim.shape))
        sim.run(5)
        a = compare(sim, ["vorticity", "lambda2", "liutex", "strain_rate"], tmp, "flow3d")
        # spot check of the ordering: a tensor component at one cell
        G = sim.derived("value", "strain_rate")
        check(a["strain_rate"][1 * 3 + 2, 3, 5, 4] == G[1, 2, 3, 5, 4],
              "(vtk) tensor component (i, j) is VTK component 3 i + j")
    done()


if __name__ == "__main__":
    main()
