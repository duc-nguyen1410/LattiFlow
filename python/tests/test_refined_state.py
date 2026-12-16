"""set_fields, populations / set_populations, set_tau, set_scalar_diffusivity,
set_brinkman, VTK extra fields and Simulation.set_velocity with an array on a
refined grid: the same calls as on a uniform grid. Without refinement boxes the
results are those of the uniform solver. The physics on two levels is checked in
tests/test_refined_state.cpp."""
import re

import numpy as np
import pytest

import lattiflow

BOX = [((0, 0), (16, 16), 1)]      # one of the four 16 x 16 blocks of level 0
X, Y = np.meshgrid(np.arange(32) + 0.5, np.arange(32) + 0.5, indexing="ij")
K = 2 * np.pi / 32


def waves(x, y):
    return 0.03 * np.sin(K * y), 0.02 * np.sin(K * x)


def solver(refine, **kw):
    s = lattiflow.Solver((32, 32), tau=0.8, device="cpu", refine=refine, **kw)
    s.add_scalar(0.05, expansion=0.1)
    s.gravity = (0.0, -1e-3)
    s.body_force = (1e-5, 0.0)
    return s


def close(a, b, tol=1e-12):
    d = np.abs(a - b).max() / np.abs(b).max()
    print(f"difference {d:.1e}")
    assert a.shape == b.shape and d < tol


def test_without_boxes_the_calls_are_those_of_the_uniform_solver():
    u, r = solver(None), solver([])
    for s in (u, r):
        s.set_fields(1.0 + 0.01 * np.cos(K * X), np.array(waves(X, Y)))
        s.set_scalar(np.cos(K * X))
        s.run(10)
    close(r.velocity(), u.velocity())
    close(r.populations(), u.populations())
    close(r.populations(0), u.populations(0))
    f, h = u.populations(), u.populations(0)
    for s in (u, r):
        s.run(3)
        s.set_populations(f)
        s.set_populations(h, 0)
        s.set_tau(0.7)
        s.set_scalar_diffusivity(0, 0.02)
        s.set_brinkman(np.where(X > 20, 0.1, 0.0))
        s.run(10)
    close(r.velocity(), u.velocity())
    close(r.scalar(), u.scalar())
    assert np.array_equal(r.brinkman(), u.brinkman())
    assert r.viscosity == u.viscosity and r.tau() == u.tau == 0.7


def test_forms_of_set_fields():
    """Numbers, arrays on the level-0 grid (the value of the level-0 cell) and functions."""
    s = lattiflow.Solver((32, 32), tau=0.8, device="cpu", refine=BOX)
    s.set_fields(1.0, waves)
    xf, yf = (np.arange(64) + 0.5) / 2, (np.arange(64) + 0.5) / 2
    exact = np.array(waves(*np.meshgrid(xf, yf, indexing="ij")))
    fine = s.level_map() == 1
    assert s.num_levels == 2 and np.abs(s.velocity() - exact)[:, fine].max() < 1e-15
    assert np.abs(s.velocity(0) - np.array(waves(X, Y)))[:, s.level_map(0) == 0].max() < 1e-15
    u = np.array(waves(X, Y))
    s.set_fields(lambda x, y: 1.0 + 0.001 * x, u)
    assert np.abs(s.velocity() - u.repeat(2, axis=1).repeat(2, axis=2)).max() < 1e-15
    assert np.abs(s.density(0) - (1.0 + 0.001 * X)).max() < 1e-14
    s.set_fields(1.0, (0.01, 0.02))
    assert np.abs(s.velocity() - np.array([0.01, 0.02])[:, None, None]).max() < 1e-16
    s.set_fields(1.0, lambda x, y: (0.01, 0.001 * y))       # a component may be a number
    assert np.abs(s.velocity(0)[0] - 0.01).max() < 1e-16
    with pytest.raises(ValueError):
        s.set_fields(1.0, np.zeros((2, 64, 64)))
    with pytest.warns(UserWarning, match="initial velocity has magnitude"):
        s.set_fields(1.0, (0.5, 0.0))


def test_calls_before_the_blocks_exist():
    """With refine= the calls are kept until the blocks are created, also again
    after a change of the geometry."""
    s = lattiflow.Solver((32, 32), tau=0.8, device="cpu", refine=BOX)
    s.add_scalar(0.05)
    s.set_tau(0.7)
    s.set_scalar_diffusivity(0, 0.02)
    s.set_brinkman(lambda x, y: np.where(x > 16, 0.1, 0.0))
    s.set_fields(1.0, waves)
    v = s.velocity()
    wall = s.add_boundary("wall")
    ids = np.zeros((32, 32), np.uint8)
    ids[:, 0] = wall
    s.geometry = ids
    assert s.tau(0) == 0.7 and s.tau(1) == pytest.approx(0.9) and s.scalar_diffusivity() == 0.02
    assert s.brinkman(0).max() == pytest.approx(0.1) and s.brinkman().shape == (64, 64)
    assert np.array_equal(s.velocity()[:, :, 8:], v[:, :, 8:]) and np.abs(v).max() > 0.02
    with pytest.raises(ValueError, match=r"alpha must have shape \(32, 32\)"):
        s.set_brinkman(np.zeros((64, 64)))
    with pytest.raises(RuntimeError, match="Brinkman"):
        s.set_sponge(np.zeros((32, 32)))


def test_populations_on_two_levels():
    s = solver(BOX)
    s.set_fields(1.0, waves)
    s.set_scalar(lambda x, y: np.cos(K * x))
    s.run(20)
    f, h, u = s.populations(), s.populations(0), s.velocity()
    assert f.shape == (64, 64, 9) and h.shape == (64, 64, 5)
    s.run(20)
    s.set_populations(f)
    s.set_populations(h, 0)
    assert np.array_equal(s.populations(), f) and np.array_equal(s.populations(0), h)
    close(s.velocity(), u, 1e-13)


def vti_arrays(path):
    """The arrays of an ImageData file with appended raw data, by name."""
    raw = path.read_bytes()
    head, data = raw.split(b'<AppendedData encoding="raw">\n_', 1)
    out = {}
    for t, name, comps, offset in re.findall(
            r'type="(\w+)" Name="(\w+)" NumberOfComponents="(\d+)" format="appended" offset="(\d+)"',
            head.decode()):
        o = int(offset)
        n = int(np.frombuffer(data[o:o + 8], np.uint64)[0])
        a = np.frombuffer(data[o + 8:o + 8 + n], t.lower())
        out[name] = a.reshape(-1, int(comps))
    return out


def test_vtk_extra_fields(tmp_path):
    s = solver(BOX)
    s.set_fields(1.0, waves)
    s.run(5)
    s.write_vtk(tmp_path / "flow", precision="double", extra=("vorticity", "strain_rate"))
    files = sorted((tmp_path / "flow").glob("*.vti"))
    assert len(files) == 2
    a = vti_arrays(files[0])                            # level 0: the whole domain
    owned = s.level_map(0).T.ravel() == 0
    w = np.where(owned, s.vorticity(level=0).T.ravel(), 0.0)
    assert np.array_equal(a["vorticity"][:, 0], w) and np.abs(w).max() > 1e-3
    g = s.strain_rate(level=0)
    assert a["strain_rate"].shape[1] == 9               # 2 x 2 padded to 3 x 3
    assert np.array_equal(a["strain_rate"][owned, 1], g[0, 1].T.ravel()[owned])
    assert np.abs(a["strain_rate"][:, 8]).max() == 0.0
    b = vti_arrays(files[1])                            # level 1: the box of its blocks
    lo = [int(2 * min(c[k] for lv, c, _ in s.blocks if lv == 1)) for k in range(2)]
    n = int(round(len(b["vorticity"])**0.5))
    cut = s.vorticity()[lo[0]:lo[0] + n, lo[1]:lo[1] + n]
    shown = b["vtkGhostType"][:, 0] == 0
    assert np.array_equal(b["vorticity"][shown, 0], cut.T.ravel()[shown])
    series = lattiflow.VtkSeries(tmp_path / "s", extra=("q_criterion",))
    series.write(s)
    assert "q_criterion" in vti_arrays(sorted(tmp_path.glob("s*/*.vti"))[0])
    with pytest.raises(ValueError, match="no_such"):
        s.write_vtk(tmp_path / "bad", extra=("no_such",))
    s = solver([((8, 8), (24, 24), 1)])                 # every block is refined: no level-0 file
    s.write_vtk(tmp_path / "all")
    assert [f.name for f in (tmp_path / "all").iterdir()] == ["level_1.vti"]


def test_simulation_set_velocity_with_an_array():
    """In m/s on the level-0 cells, as on a uniform grid."""
    def make(refine):
        return lattiflow.Simulation(x=(0, 1.6), y=(0, 1), length=1.0, cells=20, velocity=1.0,
                                    viscosity=0.1, density=1.0, periodic=(True, False),
                                    device="cpu", refine=refine)
    u, r, f = make(None), make([]), make([((0.4, 0.2), (1.2, 0.6), 1)])
    y = np.linspace(0.0, 1.0, u.shape[1])
    v = np.zeros((2,) + u.shape)
    v[0] = 4 * y * (1 - y)
    for s in (u, r, f):
        s.set_velocity(v)
    close(r.velocity(), u.velocity(), 1e-14)
    assert f.levels == 2
    mean = f.velocity(level=0)
    assert np.abs(mean - v).max() < 1e-12
    for s in (u, r, f):
        s.run(steps=50)
    close(r.velocity(), u.velocity())
    assert np.abs(f.velocity(level=0) - u.velocity()).max() < 0.02 * np.abs(u.velocity()).max()
    with pytest.raises(ValueError):
        f.set_velocity(np.zeros((2, 3, 3)))
