"""Block-refined solver through the Python API."""
import numpy as np
import pytest

import lattiflow


def channel(refine=(), obstacle_level=None, tau=0.8, F=1e-6, device="cpu"):
    """Channel with a small round obstacle; obstacle_level refines around it."""
    s = lattiflow.RefinedSolver((64, 48), tau=tau, device=device)
    wall = s.add_boundary("wall")
    obstacle = s.add_boundary("wall")

    def geometry(x, y):
        ids = np.where((y < 1) | (y > 47), wall, 0)
        return np.where((x - 32) ** 2 + (y - 24) ** 2 < 16, obstacle, ids)

    near = {obstacle: obstacle_level} if obstacle_level else None
    s.build(geometry=geometry, refine=refine, refine_near=near)
    s.body_force = (F, 0)
    return s, wall, obstacle


def test_api_and_layout():
    s, _, _ = channel(refine=[((0, 0), (16, 16), 1)])
    assert s.num_levels == 2
    assert s.tau(1) == pytest.approx(2 * (0.8 - 0.5) + 0.5)
    levels = [lv for lv, _, _ in s.blocks]
    assert levels.count(1) >= 4 and s.num_cells > 64 * 48
    # resampled fields: finest grid by default, any level on request
    assert s.velocity().shape == (2, 128, 96)
    assert s.density(0).shape == (64, 48)
    assert s.level_map(1)[0, 0] == 1 and s.level_map(1)[-1, -1] == 0
    with pytest.raises(RuntimeError, match="already built"):
        s.build()  # static: only once


def test_refine_near_and_balance():
    s, _, _ = channel(obstacle_level=2)
    lm = s.level_map(2)
    assert s.num_levels == 3
    assert lm[32 * 4, 24 * 4] == 2  # around the obstacle
    # 2:1 balance: neighbouring cells never differ by more than one level
    assert np.abs(np.diff(lm, axis=0)).max() <= 1
    assert np.abs(np.diff(lm, axis=1)).max() <= 1


def test_refine_near_keeps_walls_off_interfaces():
    """refine_near also refines blocks a wanted boundary lies just outside of,
    so the boundary never reaches a level interface (examples/cylinder_refined.py
    with refine_near={cyl: 2} used to throw 'a boundary crosses a refinement
    interface')."""
    D0, NX, NY = 16, 384, 96
    CX, CY = 5 * D0, NY / 2 + 0.5
    s = lattiflow.RefinedSolver((NX, NY), tau=0.53, device="cpu")
    wall, cyl = s.add_boundary("wall"), s.add_boundary("wall")
    inlet = s.add_boundary("velocity", velocity=(0.06, 0))
    outlet = s.add_boundary("pressure")

    def geometry(x, y):
        ids = np.zeros(x.shape, np.uint8)
        ids[(y < 1) | (y > NY - 1)] = wall
        ids[x < 1] = inlet
        ids[x > NX - 1] = outlet
        ids[(x - CX) ** 2 + (y - CY) ** 2 <= (D0 / 2) ** 2] = cyl
        return ids

    box = ((CX - 2 * D0, NY / 2 - 2 * D0 + 1), (NX - 2 * D0, NY / 2 + 2 * D0 - 1), 1)
    s.build(geometry=geometry, refine=[box], refine_near={cyl: 2})
    assert s.num_levels == 3
    lm = s.level_map(2)
    yy, xx = np.meshgrid(np.arange(NY * 4), np.arange(NX * 4))
    near = ((xx + 0.5) / 4 - CX) ** 2 + ((yy + 0.5) / 4 - CY) ** 2 <= (D0 / 2 + 0.5) ** 2  # margin: 2 level-2 cells
    assert (lm[near] == 2).all()
    s.set_uniform(1.0, (0.06, 0))
    s.run(10)
    assert np.isfinite(s.velocity(0)).all()


def test_block_size():
    assert lattiflow.RefinedSolver((64, 64), device="cpu").block_size == 16
    with pytest.raises(ValueError, match="multiple of 16"):
        lattiflow.RefinedSolver((64, 40), device="cpu")  # 40 not a multiple of 16
    with pytest.raises(ValueError, match="16, 32 or 64"):
        lattiflow.RefinedSolver((64, 64), device="cpu", block_size=24)  # not 16, 32 or 64


BLOCK_SIZES = getattr(lattiflow._core, "refined_block_sizes", lambda: [16, 32, 64])()


@pytest.mark.skipif(32 not in BLOCK_SIZES, reason="block size 32 is not in this build")
def test_block_size_32():
    s = lattiflow.RefinedSolver((64, 64), device="cpu", block_size=32)
    s.build(refine=[((0, 0), (16, 16), 1)])
    assert s.block_size == 32
    assert sorted({size for _, _, size in s.blocks}) == [16.0, 32.0]  # 32 cells at levels 0, 1
    with pytest.raises(ValueError, match="multiple of 32"):
        lattiflow.RefinedSolver((64, 48), device="cpu", block_size=32)  # 48 not a multiple of 32


@pytest.mark.skipif(32 in BLOCK_SIZES, reason="block size 32 is in this build")
def test_block_size_not_built():
    with pytest.raises(RuntimeError, match="LATTIFLOW_BLOCK_SIZES"):
        lattiflow.RefinedSolver((64, 64), device="cpu", block_size=32)


@pytest.mark.parametrize("lattice", ["D3Q19", "D3Q27"])
def test_3d(lattice):
    # 3D: geometry gets (x, y, z); a box refines one corner; rest stays at rest
    s = lattiflow.RefinedSolver((32, 32, 32), lattice=lattice, device="cpu")
    w = s.add_boundary("wall")
    s.build(geometry=lambda x, y, z: np.where(y < 1, w, 0),
            refine=[((0, 0, 0), (16, 16, 16), 1)])
    assert s.lattice == lattice and s.num_levels == 2
    assert s.velocity().shape == (3, 64, 64, 64)
    assert s.level_map(1)[0, 0, 0] == 1 and s.level_map(1)[-1, -1, -1] == 0
    m0 = s.mass()
    s.run(5)
    np.testing.assert_allclose(s.velocity(), 0.0, atol=1e-14)
    assert s.mass() == pytest.approx(m0, rel=1e-13)


def test_scalar_api():
    s = lattiflow.RefinedSolver((64, 32), device="cpu")
    hot = s.add_boundary("wall", scalar=1.0)
    assert s.add_scalar(0.1) == 0  # before build
    s.build(geometry=lambda x, y: np.where(y < 1, hot, 0), refine=[((0, 0), (16, 16), 1)])
    assert s.num_scalars == 1 and s.scalar_diffusivity() == pytest.approx(0.1)
    assert s.add_scalar(0.05, expansion=1e-3) == 1  # after build, buoyant
    s.gravity = (0, -1e-4)
    assert s.gravity == (0.0, -1e-4)
    np.testing.assert_allclose(s.scalar(1, level=0), 0.0)
    s.set_scalar(lambda x, y: 0.5 + 0.0 * x, 1)
    np.testing.assert_allclose(s.scalar(1)[:, 2:], 0.5, rtol=1e-12)  # finest grid: wall = 2 rows
    assert s.scalar(0).shape == (128, 64)
    assert s.scalar(0)[0, 0] == 1.0  # boundary cells report their value
    s.set_scalar(2.0)
    # at rest the mass equals the fluid volume (level-0 cell volumes)
    assert s.total_scalar() == pytest.approx(2.0 * s.mass(), rel=1e-12)
    with pytest.raises(IndexError):
        s.scalar(2)
    s.run(10)
    assert np.isfinite(s.scalar(1)).all()


def test_scalar_conduction_through_interface():
    # hot wall at y = 1, cold at y = 31: linear profile across a level interface
    s = lattiflow.RefinedSolver((32, 32), device="gpu" if lattiflow.gpu_available() else "cpu")
    hot = s.add_boundary("wall", scalar=1.0)
    cold = s.add_boundary("wall", scalar=0.0)
    s.build(geometry=lambda x, y: np.where(y < 1, hot, np.where(y > 31, cold, 0)),
            refine=[((0, 0), (32, 16), 1)])
    s.add_scalar(0.25)
    s.run(int(1.5 * 30 ** 2 / 0.25))
    for level in (0, 1):  # each cell at its own level
        c = s.scalar(0, level=level)[5]
        lev = s.level_map(level)[5]
        y = (np.arange(c.size) + 0.5) / 2**level
        mine = (lev == level) & (y > 1) & (y < 31)
        np.testing.assert_allclose(c[mine], 1 - (y[mine] - 1) / 30, atol=1e-5)


def test_vtk_output(tmp_path):
    import xml.etree.ElementTree as ET
    from test_vtk import read_vti, vtk
    s = lattiflow.RefinedSolver((64, 32), device="cpu")
    hot = s.add_boundary("wall", scalar=1.0)
    s.build(geometry=lambda x, y: np.where(y < 1, hot, 0), refine=[((16, 0), (40, 16), 1)])
    s.add_scalar(0.1)
    s.body_force = (1e-5, 0)
    s.run(20)
    path = s.write_vtk(tmp_path / "state", fields=("density", "velocity", "scalar", "cell_id"),
                       precision="double", spacing=0.5)
    assert path.endswith("state.vtm")
    files = [e.get("file") for e in ET.parse(path).getroot().iter("DataSet")]
    assert files == ["state/level_0.vti", "state/level_1.vti"]
    covered = 0.0
    for L, f in enumerate(files):
        ext = []
        a, dims, time = read_vti(tmp_path / f, ext)
        assert time == s.time_step
        own = a["vtkGhostType"] == 0
        assert (a["level"][own] == L).all()
        covered += own.sum() / 4**L
        # owned cells hold exactly the level's own values
        x0, y0 = ext[0], ext[2]
        rho, u, c = s.density(L), s.velocity(L), s.scalar(0, L)
        sl = (slice(x0, x0 + dims[0]), slice(y0, y0 + dims[1]))
        np.testing.assert_array_equal(a["density"][..., 0][own[..., 0]], rho[sl][own[..., 0]])
        np.testing.assert_array_equal(a["velocity"][0][..., 0][own[..., 0]], u[0][sl][own[..., 0]])
        np.testing.assert_array_equal(a["scalar"][..., 0][own[..., 0]], c[sl][own[..., 0]])
    assert covered == 64 * 32  # the levels tile the domain exactly once
    if vtk is not None:  # ParaView's reader opens the multiblock with both levels
        r = vtk.vtkXMLMultiBlockDataReader()
        r.SetFileName(path)
        r.Update()
        mb = r.GetOutput()
        assert mb.GetNumberOfBlocks() == 2
        for L in range(2):
            img = mb.GetBlock(L)
            assert img.GetSpacing()[0] == pytest.approx(0.5 / 2**L)
            assert img.GetCellData().GetArray("vtkGhostType") is not None
    series = lattiflow.VtkSeries(tmp_path / "run")
    series.write(s)
    s.run(5)
    series.write(s)
    assert len(series) == 2 and (tmp_path / "run_000025.vtm").exists()


def test_errors():
    s = lattiflow.RefinedSolver((64, 48), device="cpu")
    with pytest.raises(RuntimeError, match="call build"):
        s.run(1)  # not built
    with pytest.raises(ValueError, match="multiple of 16"):
        lattiflow.RefinedSolver((60, 48), device="cpu")  # not a multiple of the block size
    s.add_boundary("wall")
    with pytest.raises(ValueError):
        s.build(geometry=lambda x, y: np.full(x.shape, 7))  # unregistered id


def test_poiseuille_through_interfaces():
    tau, F, H = 0.8, 1e-6, 46.0
    nu = (tau - 0.5) / 3
    s = lattiflow.RefinedSolver((64, 48), tau=tau, device="gpu" if lattiflow.gpu_available() else "cpu")
    w = s.add_boundary("wall")
    s.build(geometry=lambda x, y: np.where((y < 1) | (y > 47), w, 0),
            refine=[((0, 0), (64, 24), 1), ((16, 0), (48, 48), 1)])
    s.body_force = (F, 0)
    m0 = s.mass()
    s.run(int(2 * H * H / nu))
    umax = F * H * H / (8 * nu)
    for M in range(s.num_levels):
        u = s.velocity(M)[0]
        lev = s.level_map(M)
        y = (np.arange(u.shape[1]) + 0.5) / 2**M - 1
        exact = F / (2 * nu) * y * (H - y)
        mask = (lev == M) & ((y > 0) & (y < H))[None, :]
        assert np.abs(u - exact)[mask].max() < 1e-3 * umax
    assert abs(s.mass() / m0 - 1) < 1e-6  # O(Ma^2) leak at interfaces crossed by the flow


@pytest.mark.parametrize("collision, cs", [("trt", 0.0), ("mrt", 0.0), ("bgk", 0.17)])
def test_collision_models(collision, cs):
    """TRT / MRT / LES: without refinement the regular Solver's numbers."""
    kw = dict(tau=0.8, device="cpu", collision=collision, smagorinsky=cs)
    r = lattiflow.RefinedSolver((64, 48), **kw)
    g = lattiflow.Solver((64, 48), **kw)
    assert (r.collision, r.smagorinsky) == (collision, cs) and r.trt_lambda == 3 / 16
    rw, gw = r.add_boundary("wall"), g.add_boundary("wall")
    r.build(geometry=lambda x, y: np.where((y < 1) | (y > 47), rw, 0))
    ids = np.zeros((64, 48), dtype=np.int64)
    ids[:, [0, -1]] = gw
    g.geometry = ids
    r.body_force = g.body_force = (1e-6, 0)
    r.run(300)
    g.run(300)
    np.testing.assert_allclose(r.velocity(0), g.velocity(), rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="MRT collision"):
        lattiflow.RefinedSolver((16, 16, 16), lattice="D3Q27", device="cpu", collision="mrt")


def test_device_arrays_and_probes():
    """Zero-copy arrays per level and probes equal the getters exactly."""
    s, _, _ = channel(refine=[((16, 8), (48, 40), 1), ((24, 16), (40, 32), 2)], F=1e-5)
    i = s.add_scalar(0.05)
    s.set_scalar(lambda x, y: x / 64, i)
    s.run(30)
    B = s.block_size
    for L in range(s.num_levels):
        rho, u, c, lm = s.density(L), s.velocity(L), s.scalar(i, L), s.level_map(L)
        d = np.from_dlpack(s.device_array("density", L))
        v = np.from_dlpack(s.device_array("velocity", L))
        h = np.from_dlpack(s.device_array("scalar", L, i))
        f = np.from_dlpack(s.device_array("populations", L))
        blocks = [(lo, size) for lv, lo, size in s.blocks if lv == L]
        assert d.shape == (len(blocks), B, B) and v.shape == (2, len(blocks), B, B)
        assert f.shape == (len(blocks), B + 2, B + 2, 9)
        for b, (lo, size) in enumerate(blocks):
            x0, y0 = int(lo[0] / size) * B, int(lo[1] / size) * B
            sl = np.s_[x0:x0 + B, y0:y0 + B]
            assert (lm[sl] == L).all()
            assert np.array_equal(d[b], rho[sl]) and np.array_equal(h[b], c[sl])
            assert np.array_equal(v[:, b], u[(slice(None),) + sl])
            np.testing.assert_allclose(f[b, 1:-1, 1:-1].sum(-1), rho[sl], rtol=1e-14)

    cells = [(5, 7), (64, 50), (128, 96), (255, 191)]
    p = s.probe(cells)  # finest level
    idx = tuple(np.array(cells).T)
    assert np.array_equal(p["density"], s.density()[idx])
    assert np.array_equal(p["velocity"], s.velocity()[(slice(None),) + idx])
    assert np.array_equal(p["scalar"][i], s.scalar(i)[idx])
    p0 = s.probe([(2, 2)], level=0)
    assert p0["density"][0] == s.density(0)[2, 2]
    r = s.run_probes(10, cells, every=5)
    assert r["density"].shape == (2, 4) and list(r["time_step"]) == [35, 40]
    assert np.array_equal(r["velocity"][-1], s.probe(cells)["velocity"])
    with pytest.raises(IndexError, match="outside"):
        s.probe([(256, 0)])  # outside the finest grid
