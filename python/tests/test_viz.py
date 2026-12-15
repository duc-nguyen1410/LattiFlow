"""lattiflow.viz: Matplotlib helpers (docs/viz-guide.md). Agg backend: no window."""
import doctest
import subprocess
import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import lattiflow  # noqa: E402
from lattiflow import viz  # noqa: E402

NX, NY = 48, 30


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def centres():
    return np.meshgrid(np.arange(NX) + 0.5, np.arange(NY) + 0.5, indexing="ij")


def vortex():
    x, y = centres()
    kx, ky = 2 * np.pi / NX, 2 * np.pi / NY
    return 0.05 * np.stack([np.sin(kx * x) * np.cos(ky * y) / kx, -np.cos(kx * x) * np.sin(ky * y) / ky])


def test_vorticity_of_solid_body_rotation():
    x, y = centres()
    rate = 0.01
    u = np.stack([-rate * (y - 11.0), rate * (x - 20.0)])
    w = viz.vorticity(u)
    assert w.shape == (NX, NY)
    np.testing.assert_allclose(w, 2 * rate, rtol=1e-12)
    np.testing.assert_allclose(viz.vorticity(u, dx=0.5), 4 * rate, rtol=1e-12)


def test_vorticity_of_shear_flow():
    x, y = centres()
    shear = 0.003
    np.testing.assert_allclose(viz.vorticity(np.stack([shear * y, 0 * y])), -shear, rtol=1e-12)
    np.testing.assert_allclose(viz.vorticity(np.stack([0 * x, shear * x])), shear, rtol=1e-12)


def test_vorticity_matches_the_solver():
    sim = lattiflow.Solver((NX, NY), tau=0.8)
    sim.set_fields(1.0, vortex() * 0.1)
    inner = (slice(1, -1), slice(1, -1))     # the solver wraps the periodic sides, NumPy does not
    np.testing.assert_allclose(viz.vorticity(sim.velocity())[inner], sim.vorticity()[inner],
                               atol=1e-12)


def is_fig_ax(result):
    fig, ax = result
    return isinstance(fig, Figure) and isinstance(ax, Axes) and ax.figure is fig


def test_field_plots_return_figure_and_axes():
    u = vortex()
    assert is_fig_ax(viz.plot_speed(u))
    assert is_fig_ax(viz.plot_vorticity(u))
    assert is_fig_ax(viz.plot_streamlines(u))
    assert is_fig_ax(viz.plot_scalar(np.hypot(*u), label="speed"))
    assert is_fig_ax(viz.plot_vorticity(np.zeros((2, NX, NY))))    # nothing to scale by


def test_image_orientation_and_extent():
    a = np.zeros((NX, NY))
    a[40, 5] = 1.0                                   # x = 40.5, y = 5.5
    fig, ax = viz.plot_scalar(a, dx=0.5)
    image = ax.images[0]
    assert image.get_array().shape == (NY, NX)       # rows are y
    assert image.get_array()[5, 40] == 1.0
    assert tuple(image.get_extent()) == (0, NX * 0.5, 0, NY * 0.5)
    assert image.origin == "lower"


def test_masked_cells_stay_blank():
    u = vortex()
    solid = np.zeros((NX, NY), dtype=bool)
    solid[10:20, 5:15] = True
    masked = np.ma.masked_where(np.broadcast_to(solid, u.shape), u)
    fig, ax = viz.plot_speed(masked)
    np.testing.assert_array_equal(np.ma.getmaskarray(ax.images[0].get_array()), solid.T)
    assert is_fig_ax(viz.plot_streamlines(masked, ax=ax))


def test_plots_draw_into_given_axes():
    u = vortex()
    fig, ax = plt.subplots()
    assert viz.plot_speed(u, ax=ax) == (fig, ax)
    assert viz.plot_streamlines(u, ax=ax, color="white") == (fig, ax)
    assert len(ax.images) == 1 and len(ax.collections) >= 1
    fig.canvas.draw()


def test_convergence_plot():
    steps = np.arange(0, 2000, 100)
    fig, ax = viz.plot_convergence(1e-2 * np.exp(-steps / 300), steps, label="a")
    assert is_fig_ax((fig, ax))
    assert ax.get_yscale() == "log"
    viz.plot_convergence([1e-1, 1e-2, 1e-3], ax=ax, label="b")
    assert len(ax.lines) == 2
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), steps)
    np.testing.assert_array_equal(ax.lines[1].get_xdata(), [0, 1, 2])


def test_animation(tmp_path):
    x, y = centres()
    frames = [np.sin(2 * np.pi * (x - 4 * t) / NX) for t in range(5)]
    animation = viz.animate(frames, label="wave", interval=40)
    assert isinstance(animation, FuncAnimation)
    animation.save(tmp_path / "wave.gif")
    assert (tmp_path / "wave.gif").stat().st_size > 1000
    with pytest.raises(ValueError):
        viz.animate([])


def test_device_arrays_are_accepted(tmp_path):
    """The DLPack arrays of Solver.device_array plot like NumPy arrays (CPU memory;
    an array in GPU memory must be wrapped first, e.g. with CuPy)."""
    sim = lattiflow.Solver((NX, NY), tau=0.8, device="cpu")
    sim.set_fields(1.0, vortex() * 0.1)
    sim.run(5)
    u = sim.device_array("velocity")
    assert not isinstance(u, np.ndarray)
    np.testing.assert_array_equal(viz.vorticity(u), viz.vorticity(sim.velocity()))
    assert is_fig_ax(viz.plot_speed(u))
    assert is_fig_ax(viz.plot_vorticity(u))
    assert is_fig_ax(viz.plot_streamlines(u))
    assert is_fig_ax(viz.plot_scalar(sim.device_array("density")))
    # animate copies: the solver overwrites its device buffer at the next call
    first = sim.density().copy()
    animation = viz.animate([sim.device_array("density")])
    sim.run(50)
    sim.device_array("density")
    animation.save(tmp_path / "density.gif")
    np.testing.assert_array_equal(plt.gcf().axes[0].images[0].get_array(), first.T)


def test_wrong_shapes_are_refused():
    with pytest.raises(ValueError, match=r"\(2, nx, ny\)"):
        viz.plot_speed(np.zeros((3, 8, 8, 8)))
    with pytest.raises(ValueError, match=r"\(nx, ny\)"):
        viz.plot_scalar(np.zeros((8, 8, 8)))


def test_missing_matplotlib_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    for call in (lambda: viz.plot_scalar(np.zeros((4, 4))), lambda: viz.animate([np.zeros((4, 4))]),
                 lambda: viz.plot_convergence([1.0, 0.1])):
        with pytest.raises(ImportError, match=r"pip install lattiflow\[viz\]"):
            call()
    viz.vorticity(np.zeros((2, 4, 4)))   # no plot, no Matplotlib needed


def test_importing_lattiflow_does_not_import_matplotlib():
    code = ("import sys, lattiflow, lattiflow.viz, lattiflow.geometry; "
            "sys.exit(int('matplotlib' in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_docstring_examples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)              # the examples save their figures here
    result = doctest.testmod(viz)
    assert result.attempted > 20 and result.failed == 0
    assert (tmp_path / "wave.gif").exists() and (tmp_path / "speed.png").exists()
