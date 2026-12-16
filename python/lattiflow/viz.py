"""Plots of 2D fields with Matplotlib: speed, vorticity, streamlines, scalars,
a convergence history and an animation.

Matplotlib is optional: ``pip install lattiflow[viz]``. It is imported when
the first plot is made, not with ``lattiflow``.

Fields are indexed as the solver returns them: a scalar ``a[x, y]`` of shape
``(nx, ny)``, a velocity ``u[component, x, y]`` of shape ``(2, nx, ny)``. In
the plots x runs to the right and y upwards, and cell ``(i, j)`` covers
``[i, i+1) x [j, j+1)`` times ``dx``. Of a 3D field plot a slice, e.g.
``sim.velocity()[:2, :, :, nz // 2]``.

The arrays may be NumPy arrays, the arrays of ``Solver.device_array`` or
CuPy / torch arrays; they are copied to the host only here, for plotting.
Cells masked in a NumPy masked array are left blank, e.g. the solid:
``numpy.ma.masked_where(sim.geometry != 0, sim.density())``.

Every function returns what it made, ``(figure, axes)`` or the animation, and
never opens a window: call ``fig.savefig(...)`` or ``matplotlib.pyplot.show()``.
Pass ``ax`` to draw into axes of your own, e.g. streamlines over the speed::

    from lattiflow import viz

    fig, ax = viz.plot_speed(sim.velocity())
    viz.plot_streamlines(sim.velocity(), ax=ax, color="white")
    fig.savefig("flow.png", dpi=150)
"""
from __future__ import annotations

import numpy as np

__all__ = ["vorticity", "plot_speed", "plot_vorticity", "plot_streamlines", "plot_scalar",
           "plot_convergence", "animate"]


def _pyplot():
    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError as error:
        raise ImportError("lattiflow.viz needs Matplotlib: pip install lattiflow[viz]") from error
    return plt


def _host(a) -> np.ndarray:
    """NumPy array from a NumPy, CuPy, torch or DLPack array (no copy if it is on the host)."""
    if isinstance(a, np.ndarray):
        return a
    if hasattr(a, "get"):      # CuPy
        return np.asarray(a.get())
    if hasattr(a, "detach"):   # torch
        return a.detach().cpu().numpy()
    if hasattr(a, "__dlpack__"):
        try:
            return np.from_dlpack(a)
        except Exception as error:
            raise TypeError("this array is in GPU memory: wrap it first, "
                            "e.g. cupy.from_dlpack(array)") from error
    return np.asarray(a)


def _scalar(a) -> np.ndarray:
    a = _host(a)
    if a.ndim != 2:
        raise ValueError(f"a 2D field of shape (nx, ny) is needed, got shape {a.shape}")
    return a


def _velocity(u) -> np.ndarray:
    u = _host(u)
    if u.ndim != 3 or u.shape[0] != 2:
        raise ValueError(f"a 2D velocity of shape (2, nx, ny) is needed, got shape {u.shape}")
    return u


def _axes(ax):
    if ax is not None:
        return ax.figure, ax
    return _pyplot().subplots()


def _corner(dx, x, y):
    """Cell size and lower corner of the grid: from the cell-centre coordinates ``x`` and
    ``y`` (1D arrays, as ``Simulation.coordinates()`` and ``load_npz`` give them) if given,
    else ``dx`` and (0, 0)."""
    if x is None and y is None:
        return dx, 0.0, 0.0
    if x is None or y is None:
        raise ValueError("give both x and y (cell-centre coordinates), or neither")
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    dx = float(x[1] - x[0]) if len(x) > 1 else float(y[1] - y[0])
    return dx, float(x[0]) - dx / 2, float(y[0]) - dx / 2


def _image(a, dx, ax, label, x=None, y=None, **options):
    fig, ax = _axes(ax)
    nx, ny = a.shape
    if (x is not None and len(x) != nx) or (y is not None and len(y) != ny):
        raise ValueError(f"x and y must have {nx} and {ny} entries, like the field")
    dx, x0, y0 = _corner(dx, x, y)
    image = ax.imshow(a.T, origin="lower", extent=(x0, x0 + nx * dx, y0, y0 + ny * dx),
                      **options)
    # a colour bar as tall as the image, whatever the shape of the grid
    fig.colorbar(image, ax=ax, label=label, fraction=0.046 * min(1.0, ny / nx), pad=0.03)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig, ax


def vorticity(u, dx: float = 1.0) -> np.ndarray:
    """Vorticity ``dv/dx - du/dy`` of a 2D velocity, shape ``(nx, ny)``.

    Central differences inside, one-sided at the edges of the array. The
    function knows neither walls nor periodic sides; ``Solver.vorticity``
    does, and works on the device.

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import viz
    >>> x, y = np.meshgrid(np.arange(40) + 0.5, np.arange(30) + 0.5, indexing="ij")
    >>> u = np.stack([-0.01 * (y - 15), 0.01 * (x - 20)])    # rotation at 0.01 per step
    >>> w = viz.vorticity(u)
    >>> w.shape, bool(np.allclose(w, 0.02))
    ((40, 30), True)
    """
    u = _velocity(u)
    return np.gradient(u[1], dx, axis=0) - np.gradient(u[0], dx, axis=1)


def plot_speed(u, dx: float = 1.0, ax=None, cmap: str = "viridis", *, x=None, y=None):
    """Colour map of the speed ``|u|`` of a 2D velocity. Returns ``(fig, ax)``.

    dx: cell size, for the axes (default 1: the axes count cells).
    x, y: instead of ``dx``, the cell-centre coordinates along each axis (1D
    arrays, from ``Simulation.coordinates()`` or :func:`lattiflow.runner.load_npz`):
    the axes then show the positions of the domain. The other plot functions
    take them too.

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import viz
    >>> y = np.arange(40) + 0.5
    >>> u = np.zeros((2, 120, 40))
    >>> u[0] = 0.05 * 4 * y * (40 - y) / 40**2                # channel profile
    >>> fig, ax = viz.plot_speed(u)
    >>> fig.savefig("speed.png")
    """
    u = _velocity(u)
    return _image(np.hypot(u[0], u[1]), dx, ax, "speed", x, y, cmap=cmap)


def plot_vorticity(u, dx: float = 1.0, ax=None, cmap: str = "RdBu_r", limit: float | None = None,
                   *, x=None, y=None):
    """Colour map of the vorticity (:func:`vorticity`) of a 2D velocity, with
    zero in the middle of the colour scale. Returns ``(fig, ax)``.

    limit: the colours run from ``-limit`` to ``limit``; default the largest
    magnitude in the field. The thin layers on walls are usually much stronger
    than a wake: give a smaller limit to see the wake.

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import viz
    >>> x, y = np.meshgrid(np.arange(64) + 0.5, np.arange(64) + 0.5, indexing="ij")
    >>> k = 2 * np.pi / 64
    >>> u = 0.05 * np.stack([np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y)])
    >>> fig, ax = viz.plot_vorticity(u)                       # a Taylor-Green vortex
    >>> fig.savefig("vorticity.png")
    """
    w = vorticity(u, _corner(dx, x, y)[0])
    if limit is None:
        limit = float(np.abs(w).max()) or 1.0
    return _image(w, dx, ax, "vorticity", x, y, cmap=cmap, vmin=-limit, vmax=limit)


def plot_streamlines(u, dx: float = 1.0, ax=None, density: float = 1.0, color="black",
                     *, x=None, y=None):
    """Streamlines of a 2D velocity. Returns ``(fig, ax)``.

    density: how closely the lines are drawn (Matplotlib's ``streamplot``).
    With ``ax`` the lines go over an existing plot, e.g. of :func:`plot_speed`.

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import viz
    >>> x, y = np.meshgrid(np.arange(64) + 0.5, np.arange(64) + 0.5, indexing="ij")
    >>> k = 2 * np.pi / 64
    >>> u = 0.05 * np.stack([np.sin(k * x) * np.cos(k * y), -np.cos(k * x) * np.sin(k * y)])
    >>> fig, ax = viz.plot_speed(u)
    >>> fig, ax = viz.plot_streamlines(u, ax=ax, color="white")
    >>> fig.savefig("streamlines.png")
    """
    u = _velocity(u)
    fig, ax = _axes(ax)
    nx, ny = u.shape[1:]
    dx, x0, y0 = _corner(dx, x, y)
    ax.streamplot(x0 + (np.arange(nx) + 0.5) * dx, y0 + (np.arange(ny) + 0.5) * dx, u[0].T,
                  u[1].T, density=density, color=color, linewidth=0.8)
    ax.set_xlim(x0, x0 + nx * dx)
    ax.set_ylim(y0, y0 + ny * dx)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig, ax


def plot_scalar(a, dx: float = 1.0, ax=None, label: str = "", cmap: str = "viridis",
                *, x=None, y=None):
    """Colour map of a 2D scalar field (density, temperature, phase, ...).
    Returns ``(fig, ax)``.

    label: text next to the colour bar.

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import viz
    >>> x, y = np.meshgrid(np.arange(80) + 0.5, np.arange(40) + 0.5, indexing="ij")
    >>> temperature = np.exp(-((x - 40)**2 + (y - 20)**2) / 100)
    >>> fig, ax = viz.plot_scalar(temperature, label="temperature")
    >>> fig.savefig("scalar.png")
    """
    return _image(_scalar(a), dx, ax, label, x, y, cmap=cmap)


def plot_convergence(residuals, steps=None, ax=None, label=None):
    """Residual against the time step, on a logarithmic axis. Returns ``(fig, ax)``.

    residuals: one positive number per check, e.g. the largest change of the
    velocity since the check before. steps: the time step of each check
    (default 0, 1, 2, ...). Call again with the same ``ax`` and a ``label``
    to compare runs.

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import viz
    >>> steps = np.arange(0, 5000, 100)
    >>> residuals = 1e-2 * np.exp(-steps / 400)
    >>> fig, ax = viz.plot_convergence(residuals, steps, label="channel")
    >>> fig.savefig("convergence.png")
    """
    r = _host(residuals).ravel()
    fig, ax = _axes(ax)
    ax.semilogy(np.arange(len(r)) if steps is None else _host(steps), r, label=label)
    ax.set_xlabel("time step")
    ax.set_ylabel("residual")
    ax.grid(True, which="both", alpha=0.3)
    if label is not None:
        ax.legend()
    return fig, ax


def animate(frames, dx: float = 1.0, label: str = "", cmap: str = "viridis",
            interval: int = 50):
    """Animation of a sequence of 2D scalar fields. Returns Matplotlib's
    ``FuncAnimation``; keep it and save it with ``animation.save("flow.gif")``.

    frames: the fields, each of shape ``(nx, ny)``, e.g. the speed or
    :func:`vorticity` after every 100 steps. They are copied when the function
    is called, so the buffer of ``Solver.device_array`` can be passed.
    One colour scale covers all frames. interval: milliseconds per frame.

    Example
    -------
    >>> import numpy as np
    >>> from lattiflow import viz
    >>> x, y = np.meshgrid(np.arange(60) + 0.5, np.arange(30) + 0.5, indexing="ij")
    >>> frames = [np.sin(2 * np.pi * (x - 3 * t) / 60) for t in range(20)]
    >>> animation = viz.animate(frames, label="wave")
    >>> animation.save("wave.gif")
    """
    _pyplot()  # the error that names the extra, if Matplotlib is missing
    from matplotlib.animation import FuncAnimation  # noqa: PLC0415

    frames = [_scalar(f).copy() for f in frames]  # copy() keeps a mask
    if not frames:
        raise ValueError("animate needs at least one frame")
    fig, ax = _image(frames[0], dx, None, label, cmap=cmap,
                     vmin=min(float(f.min()) for f in frames),
                     vmax=max(float(f.max()) for f in frames))
    image = ax.images[0]

    def draw(i):
        image.set_data(frames[i].T)
        return (image,)

    return FuncAnimation(fig, draw, frames=len(frames), interval=interval)
