# Plotting

The module `lattiflow.viz` draws 2D fields with
[Matplotlib](https://matplotlib.org): speed, vorticity, streamlines, scalar
fields, a convergence history and an animation. Matplotlib is optional and is
installed with

```bash
pip install lattiflow[viz]
```

`import lattiflow` does not import Matplotlib; the first plot does. Without
Matplotlib a plot stops with an error that names the command above.

```python
import lattiflow as lf
from lattiflow import geometry, viz

sim = lf.Solver((240, 80), tau=0.8)
wall = sim.add_boundary("wall")
inlet = sim.add_boundary("velocity", velocity=(0.01, 0.0))
outlet = sim.add_boundary("pressure_extrapolated", density=1.0)
ids = geometry.channel(sim.shape, wall, inlet, outlet)
ids[geometry.circle(sim.shape, (60, 40), 12)] = wall
sim.geometry = ids
sim.run(2000)

fig, ax = viz.plot_speed(sim.velocity())
fig.savefig("speed.png", dpi=150)
```

## 1. Conventions

- Fields are indexed as the solver returns them: a scalar `a[x, y]` of shape
  `(nx, ny)`, a velocity `u[component, x, y]` of shape `(2, nx, ny)`. In the
  plot x runs to the right and y upwards.
- Each function returns what it made: `(fig, ax)`, or the animation. None of
  them opens a window. Save with `fig.savefig(...)`, or call
  `matplotlib.pyplot.show()` yourself.
- Pass `ax=` to draw into axes of your own: to put several plots in one
  figure, or one plot over another.
- `dx` is the cell size, for the axes. The default 1 counts cells; with
  `lattiflow.Simulation`, pass `dx=sim.units.dx` for metres.
- Of a 3D field plot a slice: `sim.velocity()[:2, :, :, nz // 2]` is the
  in-plane velocity in the middle x–y plane.

| Function | Draws | Returns |
|---|---|---|
| `plot_speed(u)` | colour map of the speed | `(fig, ax)` |
| `plot_vorticity(u, limit=None)` | colour map of the vorticity, zero in the middle of the scale | `(fig, ax)` |
| `plot_streamlines(u, density=1.0, color="black")` | streamlines | `(fig, ax)` |
| `plot_scalar(a, label="")` | colour map of any scalar field | `(fig, ax)` |
| `plot_convergence(residuals, steps=None, label=None)` | residual against the time step, logarithmic | `(fig, ax)` |
| `animate(frames, interval=50)` | animation of a list of scalar fields | `FuncAnimation` |
| `vorticity(u, dx=1.0)` | nothing: computes `dv/dx − du/dy` | array `(nx, ny)` |

## 2. Speed and streamlines

`plot_streamlines` draws only the lines, so it goes over another plot:

```python
import matplotlib.pyplot as plt

import numpy as np

u = sim.velocity()
u = np.ma.masked_where(np.broadcast_to(sim.geometry != 0, u.shape), u)   # leave the solid blank

fig, ax = plt.subplots(figsize=(8, 3.2))
viz.plot_speed(u, ax=ax)
viz.plot_streamlines(u, ax=ax, density=1.2, color="white")
fig.savefig("streamlines.png", dpi=110, bbox_inches="tight")
```

Cells masked in a NumPy masked array stay blank in every plot, and no
streamline enters them. Without the mask the solid has the colour of zero
speed.

![Figure 1](viz/streamlines.png)

*Figure 1. Speed and streamlines of a slow flow through a bed of grains
(made with `geometry.porous_media`, porosity 0.73 inside the bed; inlet on the left at 0.002
cells per step). Script: [`docs/viz/make_figures.py`](viz/make_figures.py).*

## 3. Vorticity

`viz.vorticity(u, dx=1.0)` returns `dv/dx − du/dy` with central differences
(one-sided at the edges of the array); `plot_vorticity` plots it with a
colour scale that has zero in the middle.

```python
fig, ax = viz.plot_vorticity(sim.velocity(), limit=0.01)
fig.savefig("vorticity.png", dpi=150)
```

By default the colours span the largest magnitude in the field. That is
usually the thin layer on a wall, many times stronger than a wake, so the
wake comes out pale: give `limit` to set the range to `−limit .. limit`.

![Figure 2](viz/vorticity.png)

*Figure 2. Vorticity behind a cylinder in a channel at Reynolds number 100
(`limit=0.01`). Script: [`docs/viz/make_figures.py`](viz/make_figures.py).*

`viz.vorticity` is plain NumPy and knows neither walls nor periodic sides.
`sim.vorticity()` does (one-sided differences next to walls, wrap across
periodic sides) and computes on the device; away from walls and edges the two
agree to round-off. Pass its result to `plot_scalar` if you prefer it:

```python
fig, ax = viz.plot_scalar(sim.vorticity(), label="vorticity", cmap="RdBu_r")
```

## 4. Scalar fields

`plot_scalar` plots any array of shape `(nx, ny)`: density, pressure,
temperature, a phase field, a mask.

```python
fig, ax = viz.plot_scalar(sim.density() - 1.0, label="density − 1")
fig, ax = viz.plot_scalar(sim.geometry != 0, label="solid", cmap="gray_r")
```

## 5. Convergence

To see whether a flow has become steady, record how much the velocity changes
between checks and plot it:

```python
steps, residuals = [], []
u = sim.velocity()
for _ in range(20):
    sim.run(250)
    new = sim.velocity()
    steps.append(sim.time_step)
    residuals.append(np.abs(new - u).max())      # largest change in 250 steps
    u = new

fig, ax = viz.plot_convergence(residuals, steps)
fig.savefig("convergence.png", dpi=150)
```

![Figure 3](viz/convergence.png)

*Figure 3. Largest change of the velocity in 250 steps for the flow of
Figure 1. Script: [`docs/viz/make_figures.py`](viz/make_figures.py).*

A straight line on this plot is an exponential approach to the steady state.
To compare runs, call `plot_convergence` again with the same `ax` and a
`label` for each.

## 6. Animation

Collect one scalar field per frame and pass the list to `animate`. It
returns Matplotlib's `FuncAnimation`; keep it in a variable and save it.

```python
frames = []
for _ in range(20):
    sim.run(100)
    frames.append(viz.vorticity(sim.velocity()))

animation = viz.animate(frames, label="vorticity", cmap="RdBu_r", interval=50)
animation.save("wake.gif")            # .mp4 needs ffmpeg
```

One colour scale covers all frames. In a notebook,
`IPython.display.HTML(animation.to_jshtml())` shows it inline.

## 7. Arrays on the device

The functions also take the arrays of `sim.device_array(...)` and CuPy or
torch arrays, and copy them to the host only for the plot:

```python
fig, ax = viz.plot_speed(sim.device_array("velocity"))
```

On a CPU solver `device_array` returns host memory and nothing is copied. On
a GPU solver wrap the array first (`cupy.from_dlpack(sim.device_array("velocity"))`),
as for any other use of it; `viz` then calls `.get()`. `animate` copies every
frame when it is called, because the solver reuses the buffer of
`device_array` for the next call.

## 8. Tests and figures

```bash
python -m pytest -q python/tests/test_viz.py     # needs Matplotlib; skipped without it
python docs/viz/make_figures.py                  # rewrites the three figures (about a minute, CPU)
```

The tests use the `Agg` backend (no window). They check that each function
returns its figure and axes, the orientation of the image, the vorticity of a
solid-body rotation (2Ω) and of a shear flow (−S) to round-off, agreement with
`sim.vorticity()`, the device arrays, the error without Matplotlib, and every
example in the docstrings.
