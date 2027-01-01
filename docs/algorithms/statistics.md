# Spectra, PDFs and time series

Source: `python/lattiflow/post.py`

[← index](README.md) · operators: [derivatives.md](derivatives.md) ·
integrals, Nusselt, time averages: [reductions.md](reductions.md) ·
guide: [post-guide.md §7](../post-guide.md#7-spectra-pdfs-and-time-signals)

Statistics that need a whole field at once (Fourier transforms, histograms)
are done in Python with NumPy, or with CuPy when the array is a CuPy array
(then they stay on the GPU). There is no C++ FFT dependency. The functions
act on arrays; `Solver` methods of the same name (`sim.fft`,
`sim.energy_spectrum`, `sim.scalar_spectrum`, `sim.pdf`, `sim.joint_pdf`,
`sim.skewness`, `sim.flatness`, `sim.monitor`) pick the fluid cells and the
periodic axes of the solver.

```{image} ../pictures/post_map.png
:alt: Six cards. After a run: a new field such as the vorticity, a number such as the mean or the largest value, a profile from wall to wall, a spectrum. During a run, to be asked for before it starts: a mean over time, a signal in time and its frequency
:width: 100%
:target: ../_images/post_map.png
```

*What a run can tell you, and the call for each. The small plots are sketches of a made-up
flow. Click the picture to enlarge it.*

## Fourier transforms — `fft`, `wavenumbers`, `periodic_axes`

`fft(f, axes)` is `fftn(f, axes, norm="forward")`: the coefficient of
wavenumber **k** is the mean of $f\,e^{-i\mathbf k\cdot\mathbf x}$, so
Parseval reads

$$ \overline{|f|^2} = \sum_{\mathbf k} |\hat f_{\mathbf k}|^2 . $$

`wavenumbers(n, dx)` gives $k = 2\pi m/(n\,\Delta x)$ in FFT order.

`periodic_axes(sim)`: the axes along which the flow wraps around (some cell
of the first plane and its periodic neighbour in the last plane are both
fluid). A channel with walls on y is periodic in x only.

**Non-periodic axes.** A discrete Fourier transform treats the data as
periodic. Along a wall-bounded axis the two ends differ, the jump spreads
over all wavenumbers (leakage) and the spectrum decays like $k^{-2}$
whatever the flow. The solver methods therefore transform only the periodic
axes and **average the spectrum over the others** (a channel gives
$E(k_x)$ averaged over y). To analyse a non-periodic direction, window the
data first (e.g. `np.hanning`) or use a basis that fits the walls.

## Energy and scalar spectra — `energy_spectrum`, `scalar_spectrum`

For a velocity field `u` of shape `(dim, *shape)`:

$$ E(k)\,\Delta k = \tfrac12 \sum_{\mathbf k \in \text{bin}(k)} \sum_i |\hat u_{i,\mathbf k}|^2, \qquad
\sum_k E(k)\,\Delta k = \tfrac12\overline{|\mathbf u|^2}, $$

with averages over the non-transformed axes. `axis=None` bins $|\mathbf k|$
in shells of width $\Delta k = 2\pi/L_{\max}$ centred on $m\Delta k$;
`axis=a` gives the 1D spectrum $E(k_a)$, $k_a \ge 0$ (both signs folded,
$\Delta k = 2\pi/L_a$). The kinetic energy is
`sum(E) * dk * num_cells` = `sim.kinetic_energy()` in a periodic box
(tested). `scalar_spectrum` is the same for one component; the solver
method subtracts the mean, so `sum(E) * dk` is half the variance.

## Frequencies — `time_spectrum`, `dominant_frequency`, `strouhal`

`time_spectrum(signal, dt, nperseg)` is the one-sided power spectral density
of the mean-removed signal (cycles per unit time): `scipy.signal.welch`
(Hann windows, half overlap) when SciPy is installed, else one
Hann-windowed periodogram. `dominant_frequency` takes the highest peak
above f = 0 and refines it with a parabola through the log power of the
peak and its two neighbours (accurate to a small fraction of the frequency
step 1/(n dt)). `strouhal(signal, dt, L, U)` $= fL/U$, e.g. from the lift
coefficient behind a cylinder.

## PDFs and moments — `pdf`, `joint_pdf`, `skewness`, `flatness`

`pdf(values, bins, range, region)` returns bin centres and the density
(`histogram(density=True)`), so $\sum p\,\Delta = 1$ over the binned range.
`joint_pdf(a, b, ...)` does the same in 2D. `skewness` =
$\langle f'^3\rangle/\sigma^3$, `flatness` = $\langle f'^4\rangle/\sigma^4$ (3
for a Gaussian, 1.8 for a uniform distribution). `region` is a boolean mask;
the solver methods use the fluid cells and an optional box or mask.

## Time series — `TimeSeries`, `Solver.monitor`

`TimeSeries(sim, name=function, ...)` evaluates each function (no
arguments, returns a number) at `record()`; `run(steps, every)` runs and
records; `ts[name]`, `ts.time_step` are NumPy arrays; `save(path)` writes
CSV. Native diagnostics (`sim.kinetic_energy`, `sim.nusselt`, `sim.max`,
...) are cheap to record because they reduce on the device.

## Tests

`python/tests/test_postprocess.py`: FFT peak at the right wavenumber,
Parseval on a Taylor–Green field (shell and 1D spectra sum to the kinetic
energy to 1e-12), slope −5/3 of a synthetic spectrum, the periodic-axis
detection of a channel; Gaussian and uniform PDFs (integral 1, skewness,
flatness), joint PDF normalisation, wall cells left out; dominant frequency
and Strouhal number of a noisy sine.
