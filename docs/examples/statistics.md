# Statistics of decaying turbulence

A tour of the post-processing functions on one flow: two-dimensional
turbulence that decays in a periodic box. The script records the kinetic
energy, the enstrophy and the dissipation in time, checks the energy budget,
averages the velocity in time, and at the end computes the vorticity, the Q
criterion, the energy spectrum and the distribution of the vorticity. The
energy and the enstrophy in time are compared with a spectral code (Dedalus).

![Vorticity of two-dimensional turbulence that decays in a periodic box](../statistics.gif)

*Vorticity over the default run (256 × 256 cells), saved with `--gif` (the
second command under [Run it](#run-it)). Red turns anticlockwise and blue
clockwise.*

## Problem formulation

The flow obeys the incompressible Navier–Stokes equations in a square box of
side $L$ that is periodic in both directions, without a force. With lengths in
$L$, velocities in $U$, the largest velocity component at the start, and times
in $L / U$ they read

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re} \nabla^2 \mathbf u, \qquad \nabla \cdot \mathbf u = 0,
  \qquad Re = \frac{U L}{\nu} .
$$

So the script gives $\nu = 1 / Re$ to `lf.Simulation` as the viscosity.

Nothing feeds the flow, so its kinetic energy $E$ falls at the rate of the
dissipation:

$$
\frac{\mathrm d E}{\mathrm d t} = -\int \varepsilon \,\mathrm d V, \qquad
E = \frac12 \int \lvert \mathbf u \rvert^2 \,\mathrm d V, \qquad
\varepsilon = 2 \nu\, S : S,
$$

with $S$ the strain rate. In a periodic box the dissipation is also
$2 \nu$ times the enstrophy $\tfrac12 \int \omega^2\, \mathrm d V$, with
$\omega$ the vorticity. The script checks both statements. The energy is per
unit density.

| | |
|---|---|
| Domain | a square of side 1, periodic in $x$ and $y$; $n$ × $n$ cells, $n$ = 256 (`--n`), lattice D2Q9 |
| Initial state | random vortices: a stream function with random phases and its energy near the wavelength 1/8, the same in every run (fixed seed); density 1 |
| Largest velocity component at the start | 1, which is 0.05 cells per time step |
| Reynolds number | $Re = 25\, n$ = 6400: 25 for each cell along the side |
| Viscosity | $1 / Re$ (relaxation time 0.506 for any $n$) |
| Before the records start | 100 time steps, in which the pressure waves of the start settle |
| Length of the run | 4000 time steps after these (`--steps`), 0.78 $L / U$ |
| Records | energy, enstrophy, dissipation and largest vorticity every 50 time steps |
| Time average | of the velocity, one sample every 10 time steps |

`Simulation` warns that the relaxation time is close to 1/2. The energy budget
below says how well the grid resolves the flow.

The diagnostics are methods of the solver, `solver = sim.solver`, which works
in lattice units; the script converts the numbers with `sim.units`. The
functions of `lattiflow.post` take arrays in any units.

| Step | Call |
|---|---|
| Record numbers in time | `post.TimeSeries(sim, energy=..., enstrophy=..., eps=..., omega_max=...)` holds the series. A callback of `runner.Runner` calls its `record()` every 50 steps, and `save(path)` writes the CSV file. The numbers come from `solver.kinetic_energy()`, `solver.enstrophy()`, `solver.integrate("dissipation")` and `solver.norm("vorticity", np.inf)` |
| Time average | `solver.start_averaging(["velocity"], every=10)`, then `solver.time_average()` and `solver.averaging_samples` |
| Fields at the end | `solver.vorticity()`, `solver.q_criterion()` |
| Spectrum | `post.energy_spectrum(sim.velocity(), dx)` returns the wavenumbers and the energy in each |
| Distribution | `post.pdf(field, bins=60, range=(-6, 6))`, `post.skewness(field)`, `post.flatness(field)` |
| Single numbers | `solver.reynolds_number(l)` with a length in cells; `solver.max("vorticity")` with the place of the maximum |
| File for ParaView | `solver.write_vtk(path, extra=("vorticity", "q_criterion", "liutex", "avg:velocity"))`, in lattice units |

## Reference

There is no published value for this flow: the start is random. The first
check is a run of the same flow with a spectral code; the others are
identities that hold for any flow in a periodic box.

- Dedalus (Burns et al. 2020) solves the same equations from the same start,
  with 256 × 256 Fourier modes. The script is
  [docs/examples/reference/statistics_dedalus.py](reference/statistics_dedalus.py)
  and the energy and the enstrophy of both codes are in
  [statistics_dedalus.csv](reference/statistics_dedalus.csv). In its run the
  energy lost equals the time integral of $2 \nu Z$, with $Z$ the enstrophy, to
  five digits.

- Energy budget: $-\mathrm d E / \mathrm d t$ equals
  $\int \varepsilon\, \mathrm d V$. The script takes the derivative from the
  recorded energy and prints the mean of
  $\lvert \mathrm d E / \mathrm d t + \varepsilon \rvert / \varepsilon$. The
  [post-processing guide](../post-guide.md), section 4.3, uses this number as
  a test of the resolution: a gap of more than a few percent tells that the
  small scales are under-resolved.
- $2 \nu$ times the enstrophy over the dissipation is 1
  ([post-processing guide](../post-guide.md), section 4.2).
- Parseval: the sum of the energy spectrum is the kinetic energy. The script
  prints the ratio, which is 1 to round-off.
- A Gaussian distribution has the flatness 3.

## Result

![Vorticity at the end of the run, with the energy spectrum, the distribution of the vorticity and the energy budget](../statistics.png)

*The picture that the script saves, `build/media/statistics/statistics.png`,
from the default command on a CPU. Left: the vorticity at the end of the run,
after 4100 time steps; the colour range ends at the 99th percentile of its
magnitude. Then the energy spectrum with a line of slope $k^{-3}$, the
distribution of the vorticity with a Gaussian, and the two sides of the energy
budget in time.*

| Number | Default, 256 × 256, 4000 steps | Short run of the test, `--n 64 --steps 400` | Exact |
|---|---|---|---|
| Kinetic energy at the first and the last record, in $U^2 L^2$ | 0.070394 and 0.055522, over 3950 steps | 0.066263 and 0.050618, over 350 steps | |
| Energy budget: mean of $\lvert \mathrm d E / \mathrm d t + \varepsilon \rvert / \varepsilon$ | 1.54 × 10⁻² | 1.41 × 10⁻¹ | 0 |
| $2 \nu$ enstrophy over the dissipation | 0.999564 | 0.999017 | 1 |
| Parseval ratio | 1.000000000000 | 1.000000000000 | 1 |
| Reynolds number $u_{rms}\, l / \nu$ with $l = L / 8$ at the end | 267 | 64 | |
| Vorticity: skewness and flatness | 0.029 and 3.86 | −0.114 and 3.33 | Gaussian: 0 and 3 |
| Cells with $Q > 0$ | 38 % | 41 % | |
| Samples in the time average; largest mean velocity component, in $U$ | 400; 0.7116 | 40; 0.8009 | |
| Number from | own run, CPU | own run, CPU | |

In the default run the energy falls by 21 % (computed here from the two
values), and the two sides of the energy budget agree to 1.5 % on average.
On the coarse grid of the test the gap is 14 %: by the guide, its small
scales are under-resolved.

Against Dedalus, default case:

| Number | LattiFlow | Dedalus | Difference at the end | Largest difference over the run |
|---|---|---|---|---|
| Kinetic energy at $t = 0.80\, L / U$ | 0.055522 | 0.055697 | −0.31 % | 0.36 % |
| Enstrophy at the same time | 41.02 | 41.69 | −1.59 % | 2.11 % |
| Energy lost over the time integral of $2 \nu Z$ | 1.014 | 1.00000 | | |

## Run time

Times measured for this case, with the source of each.

| Run | Hardware | Wall time | Number from |
|---|---|---|---|
| Default | not stated | 5 s | card of the [examples page](index.md), `examples/README.md` |
| Default, whole script | a GPU, on 15 December 2026 | 3 s | own run |
| The reference with Dedalus, 256 × 256 modes | one core of a CPU, while other jobs ran | 246 s | own run |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow.

```bash
python examples/statistics.py
```

The same on a GPU, with the animation shown above:

```bash
python examples/statistics.py --gif statistics.gif --device gpu
```

The comparison with Dedalus reads the records of the first command (it needs
[Dedalus 3](https://dedalus-project.org)):

```bash
OMP_NUM_THREADS=1 python docs/examples/reference/statistics_dedalus.py --series build/media/statistics/series.csv
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--n` | `256` | cells along each side of the box; the Reynolds number is 25 for each |
| `--steps` | `4000` | time steps after the first 100 |
| `--gif PATH` | off | also save an animation of the vorticity |

This is the output of the default command, from the run in the table
above:

```text
lattiflow.Simulation(x=(0, 1), y=(0, 1) m, cells=(256, 256), Units(dx=0.00390625 m, dt=0.000195313 s, rho0=1 kg/m^3, tau=0.506, lattice velocity=0.05 (Mach 0.0866), Re=6400), device='cpu')
energy 7.0394e-02 -> 5.5522e-02 over 3950 steps
energy budget: mean |dE/dt + eps| / eps = 1.54e-02
periodic box: 2 nu enstrophy / eps = 0.999564
Reynolds number u_rms l / nu with l = L / 8: 267
Parseval: sum(E) dk / kinetic energy = 1.000000000000
vorticity: skewness 0.029, flatness 3.86 (Gaussian: 3)
Q > 0 in 38 % of the cells; max |omega| at (139, 45)
400 samples averaged; max |<u>| = 7.116e-01
wrote build/media/statistics/flow.vti and build/media/statistics/series.csv
saved build/media/statistics/statistics.png
```

It writes three files under `build/media/statistics/`: `flow.vti` for
ParaView with the vorticity, the Q criterion, the Liutex field and the mean
velocity next to the usual fields; `series.csv` with the records in time; and
`statistics.png`.

## References

Burns, K. J., Vasil, G. M., Oishi, J. S., Lecoanet, D. & Brown, B. P. (2020).
Dedalus: A flexible framework for numerical simulations with spectral methods.
*Physical Review Research* **2**, 023068.
[doi:10.1103/PhysRevResearch.2.023068](https://doi.org/10.1103/PhysRevResearch.2.023068)

## See also

- Guides: [post-processing](../user-guide/post-processing.md) for the
  functions in short; the [post-processing guide](../post-guide.md) for the
  method behind each: gradients (section 2), vortex criteria (3), energy and
  dissipation (4), time averages (6), spectra and distributions (7), VTK
  output (8); [ParaView output](../user-guide/paraview-output.md).
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:class}`lattiflow.post.TimeSeries`,
  {py:func}`lattiflow.post.energy_spectrum`, {py:func}`lattiflow.post.pdf`,
  {py:class}`lattiflow.runner.Runner`; the methods of `lattiflow.Solver` are in
  the [Python reference](../api/python.md).
- Related: [Taylor–Green turbulence](taylor_green_turbulence.md), a
  three-dimensional flow that decays, with four collision models.
- Source: [examples/statistics.py](../../examples/statistics.py)
