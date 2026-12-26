# Turbulent channel at Re_τ = 180

Fully developed turbulent flow between two walls, driven by a uniform force.
The mean velocity and the Reynolds stresses are compared with the spectral
simulation of Moser, Kim & Mansour (1999) at $Re_\tau = 178.12$. With 64
cells across half the distance of the walls the mean velocity is within
0.30 $u_\tau$ of the reference everywhere. The peak of the streamwise
intensity is 6 % too high, and a finer grid does not bring it down.

![Mean velocity, root-mean-square velocities and Reynolds shear stress in wall units for 48 and 64 cells across half the channel, with the spectral simulation](channel_re180.png)

*(a) Mean velocity. (b) Root-mean-square values of the three velocity
components. (c) Reynolds shear stress. Black: the spectral simulation. Drawn
by the second command under [Draw the figure](#draw-the-figure) from the CSV
files beside this page.*

![Streamwise velocity of the turbulent channel at one time, in a plane parallel to the walls near the lower wall and in a plane across the flow](channel_re180_snapshot.png)

*The flow at one time, $t = 8.00\ \delta / u_\tau$: the streamwise velocity
in $u_\tau$ on a fixed range of 0 to 20 (the largest value in the box is
21.1). (a) In the plane parallel to the walls at $y^+ = 13.9$ above the
lower wall: long streaks of slow fluid (blue, down to 2.1) between faster
fluid (up to 16.4). (b) In a plane across the flow: slow fluid leaves both
walls in plumes. **This picture is from a coarser and shorter run than the
results of this page**: 32 cells across $\delta$ (200 × 64 × 100 cells of
5.57 wall units), BGK, double precision, on the workstation GPU, made for the
picture only. In it the wall shear stress stayed between 0.93 and 1.06 at
both walls from $t = 3.5$ on, and the bulk velocity still rose slowly (16.03
at $t = 6$, 16.09 at $t = 8$). The profiles and numbers of this page come
from the runs with 48 and 64 cells. Made by the two commands under
[Draw a snapshot](#draw-a-snapshot).*

## Problem formulation

Two walls at rest lie at the distance $2 \delta$. A uniform force per unit
mass $f$ drives the flow along $x$. The flow is periodic along $x$ and along
$z$, across the flow; $y$ points from wall to wall. In the mean the force
balances the shear stress at the two walls, so it fixes the friction velocity
$u_\tau = \sqrt{\tau_w / \rho}$:

$$
f = \frac{u_\tau^2}{\delta}, \qquad Re_\tau = \frac{u_\tau\, \delta}{\nu} .
$$

With lengths in $\delta$, velocities in $u_\tau$ and times in
$\delta / u_\tau$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re_\tau}\, \nabla^2 \mathbf u + \mathbf e_x, \qquad
\nabla \cdot \mathbf u = 0, \qquad
\mathbf u = 0 \ \text{at}\ y = 0 \ \text{and}\ y = 2 .
$$

A distance from the wall in wall units is $y^+ = y\, Re_\tau$.

| | |
|---|---|
| Domain | $6.25 \times 2 \times 3.125$ in $\delta$ (`--length`, `--width`): periodic along $x$ and $z$ |
| Faces `y-`, `y+` | walls at rest, $\mathbf u = 0$ |
| Grid | 48 or 64 cells across $\delta$ (`--cells`): 300 × 96 × 150 or 400 × 128 × 200 cells, lattice D3Q19 (the default in 3D). The cell is a cube of 3.71 or 2.78 wall units |
| Collision | BGK (`--collision`), double precision |
| Reynolds number | $Re_\tau = 178.12$, the value of the reference |
| Viscosity | $\nu = 1 / Re_\tau$, the coefficient in front of $\nabla^2 \mathbf u$ |
| Force | `set_body_force(acceleration=(1, 0, 0))`: the term $\mathbf e_x$ |
| `ref_length`, `ref_velocity`, density | 1, 18.3, 1: the half distance $\delta$, the expected velocity at the centre in $u_\tau$, and the density |
| Lattice velocity of `ref_velocity` | 0.08 (`--lattice-velocity`): Mach number 0.139 at the centre |
| Initial state | a mean profile of the turbulent shape plus disturbances without divergence, at most 4 $u_\tau$ (`--disturbance`), zero at the walls |
| Length of the run | 25 $\delta / u_\tau$ to forget the start (`--spinup`), then 30 $\delta / u_\tau$ of averaging (`--average`) |

The calls that set this up:

```{literalinclude} channel_re180.py
:language: python
:start-at: n, nu = args.cells, 1.0 / RE_TAU
:end-before: h, turnover = 1.0 / n
```

### What is measured

After the spin-up the solver averages the velocity and its products on the
device (`sim.solver.start_averaging`, `time_average`, `reynolds_stress`, in
lattice units), about 300 samples per $\delta / u_\tau$. At the end the script
averages over $x$ and $z$ and over the two halves of the channel. It writes
the mean velocity $U(y)$ and the stresses $\langle uu \rangle$,
$\langle vv \rangle$, $\langle ww \rangle$, $\langle uv \rangle$ of the
fluctuations, all in $u_\tau$.

## Reference

Moser, Kim & Mansour (1999): a spectral simulation, with Fourier modes along
$x$ and $z$ and Chebyshev polynomials along $y$ (the method of Kim, Moin &
Moser 1987), in a box $4 \pi \delta$ long and $4 \pi \delta / 3$ wide. Their
files `chan180.means` and `chan180.reystress` hold the profiles. Read from
the files: $Re_\tau = 178.12$, the velocity at the centre is 18.301, the
largest $\langle uu \rangle$ is 7.066 at $y^+ = 15.3$, and the largest
$-\langle uv \rangle$ is 0.723 at $y^+ = 30.0$.

**The two files are not in the repository.** They were downloaded from a
public copy of the data, and the repository holds no copy. The figure above
was drawn with copies outside the repository. To compare your own runs, get
the two files and give their folder with `--reference`; without them the
script draws the runs alone.

The box of this page, $6.25\, \delta$ by $3.125\, \delta$, is half as long as
the box of the reference and three quarters as wide.

## Result

Both runs used BGK in double precision with LattiFlow 0.3.1 on a GPU,
averaged from $t = 25$ to $t = 55\ \delta / u_\tau$ (9150 samples).

| Quantity | Reference | 48 cells across $\delta$ | 64 cells across $\delta$ |
|---|---|---|---|
| Mean velocity at the centre | 18.301 | 18.168 (−0.73 %) | 18.204 (−0.53 %) |
| Largest difference of the mean velocity, in $u_\tau$ | | 0.481 at $y^+ = 16.7$ | 0.300 at $y^+ = 15.3$ |
| Mean velocity in the first cell | | 1.818 at $y^+ = 1.86$ (reference there 1.843) | 1.381 at $y^+ = 1.39$ (reference there 1.385) |
| Largest $\langle uu \rangle$, the streamwise peak | 7.066 at $y^+ = 15.3$ | 7.465 at $y^+ = 16.7$ (**+5.6 %**) | 7.511 at $y^+ = 15.3$ (**+6.3 %**) |
| Largest $\langle vv \rangle$ | 0.699 | 0.713 (+1.9 %) | 0.715 (+2.2 %) |
| Largest $\langle ww \rangle$ | 1.182 | 1.180 (−0.2 %) | 1.186 (+0.3 %) |
| Largest $-\langle uv \rangle$ | 0.723 at $y^+ = 30.0$ | 0.704 at $y^+ = 31.5$ (−2.6 %) | 0.715 at $y^+ = 32.0$ (−1.2 %) |
| Largest error of the shear stress balance, $\nu\, dU/dy - \langle uv \rangle = 1 - y$ | 0 | 0.023 | 0.017 |
| Largest difference of $U$ between the two halves of the channel | 0 | 0.127 | 0.181 |
| Bulk velocity, mean over the averaging time | | 15.55 | 15.60 |
| Wall shear stress, mean over the averaging time, lower and upper wall | 1 | 1.007 and 1.005 | 1.007 and 1.005 |

The first, second and fourth rows of results and the differences in them are
printed by the script when it draws the figure. The other rows are computed for this page
from the CSV files beside it and the two reference files: the largest values
of each profile, the balance with the formula of the script, and the last two
rows from the time series `channel_re180_n48_series.csv` and
`channel_re180_n64_series.csv`.

What the numbers say, and their limits:

- **The mean velocity agrees and improves with the grid.** The largest
  difference falls from 0.48 to 0.30 $u_\tau$; it lies in the buffer layer
  near $y^+ = 15$. The centre-line velocity is 0.5 % low with 64 cells.
- **The streamwise intensity peak is 6 % too high and does not converge with
  the grid**: +5.6 % with 48 cells and +6.3 % with 64. The cause is open. The
  box, which is smaller than that of the reference, the Mach number of 0.14
  and the D3Q19 lattice are candidates. None of them was tested.
- **The average at 64 cells may not be long enough for that peak.** The
  running value of the largest $\langle uu \rangle$, printed every
  5 $\delta / u_\tau$ of averaging, fell all the time in that run: 8.050,
  7.845, 7.710, 7.632, 7.578, 7.511. With 48 cells it stayed between 7.418
  and 7.500. A longer average was not made, so the +6.3 % carries this
  uncertainty. The two halves of the channel also still differ by 0.13 and
  0.18 $u_\tau$ in the mean velocity.
- **The wall-normal and spanwise intensities** are within 2.2 % and 0.3 % of
  the reference at their largest values, and the Reynolds shear stress is 1.2 %
  low at its largest value with 64 cells.
- **The profiles of the two runs were corrected after the runs.** The runs
  were made with an earlier version of the script, which counted the layer of
  boundary cells below the lower wall as the first row of fluid, so every
  value sat one cell too far from the wall. In the stored CSV files that row
  is removed and $y$ is moved back by one cell (the first line of each file
  says so). The script is corrected and was checked in a short run with 8
  cells; the two long runs were not repeated with it. The line "shear stress
  balance" that the two long runs printed used the shifted rows and is not
  valid; the balance in the table is computed from the corrected files.
- **The relaxation times are close to 1/2** (0.50353 and 0.50471), and
  LattiFlow prints a warning about it. BGK stayed stable in both runs.
- Only BGK on the D3Q19 lattice in double precision and one box were run.

## Run time

| Cells across $\delta$ | Grid | Steps | Wall time | Hardware | Number from |
|---|---|---|---|---|---|
| 48 | 300 × 96 × 150 | 603 900 | 1592 s (27 min) | an NVIDIA A30 (24 GB), double precision | last lines of the run |
| 64 | 400 × 128 × 200 | 805 200 | 5317 s (89 min) | an NVIDIA A30 (24 GB), double precision | last lines of the run |

The times include the spin-up, the averaging and a line of monitoring every
$0.25\ \delta / u_\tau$, which copies the velocity field from the device. No
other code was timed on this case.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The runs of this page
were made on a GPU.

```bash
python docs/turbulence/channel_re180.py --cells 48 --device gpu --out .
python docs/turbulence/channel_re180.py --cells 64 --device gpu --out .
```

A short check on a CPU that the script runs (8 cells across $\delta$ and one
$\delta / u_\tau$, a few seconds; far too coarse and too short for a result):

```bash
python docs/turbulence/channel_re180.py --cells 8 --spinup 0.5 --average 0.5 --device cpu --out .
```

Each run writes two files into the folder given with `--out`, here the
current folder: `channel_re180_n<cells>_series.csv` while it runs (`t`, bulk
velocity, wall shear stress at the two walls, rms of $v$) and
`channel_re180_n<cells>.csv` with the profiles (`y`, `y_plus`, `U`, `uu`,
`vv`, `ww`, `uv` and the difference of $U$ between the two halves). Without
`--out` the files go to `docs/turbulence/` and replace the stored ones of the
same grid. `--length` and `--width` times `--cells` must be whole numbers of
cells.

| Option | Default | Meaning |
|---|---|---|
| `--cells` | `64` | cells across $\delta$, half the distance of the walls |
| `--length` | `6.25` | length of the box along the flow, in $\delta$ |
| `--width` | `3.125` | width of the box, in $\delta$ |
| `--spinup` | `25` | time before the averaging starts, in $\delta / u_\tau$ |
| `--average` | `30` | length of the averaging, in $\delta / u_\tau$ |
| `--disturbance` | `4` | largest disturbance at the start, in $u_\tau$ |
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--collision` | `bgk` | `bgk`, `trt`, `mrt` or `hrr` |
| `--lattice-velocity` | `0.08` | the centre-line velocity in lattice units; the Mach number is 1.73 times this |
| `--out DIR` | the folder of the script | folder of the CSV files and the figure |
| `--snapshot FILE` | off | also save the velocity field at the end of the run (`npz`) |
| `--plot` | off | draw the CSV files of `--out`, do not run |
| `--reference DIR` | `docs/turbulence/reference` | folder with `chan180.means` and `chan180.reystress` |

The script prints the set-up that `Simulation` chose, a line of monitoring
every $0.25\ \delta / u_\tau$, a line with the profiles every
5 $\delta / u_\tau$ of averaging, and the number of steps with the time. It
stops by itself if the velocity is not finite or if the disturbances die out
and the flow becomes laminar.

### Draw the figure

The stored profiles of the two runs are beside this page:
[channel_re180_n48.csv](channel_re180_n48.csv) and
[channel_re180_n64.csv](channel_re180_n64.csv), with the time series
[channel_re180_n48_series.csv](channel_re180_n48_series.csv) and
[channel_re180_n64_series.csv](channel_re180_n64_series.csv). The first
command draws the profiles alone. The second adds the spectral simulation and
prints the differences; it needs the two reference files (see
[Reference](#reference)). The picture needs `matplotlib`.

```bash
python docs/turbulence/channel_re180.py --plot
python docs/turbulence/channel_re180.py --plot --reference path/to/folder
```

Both write `channel_re180.png` into `docs/turbulence/`. The first one
replaces the figure of this page with one that has no reference curves. These
are the lines that the second command printed for this page:

```text
reference (spectral DNS): U at the centre 18.301, largest <uu> 7.066 at y+ = 15.3
48 cells across delta: U at the centre 18.168, largest <uu> 7.465 at y+ = 16.7; U against the reference: -0.73 % at the centre, at most 0.481 u_tau (at y+ = 16.7); largest <uu> +5.6 %
64 cells across delta: U at the centre 18.204, largest <uu> 7.511 at y+ = 15.3; U against the reference: -0.53 % at the centre, at most 0.300 u_tau (at y+ = 15.3); largest <uu> +6.3 %
```

### Draw a snapshot

The first command runs 32 cells across $\delta$ to $t = 8$ and saves the
velocity field there (58 560 time steps, 1486 s on the workstation GPU while
other jobs ran; the file has 14 MB). It also writes the two CSV files of that
grid into the current folder. The second command draws the streamwise
velocity in the two planes and writes `channel_re180_snapshot.png` into the
current folder. The script is
[docs/turbulence/channel_snapshot.py](channel_snapshot.py).

```bash
python docs/turbulence/channel_re180.py --cells 32 --spinup 7 --average 1 --device gpu --out . --snapshot channel_t8.npz
python docs/turbulence/channel_snapshot.py channel_t8.npz
```

## References

As the docstring of the script names them:

Moser, Kim & Mansour (1999). *Phys. Fluids* **11**, 943. The spectral
simulation and the files `chan180.means` and `chan180.reystress`.

Kim, Moin & Moser (1987). The numerical method of that simulation.

## See also

- Guides: [physical units](../units-guide.md) for `ref_length` and
  `ref_velocity`; the [post-processing guide](../post-guide.md) for time
  averages and the Reynolds stress.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:class}`lattiflow.runner.Runner`.
- Related: [Taylor–Green vortex at Re = 1600](taylor_green_re1600.md);
  [statistics of decaying turbulence](../examples/statistics.md).
- Source: [docs/turbulence/channel_re180.py](channel_re180.py)
