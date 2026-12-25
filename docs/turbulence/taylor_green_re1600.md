# Taylor–Green vortex at Re = 1600

A periodic box starts from a smooth vortex, which breaks up into turbulence
and decays. The rate at which the kinetic energy is lost is compared with a
pseudo-spectral solution on 512³ modes. With 128³, 256³ and 384³ cells the
peak of that rate differs from the spectral one by −3.7 %, +2.3 % and +0.4 %.

![Loss of kinetic energy and resolved dissipation against time for 128, 256 and 384 cells along each side, with the spectral solution](taylor_green_re1600.png)

*(a) Loss of kinetic energy, $-dE/dt$. (b) Dissipation that the grid
resolves, $2 \nu$ times the enstrophy. Dashed: the pseudo-spectral solution
with 512³ modes. Drawn by the second command under
[Draw the figure](#draw-the-figure) from the CSV files beside this page.*

![Vorticity magnitude of the Taylor–Green vortex at t = 9 in two planes of the box, 128 cells along each side](taylor_green_re1600_snapshot.png)

*The flow at $t = 9.00\, L / V_0$, near the peak of the energy loss: the
magnitude of the vorticity, in $V_0 / L$ on a fixed range of 0 to 12 (the
largest value in the box is 26.8), (a) in the plane $x = \pi L$ and (b) in
the plane $z = \pi L / 2$. From a run with 128³ cells, BGK, double precision
on the workstation GPU, which repeats the first 9 $L / V_0$ of the 128³ run
of this page: the kinetic energy at $t = 9$ is 0.085600 in both. This is the
coarsest grid of the page, and the finest scales in (b) are those of the
grid. Made by the two commands under [Draw a snapshot](#draw-a-snapshot).*

## Problem formulation

This is the test case C3.3 (later C3.5) of the workshops on high-order
methods. The box is periodic in the three directions with the side
$2 \pi L$. The flow starts from

$$
\begin{aligned}
u &= V_0 \sin\frac{x}{L} \cos\frac{y}{L} \cos\frac{z}{L}, \qquad
v = -V_0 \cos\frac{x}{L} \sin\frac{y}{L} \cos\frac{z}{L}, \qquad w = 0, \\
p &= p_0 + \frac{\rho V_0^2}{16}
     \Bigl(\cos\frac{2x}{L} + \cos\frac{2y}{L}\Bigr)
     \Bigl(\cos\frac{2z}{L} + 2\Bigr).
\end{aligned}
$$

The only input is the Reynolds number $Re = V_0 L / \nu = 1600$. With lengths
in $L$, velocities in $V_0$ and times in $L / V_0$ the equations are

$$
\frac{\partial \mathbf u}{\partial t} + \mathbf u \cdot \nabla \mathbf u
  = -\nabla p + \frac{1}{Re}\, \nabla^2 \mathbf u, \qquad
\nabla \cdot \mathbf u = 0 .
$$

The vortices stretch each other, break up near $t = 9\, L / V_0$ and decay.

| | |
|---|---|
| Domain | $0 \le x, y, z \le 2 \pi$: a cube, periodic in the three directions |
| Grid | 128, 256 or 384 cells along each side (`--cells`), lattice D3Q19 (the default in 3D) |
| Collision | BGK (`--collision`), double precision |
| Viscosity | $\nu = 1 / Re = 1 / 1600$, the coefficient in front of $\nabla^2 \mathbf u$ |
| `ref_length`, `ref_velocity`, density | $2 \pi$, 1, 1: the side of the box, the speed $V_0$ and the density |
| Lattice velocity of $V_0$ | 0.05 (`--lattice-velocity`): Mach number 0.087 |
| Initial state | the velocity and the pressure above |
| Length of the run | 20 $L / V_0$ (`--time`) |

The calls that set this up:

```{literalinclude} taylor_green_re1600.py
:language: python
:start-at: n, side = args.cells
:end-before: del u, rho
```

`Simulation.set_velocity` starts with a uniform pressure, which sends out
sound waves. The script therefore gives the velocity and the density of the
start to `sim.solver.set_fields` in lattice units, where the pressure is the
density over 3.

### What is measured

Every $0.05\, L / V_0$ the script records three means over the box:

- the kinetic energy $E = \tfrac12 \langle |\mathbf u|^2 \rangle$;
- the enstrophy $\tfrac12 \langle |\boldsymbol\omega|^2 \rangle$, with the
  vorticity from central differences of the velocity;
- the dissipation rate $2 \nu \langle S_{ij} S_{ij} \rangle$ with the strain
  rate taken from the populations (`eps_moments` in the CSV files).

From $E$ it computes $-dE/dt$ by central differences in time. In an exact
incompressible solution the three rates are equal:
$-dE/dt = 2 \nu \times$ enstrophy $= 2 \nu \langle S_{ij} S_{ij} \rangle$.
On a grid, $-dE/dt$ is the whole loss of energy and $2 \nu \times$ enstrophy
is the part that the resolved velocity field explains. The difference of the
two is dissipation by the numerical method.

## Reference

The reference is the pseudo-spectral solution with 512³ modes that the
workshop gives with the case: the file `spectral_Re1600_512.gdiag` with the
columns $t$, $E$, $-dE/dt$ and enstrophy (van Rees, Leonard, Pullin &
Koumoutsakos 2011, listed under [References](#references)). Read from the
file: the peak of $-dE/dt$ is 0.012858 at $t = 8.97$, and $E = 0.021567$ at
$t = 19.99$.

**The file is not in the repository.** It was downloaded from the data files
of the workshop case, and the repository holds no copy. The figure above was
drawn with a copy outside the repository. To compare your own runs, get the
file and give its path with `--reference`; without it the script draws the
runs alone and still prints their peaks.

## Result

All three runs used BGK in double precision with LattiFlow 0.3.1 on a GPU.

| Cells | Relaxation time | Steps | Peak of $-dE/dt$ | at $t$ | From the spectral peak, 0.012858 at 8.97 | Largest difference of the curve after $t = 1$ | $E$ at $t = 20$ | From the spectral $E$, 0.021567 |
|---|---|---|---|---|---|---|---|---|
| 128³ | 0.50191 | 8 149 | 0.012387 | 8.80 | −3.7 % | 10.8 % of the spectral peak, at $t = 11.60$ | 0.022549 | +4.6 % |
| 256³ | 0.50382 | 16 298 | 0.013156 | 8.95 | +2.3 % | 6.7 %, at $t = 11.15$ | 0.020315 | −5.8 % |
| 384³ | 0.50573 | 24 447 | 0.012908 | 8.95 | +0.4 % | 4.1 %, at $t = 11.35$ | 0.021133 | −2.0 % |

The peaks, the times, the steps and $E$ at the end are in the result line of
each run; the script printed the differences when it drew the figure. The
differences of the curve after $t = 1$ are computed for this page from the
same CSV files and the reference file.

How much of the loss the grid resolves:

| Cells | $2 \nu \times$ enstrophy at the peak of $-dE/dt$ | Share of $-dE/dt$ there | Peak of $2 \nu \times$ enstrophy | Of the spectral peak, 0.012858 | `eps_moments` at the peak of $-dE/dt$ | Ratio to $-dE/dt$ there |
|---|---|---|---|---|---|---|
| 128³ | 0.007847 | 63 % | 0.007894 | 61 % | 0.029121 | 2.35 |
| 256³ | 0.010788 | 82 % | 0.010825 | 84 % | 0.015178 | 1.15 |
| 384³ | 0.011692 | 91 % | 0.011712 | 91 % | 0.013487 | 1.04 |

What the numbers say, and their limits:

- **The peak of the energy loss converges to the spectral value**, but not
  from one side: it is below it with 128³ cells and above it with 256³ and
  384³.
- **A good peak of $-dE/dt$ does not mean a resolved flow.** With 128³ cells
  the peak is within 3.7 %, yet only 63 % of the loss there is dissipation of
  the resolved velocity field; the other 37 % is dissipation by the method.
  With 384³ cells this part is 9 %. Panel (b) of the figure shows it.
- **After the peak the curves differ more than at the peak**: by up to 4.1 %
  of the spectral peak with 384³ cells, near $t = 11$.
- **The dissipation from the populations is too high on these grids**: 2.35,
  1.15 and 1.04 times $-dE/dt$ at the peak. It approaches $-dE/dt$ with finer
  grids. The cause was not studied; use $-dE/dt$ or the enstrophy for this
  flow.
- **The first samples of the 128³ run oscillate.** Before $t = 1$ the 128³
  curve differs from the spectral one by up to 26.3 % of the spectral peak
  (at $t = 0$). A likely cause, not measured: `set_fields` starts with
  equilibrium populations, and the missing part decays slowly at a relaxation
  time this close to 1/2.
- **The relaxation times are close to 1/2**, and LattiFlow prints a warning
  about it for every one of these grids. BGK stayed stable in the three runs.
  On coarser grids it may not; the
  [example with four collision models](../examples/taylor_green_turbulence.md)
  shows that at a higher Reynolds number.
- A run with 512³ cells was not made.
- Only BGK on the D3Q19 lattice in double precision was run. The other
  collision models, D3Q27 and single precision were not compared with this
  reference.

## Run time

| Cells | Steps | Wall time | Hardware | Number from |
|---|---|---|---|---|
| 128³ | 8 149 | 13 s | an NVIDIA L40 (46 GB), double precision | result line of the run |
| 256³ | 16 298 | 188 s | the same | result line of the run |
| 384³ | 24 447 | 957 s | the same | result line of the run |

The times are those of the time stepping with the sums every
$0.05\, L / V_0$; they do not include the start of Python and of the device.
No other code was timed on this case.

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The runs of this page
were made on a GPU.

```bash
python docs/turbulence/taylor_green_re1600.py --cells 128 --device gpu --out .
python docs/turbulence/taylor_green_re1600.py --cells 256 --device gpu --out .
python docs/turbulence/taylor_green_re1600.py --cells 384 --device gpu --out .
```

A short check on a CPU that the script runs (32³ cells to $t = 1$, a few
seconds; far too coarse for a result):

```bash
python docs/turbulence/taylor_green_re1600.py --cells 32 --time 1 --device cpu --out .
```

Each run writes `taylor_green_re1600_N<cells>_bgk.csv` into the folder given
with `--out`, here the current folder, with the columns `t`, `E`,
`minus_dEdt`, `enstrophy`, `two_nu_enstrophy` and `eps_moments`. Without
`--out` the file goes to `docs/turbulence/` and replaces the stored one of
the same grid.

| Option | Default | Meaning |
|---|---|---|
| `--cells` | `128` | cells along each side of the box |
| `--device` | `auto` | `cpu`, `gpu` or `auto` |
| `--precision` | `double` | `double` or `single` |
| `--collision` | `bgk` | `bgk`, `trt`, `mrt` or `hrr` |
| `--lattice-velocity` | `0.05` | $V_0$ in lattice units; the Mach number is 1.73 times this |
| `--time` | `20` | length of the run in $L / V_0$ |
| `--out DIR` | the folder of the script | folder of the CSV files and the figure |
| `--snapshot FILE` | off | also save the velocity field at the end of the run (`npz`) |
| `--plot` | off | draw the CSV files of `--out`, do not run |
| `--reference FILE` | `docs/turbulence/reference/spectral_Re1600_512.gdiag` | file of the spectral solution |

The script prints the set-up that `Simulation` chose, a progress line every
30 s and one result line. This is the line of the 384³ run:

```text
N = 384, bgk: peak of -dE/dt 0.012908 at t = 8.95; 2 nu enstrophy there 0.011692; E at the end 0.021133; 24447 steps in 957 s
```

### Draw the figure

The stored results of the three runs are beside this page:
[taylor_green_re1600_N128_bgk.csv](taylor_green_re1600_N128_bgk.csv),
[taylor_green_re1600_N256_bgk.csv](taylor_green_re1600_N256_bgk.csv) and
[taylor_green_re1600_N384_bgk.csv](taylor_green_re1600_N384_bgk.csv).
The first command draws them alone and prints the peak of each. The second
adds the spectral solution and prints the differences; it needs the reference
file (see [Reference](#reference)). The picture needs `matplotlib`.

```bash
python docs/turbulence/taylor_green_re1600.py --plot
python docs/turbulence/taylor_green_re1600.py --plot --reference path/to/spectral_Re1600_512.gdiag
```

Both write `taylor_green_re1600.png` into `docs/turbulence/`. The first one
replaces the figure of this page with one that has no reference curve.

### Draw a snapshot

The first command runs to $t = 9$ and saves the velocity field there (3667
time steps, 141 s on the workstation GPU while other jobs ran; the file has
8.6 MB). The second takes the vorticity from it by central differences and
writes `taylor_green_re1600_snapshot.png` into the current folder. It prints
the enstrophy of the field, 6.116, the value of the run at that time. The
script is [docs/turbulence/taylor_green_snapshot.py](taylor_green_snapshot.py).

```bash
python docs/turbulence/taylor_green_re1600.py --cells 128 --time 9 --device gpu --out . --snapshot tgv_t9.npz
python docs/turbulence/taylor_green_snapshot.py tgv_t9.npz
```

## References

As the docstring of the script names them:

van Rees, Leonard, Pullin & Koumoutsakos (2011). *J. Comput. Phys.* **230**,
2794. The pseudo-spectral solution with 512³ modes.

The test case C3.3 (later C3.5) of the workshops on high-order methods, which
gives the file `spectral_Re1600_512.gdiag`.

## See also

- Guides: [physical units](../units-guide.md) for `ref_length` and
  `ref_velocity`; the [post-processing guide](../post-guide.md) for the
  kinetic energy, the enstrophy and the dissipation.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:class}`lattiflow.runner.Runner`.
- Related: [turbulent channel at Re_τ = 180](channel_re180.md);
  [turbulence on a coarse grid: four collision models](../examples/taylor_green_turbulence.md),
  the same flow at Re = 19 200 based on the side of the box (3056 in the definition
  of this page), where BGK is unstable.
- Source: [docs/turbulence/taylor_green_re1600.py](taylor_green_re1600.py)
