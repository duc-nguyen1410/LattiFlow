# Chaotic stratified shear layer

The script of the
[Kelvin-Helmholtz billow](kelvin_helmholtz.md) with other options: four
wavelengths in the domain, a higher Reynolds number and a weaker
stratification, on three grid levels. The billows pair, and the flow becomes
chaotic. It is two-dimensional, so this is not turbulence.

![Buoyancy and vorticity of a row of billows that pair and break down into many small vortices](../kelvin_helmholtz_chaotic.gif)

*Buoyancy (top) and vorticity (bottom) over the whole run, saved with `--gif`
by the command under [Run it](#run-it). The still picture of the end of the
run is under [Result](#result).*

## Problem formulation

The equations, the background and the calls are those of the
[page of the billow](kelvin_helmholtz.md#problem-formulation): a shear layer
$\tanh(z)$ given as `background_velocity`, a buoyancy that grows linearly with
height given as `background_gradient`, and the three numbers
$Re = U d / \nu$, $Pr = \nu / \kappa$ and $Ri = N^2 d^2 / U^2$. Only what
differs is listed here.

| | The billow (default) | This case |
|---|---|---|
| Wavelengths in the domain (`--waves`) | 1: length 8.889 | 4: length 35.556, which is $4 \cdot 2 \sqrt 2\, \pi = 35.543$ rounded to whole blocks of 16 cells |
| Reynolds number (`--reynolds`) | 1000 | 4000 |
| Richardson number (`--richardson`) | 0.1 | 0.05 |
| Prandtl number (`--prandtl`) | 1 | 1 |
| Cells per unit length outside the bands (`--cells`) | 9 | 18: 640 × 360 cells |
| Refined bands (`--band`) | $\lvert z \rvert < 3$, twice as fine | $\lvert z \rvert < 6$ twice as fine, and $\lvert z \rvert < 4$ four times as fine: 72 cells per unit length |
| Grid levels | 2 | 3 |
| Start | one wave of size 0.01 | a sum of 12 waves, with 1 to 12 wavelengths in the domain, each of random size between 0.003 and 0.01 and of random phase; the random numbers have a fixed seed |
| Length of the run (`--time`) | 100 $d / U$ | 160 $d / U$ |

The domain goes from $z = -10$ to 10 between free-slip walls and is periodic
in $x$, as in the default case.

The grid: one box per number after `--band`, each one level finer than the
one before.

```{literalinclude} ../../examples/kelvin_helmholtz.py
:language: python
:start-at: sim = lf.Simulation(x=(0, length)
:end-before: sim.set_boundary("y-", "free_slip")
```

The waves of the start. With more than one wavelength in the domain there are
three times as many waves as wavelengths:

```{literalinclude} ../../examples/kelvin_helmholtz.py
:language: python
:start-at: "# Waves of the start"
:end-before: "def wave(x, z):"
```

With these options `Simulation` builds this grid (the lines that it prints for
the grid; from a check on a CPU made for this page that builds the set-up of
the command and runs no step):

```text
  refined grid: 3 level(s), 7040 blocks of 16 x 16 cells, 1802240 cells (the uniform grid of level 2 would have 3768320)
  level 0: cell size 0.0555556 m (18 cells across ref_length), time step 0.00277778 s, tau 0.500675, 81920 cells
  level 1: cell size 0.0277778 m (36 cells across ref_length), time step 0.00138889 s, tau 0.50135, 245760 cells within x=(0, 35.5556), y=(-6.66667, 6.66667) m
  level 2: cell size 0.0138889 m (72 cells across ref_length), time step 0.000694444 s, tau 0.5027, 1474560 cells within x=(0, 35.5556), y=(-4, 4) m
```

`Simulation` labels lengths with m and times with s; here they are $d$ and
$d / U$. A band is widened to whole blocks of 16 cells, so level 1 reaches
$\lvert z \rvert = 6.67$.

## Reference

The repository has no reference for this case, and none is to be expected for
its details: a chaotic flow depends on the start, the grid and the rounding of
the computer. Averages could be compared with another code or with a finer
grid; the repository holds no such run.

## Result

The repository records no number for this case. With more than one wavelength
the script prints one result, the largest kinetic energy of the perturbation
and its time, and no file of the repository states it. The result is the
animation at the top and this picture of the end of the run:

![Buoyancy and vorticity of the shear layer at the end of the run: the layer has broken down into many small vortices](../kelvin_helmholtz_chaotic.png)

*The picture that the script saves at the end of the run of the command under
[Run it](#run-it), at $t = 160\, d / U$: buoyancy (top) and vorticity
(bottom). The picture is cut at $\lvert z \rvert = 5.9$.*

## Run time

Times measured for this case, with the file that states each.

| Code | Hardware | Grid | Time simulated | Wall time | Number from |
|---|---|---|---|---|---|
| LattiFlow, the command under [Run it](#run-it) | the GPU of a workstation (not named) | 1.8 million cells on three levels | 160 $d / U$ | 22 min | card of the [examples page](index.md), `examples/README.md` |

## Run it

From the repository root, after the
[installation](../getting-started/installation.md). The picture needs
`matplotlib`, the animation Pillow. The case is made for a GPU:

```bash
python examples/kelvin_helmholtz.py --waves 4 --reynolds 4000 --richardson 0.05 --cells 18 --band 6 4 --time 160 --device gpu --gif kelvin_helmholtz_chaotic.gif
```

The docstring names this command without `--gif`. The options are listed on
the [page of the billow](kelvin_helmholtz.md#run-it); `--band 6 4` gives two
numbers, one per refined band.

The script prints the set-up that `Simulation` chose, a progress line about
every two seconds and one result line, the largest kinetic energy of the
perturbation with its time. It prints no growth rate when there is more than
one wavelength. No output of this command is shown here: it was not run for
this page.

It writes `kelvin_helmholtz.png` in the current folder (the same name as in
the default case) and the animation under the name given with `--gif`
(50 frames).

## References

The repository names no paper for this example.

## See also

- Guides: [grid refinement](../user-guide/grid-refinement.md) for `refine=`
  and several levels; [physical units](../units-guide.md), section 4, for
  `background_velocity`.
- API: {py:class}`lattiflow.Simulation <lattiflow.units.Simulation>`,
  {py:meth}`add_scalar <lattiflow.units.Simulation.add_scalar>`,
  {py:meth}`set_velocity <lattiflow.units.Simulation.set_velocity>`,
  {py:meth}`velocity <lattiflow.units.Simulation.velocity>`,
  {py:class}`lattiflow.runner.Runner`.
- Related: [Kelvin-Helmholtz billow in a stratified shear layer](kelvin_helmholtz.md),
  the default case of the script with the equations, the options and a growth
  rate; the
  [double-diffusive wake on a refined grid](double_diffusive_wake.md), another
  stratified flow on a refined grid.
- Source: [examples/kelvin_helmholtz.py](../../examples/kelvin_helmholtz.py)
