# Two-phase flow validation scripts

The tutorial that explains these scripts, and the newer checks of this
folder (`check_formulas.py`, `flat_interface.py`, `laplace_law.py`,
`oscillation.py`, `ratio_limit.py`, `plot_bubble.py`, `units.py`,
`droplet.cpp`), is [docs/multiphase-guide.md](../multiphase-guide.md).

The scripts and data behind the two-phase validation table
([methods §18](../methods.md), [Two-phase flow in brief](../user-guide/two-phase.md)). Each script states its
arguments in its first lines and writes its CSV to the current folder.
Install the Python package first ([Installation](../getting-started/installation.md)), then
run from this folder, e.g.:

```bash
cd docs/multiphase
python laplace.py 1000            # static droplet, density ratio 1000
python poiseuille.py 1000 1 0.01 0.1 32    # rho_A rho_B nu_A nu_B h
python rising_bubble.py           # Hysing et al. 2009 (see the script for cases)
python rayleigh_taylor.py         # single-mode Rayleigh–Taylor
python bubble1000.py              # Begmohammadi et al. 2020, case A1
```

| Script | Case | Data |
|---|---|---|
| `laplace.py` | Laplace law, static droplet | `laplace_<ratio>_bgk.csv` |
| `poiseuille.py` | layered Poiseuille flow | `poiseuille_rho*_mu*_h*_W*_*.csv` |
| `rising_bubble.py` | Hysing rising bubble, cases 1 and 2, with the hydrostatic start of each column (its sound waves change the rise velocity, see the guide, section 6.4) | `bubble_case*_N*.csv` |
| `plot_bubble.py` | Figure 4 of the guide, runs of [`examples/rising_bubble.py`](../../examples/rising_bubble.py) | `bubble_case*_D*.csv` |
| `rayleigh_taylor.py` | Rayleigh–Taylor instability | `rt_*.csv` |
| `rt_linear.py` | its linear growth rate for an interface of finite thickness | |
| `bubble1000.py` | rising bubble at density ratio 1000 | `bubble1000_A1_bgk.csv` |
