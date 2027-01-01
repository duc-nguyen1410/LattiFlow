# Vortex-induced vibration of a spring-mounted cylinder

The data behind `viv.png` ([Bodies](../user-guide/bodies.md), "Spring-mounted bodies"). Each point is one run of
`examples/viv_cylinder.py`: 1 DOF across the flow, no damping (ζ = 0),
20 cells across the cylinder, a 30D × 20D channel, 100 D/U per run at Re 150 and 120 D/U at Re 100. Four points at
Re 150 were run with 40 cells too (the crosses in the figure).

| File | What |
|---|---|
| `viv_sweep.csv` | cells across the cylinder, A/D (mean and largest cycle), f/f_n and St = fD/U for each U\*; literature A/D where available |
| `viv_traces.csv` | y/D against tU/D at Re 150, U\* = 4 and 8 (every 16th step) |
| `plot_viv.py` | makes `viv.png` from the two CSVs |

```bash
python docs/viv/plot_viv.py
```

One point of the sweep (a few minutes on a GPU):

```bash
python examples/viv_cylinder.py --ustar 4 --mstar 2.546 --re 150 --cells 20 --time 100 --device gpu
```

Literature values:
- Re 150, m\* = 8/π: the Ahn & Kallinderis case as computed by Qin et al.
  (2020, arXiv:2003.12186, section 4.5): the largest amplitude of each run, with 80 cells across the cylinder in a
  40D × 20D channel.
- Re 100, m\* = 10: Menon & Mittal (2020, J. Fluid Mech. 907, A37), U\* = 6.
  The values 0.55–0.57 at U\* = 5 are for 2 DOF and are not plotted.

At Re 150 the amplitude differs from these values by +2.2 %, +0.2 %, −3.5 % and −9.2 % at U\* = 4, 5, 6 and 7 with
20 cells across the cylinder, and by +1.6 %, +1.2 %, +0.2 % and −0.8 % with 40. At Re 100 and U\* = 6 it differs by
+1.0 %. More: [the example page](../examples/viv_cylinder.md#result).
