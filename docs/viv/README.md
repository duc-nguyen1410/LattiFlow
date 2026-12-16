# Vortex-induced vibration of a spring-mounted cylinder

The data behind `viv.png` ([Bodies](../user-guide/bodies.md), "Spring-mounted bodies"). Each point is one run of
`examples/viv_cylinder.py`: 1 DOF across the flow, no damping (ζ = 0),
D = 20 cells, U = 0.08, a 30D × 20D channel, 100–120 D/U per run.

| File | What |
|---|---|
| `viv_sweep.csv` | A/D, f/f_n and St = fD/U for each U\*; literature A/D where available |
| `viv_traces.csv` | y/D against tU/D at Re 150, U\* = 4 and 8 (every 10th step) |
| `plot_viv.py` | makes `viv.png` from the two CSVs |

```bash
python docs/viv/plot_viv.py
```

One point of the sweep (a few minutes on a GPU):

```bash
python examples/viv_cylinder.py --ustar 4 --mstar 2.546 --re 150 --D 20 --U 0.08 --periods 100
```

Literature values:
- Re 150, m\* = 8/π: the Ahn & Kallinderis case as computed by Qin et al.
  (2020, arXiv:2003.12186).
- Re 100, m\* = 10: Menon & Mittal (2020, J. Fluid Mech. 907, A37), U\* = 6.
  The values 0.55–0.57 at U\* = 5 are for 2 DOF and are not plotted.

A/A_lit: within 0.4 % at the peak (Re 150, U\* = 4); 6–15 % low on the
upper branch (U\* = 5–7), likely the resolution (D = 20) and 5 % blockage
(not yet tested).
