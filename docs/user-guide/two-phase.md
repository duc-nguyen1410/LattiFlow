# Two-phase flow in brief

```{image} two_phase_map.png
:alt: The phase-field equation, the momentum equation and a drop between two walls, with a box at each term that names the call of Solver that sets it
:width: 100%
:target: ../_images/two_phase_map.png
```

*The two equations and the calls of `Solver` that set each term. `add_phase_field`
is one call that takes all its parameters together.*

Two immiscible fluids, light and heavy, on the regular `Solver`: a
conservative phase field φ (0 light, 1 heavy) tracks the interface
(conservative Allen–Cahn equation) and a velocity-based hydrodynamic
equation runs static drops and steady flows at density ratios up to 1000 (Fakhari et al. 2017;
[docs/methods.md §18](../methods.md#18-two-phase-flow-conservative-phase-field)).
Tutorial with derivations and runnable checks: [docs/multiphase-guide.md](../multiphase-guide.md).
Density and viscosity follow φ, surface tension acts through the chemical
potential, gravity acts as ρ(φ)g (`sim.gravity`); the uniform body force
`sim.body_force` comes on top, e.g. −ρ_heavy·g to take out the weight of the
surrounding fluid.

```python
import numpy as np
import lattiflow

sim = lattiflow.Solver((128, 128), device="cpu", precision="double")
sim.add_phase_field(rho_light=1.0, rho_heavy=1000.0, nu_light=0.1, nu_heavy=0.1,
                    sigma=1e-3, width=4.0, mobility=0.02)
x, y = np.indices(sim.shape) + 0.5 - 64
sim.set_phase(0.5 - 0.5 * np.tanh(2 * (np.hypot(x, y) - 20) / 4.0))  # heavy droplet, R = 20
sim.run(5000)
p = sim.pressure()
print(p[64, 64] - p[2, 2], "vs sigma / R =", 1e-3 / 20)   # 4.96e-05 vs 5e-05
```

`phase()`, `pressure()`, `density()` (ρ(φ)) and `velocity()` return the
fields. With gravity, pass the hydrostatic pressure to
`set_phase(phi, pressure=...)` so the run does not start with sound waves.
[`examples/rayleigh_taylor.py`](../../examples/rayleigh_taylor.py) runs the
single-mode Rayleigh–Taylor instability (At = 0.5; with `--width 128 --time 4`
about 20 s on a GPU).

Parameters: interface width W = 4–5 cells, mobility 0.01–0.05, both kinematic
viscosities ≥ 0.005 and interface velocities well below 0.1. Walls (also
moving) give a 90° contact angle; pressure boundaries, porous zones, scalars,
IBM or interpolated bodies, LES, probes and the refined solver are not
supported with a phase field yet (the solver says so). The flow populations
use `collision=` (BGK, TRT, MRT; not HRR); φ uses BGK.

Accuracy (`docs/multiphase/`, `python/tests/test_multiphase.py`):

- Laplace law, static droplet R = 12–32 (W = 4): pressure jump within
  −7 % at density ratio 1 (the error of the discrete surface-tension force on a
  4-cell interface; −0.7 % at W = 8) and within 2.5 % at ratios 100 and 1000;
  spurious currents 2·10⁻⁶ (ratio 1) to 10⁻⁸ (ratio 1000) for σ = 10⁻³;
  ∫φ conserved to 10⁻¹².
- Layered Poiseuille, viscosity ratio 10: 0.1 % from the diffuse-interface
  solution, 4–8 % from the sharp-interface one (the interface is W cells thick).
- Rayleigh–Taylor, At = 0.5: linear growth rate −2.6 % (L = 256), late bubble
  speed within 3 % of Goncharov's potential-flow value at Re = 256.
- Rising bubble (Hysing et al. 2009 case 1, ratio 10, D = 100): peak rise
  velocity +0.5 %, centroid height at t = 3 −0.2 %.
- Ratio 1000: static and steady cases above are accurate and a rising bubble
  stays stable, but the Hysing case 2 bubble rises too slowly (centroid
  0.93 against 1.13 at D = 100); dynamic flows are validated up to ratio 100.
