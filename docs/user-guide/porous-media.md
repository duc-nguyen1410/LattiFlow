# Porous media in brief

Guide with the Guo–Zhao model derived and validated: [docs/scalar-porous-guide.md §5](../scalar-porous-guide.md#5-porous-media).

Two scales:

- **Pore scale**: resolve the solid matrix (e.g. a micro-CT image) as wall
  cells in `geometry`; nothing else is needed.
- **REV scale**: porous *zones* whose cells hold fluid that feels the drag of
  an unresolved matrix (Guo & Zhao 2002, generalized LBM for the
  Brinkman–Forchheimer equation):

  ∂u/∂t + (u·∇)(u/ε) = −∇(εp)/ρ + ν∇²u − εν/K u − εF_ε/√K |u|u + εG

```python
bed = sim.add_porous(porosity=0.4, permeability=2.0)  # K in lattice units (cells²)
ids[(x > 100) & (x < 160)] = bed                       # mark cells like a boundary
sim.geometry = ids
u = sim.velocity()                                    # superficial (Darcy) velocity in the bed
```

Zone ids are 128–255 (boundaries are 1–127); `update_porous()` changes a zone
between runs. The Forchheimer coefficient defaults to Ergun's
F_ε = 1.75/√(150ε³) (`forchheimer=0` for pure Darcy–Brinkman). Porous zones
mix freely with clear fluid, walls, inlets/outlets, scalars and buoyancy (the
body force and buoyancy act as εG inside the zone). On the refined solver the
permeability is given in level-0 units and scaled per level; a zone must lie
inside one level (`build()` reports a zone crossing a level interface).

Accuracy (`tests/test_porous.cpp`): uniform Darcy and Forchheimer flow exact
to 10⁻⁶ on every lattice, precision and device; Brinkman channel within 0.5 %;
clear fluid over a porous layer (velocity and stress continuous at the
interface) within 0.2–0.6 %; a refined porous block matches the regular
solver on the fine grid to 10⁻³.

Note: with BGK collision the half-way bounce-back wall error inside a thin
Brinkman layer grows with τ (at r = √(ε/K) ≈ 0.9 per cell: 1.5 % at τ = 0.6,
2.6 % at 0.8, 17 % at 1.2; it converges at second order with resolution at
fixed τ). Resolve the Brinkman layer (r Δx ≪ 1) or keep τ small next to walls
in porous zones; on refined grids the fine levels run at larger τ. A
two-relaxation-time collision (`collision="trt"`) reduces this dependence.
