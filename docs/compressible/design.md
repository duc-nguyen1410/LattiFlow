# Wave D: compressible flow. Literature, model choice and prototype

Status: phase 0 (design). No solver code has been changed. This page
recommends a model, backs it with a small NumPy prototype
([prototype/](prototype/)), and plans steps D2–D6. The questions in §7 need
the user's decision before D2 starts.

Contents
1. Summary
2. Literature
3. The recommended model
4. Prototype results
5. Limits: Mach number, temperature, lattices
6. Implementation plan D2–D6
7. Open questions for the user
8. References

---

## 1. Summary

- **Model.** Density-based hybrid recursive-regularized LBM (HRR) on the
  standard lattices, after Feng et al. (2019) and Renard et al. (2021a):
  - f carries mass and momentum, with a third-order Hermite equilibrium at
    the local temperature θ = p/(ρ c_s²);
  - a forcing term ψ removes the error of the missing third-order moments,
    plus a trace term that gives zero bulk viscosity;
  - ψ uses first-order upwind differences;
  - HRR blend σ = 0.5;
  - the energy is carried by the entropy s, solved by finite volumes (MUSCL,
    van Albada limiter, upwind face values, Heun RK2) on the same grid and
    time step.
- **Prototype (D2Q9, NumPy).** All four requested checks pass, with one known
  weakness:

  | Check | Result |
  |---|---|
  | (a) sound speed | error +4.5e-4 (θ = 0.3) and +2.2e-4 (θ = 0.8) |
  | (b) Sod, N = 400 | L1 errors 4.5e-3 (ρ), 8.6e-3 (u), 3.3e-3 (p); waves at the right places |
  | (c) vortex, Ma 0.5, one period | velocity error 4.1 % (100²) and 0.89 % (200²); second order |
  | (d) Mach limit, σ = 0.5, upwind ψ | stable to Ma 1.5 at CFL 0.8 (flow along x and along the diagonal); 1.25 (x) and 1.75 (diagonal) at CFL 0.5 |

  **Weakness:** the entropy form does not conserve energy at a shock. On the
  Sod plateau between the contact and the shock, T is 3.6 % too low and ρ is
  2.9 % too high. This error does not shrink with the grid.
- **Conservative total energy:**
  - with a standard FV flux it fixes Sod (plateau error −0.03 % at N = 800),
    but it is unstable in 2D, even at rest;
  - with the LBM-consistent flux of Zhao et al. (2020) it is stable at rest,
    but needs a shock sensor and upwinding when the fluid moves.

  That is D4 work, or Wave E (§7, Q1).
- **Lattices.**
  - D2Q9 and D3Q27: only the diagonal moments Q_xxx are missing, and one
    correction term handles them.
  - D3Q19 also misses Q_xxy and Q_xyz. It needs a rotated equilibrium basis
    and off-diagonal correction terms, and it stays less isotropic. My advice
    is D3Q27 for 3D compressible runs (§7, Q2).
- **A bug the prototype found** (§4.0), which D2 must not repeat:
  - the half-step treatment of ψ must count ψ once;
  - counted twice, it adds a viscosity of about 0.06 (lattice units) to the
    normal stresses when θ ≠ 1;
  - a 45° shear-wave test catches it, so that test is the "done when" of D2.

---

## 2. Literature

All references were checked against Crossref or OpenAlex (DOI, authors, year,
journal); see §8. "Full text" means the paper was read from an open copy (HAL,
arXiv or Europe PMC); otherwise only the abstract was read.

### 2.1 The hybrid HRR family (Sagaut group, Marseille; code ProLB)

**Feng, Boivin, Jacob & Sagaut (2019), JCP**: hybrid recursive regularized
thermal LBM for high-subsonic flow. Full text.

- *Model.*
  - D2Q9 with HRR-BGK and a third-order Hermite equilibrium; the order-2 and
    order-3 coefficients carry (θ − 1).
  - Appendix B gives the corrections for D3Q19 and D3Q27.
- *Energy.*
  - Entropy, non-conservative: ∂s/∂t + u·∇s = [∇·(λ∇T) + Φ]/(ρT).
  - FV with MUSCL (κ = 1/3, van Albada), centred diffusion and RK2.
  - The LB step first gives ρ and u; then the RK stages give s, T and p.
- *Correction.*
  - ψ_i = w_i/(2c_s⁴) Σ_α H_iαα ∂_α[ρu_α(1 − θ − u_α²)], with centred
    differences.
  - It cancels the diagonal defect Ψ_ααα = ρu_α(θ − 1 + u_α²).
  - The FD stress uses an isotropic second-order gradient.
- *σ.* σ = 0.5 is recommended; σ ≥ 0.5 removes the Galilean defect; σ = 0 is
  too dissipative.
- *Limits and tests.*
  - Smooth flow up to sonic: acoustic pulse at Ma 0 and 1.
  - Isentropic vortex at Ma ≈ 0.42 on a 200² grid.
  - Flat plate at Ma 0.3 and 0.87.
  - The reference temperature is large (T₀ = 25–64) and sets δt = δx/√T₀.
- *Boundary conditions.* FD reconstruction of f with σ = 0 at boundary nodes,
  using one-sided gradients.

**Renard, Feng, Boussuge & Sagaut (2021a), Comput. Fluids**: the same model,
extended to supersonic flow on D2Q9. Full text (arXiv 2002.03644).

- The Feng (2019) model blows up for a vortex at Ma ≥ 1. The fixes:
  - *E1 upwind:* ∂_xΓ_x is taken first-order upwind on the sign of u_x,
    "mandatory for high Mach".
  - *E2 trace term:* E2 = p((D+2)/D − γ)(∇·u)δ. It gives a traceless viscous
    stress (no bulk viscosity) for γ ≠ (D+2)/D.
  - *Viscous heating:* Φ is taken from the LBM stress.
  - *Higher-order HRR:* recursive off-equilibrium moments up to fourth
    order.
- *Energy.* Primitive entropy, MUSCL, explicit Euler.
- *Time step.* The CFL number is (1 + Ma)√(γ c_s² θ). The reference
  temperature is the lever: θ_max < 1/(γ(1 + Ma)² c_s²).
- *σ.* σ = 0 is the most robust, and higher Ma needs a smaller σ.
- *Tests.*
  - Shear-wave viscosity up to Ma 1.5.
  - Vortex at Ma 0.3, 0.8 and 1.3.
  - Sound speed for γ = 1.1–2.0.
  - Sod (3:1), 401 points, σ = 0.4: the T plateau is too low because the
    energy equation is non-conservative, the same error we see in §4.2.
  - Shock–vortex interaction at Ms = 1.2.

**Renard, Wissocq, Boussuge & Sagaut (2021b), JCP**: linear stability of
these schemes. Full text (arXiv 2006.08477).

- Without E1, D1Q3, D2Q9 and D3Q27 are unstable above Ma = √3 − 1 ≈ 0.73.
- With E1, lower θ and lower σ help.
- Of 20 energy variables tested, only entropy is usable:
  - primitive s is stable to Ma ≈ 0.95 for θ ∈ [0.1, 0.8] with σ = 0;
  - ρs is stable only to Ma 0.5;
  - e, E, ρe and ρE (explicit pressure) are unstable.
- Our 2D total-energy failure (§4.5) agrees with this.

**Guo, Feng, Jacob, Renard & Sagaut (2020), JCP**: the D3Q19 version used in
ProLB. Full text.

- Table 3 gives the defects:
  - D3Q27: only Ψ_xxx;
  - standard D3Q19: also Ψ_xxy = ρu_y[(θ−1)/6 + u_z²/2] and Ψ_xyz = ρu_xu_yu_z;
  - D3Q19 with the rotated equilibrium basis: Ψ_xxy = 0, Ψ_xyz remains.
- The correction derivatives are second-order upwind-biased.
- The conservative ρs form fails because of an O(Kn²) mass error of the LBM.
- A JST-type pressure sensor adds viscosity at shocks.
- σ = 0.5 (inviscid), 0.7 (viscous supersonic), 0.9 (viscous high subsonic).
- Tests: a 4 % bump at Ma 1.4, and a flat plate at Ma 0.5, 1.0 and 1.5.
- Standard D3Q19 has more Galilean-invariance error than D3Q27.

**Farag, Zhao, Coratger, Boivin, Chiavassa & Sagaut (2020), Phys. Fluids**:
pressure-based HRR on D3Q19 with the rotated basis. Full text.

- Σ f_eq = p/c_s², with a predictor–corrector for ρ, and entropy by
  MUSCL-Hancock.
- No case-dependent reference temperature; f_eq stays positive more easily.
- All correction derivatives are first-order upwind.
- Tests:
  - vortex, entropy and acoustic waves at Ma 0.5, 1 and 1.5;
  - thermal Couette flow to Ma ≈ 1.5;
  - Sod with 400 points;
  - shock–vortex interaction at Ms 1.2.

**Farag, Coratger, Wissocq, Zhao, Boivin & Sagaut (2021), Phys. Fluids**:
unifies the pressure- and density-based methods. Full text.

- Without forcing the two methods are identical, and both differ from the
  classical one by a fourth-order term.
- Smooth flow to Ma 3–4 on D3Q19r (2D tests), at CFL 0.1–0.15.
- Above Ma ≈ 1.7 it needs artificial bulk viscosity μ_β = 0.05 μ Ma_local
  and a density-based shock sensor.
- Tests: 2D Riemann problems on 400² grids.

**Zhao, Farag, Boivin & Sagaut (2020), Phys. Fluids**: fully conservative
hybrid. Full text.

- The convective energy flux is built from the collided populations:
  ∇·(ρuφ) = Σ_i (φ f_i^col − (φ f_i^col)(x − c_i)).
- The mass part of the energy flux is then exactly the LBM mass flux. This
  removes the inconsistency that broke ρs or ρE.
- The flux is fully upwind at shocks (by a sensor) and centred elsewhere.
- Conservative E then works: Sod, a 2D Riemann problem, and a Taylor–Green
  vortex at Ma 0.8.

**Later work** (abstracts only, not used for numbers):
- Guo & Feng (2024): conservative total energy, double Mach reflection at
  Ma 10 on standard lattices.
- Wissocq, Taileb, Zhao & Boivin (2023): detonations.

### 2.2 Foundations of HRR

**Coreixas, Wissocq, Puigt, Boussuge & Sagaut (2017), PRE**: recursive
formulas for the Hermite coefficients a₀⁽ⁿ⁾ and a₁⁽ⁿ⁾. Full text.

- Recursive regularization widens the stability range on D2Q9.
- The compressible tests use D2V37 only.

**Jacob, Malaspinas & Sagaut (2018), J. Turbulence**: introduces HRR. Full
text.

- The blend: P̃⁽¹⁾ = σP⁽¹⁾ + (1 − σ)·(FD stress).
- With centred differences HRR adds a hyperviscosity
  ν_σ = (1 − σ)/(6σ)·Δx² c_s² τ.
- It introduces the rotated D3Q19 third-order basis.

### 2.3 Other routes on standard lattices

**Prasianakis & Karlin (2007), PRE**: one population on D2Q9 with correction
terms for momentum and energy. Full text. Low-Mach thermal flow only.

**Saadat, Bösch & Karlin (2019), PRE**: two populations (f for mass and
momentum, g for energy) on standard lattices, with variable Pr and γ.
Abstract only.
- The supersonic tests used a shifted lattice.
- Saadat, Dorschner & Karlin (2021, arXiv 2102.09512) later ran on-lattice
  D3Q27 supersonic flow (Ma 1.2 shocks), with a first-order upwind defect
  term.

**Latt, Coreixas, Beny & Parmigiani (2020), Phil. Trans. A**: numerical
(entropy-maximising) equilibria. Full text.
- Standard lattices fail near Ma ≈ 1.3.
- Supersonic flow needs D3Q39.

**Frapolli, Chikatamarla & Karlin (2016a, PRL; 2016b, PRE)**: shifted
(comoving) lattices and entropic LBM for gas dynamics. Abstracts only.
- Multi-speed lattices, shifted for high Mach numbers.
- Not standard lattices, so outside the scope agreed for Wave D.

**Hosseini, Darabiha & Thévenin (2020), Phil. Trans. A**: von Neumann
stability against Ma and θ on standard stencils. Abstract only. Its limits
were not read, so no numbers from it are used here.

### 2.4 What the literature agrees on

1. Without a correction for the missing third-order moments the viscous
   stress is wrong for θ ≠ 1, and the scheme is unstable above Ma ≈ 0.73.
2. **The correction term must be upwinded** for Ma ≳ 1. Use first-order
   upwind (Renard; Farag; Saadat 2021), or second-order upwind-biased (Guo)
   when subsonic.
3. **σ must drop as Ma grows:** 0.5 is a good default; use 0 or a dynamic σ
   near shocks.
4. **Entropy is the robust energy variable** for explicit coupling. A
   conservative energy needs fluxes consistent with the LBM mass flux.
5. **The time step is acoustic:** (1 + Ma)·c ≲ 1 cell per step. So higher Mach
   numbers mean a lower lattice temperature and more steps.
6. **D3Q27 is clean; D3Q19 needs the rotated basis and extra corrections.**
   ProLB runs D3Q19 up to Ma ≈ 1.5.

---

## 3. The recommended model

Lattice units: Δx = Δt = 1, c_s² = 1/3. The gas constant is r = 1, so the
lattice temperature is T = p/ρ = θ c_s² and the sound speed is
c = √(γT) = √(γθ/3). The time step and the reference temperature are fixed by
the CFL rule (§3.6).

### 3.1 Unknowns

| Symbol | Meaning |
|---|---|
| f_i | populations (Q per cell), mass and momentum |
| ρ = Σ f_i, ρu = Σ f_i c_i | density and momentum |
| s = ln T/(γ − 1) − ln ρ | entropy per unit mass (with r = 1, up to a constant), one FV unknown per cell |
| T = exp((γ − 1)(s + ln ρ)) | temperature |
| p = ρT, θ = T/c_s² | pressure and scaled temperature |

### 3.2 Equilibrium (D2)

The third-order Hermite equilibrium at the local temperature, with
t₁ = c_s²(θ − 1):

f_i^eq = w_i ρ [ 1 + c_i·u/c_s² + (uu + t₁ I) : H_i⁽²⁾/(2c_s⁴)
                + Σ_supported a₃ : H_i⁽³⁾/(6c_s⁶) ],

where a₃,αβγ/ρ = u_αu_βu_γ + t₁(u_α δ_βγ + u_β δ_αγ + u_γ δ_αβ).

Which third-order terms a lattice supports:
- **D2Q9:** H_xxy and H_xyy.
- **D3Q27:** all terms except H_xxx, H_yyy, H_zzz.
- **D3Q19:** only the six rotated combinations H_xxy ± H_yzz, H_xzz ± H_xyy and
  H_yyz ± H_xxz (Jacob 2018; Guo 2020, eq. 8). H_xyz is missing.

### 3.3 Correction term ψ (D2)

The equilibrium's third moment differs from the Maxwellian one by
Ψ_αβγ = Q^MB − Q^lattice:
- on D2Q9 and D3Q27 only the diagonal part is nonzero:
  Ψ_ααα = ρu_α(θ − 1 + u_α²);
- on D3Q19 with the rotated basis, Ψ_xyz = ρu_xu_yu_z remains as well.

The source term restores the right stress:

ψ_i = w_i/(2c_s⁴) · Σ_αβ S_αβ H_i,αβ⁽²⁾

S_αα = ∂_α Γ_α + E2,   Γ_α = ρu_α(1 − θ − u_α²),   E2 = p((D+2)/D − γ) ∇·u

On D3Q19 also S_xy = −∂_z(ρu_xu_yu_z), and the cyclic versions.

- **∂_αΓ_α is first-order upwind** on the sign of u_α. The centred form is
  unstable above Ma ≈ 1 (§4.4).
- **E2** removes the bulk viscosity: with the real energy equation the trace of
  the stress would otherwise be p(2/D + 1 − γ)∇·u.

### 3.4 HRR collision (D1 + D2)

The off-equilibrium second moment is a blend:

a₁ = σ · dev[ Σ_i H_i⁽²⁾(f_i − f_i^eq) + ½S ] + (1 − σ) · (−τ p)(∇u + ∇uᵀ − (2/D)(∇·u)I)

- dev[·] removes the trace.
- ∇u uses the isotropic second-order gradient (1/c_s²) Σ_i w_i c_i u(x + c_i).
- The third-order off-equilibrium terms follow by recursion (Coreixas 2017),
  for example a₁,xxy = 2u_x a₁,xy + u_y a₁,xx.
- The post-collision populations are:

  f_i* = f_i^eq + (1 − 1/τ) f_i^neq,reg(a₁) + ½ ψ_i,   τ = μ/p + ½ (local).

- **Do not write (1 − 1/(2τ))ψ_i here.** a₁ already holds +S/2, so ψ must be
  counted only once (§4.0). This is the change of variables f̄ = f − ψ/2: the
  standard form f̄* = f^eq + (1 − 1/τ)(f̄ − f^eq) + (1 − 1/(2τ))ψ, after
  regularization.
- Then stream f* as usual.

### 3.5 Energy equation (D3)

∂s/∂t + u·∇s = [∇·(κ∇T) + Φ]/(ρT),   κ = μ c_p/Pr,   c_p = γ/(γ − 1),
Φ = μ (∇u + ∇uᵀ − (2/D)∇·u I) : ∇u.

**Advection** (finite volumes):
- On each axis, MUSCL face values (κ = 1/3, van Albada limiter) with the
  upwind value on the face velocity ½(u_i + u_{i+1}). This is the Rusanov
  flux with speed |u|.
- (u·∇s)_i = u_i (ŝ_{i+½} − ŝ_{i−½}).

**Diffusion and heating:** centred, with a five-point Laplacian (D2Q9) or a
seven-point one (3D).

**Time step:** Heun (RK2). One time step of the coupled scheme:

1. ρⁿ, uⁿ from fⁿ; Tⁿ from (ρⁿ, sⁿ); store them as fields, because gradients
   need neighbours.
2. L₁ = RHS(sⁿ; ρⁿ, uⁿ); s* = sⁿ + L₁.
3. HRR collision with ψ, using ρⁿ, uⁿ, θⁿ and their gradients; then streaming
   gives fⁿ⁺¹.
4. ρⁿ⁺¹, uⁿ⁺¹ from fⁿ⁺¹; L₂ = RHS(s*; ρⁿ⁺¹, uⁿ⁺¹);
   sⁿ⁺¹ = sⁿ + ½(L₁ + L₂); then Tⁿ⁺¹.

### 3.6 Parameters

| Parameter | Value | Why |
|---|---|---|
| σ | 0.5 | best accuracy that is still stable to Ma 1.5 (§4.4); Feng (2019) and Guo (2020) |
| ψ derivative | first-order upwind | centred fails at Ma ≥ 1.25–1.5 (§4.4) |
| E2 | on | zero bulk viscosity, right acoustic damping (Renard 2021a) |
| CFL = (1 + Ma_max)√(γθ_max/3) | ≤ 0.8 | stability; also sets θ_max and the physical time step |
| τ | μ/p + ½ per cell | constant μ, or Sutherland's law in D5 |
| Pr | input, default 0.71 | κ = μc_p/Pr |

The **unit choice**: the user gives the largest expected Mach number and
temperature. The code picks the velocity scale a = Δt/Δx (physical) so that
the CFL rule holds. For example:
- Ma 0.5 and T_max/T_∞ = 1: θ_∞ ≤ 0.97;
- Ma 1.5: θ_∞ ≤ 0.22, so about 2.1 times more steps than at θ = 1 for the
  same physical time.

### 3.7 Boundaries (D5)

As in all the hybrid papers, boundary nodes rebuild f by regularization with
σ = 0, from macroscopic values and one-sided gradients:
- **adiabatic wall:** u = 0; ∂ₙp = 0; ∂ₙT = 0, so the entropy flux is zero;
- **isothermal wall:** u = 0, T = T_w, ∂ₙp = 0;
- **outflow:** p held at p_∞ (non-reflecting would be characteristic, LODI),
  other variables zero-gradient;
- **inflow:** ρ, u, T given (subsonic: u and T given, ρ extrapolated).

Lattiflow's bounce-back and interpolated bounce-back keep working for u. The
FV side then needs wall values of s.

---

## 4. Prototype results

Code: [prototype/](prototype/). `hybrid.py` is the solver, under 300 lines;
`riemann.py` is the exact Riemann solver. Each check is a script that writes a
CSV and a figure in [figures/](figures/). Every script runs from a fresh clone
with NumPy and Matplotlib only (no Lattiflow build needed):

```bash
cd docs/compressible/prototype
python viscosity.py     # and the others; or: bash run_all.sh  (about 15–20 minutes)
```

All figures use Okabe–Ito colours. The runs used `OMP_NUM_THREADS=4`.

### 4.0 Viscosity at θ ≠ 1, and the bug it caught (`viscosity.py`)

A shear wave on a 32² grid, μ = 0.01. Measured ν / set ν:

| θ | wave | σ = 1, ψ on | σ = 1, ψ off | σ = 0.5, ψ on | σ = 0.5, ψ off |
|---|---|---|---|---|---|
| 1.0 | along x | 1.045 | 1.045 | 1.080 | 1.080 |
| 1.0 | at 45° | 1.041 | 1.041 | 1.113 | 1.113 |
| 0.5 | along x | 1.024 | 1.024 | 1.040 | 1.040 |
| 0.5 | at 45° | **1.061** | **2.547** | **1.123** | **6.521** |

- **Why only the 45° wave.** A wave along x feels only Π_xy, which D2Q9
  represents correctly. The 45° wave feels Π_xx − Π_yy, which is where Q_xxx
  is missing.
- **With ψ,** the error at θ = 0.5 equals the error at θ = 1:
  - a few percent from the grid (32 cells);
  - more with σ = 0.5, from the hyperviscosity of the FD part.
- **The bug.** The first version of the prototype counted ψ twice. That added
  a viscosity of about 0.06 to the normal stresses, whatever μ was. The vortex
  at θ = 0.5 lost 60 % of its amplitude in 300 steps, and at θ = 1.3 it grew.
  This table is the test that catches it.

### 4.1 Sound speed (`sound_speed.py`)

![sound speed](figures/sound_speed.png)

The test is a 1e-3 isentropic density bump on 400 cells. The pulse centroid
is fitted for 40 ≤ t ≤ 160.

| θ | √(γT) | measured | error |
|---|---|---|---|
| 0.3 | 0.374166 | 0.374332 | +4.5e-4 |
| 0.8 | 0.611010 | 0.611141 | +2.2e-4 |

The speed is the adiabatic one, √(γT), not √T: the entropy coupling works.

### 4.2 Sod shock tube (`sod.py`)

![Sod](figures/sod.png)

- **Setup.** Sod (1978), t = 0.2. The scale a = 0.4 gives θ = 0.48 on the
  left and a largest signal speed of 0.9.
- **Parameters.** μ = 2e-3, σ = 0.5, no sensor and no filter.

| N (cells per unit length) | L1 ρ | L1 u | L1 p | plateau ρ | plateau T |
|---|---|---|---|---|---|
| 200 | 5.9e-3 | 1.0e-2 | 4.4e-3 | +2.9 % | −3.6 % |
| 400 | 4.5e-3 | 8.6e-3 | 3.3e-3 | +2.9 % | −3.6 % |
| 800 | 3.6e-3 | 8.1e-3 | 2.7e-3 | +2.9 % | −3.6 % |

- **What passes.**
  - The rarefaction, the contact and the shock are in the right places.
  - p and u on the plateau are right.
  - The run is stable with no sensor. The shock has one overshoot cell.
- **What does not pass.**
  - Between the contact and the shock, T is 3.6 % too low and ρ is 2.9 % too
    high, at every grid. Renard et al. (2021a) report the same.
  - The cause: an entropy equation is not a conservation law, so the
    Rankine–Hugoniot entropy jump is not enforced. It is captured only as far
    as the viscous heating Φ is resolved inside the shock. The shock is two
    or three cells thick here, so it is not.
  - Because of this plateau error, the L1 errors stop converging.
  - The error grows with shock strength. Ms = 1.75 here; weak shocks
    (Ms ≲ 1.2) are much less affected.
- **Grid needed.** 200 cells per unit length already gives every wave. A finer
  grid does not remove the plateau error.

### 4.3 Isentropic vortex at Ma 0.5 (`vortex.py`)

![vortex](figures/vortex.png)

- **Setup.** Periodic n × n grid. Radius R = 0.06 n, swirl strength 0.3c,
  θ = 0.5, μ = 1e-4, σ = 0.5. The vortex is advected for one period.

| n | steps | velocity error (rms / rms of the vortex) |
|---|---|---|
| 50 (R = 3 cells) | 207 | 19.1 % |
| 100 (R = 6) | 414 | 4.1 % |
| 200 (R = 12) | 828 | 0.89 % |

- **Result.**
  - The convergence order is 2.2.
  - Shape, position and pressure dip are kept (figure, n = 100).
  - The vortex needs about 10 cells per radius for errors below 2 %.

### 4.4 Mach limit (`mach_limit.py`)

![Mach limit](figures/mach_limit.png)

- **Setup.** A uniform flow at Ma with random 1e-3 noise in ρ, u and T, on a
  32² periodic grid, for 3000 steps.
  - τ − ½ = 0.005 (high Reynolds number, the hard case).
  - The temperature comes from the CFL number (1 + Ma)c.
  - Flow along x or along the lattice diagonal.
- **Stability criterion.** The run must stay finite and the noise must not
  grow more than tenfold.
- **Reading the table.** Ma is scanned in steps of 0.25. Each entry is the
  last Ma before the first unstable one.

| σ | ψ | 0°, CFL 0.5 | 0°, CFL 0.8 | 45°, CFL 0.5 | 45°, CFL 0.8 |
|---|---|---|---|---|---|
| 0 | upwind | 1.0 | 3.0 | 1.0 | 1.0 |
| 0 | centred | 1.0 | 1.0 | 1.0 | 1.0 |
| **0.5** | **upwind** | **1.25** | **1.5** | **1.75** | **1.5** |
| 0.5 | centred | 1.0 | 1.0 | 1.0 | 1.0 |
| 0.9 | upwind | 0.25 | 0.5 | 0.25 | 0.5 |
| 0.9 | centred | 0.25 | 0.5 | 0.25 | 0.5 |

- **Reading.**
  - The upwind ψ with σ = 0.5 is the only setting that reaches the target
    Ma 1.5 in three of the four cases (1.25 at CFL 0.5, along x).
  - The centred ψ stops at Ma 1.0, as Renard et al. (2021b) predict.
  - σ = 0.9 fails at Ma 0.5 (CFL 0.5) or 0.75 (CFL 0.8) in this long, nearly
    inviscid test.
    It is fine for one vortex period (§4.3 used 0.5).
  - σ = 0 is not more stable here, unlike in the literature. With pure FD
    stresses and central gradients at τ − ½ = 0.005, odd–even modes grow
    (the single 3.0 is an outlier along x).
- **Lower temperature is not always more stable.** CFL 0.5 means θ ≈ 0.13 at
  Ma 1, and there the correction Γ ∝ (1 − θ) is large.
- **Practical limit on D2Q9:** Ma ≈ 1.25–1.5 with σ = 0.5, upwind ψ and
  CFL ≈ 0.8, for nearly inviscid flow. With more viscosity the margins grow.
- **For one vortex period** (a weaker test), upwind ψ with σ = 0.5 runs to
  Ma 1.8 with 3.5 % error on 64² (scratch scan, not in the CSV).

### 4.5 Which energy variable? (`energy_variants.py`)

![energy variants](figures/energy_variants.png)

| Energy variable | Sod plateau T (N = 400 / 800) | Sod L1 ρ (N = 800) | 1D noise, Ma 0 / 0.5 | 2D noise, Ma 0 / 0.5 |
|---|---|---|---|---|
| entropy s (recommended) | −3.6 % / −3.6 % | 3.6e-3 | stable / stable | stable / stable |
| total E, FV MUSCL + Rusanov (γ\|u\|) | −0.15 % / −0.03 % | 1.2e-3 | stable / stable | blow-up, step 18 / 39 |
| total E, LBM-consistent centred flux | blow-up | | stable / blow-up | stable / blow-up |

- **Total E with standard FV fluxes.**
  - It gives the right shock jump and converges at first order in L1.
  - It shows a start-up spike in T at the contact.
  - It is unstable in 2D, even at rest. This agrees with the linear analysis
    of Renard et al. (2021b).
- **Total E with the Zhao (2020) idea** (the populations carry the convective
  flux).
  - It cures the instability at rest.
  - Centred, it is unstable with mean flow.
  - Fully upwind, it is stable but very diffusive (diffusivity ≈ T/2).
  - Zhao et al. switch between the two with a shock sensor. That was not
    tried here.

---

## 5. Limits: Mach number, temperature, lattices

| Lattice | Realistic Ma (smooth flow) | Weak shocks | Notes |
|---|---|---|---|
| D2Q9 | ≤ 1.25–1.5 (prototype, σ = 0.5, upwind ψ); Renard: 1.3–1.5 | Ms ≲ 1.2 with a sensor (D4) | only Ψ_xxx, Ψ_yyy |
| D3Q27 | ≈ 1.5 expected (same defect structure as D2Q9) | as D2Q9 | the recommended 3D lattice |
| D3Q19 | ≈ 1 safe; 1.4–1.5 in ProLB with rotated basis + off-diagonal ψ + upwind | as D3Q27 but less isotropic | see below |

**Temperature.** The CFL rule (1 + Ma)√(γθ/3) ≤ 0.8 gives θ_max for each Ma:

| Ma | 0 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| θ_max (γ = 1.4) | 1.37 | 0.61 | 0.34 | 0.22 |

- Inside a run, T_max/T_min is limited only by the CFL rule at T_max and by
  stability at low θ.
- The prototype ran θ = 0.13–0.8. The literature uses θ ∈ [0.1, 0.8] (Renard
  2021b).
- A ratio of about 4–6 is realistic, for example a hot wall at 3 T_∞.
- Larger ratios cost time steps: Δt ∝ √(T_ref/T_max).

**What does not work on D3Q19.**
- Standard D3Q19 lacks H_xyz and represents H_xxy-type terms only in the
  combinations H_xxy ± H_yzz.
- With the standard equilibrium, Ψ_xxy = ρu_y[(θ − 1)/6 + u_z²/2] and
  Ψ_xyz = ρu_xu_yu_z are nonzero.
- The first is linear in u when θ ≠ 1. It gives a wrong, anisotropic stress
  even at low Mach number whenever T ≠ T_ref.
- It is removed by the rotated basis, but Ψ_xyz remains. It needs off-diagonal
  ψ terms (S_xy = −∂_z(ρu_xu_yu_z) and cyclic), and isotropy is still worse
  than D3Q27 (Guo 2020).
- The 2D prototype cannot test D3Q19. The D2 tests must (§6).

**Rejected alternatives.**
- *Two-population or single-population thermal LBM* (Prasianakis & Karlin;
  Saadat et al.):
  - it needs a second set of Q populations for energy, so double memory;
  - supersonic flow used shifted lattices until 2021.
  - It is a valid alternative, but the hybrid needs one scalar per cell and is
    what the plan approved.
- *Shifted or high-order lattices* (Frapolli; D2V37 and D3V39; Latt 2020):
  outside the agreed Ma ≤ 1.5, standard-lattice scope.
- *Pressure-based HRR* (Farag 2020, 2021):
  - it reaches higher Ma on D3Q19r, but needs a predictor–corrector for ρ, and
    Σf = p/c_s² changes what Lattiflow's f means;
  - Farag (2021) shows it equals an improved density-based scheme, so we keep
    density-based.
  - Revisit it if Ma 2–3 is approved.
- *Numerical equilibria* (Latt 2020): fail near Ma 1.3 on standard lattices.
- *Conservative E with standard FV fluxes:* unstable in 2D (§4.5).

---

## 6. Implementation plan D2–D6

The plan follows Lattiflow's one-file-per-step layout (code-guide.md §2). The
compressible solver runs its own kernels, as the phase field does
(`phase_step.hpp`). Gradients need neighbour moments, so a moments pass comes
first. Memory per cell: Q populations ×2, plus ρ, u (D components), T, s and
s* (about D + 4 scalars).

### D1 (in progress elsewhere): HRR collision

The D1 agent adds HRR to `collision.hpp` (`CollisionModel`).

**Needed from D1:** a function that takes a given a₁ (σ-blended) and builds
f^neq with the recursive third-order terms. D2 then extends it with θ and ψ.

**Check when it lands:**
- σ, the FD gradient (isotropic) and dev[·] match §3.4;
- the D3Q19 recursion uses the rotated basis.

### D2: thermal equilibrium and the correction term ψ

**Files.**
- `equilibrium.hpp`: `feq_thermal<S>(i, rho, u, theta)` with the supported
  third-order terms per lattice (§3.2). D3Q19 uses the rotated basis.
- New `compressible.hpp`: `gamma_defect()`, `psi_moments()` (upwind ∂Γ, E2,
  D3Q19 off-diagonal terms), and `psi_i()`.
- `collision.hpp`: HRR with θ, τ = μ/p + ½, and +½ψ (§3.4).
- New `compressible_step.hpp`:
  - `CompMoments` kernel: pull f, store ρ, u, T;
  - `CompStreamCollide` kernel: pull, then collide with gradients from the
    stored fields.
- At this step T is held fixed (frozen temperature field) or isothermal at
  θ ≠ 1, so D2 tests the LBM part alone.

**Done when:**
1. **Shear waves at 0° and 45°** (the §4.0 table) on D2Q9, D3Q19 and D3Q27,
   θ ∈ {0.5, 1, 1.3}, σ ∈ {0.5, 1}. The viscosity is within 3 % of the target
   at 64 cells per wavelength, and the 45° and 0° results agree within 2 %.
   This catches a double-counted ψ.
2. **3D only:** shear waves in the planes (x, y) and (x, z), plus the diagonal
   (1, 1, 1), so that the D3Q19 off-diagonal ψ terms are exercised.
3. **Galilean invariance:** the same shear wave on a uniform flow at Ma 0.5
   and 1 (u ⟂ k). Its viscosity is the same as at rest, within 3 %.
4. A Python check against `docs/compressible/prototype/hybrid.py` on D2Q9:
   identical to round-off for 10 steps with T frozen.

### D3: the FV entropy equation, coupled every step

**Files.**
- New `energy.hpp`: `muscl_faces()` (κ = 1/3, van Albada), `entropy_rhs()`
  (upwind advection, centred conduction, Φ).
- `compressible_step.hpp`: kernels `EntropyStage1` and `EntropyStage2`, and
  the step order of §3.5.
- `solver_impl.hpp`: `run_compressible_steps()`.
- `lattiflow.hpp`: Config fields `compressible`, `gamma`, `prandtl`, `mu`,
  `mach_max`, `temperature_ratio_max`; the unit choice of §3.6 lives in one
  helper.
- Python: `Solver(..., compressible=True)` with `temperature()` and
  `pressure()` outputs.
- `fields.hpp`: initial T or p.

**Done when** (each is a C++ or Python test plus a docs check):
1. Sound speed at θ = 0.3 and 0.8 within 1e-3 (as §4.1), on all three
   lattices.
2. Isentropic vortex at Ma 0.5, one period: 100² gives ≤ 5 %, 200² gives
   ≤ 1.2 %, and the order is ≥ 1.8 (as §4.3). In 3D, a vortex column on
   D3Q27 and D3Q19.
3. Sod at N = 400: L1(ρ) ≤ 6e-3, and wave positions within 2 cells. The
   plateau T error of −3.6 % is the expected value, logged, not hidden.
4. Thermal Couette flow (viscous heating and conduction) against the exact
   profile, within 1 % at 32 cells (Farag 2020 test).
5. The noise test of §4.4 is stable at Ma 1.25 (σ = 0.5, CFL 0.8), in 2D and
   3D.

### D4: shock sensor, selective filter, and (if approved) conservative energy

**Files.**
- `compressible.hpp`: a density-based sensor,
  ε = |ρ_{i−1} − 2ρ_i + ρ_{i+1}|/(ρ_{i−1} + 2ρ_i + ρ_{i+1}) (Farag 2021). It
  catches contacts too.
- In cells with a high ε:
  - set σ → 0 (pure FD stress);
  - add artificial bulk viscosity μ_β = 0.05 μ Ma_local (Farag 2021), or
    ε-scaled viscosity (Guo 2020);
  - use the limited MUSCL face values (limiter off elsewhere).
- Optional selective filter: a 6th-order filter on ρ, u and s, with
  coefficient ~0.05, applied every n steps.
- **If Q1 is answered "conservative":** E with the Zhao (2020)
  population-based flux, centred in smooth regions and upwind at the
  sensor. §4.5 shows it is not stable without the sensor.

**Done when:**
1. Sod at N = 400 has no overshoot above 2 %.
2. Shock–vortex interaction (Ms 1.2, Mv 0.25, Re 800; Inoue & Hattori setup as
   used by Renard 2021a and Farag 2020): the sound-pressure profile matches the
   reference within 5 %.
3. The vortex test at Ma 0.5 is not degraded by more than 10 % (the sensor
   stays off in smooth flow).
4. If conservative: the Sod plateau T error is ≤ 0.5 % at N = 400.

### D5: boundaries

**Files.**
- `boundary_table.hpp`: new `BcEntry` types `kBcAdiabaticWall`,
  `kBcIsothermalWall`, `kBcInflow`, `kBcOutflow`.
- `boundary.hpp`: the regularized reconstruction (σ = 0) from macroscopic
  values and one-sided gradients.
- `energy.hpp`: wall fluxes of s (zero for adiabatic walls; T_w for
  isothermal walls).
- Outflow: fixed p first, then characteristic (LODI) if reflections matter.
- Sutherland's law for μ(T).

**Done when:**
1. Thermal Couette flow with isothermal walls matches the exact profile
   within 1 %.
2. Compressible Poiseuille flow with adiabatic walls conserves mass within
   1e-10 per step.
3. An acoustic pulse leaving through the outflow reflects ≤ 5 % (fixed p) or
   ≤ 1 % (characteristic) of its amplitude.
4. A laminar flat plate at Ma 0.5 has skin friction within 3 % of the
   compressible Blasius solution.

### D6: refined grids

**Files.**
- `refined_*`: carry T and s on blocks; `level_coupling.hpp` rescales a₁
  between levels with the local τ = μ/p + ½.
- Acoustic scaling (Δt ∝ Δx) keeps the CFL number the same on every level.
- Interface fluxes of s: interpolate in the ghost cells. Use flux matching if
  conservative E is chosen.

**Done when:**
1. The vortex at Ma 0.5 crosses a refinement interface (2:1) with ≤ 1.5 times
   the uniform-grid error.
2. An acoustic pulse crosses the interface with ≤ 2 % reflection.
3. The mass of the whole domain is conserved to round-off.

---

## 7. Open questions for the user (before D2)

1. **Energy variable.**
   - *Entropy (recommended for D3):* robust and simple, but a 3.6 % T error
     behind an Ms = 1.75 shock.
   - *Conservative total energy in D4,* via the Zhao (2020) flux plus a
     sensor: more work and not yet shown stable here.
   - Or leave all shock-dominated cases to Wave E.
2. **D3Q27 for 3D compressible runs?**
   - Recommended: D3Q27 required (clean diagonal correction, best isotropy).
   - D3Q19 allowed only with the rotated basis and the off-diagonal ψ terms,
     and documented as "Ma ≲ 1, check isotropy".
   - D3Q19 saves 30 % memory, but needs extra code and testing in D2.
3. **The Mach target.**
   - In the prototype, Ma 1.5 is at the edge of stability on D2Q9 (1.25 at
     CFL 0.5).
   - Is "Ma ≤ 1.25 guaranteed, 1.5 best effort with the D4 sensor" acceptable?
     Or should D2 also try the fourth-order HRR terms and the F-at-(t − Δt)
     projection of Farag (2021), which push the limit higher?
4. **Time-step cost.** At Ma 1.5 the CFL rule forces θ ≈ 0.22, about 2.1 times
   more steps than an isothermal run at θ = 1 for the same physical time. Is
   that acceptable, or should the user choose the CFL number?
5. **The upwind ψ.**
   - First-order upwind is needed for stability.
   - It adds an O(Δx) error to the normal stresses, of size ½|u|·∂Γ.
   - Make it second-order upwind-biased (Guo 2020) below Ma ≈ 0.8 and
     first-order above? A test in D2 can decide.
6. **Bulk viscosity.** Zero, via E2, as in Renard (2021a); or Stokes plus a
   user value?
7. **Precision.** The entropy form uses exp and log. Should single precision
   be allowed for compressible runs? (Suggestion: double only, at first.)

---

## 8. References

Status: **verified** means the DOI, authors, year, journal and pages were
checked against Crossref or OpenAlex. "Full text" means it was read from the
open copy given.

1. Feng, Y., Boivin, P., Jacob, J. & Sagaut, P. 2019 Hybrid recursive regularized thermal lattice Boltzmann model for high subsonic compressible flows. *J. Comput. Phys.* **394**, 82–99. doi:10.1016/j.jcp.2019.05.031. Verified; full text https://hal.science/hal-02142837
2. Renard, F., Feng, Y., Boussuge, J.-F. & Sagaut, P. 2021a Improved compressible hybrid lattice Boltzmann method on standard lattice for subsonic and supersonic flows. *Comput. Fluids* **219**, 104867. doi:10.1016/j.compfluid.2021.104867. Verified; full text arXiv:2002.03644
3. Renard, F., Wissocq, G., Boussuge, J.-F. & Sagaut, P. 2021b A linear stability analysis of compressible hybrid lattice Boltzmann methods. *J. Comput. Phys.* **446**, 110649. doi:10.1016/j.jcp.2021.110649. Verified; full text arXiv:2006.08477
4. Guo, S., Feng, Y., Jacob, J., Renard, F. & Sagaut, P. 2020 An efficient lattice Boltzmann method for compressible aerodynamics on D3Q19 lattice. *J. Comput. Phys.* **418**, 109570. doi:10.1016/j.jcp.2020.109570. Verified; full text https://hal.science/hal-03232070
5. Farag, G., Zhao, S., Coratger, T., Boivin, P., Chiavassa, G. & Sagaut, P. 2020 A pressure-based regularized lattice-Boltzmann method for the simulation of compressible flows. *Phys. Fluids* **32**, 066106. doi:10.1063/5.0011839. Verified; full text https://hal.science/hal-02885427
6. Farag, G., Coratger, T., Wissocq, G., Zhao, S., Boivin, P. & Sagaut, P. 2021 A unified hybrid lattice-Boltzmann method for compressible flows: bridging between pressure-based and density-based methods. *Phys. Fluids* **33**, 086101. doi:10.1063/5.0057407. Verified; full text https://hal.science/hal-03324229
7. Zhao, S., Farag, G., Boivin, P. & Sagaut, P. 2020 Toward fully conservative hybrid lattice Boltzmann methods for compressible flows. *Phys. Fluids* **32**, 126118. doi:10.1063/5.0033245. Verified; full text https://hal.science/hal-03087980
8. Coreixas, C., Wissocq, G., Puigt, G., Boussuge, J.-F. & Sagaut, P. 2017 Recursive regularization step for high-order lattice Boltzmann methods. *Phys. Rev. E* **96**, 033306. doi:10.1103/PhysRevE.96.033306. Verified; full text arXiv:1704.04413
9. Jacob, J., Malaspinas, O. & Sagaut, P. 2018 A new hybrid recursive regularised Bhatnagar–Gross–Krook collision model for lattice Boltzmann method-based large eddy simulation. *J. Turbul.* **19** (11–12), 1051–1076. doi:10.1080/14685248.2018.1540879. Verified; full text hal-02114308
10. Prasianakis, N. I. & Karlin, I. V. 2007 Lattice Boltzmann method for thermal flow simulation on standard lattices. *Phys. Rev. E* **76**, 016702. doi:10.1103/PhysRevE.76.016702. Verified; full text arXiv:cond-mat/0703598
11. Saadat, M. H., Bösch, F. & Karlin, I. V. 2019 Lattice Boltzmann model for compressible flows on standard lattices: variable Prandtl number and adiabatic exponent. *Phys. Rev. E* **99**, 013306. doi:10.1103/PhysRevE.99.013306. Verified; abstract only
12. Saadat, M. H., Dorschner, B. & Karlin, I. V. 2021 Extended lattice Boltzmann model. arXiv:2102.09512 (preprint; the journal version was not checked: unverified)
13. Frapolli, N., Chikatamarla, S. S. & Karlin, I. V. 2016a Lattice kinetic theory in a comoving Galilean reference frame. *Phys. Rev. Lett.* **117**, 010604. doi:10.1103/PhysRevLett.117.010604. Verified; abstract only
14. Frapolli, N., Chikatamarla, S. S. & Karlin, I. V. 2016b Entropic lattice Boltzmann model for gas dynamics: theory, boundary conditions, and implementation. *Phys. Rev. E* **93**, 063302. doi:10.1103/PhysRevE.93.063302. Verified; abstract only
15. Hosseini, S. A., Darabiha, N. & Thévenin, D. 2020 Compressibility in lattice Boltzmann on standard stencils: effects of deviation from reference temperature. *Phil. Trans. R. Soc. A* **378**, 20190399. doi:10.1098/rsta.2019.0399. Verified; abstract only (no numbers used)
16. Latt, J., Coreixas, C., Beny, J. & Parmigiani, A. 2020 Efficient supersonic flow simulations using lattice Boltzmann methods based on numerical equilibria. *Phil. Trans. R. Soc. A* **378**, 20190559. doi:10.1098/rsta.2019.0559. Verified; full text Europe PMC PMC7333948. (Not JCP 2021, as first remembered.)
17. Guo, S. & Feng, Y. 2024 Hybrid compressible lattice Boltzmann method for supersonic flows with strong discontinuities. *Phys. Fluids* **36**, 076129. doi:10.1063/5.0221289. Verified; abstract only
18. Wissocq, G., Taileb, S., Zhao, S. & Boivin, P. 2023 A hybrid lattice Boltzmann method for gaseous detonations. *J. Comput. Phys.* **494**, 112525. doi:10.1016/j.jcp.2023.112525. Verified; not read
19. Sod, G. A. 1978 A survey of several finite difference methods for systems of nonlinear hyperbolic conservation laws. *J. Comput. Phys.* **27**, 1–31. doi:10.1016/0021-9991(78)90023-2. Verified
20. Toro, E. F. 1999 *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 2nd edn. Springer. doi:10.1007/978-3-662-03915-1. Verified (exact Riemann solver, ch. 4)

Shock–vortex reference setup: Inoue, O. & Hattori, Y. 1999 *J. Fluid Mech.* 380, 81–116. Unverified; cited as used by references 2 and 5.
