# Validation

Every validation case with its reference and result.

Eight of them as figures (click a card for its page); the tables below have all, sorted by topic.

:::::{grid} 1 2 2 2
:gutter: 3

::::{grid-item-card} Lid-driven cavity
:link: ../examples/cavity
:link-type: doc
:img-top: ../cavity.png
:img-alt: Speed and streamlines in a lid-driven cavity at Re = 100, and the centre-line velocity against Ghia, Ghia and Shin
:class-card: lf-plot

Velocity on the centre line, Re = 100. Circles: Ghia, Ghia and Shin (1982).
::::

::::{grid-item-card} Turbulent channel
:link: ../turbulence/channel_re180
:link-type: doc
:img-top: ../turbulence/channel_re180.png
:img-alt: Mean velocity, root-mean-square velocities and Reynolds shear stress in wall units for 48 and 64 cells across half the channel, with the spectral simulation
:class-card: lf-plot

Mean and fluctuations of the velocity. Black: the spectral simulation of Moser, Kim and Mansour (1999).
::::

::::{grid-item-card} Taylor–Green vortex, Re = 1600
:link: ../turbulence/taylor_green_re1600
:link-type: doc
:img-top: ../turbulence/taylor_green_re1600.png
:img-alt: Loss of kinetic energy and resolved dissipation against time for 128, 256 and 384 cells along each side, with the spectral solution
:class-card: lf-plot

Loss of energy on three grids. Dashed: a spectral solution (van Rees et al. 2011).
::::

::::{grid-item-card} Cylinder on springs
:link: ../examples/viv_cylinder
:link-type: doc
:img-top: ../viv/viv.png
:img-alt: Amplitude and frequency of the motion against the reduced velocity, with published amplitudes, and the motion in time inside and outside lock-in
:class-card: lf-plot

Amplitude and frequency of the motion against published values.
::::

::::{grid-item-card} Steady states of plane Couette flow
:link: ../examples/ecs_couette
:link-type: doc
:img-top: ../ecs/couette_bifurcation.png
:img-alt: Dissipation against Reynolds number for all branches
:class-card: lf-plot

Eleven unstable solutions. Dashed lines and squares: Gibson, Halcrow and Cvitanović (2009).
::::

::::{grid-item-card} Rising bubble
:link: ../examples/rising_bubble
:link-type: doc
:img-top: ../rising_bubble.png
:img-alt: Surface of the bubble at four times and the three benchmark quantities in time
:class-card: lf-plot

Height, speed and shape. Black marks: the benchmark of Hysing et al. (2009).
::::

::::{grid-item-card} Ice over convecting water
:link: ../examples/melting_ice
:link-type: doc
:img-top: ../ice/ice_two_papers.png
:img-alt: Three long boxes with rolls in the water and a wavy surface of the ice above them, and two charts: the height of the water rises and stays near the line of the paper; from melting and from freezing it ends at nearly the same height
:class-card: lf-plot

Height of the water under the ice. Dashed: Toppaladoddi (2021) and Purseed et al. (2020).
::::

::::{grid-item-card} Dam break
:link: ../examples/dam_break
:link-type: doc
:img-top: ../dam_break.png
:img-alt: The water at three times, and the position of its front beside the measured points
:class-card: lf-plot

Position of the front. Circles: measured by Martin and Moyce (1952).
::::

:::::

## Flow in simple channels and boxes

| Case | Reference | Result |
|---|---|---|
| Cylinder at Re = 100 (`examples/cylinder.py`) | St → 0.164–0.166 unconfined (Williamson 1996) | St = 0.240 / 0.191 / 0.176 at blockage 20 / 10 / 5 % |
| Taylor–Green vortex, all lattices × precisions × devices | exact decay | 0.13 % amplitude error |
| Poiseuille channel, BGK vs TRT (Λ = 3/16) vs MRT, τ = 0.6 / 1 / 1.5 / 2.5 | exact parabola | BGK 3.7·10⁻³ … 7.9·10⁻² (grows with τ); TRT and MRT ≤ 4·10⁻⁹ for every τ, D2Q9 / D3Q19 / D3Q27 |
| Taylor–Green vortex with TRT and MRT, CPU and GPU | exact decay | 0.097 % amplitude error; CPU = GPU bit for bit |
| Poiseuille channel (body force + walls), all lattices × precisions × devices | exact parabola | L2 error 2–4·10⁻⁴ |
| Couette flow (moving wall) | exact linear profile | 2·10⁻¹¹ |
| Lid-driven cavity, Re = 100, 128² | Ghia, Ghia & Shin (1982) | max deviation 0.5 % of lid speed |

## Collision models and turbulence

| Case | Reference | Result |
|---|---|---|
| 3D Taylor–Green vortex, D3Q19 32³, Re = 19 200 | stability | BGK blows up; BGK or TRT + Smagorinsky (Cs = 0.17) stable, energy decays to 3 % / 2 % |
| 3D Taylor–Green vortex, Re = 1600, transition and decay, BGK, D3Q19, 128³ / 256³ / 384³, GPU ([page](../turbulence/taylor_green_re1600.md), `docs/turbulence/taylor_green_re1600.py`) | pseudo-spectral solution with 512³ modes (van Rees, Leonard, Pullin & Koumoutsakos 2011): peak of −dE/dt 0.012858 at t = 8.97; the file is not in the repository | peak 0.012387 / 0.013156 / 0.012908 (−3.7 % / +2.3 % / +0.4 %); resolved share of the loss at the peak 63 % / 82 % / 91 % |
| Turbulent channel, Re_τ = 178, BGK, D3Q19, 48 / 64 cells across the half height, box 6.25 × 2 × 3.125, GPU ([page](../turbulence/channel_re180.md), `docs/turbulence/channel_re180.py`) | spectral simulation of Moser, Kim & Mansour (1999): centre-line velocity 18.301, largest ⟨uu⟩ 7.066; the files are not in the repository | centre-line velocity 18.168 / 18.204 (−0.73 % / −0.53 %); mean profile within 0.481 / 0.300 u_τ; largest ⟨uu⟩ 7.465 / 7.511 (+5.6 % / +6.3 %): **6 % high, not converging with the grid, cause open** |
| Eddy diffusivity of a scalar with the Smagorinsky model (`turbulent_prandtl`): a wave across uniform shear, lattice and finite-volume scalars, 64 cells | decay with D + ν_t/Pr_t | diffusivity off by 2.1·10⁻⁴ (2D) and at most 9.6·10⁻⁴ (3D), order 2 |
| Eddy diffusivity on two levels: steady flux between two walls, 32 coarse cells | exact profile, with another slope on each level | largest error 10⁻⁵ (lattice), 5·10⁻³ (finite volumes) of the difference between the walls |

## Walls, inlets and outlets

| Case | Reference | Result |
|---|---|---|
| Inlet / outlet channel | mass balance, developed parabola | flux constant to 10⁻¹⁴; u_max/u_mean = 1.499 |
| Free slip: half channel vs full channel, D2Q9 / D3Q19 / D3Q27 (`docs/boundaries/boundary_check.py`) | full channel | equal to 3·10⁻¹⁴ |
| Partial slip, l_s = 0 / 1 / 4 / 16, TRT and BGK | exact Navier-slip Poiseuille | TRT ≤ 6·10⁻⁷, slip length exact; BGK 2–5·10⁻⁴ (bounce-back slip) |
| Parabolic inlet profile, pressure outlet; amplitude 1 + 0.5 sin(2πt/2000) | mass balance, parabola, a(t) | flux constant to 2·10⁻¹³, shape 2.4·10⁻³; flux / a(t) constant to 1.2·10⁻³ |
| Zero-gradient outlet, uniform inlet, free-slip channel | mass balance | flux constant to 10⁻¹⁴, density steady (with no-slip walls mass piles up: [guide §5](../boundaries/boundary-guide.md#5-zero-gradient-outlet-and-pressure-inlet)) |
| Pressure inlet + pressure outlet | Hagen–Poiseuille | flux constant to 10⁻¹²; profile 2·10⁻³ |

## Heat, salt and other scalars

| Case | Reference | Result |
|---|---|---|
| Scalar walls: fixed flux, Robin h = 0.01 / 1 | exact linear profiles | 6·10⁻¹¹ / 5·10⁻¹³ / 3·10⁻¹³ |
| Scalar: diffusion of a sine mode, all lattices × precisions × devices | exact decay | 0.08–0.11 % amplitude error |
| Scalar: advection–diffusion in uniform flow | exact decay and drift | 0.25–0.4 % amplitude, ≤ 5·10⁻⁴ rad phase |
| Scalar: conduction between a hot and a cold wall | exact linear profile | 3·10⁻⁹ |
| Scalar: channel filled from the inlet | C = 1 everywhere | 1.4·10⁻³ (1.4·10⁻² in the outlet layer) |
| Scalar: insulated walls + shear flow | conservation | drift 5·10⁻¹³, no negative values |
| Scalar held on a shape: conduction between two circles, inner radius 7.3 / 14.5 cells (`python/tests/test_shape_scalar.py`) | exact logarithmic profile | largest error 1.4 % / 0.8 % of the difference; heat right to 0.7 % |
| Finite-volume scalars: walls with a given flux or a Robin condition, uniform and refined grid (`python/tests/test_fv_walls.py`) | linear profiles in any flow; decaying profiles; total against the flux | 5·10⁻¹⁵; second order; 5·10⁻¹⁴ |
| Finite-volume scalars: laminar channel, the same flux at both walls, 8 / 16 cells (same file) | Nu = 140/17 = 8.2353 | 8.2287 / 8.2337 |
| Heated square cavity, Pr = 0.71, Ra = 10³ / 10⁴ / 10⁵ (32² / 64² / 64²) | Nu = 1.118 / 2.243 / 4.519 (de Vahl Davis 1983) | −0.09 % / −0.01 % / −0.31 % (−0.05 % at 128²); single precision the same |
| Rayleigh–Bénard onset, rigid walls, H = 48 | Ra_c = 1707.76 (linear theory) | 1711.9 (+0.24 %) |
| Salt-finger onset: T + S, Lewis number 4, density ratio 2, H = 32 | Ra_S − Ra_T = 1707.76 → Ra_S,c = 3415.5 | 3436.3 (+0.6 %); stable with equal diffusivities |

## Ice

| Case | Reference | Result |
|---|---|---|
| Ice: a front that melts / freezes in 1D, 16 cells (`python/tests/test_ice.py`, [table](../algorithms/ice.md#accuracy)) | exact solution of Neumann | 0.05 / 0.03 cells off on average; 0.18 / 0.37 cells with the conductivity and heat capacity of real ice |
| Ice over water that convects, warm plate below and cold plate above, Ra = 10⁶, Pr = 1 (`docs/ice/two_papers.py`, [page](../examples/melting_ice.md#against-two-papers)) | Toppaladoddi (2021): Nu = 16.27, Ra of the water at the end about 6.5·10⁶ | Nu = 15.87 / 16.09 with 640 × 160 / 1280 × 320 cells, Ra 6.31·10⁶ on both; on adaptive blocks, 32 % of the box in fine cells: Nu = 15.74 |
| Same, melting point in the middle between both plates: height of the water at the end when ice melts / when water freezes (same script) | 0.866, formula (17) of Purseed et al. (2020), which takes the ice as flat | 0.866 / 0.849 with 720 × 80 cells, 0.867 / 0.849 with 1440 × 160. Partly luck: Nu is about 15 % / 7 % above the one in the formula |
| Same, melting point 0.9: the water freezes until the flow stops | exact height 0.1 (Purseed et al. 2020) | 0.1000 with 80 cells, where 0.1 is an edge between two cells; a flat surface at rest can be half a cell off ([table](../algorithms/ice.md#accuracy)) |
| Flat ice under a linear shear of warm salty water, 64 / 128 / 256 cells across the water (`docs/ice/ice_current.py`, [page](../ice/ice_current.md)) | separate finite-volume solution of the same equations (`docs/ice/ice_current_reference.py`) | melting rate 0.30 / 0.11 / 0.04 % off on average, largest difference 1.7 / 0.4 / 0.2 % for x between 0.25 and 1.75 heights, as means of two neighbouring cells |
| Flat ice: how fast it melts in water at rest, 1D, 32 / 64 cells (`python/tests/test_flat_ice.py`, [table](../algorithms/ice.md#flat-ice)) | exact solution for a surface that stays | 0.19 / 0.052 % off (heat 10 times as fast as salt), 0.053 / 0.015 % (100 times, `finer=4`), 0.045 / 0.011 % (fresh water), 0.60 / 0.15 % (freezing) |

## Two-phase flow

| Case | Reference | Result |
|---|---|---|
| Two-phase: static droplet, 128², R = 12–32, W = 4, σ = 10⁻³ (`docs/multiphase/laplace.py`) | Δp = σ/R | density ratio 1: +1.1 … 0.0 %; ratios 10, 100 and 1000: +1.4 … +0.2 %; spurious currents 2.1·10⁻⁶ / 9·10⁻⁹ (ratio 1 / 1000); ∫φ to 2·10⁻¹² |
| Two-phase: drop that oscillates, W = 4, density ratios 1, 10 and 100 (`docs/multiphase/oscillation.py`) | exact linear theory of two viscous fluids | period +3.5 / +1.7 / +1.1 % at R = 32 / 48 / 64 (ratio 1, ν = 0.01), +1.4 % at ratio 10 and +0.4 % at 100 (R = 32) |
| Two-phase: layered Poiseuille, viscosity ratio 10, h = 32 | diffuse-interface solution; sharp interface | 0.10 % (TRT 0.08 %); 7.6 % (4.2 % at h = 64) |
| Two-phase: Rayleigh–Taylor, At = 0.5, Re = 3000, a₀ = 0.01 L (`examples/rayleigh_taylor.py`) | linear theory for an interface of 4 cells (`docs/multiphase/rt_linear.py`); Goncharov (2002) bubble speed | growth rate 0.0 % (L = 128), +0.4 % (L = 256); bubble 1.02 / 0.97 / 0.99 × at t* = 2 / 3 / 4 (Re = 256) |
| Two-phase: rising bubble, Hysing et al. (2009) case 1 (ratio 10), `examples/rising_bubble.py`, D = 32 / 64 / 128 / 256 cells ([page](../examples/rising_bubble.md)) | V_c,max = 0.2419 ± 0.0002, c_min = 0.9012 ± 0.0001, y_c(3) = 1.081 ± 0.001 | V_c,max 0.2394 / 0.2397 / 0.2402 / 0.2405; c_min 0.9068 / 0.9022 / 0.9012 / 0.9015; y_c(3) 1.0653 / 1.0727 / 1.0767 / 1.0788 |
| Two-phase: rising bubble, Hysing case 2 (ratio 1000), the same script and grids | first peak 0.2502–0.2524, second peak 0.2393–0.2440, y_c(3) = 1.125–1.138 | first peak 0.2526 / 0.2515 / 0.2508 / 0.2496; second peak 0.2166 / 0.2203 / 0.2264 / 0.2301; y_c(3) 1.0900 / 1.1026 / 1.1141 / 1.1237 |
| Two-phase: dam break, Re = 500 / 2000 / 4000 with 32 / 64 / 128 cells across the column (`examples/dam_break.py`, [page](../examples/dam_break.md)) | position of the front, measured (Martin & Moyce 1952) | 4.9 / 3.9 / 3.5 % behind on average, 7.9 / 6.2 / 5.9 % at most; in 3D, in a channel of the width of the column, at Re = 500: 6.8 % and 10.9 % |

## Porous media

| Case | Reference | Result |
|---|---|---|
| Brinkman channel, low permeability, H = 32 → 64 | second-order convergence | BGK ratio 2.80 (τ-dependent wall error); TRT ratio 3.52 for every τ, error 5.1·10⁻³ at H = 32 (BGK 2.5·10⁻²) |
| Porous: uniform medium, Darcy and Forchheimer, all lattices × precisions × devices | u = GK/ν; quadratic Forchheimer root | 10⁻⁶ (double), 10⁻⁴ (single) |
| Porous: Brinkman channel (ε = 0.6, K = 4) | cosh profile | 0.55 % of u_max; low K (r Δx ≈ 0.9) converges at 2nd order |
| Porous: clear fluid over a porous layer | exact coupled solution | 0.23 % / 0.58 % |
| Porous: block inside a refined box | regular solver on the fine grid | 9.7·10⁻⁴ |
| Porous: bed under clear fluid on two levels, Da = 10⁻², 10⁻³ and 3·10⁻⁴, 60 fine cells across the channel | exact Brinkman solution | largest error 4.5·10⁻⁴, 1.8·10⁻³ and 3.6·10⁻³ of u_max (uniform grid with the fine cells: 4.0·10⁻⁴, 1.8·10⁻³ and 3.6·10⁻³) |

## Bodies

| Case | Reference | Result |
|---|---|---|
| Vortex-induced vibration, spring-mounted cylinder, 1 DOF, ζ = 0, D = 20 cells (`examples/viv_cylinder.py`, [page](../examples/viv_cylinder.md)): Re = 150, m\* = 8/π, U\* = 3 / 4 / 5 / 6 / 7 / 8 | A/D = 0.075 / 0.551 / 0.520 / 0.459 / 0.370 / 0.084 (Ahn & Kallinderis case as computed by Qin et al. 2020, arXiv:2003.12186) | 0.073 / 0.563 / 0.521 / 0.443 / 0.336 / 0.078; with D = 40 cells, U\* = 4 / 5 / 6 / 7: 0.560 / 0.526 / 0.460 / 0.367; locked in (f ≈ f_n) for U\* = 4–7 |
| Same, Re = 100, m\* = 10, U\* = 4 / 4.5 / 5 / 5.5 / 6 / 7 / 8 | onset near U\* ≈ 4.6 (Cheng, Lien & Dowell, arXiv:2406.04538); A/D ≈ 0.49 at U\* = 6 (Menon & Mittal 2020); 0.55–0.57 at U\* = 5 with 2 DOF | 0.027 / 0.117 / 0.561 / 0.535 / 0.495 / 0.348 / 0.170; f D/U = 0.1938 at U\* = 5 (2-DOF references: 0.19) |
| Body that the flow turns: ellipse with half axes a and a/2 in shear flow G y, Re = 0.1, a = 8 / 16 cells ([methods §13.1](../methods.md#131-spring-mounted-bodies-fluidstructure-interaction)) | half a turn takes 2.5 π/G (Jeffery 1922, no inertia) | 5.4 % / 2.8 % longer |
| Sphere that falls in a closed box of liquid, Re = 1.4 / 30, 18 cells across it ([methods §13.1](../methods.md#131-spring-mounted-bodies-fluidstructure-interaction)) | largest speed 0.036 / 0.120 m/s, measured (ten Cate et al. 2002) | 0.0344 / 0.1197 m/s |

## Dye and grains

| Case | Reference | Result |
|---|---|---|
| Grains: share of the silt that convection rolls keep up, 24 / 48 / 96 cells (`examples/settling_grains.py`, [page](../examples/settling_grains.md)) | share of the water inside closed lines (Stommel 1949): 41.9 / 42.9 / 43.3 % | 43.8 % on every grid |

## Grid refinement

| Case | Reference | Result |
|---|---|---|
| Refined grid, no refinement | regular solver | identical in double precision; 2.6·10⁻¹² in single |
| Refined grid: Couette, interfaces along / across the shear, block sizes 16 / 32 / 64 | exact linear profile | ≤ 1.1·10⁻⁵ of U |
| Refined grid: Poiseuille, interfaces along / across, 3 levels | exact parabola | ≤ 3.4·10⁻⁴ of u_max (uniform grid: 1.3·10⁻⁴) |
| Refined grid: start-up Poiseuille | series solution | ≤ 3.1·10⁻⁴ of u_max (uniform: 2.2·10⁻⁴) |
| Refined grid: cylinder at Re = 100, free-slip channel walls (`examples/cylinder_refined.py`) | uniform fine grid | `--steps 30000`: St 0.1919 vs 0.1918, wake amplitude 1.3668 vs 1.3660, 65 % of the cells |
| Refined grid: scalar, no refinement / conduction through an interface | regular solver / exact linear profile | identical / 6·10⁻¹⁰ |
| Refined grid: heated cavity Ra = 10⁴, hot and cold walls refined | Nu = 2.243 (de Vahl Davis) | 2.2446 (+0.07 %) |
| Refined grid: mean Nusselt number of a warm cylinder in a wide stream, Pr = 0.7, Re = 20 / 40 / 100, 48 cells across it (`examples/heated_cylinder.py`, [page](../examples/heated_cylinder.md)) | 2.463 / 3.278 / 5.02 (Deka & Sen 2024); 5.09 at Re = 100 (Golani & Dhiman 2014) | 2.454 / 3.271 / 5.151; at Re = 100 it is 1.3 and 2.6 % above the two published values |

## Adjoint optimization

| Case | Reference | Result |
|---|---|---|
| Adjoint: dot-product test ⟨J v, w⟩ = ⟨v, Jᵀw⟩, collision / streaming / step, D2Q9 and D3Q19, BGK and TRT (`tests/test_adjoint.cpp`) | exact transpose | worst 8.9·10⁻¹⁴ |
| Adjoint: one step against a complex-step NumPy reference (`docs/adjoint/adjoint_step_check.py`) | independent implementation | forward 1.1·10⁻¹⁵ after 400 steps; adjoint 3.8·10⁻¹⁶ (populations), 2.1·10⁻¹⁶ (α) |
| Adjoint: steady gradients of 6 objectives w.r.t. α, inlet velocity and outlet density, 2D BGK / TRT, 3D TRT, closed channel (`docs/adjoint/gradient_check.py`) | 4th-order central differences | 62 derivatives, worst 1.8·10⁻⁷ |
| Scalar adjoint: dot-product tests, D2Q9+D2Q5 and D3Q19+D3Q7, BGK and TRT, with and without buoyancy, CPU and GPU (`tests/test_scalar_adjoint.cpp`) | exact transpose | worst 1.5·10⁻¹⁴ |
| Scalar adjoint: steady gradients of Nusselt number, mean / point temperature, heat flux, w.r.t. α, diffusivity, wall temperature, forced and natural convection (`docs/adjoint/scalar_gradient_check.py`) | 4th-order central differences | 140 derivatives, worst 6.2·10⁻⁸ |
| Unsteady adjoint: N-step dot-product tests, D2Q9 / D3Q19, BGK / TRT, CPU and GPU (`tests/test_unsteady_adjoint.cpp`) | exact transpose | worst 5.7·10⁻¹⁵ |
| Unsteady adjoint: gradient of the time-averaged drag of a shedding cylinder, Re = 100 (`docs/adjoint/unsteady_check.py`) | 4th-order central differences | 6 derivatives (α, inlet, outlet, initial state), worst 2.2·10⁻⁹; checkpointed (K = 30) = stored to 7.9·10⁻¹⁶ |
| Shape adjoint: one-step dot-product tests for populations, marker positions and weights, link fractions; D2Q9 / D3Q19, BGK / TRT, CPU and GPU (`tests/test_shape_adjoint.cpp`) | exact transpose | worst 2.8·10⁻¹⁴ |
| Shape gradients of drag, lift, pressure drop and dissipation w.r.t. Fourier coefficients (2D IBM body, BGK / TRT; the same body with interpolated bounce-back) and ellipsoid semi-axes (3D IBM) (`docs/adjoint/shape_fd_check.py`) | 4th-order central differences | 72 derivatives; worst 5.1·10⁻⁷ (2D IBM), 2.6·10⁻¹⁰ (3D); three small pressure-drop components of the interpolated body 1.1–2.8·10⁻⁶ (round-off in J), 5.7·10⁻⁸ relative to the largest component |
| Shape optimization: minimum drag at fixed area, Re = 0.48, IBM (`docs/adjoint/shape_optimize.py`) | Pironneau (1974): 90° front wedge | C_D −7.6 %, converged; fore-aft symmetric, rounded ends (47° by a line fit): the wedge is not reproduced with 9 Fourier modes |
| Topology optimization: Borrvall–Petersson double pipe, L_x = 1 / 1.5 (`docs/adjoint/double_pipe.py`) | φ = 22.0956 / 23.5732 (Alexandersen 2023, FEM) | 22.27 / 24.15 (+0.8 % / +2.5 %), same layouts |

## Steady states and stability

| Case | Reference | Result |
|---|---|---|
| ECS unit tests (`python/tests/test_ecs.py`, CPU and GPU, numpy and CuPy) | GMRES / hookstep on linear systems; Arnoldi on maps with known eigenvalues, odd-even modes left out; Newton on the conduction state and an open channel | all pass; Newton quadratic, conduction state to 10⁻¹², open channel steady to the tolerance |
| ECS: Rayleigh–Bénard onset, box 2H × H, Newton + Arnoldi, H = 16 / 32 (`examples/ecs_rbc_validation.py --H 16`) | Ra_c = 1707.76 at k_c = 3.117 (the box fixes k = π, slightly higher) | 1718.7 / 1710.9, second order; extrapolated 1708.3 |
| ECS: convection rolls at Ra = 2500 by Newton, H = 16 / 32 (same script) | long time stepping (30 diffusive times) | Nu 1.474809 vs 1.474807 / 1.474464 vs 1.474463 |
| ECS: Rayleigh–Bénard bifurcation diagram, onset + branch switching + continuation of the rolls; Pr = 1, k = π, H = 16 / 32 / 64 and Pr = 0.71, k = 3.117, H = 63 / 126 (`docs/ecs/rbc_bifurcation.py`, [ECS guide §5.4](../ecs-guide.md#54-bifurcation-diagram-of-rayleighbénard-convection)) | Ra_c of linear theory at the k of the box: 1707.92 / 1707.76; Nu of the rolls from Dedalus (`docs/ecs/rbc_bifurcation_dedalus.py`) | Ra_c 1718.39 / 1710.59 / 1708.61 (+0.040 % at H = 64) and 1708.32 / 1707.92 (+0.010 % at H = 126); Nu on the finest grids within 0.049 % (Pr = 1, Ra 1750–5000) and 0.006 % (Pr = 0.71, Ra 2000–10⁴); about second order |
| ECS: unstable steady wake of a cylinder at Re = 100, D = 20, Newton + Arnoldi (`examples/ecs_cylinder.py --diameter 20`, GPU, about 7 min with CuPy) | nekecs (Nektar++, same domain 59 D × 49 D): recirculation 6.19 D, λ = 0.1270 ± 0.7407i U/D | 6.35 D (+2.6 %), λ = 0.1242 ± 0.7311i (growth −2.2 %, frequency −1.3 %), Ritz residual 1.3·10⁻⁷ |
| ECS: vortex-shedding periodic orbit of the cylinder at Re = 100, D = 20, Newton with period search (`examples/ecs_cylinder_orbit.py`, GPU, about 25 min) | nekecs: T = 5.98417 D/U (St 0.167108) | T = 5.99953 D/U (St 0.166680, +0.26 %), relative residual 4·10⁻¹², closure after 2 periods 2·10⁻¹¹, Floquet shift multiplier 0.999999 (residual 8·10⁻⁸); nekecs's 0.649, 0.579 ± 0.146i not reached: 120 Arnoldi steps find unconverged multipliers of modulus ≈ 0.95 first (probably weakly damped acoustic modes, unverified) |

## How the tests run

`ctest` runs the C++ suites and the Python tests. The suites of the refined grid take most of the time. The VTK
tests read every file back with VTK's own `vtkXMLImageDataReader` (the reader
ParaView uses) and compare it value by value with the solver's arrays.

Mass is conserved to round-off: the relative drift stays below 10⁻¹² in double
precision and reaches 10⁻⁵–10⁻⁴ in single precision over long runs (measured
values in [docs/methods.md §3](../methods.md#3-populations-and-precision)).
