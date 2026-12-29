# Roadmap

Done items are struck through; the next steps of each line follow them.

1. ~~Library + runtime device/lattice/precision selection + MLUPS timing~~ (done)
2. ~~Walls, inlets/outlets, body force; Poiseuille + cavity validation~~ (done) ·
   ~~boundary catalogue: free and partial slip, inlet profiles with a
   time-varying amplitude, zero-gradient outlet, pressure inlet, scalar fixed
   flux and Robin walls~~ (done; both solvers, MPI) · next: non-reflecting
   characteristic (LODI) boundaries, slip on curved walls
3. ~~Python package: `pip install`, NumPy in/out~~ (done) · ~~zero-copy GPU
   arrays for CuPy/PyTorch, point probes (avoid copying whole fields)~~ (done;
   `RefinedSolver`: one level at a time)
4. ~~VTK output for ParaView~~ (done) · possible later: compressed VTK files
5. ~~Scalar transport on D2Q5 / D3Q7, carried by the flow~~ (done) ·
   ~~Boussinesq buoyancy with several scalars (thermal and double-diffusive
   convection)~~ (done) · ~~scalars fused into the flow kernel~~ (done) ·
   possible next: a second-order outflow condition
6. Grid refinement (`RefinedSolver`): ~~2D, blocks + halo, several levels,
   boxes + refine-near-boundaries, validated~~ (done) · ~~3D (D3Q19 / D3Q27)~~
   (done) · ~~scalars and buoyancy on refined grids~~ (done) · ~~VTK output
   (one ImageData per level, hidden ghost cells)~~ (done) · ~~TRT / MRT /
   Smagorinsky LES, zero-copy arrays and probes~~ (done) · ~~IBM bodies with
   prescribed motion or on springs~~ (done) · ~~levels that follow the
   flow~~ (done) · ~~two fluids in 2D, the finest level follows the
   interface~~ (done) · next: two fluids in 3D
7. Physics extensions: ~~porous media (REV Brinkman–Forchheimer zones)~~ (done) ·
   ~~bodies from STL / polygons with interpolated bounce-back, force and torque~~
   (done) · ~~immersed boundary method, bodies with prescribed motion~~ (done) ·
   ~~multiphase flow (phase field)~~ (done; uniform grids, and refined grids in
   2D; moving interfaces compared with references up to density ratio 1000) · ~~spring-mounted bodies (FSI), validated
   in 2D (VIV of a cylinder)~~ (done) · ~~IBM on refined grids (prescribed
   motion, spring-mounted bodies)~~ (done) · ~~contact angles of two fluids~~ (done) ·
   next: free rigid bodies (6 DOF)
8. Exact coherent structures (`lattiflow.ecs`): ~~Newton–Krylov search for
   equilibria, Arnoldi stability, parameter continuation, GPU Krylov vectors~~
   (done) · ~~periodic orbits (period search, Floquet multipliers)~~ (done;
   cylinder shedding period within 0.26 % of nekecs) · ~~travelling waves and
   relative periodic orbits (shift search), symmetry constraints
   (reflections)~~ (done; relative periodic orbit of double-diffusive
   convection in a test) · ~~continuation of travelling waves and orbits,
   with stability along the branch~~ (done) · next: Floquet multipliers of
   the cylinder orbit (acoustic LB modes hide the physical ones), moving walls
   with the local density
9. Collision and parallelism: ~~TRT, MRT (D2Q9, D3Q19), Smagorinsky LES~~
   (done; also on refined grids) · ~~MPI~~ (done; uniform `Solver` only, slabs
   in x) · ~~HRR collision~~ (done; uniform and refined solvers, not MPI) · next: cumulant
   collision · MPI is paused until a contributor needs it for large runs: the work goes into laptops, workstations
   and single nodes ([MPI guide](../mpi-guide.md))
10. Adjoint and optimization: ~~discrete adjoint of the uniform `Solver`
   (BGK / TRT, walls, inlets, outlets, Brinkman design field), steady
   gradients of drag, pressure drop, dissipation, flow rate and profile
   objectives, topology optimization with MMA~~ (done; Borrvall–Petersson
   double pipe within 0.8 % / 2.5 % of Alexandersen 2023, see
   [docs/adjoint-guide.md §12](../adjoint-guide.md#12-how-to-use-it-in-lattiflow))
   · ~~time-dependent adjoint with binomial checkpointing, exact JVP / VJP
   for ECS~~ (done, [§13](../adjoint-guide.md#13-unsteady-adjoint-and-checkpointing))
   · ~~scalar / buoyancy adjoint, per-cell diffusivity design field, heat
   objectives~~ (done, [§14](../adjoint-guide.md#14-scalars-buoyancy-and-heat-transfer-optimization))
   · ~~shape sensitivities of IBM markers and interpolated bounce-back links,
   drag minimization at fixed area~~ (done, [§15](../adjoint-guide.md#15-shape-sensitivities))
   · next: a converged heat-sink optimization (`lattiflow.heat` oscillates at
   large conductivity penalties), unsteady adjoint with scalars, unsteady
   shape adjoint (moving bodies), refined grids (also for shape
   sensitivities)
