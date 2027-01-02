// LattiFlow public API.
//
// This header deliberately does not include Kokkos: user code (and the Python
// wrapper) only sees plain C++ types. All Kokkos / GPU code lives inside
// the lattiflow library.
//
// Typical use:
//
//   lattiflow::ScopeGuard guard(argc, argv);            // starts / stops Kokkos
//   lattiflow::Config cfg;
//   cfg.lattice = lattiflow::Lattice::D2Q9;
//   cfg.device  = lattiflow::Device::GPU;               // or CPU, or Auto
//   cfg.precision = lattiflow::Precision::Single;       // optional, default Double
//   cfg.nx = 512; cfg.ny = 512; cfg.tau = 0.6;
//   auto sim = lattiflow::make_solver(cfg);
//   sim->set_uniform(1.0, 0.0, 0.0);
//   sim->run(1000);
//   std::vector<double> rho = sim->density();       // shape (nx, ny, nz), C order
//
// Array conventions (all host-side std::vector<double>, C / row-major order):
//   scalar field : shape (nx, ny, nz),       index ((x*ny + y)*nz + z)
//   vector field : shape (dim, nx, ny, nz),  index (((c*nx + x)*ny + y)*nz + z)
// For 2D lattices nz is always 1 and dim is 2.
//
// Geometry and boundaries:
//   Every cell has a uint8 id (same (nx, ny, nz) layout). id 0 = fluid; any
//   other id marks a boundary cell whose behaviour was registered with
//   add_boundary(). The domain is periodic wherever no boundary cells are
//   placed, so a channel is "walls on two sides, periodic elsewhere":
//
//     auto wall = sim->add_boundary({lattiflow::BoundaryType::Wall});
//     auto lid  = sim->add_boundary({lattiflow::BoundaryType::Wall, {0.1, 0, 0}});
//     std::vector<std::uint8_t> ids(n, 0);   ... mark cells with wall / lid ...
//     sim->set_geometry(ids);
//
//   Boundaries sit half-way between a fluid cell and a boundary cell.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "lattiflow/geometry.hpp"

namespace lattiflow {

// Flow lattices. D3Q19 is the standard 3D choice; D3Q27 is more isotropic and
// is the option for fully turbulent flows. (Scalars use D2Q5 / D3Q7
// internally, see add_scalar().)
// Auto (the default of Config) follows the grid: D2Q9 when nz is 1, D3Q19 otherwise.
enum class Lattice { D2Q9, D3Q19, D3Q27, Auto };
enum class Device { Auto, CPU, GPU };
// Storage and arithmetic precision of the populations. Single is several
// times faster on GPUs with weak FP64 (GeForce / workstation cards) and halves
// memory, but loses accuracy at very low Mach number (the populations f_i are
// stored as they are, so small deviations from equilibrium lose digits).
// Double is the default and the choice for research. Results are always
// returned as double.
enum class Precision { Double, Single };
// Collision operator of the flow (docs/methods.md §4.1). tau sets the shear
// viscosity in all four.
//   BGK: single relaxation time (default).
//   TRT: two relaxation times; the odd rate follows from trt_lambda. With
//        Lambda = 3/16 bounce-back walls sit exactly half-way for every tau
//        >= 0.6 (Poiseuille), instead of moving with tau as in BGK. For
//        stability Lambda is at most s (1/10 + 20 s), s = tau - 1/2, which is
//        below 3/16 for tau < 0.6 (not for two-phase flow).
//   MRT: multiple relaxation times in moment space, D2Q9 (Lallemand & Luo
//        2000) and D3Q19 (d'Humieres et al. 2002) only. Odd moments relax
//        like TRT (trt_lambda), the other non-hydrodynamic moments at fixed
//        rates from those papers.
//   HRR: hybrid recursive regularized BGK (Jacob, Malaspinas & Sagaut 2018),
//        D2Q9 / D3Q19 / D3Q27. The non-equilibrium stress is a blend
//        hrr_sigma * (projected stress) + (1 - hrr_sigma) * (finite-difference
//        strain rate), rebuilt with third-order Hermite terms. Robust at high
//        Reynolds number; no LES (smagorinsky must be 0).
// Solver and RefinedSolver support all four; BGK, TRT and MRT also with LES.
enum class Collision { BGK, TRT, MRT, HRR };
// Equilibrium distribution of the flow (docs/methods.md §1, §1.1).
//   Standard:  the second-order equilibrium (default).
//   Corrected: D3Q19 only. Removes the term -rho u_g^2 / 6 that the standard
//              form has in sum_i c_a^2 c_b^2 f_i^eq on D3Q19 (a, b, g the three
//              axes), which the Maxwell distribution and D3Q27 do not have: in
//              a shear flow it lets streaks drive rolls. Mass, momentum and the
//              momentum flux are unchanged. Regular Solver on one device, every
//              collision model; make_solver() refuses it for other lattices and
//              with MPI, make_refined_solver() refuses it, and so do
//              add_phase_field() and the adjoint and tangent functions.
enum class Equilibrium { Standard, Corrected };
// How a force enters the collision (docs/methods.md §5.1).
//   Guo:        the force term of Guo, Zheng & Shi (2002), with a part 9 (c.u)(c.F) - 3 u.F
//               (default). Right where the force speeds the flow up or slows it down.
//   FirstOrder: the same without that part. Right in steady and slowly changing flow, such
//               as convection and salt fingers: there the part leaves a false stress that
//               grows with the square of the time step. Use it with TRT or MRT: BGK has an
//               error of its own that is larger. HRR, add_phase_field(), the adjoint and
//               tangent functions and MPI refuse it.
enum class ForceTerm { Guo, FirstOrder };

struct Config {
  Lattice lattice = Lattice::Auto;  // D2Q9 if nz == 1, else D3Q19; config() of a solver holds the one used
  Device device = Device::Auto;  // Auto = GPU if one was compiled in, else CPU
  Precision precision = Precision::Double;
  int nx = 128;
  int ny = 128;
  int nz = 1;                    // ignored (forced to 1) for 2D lattices
  double tau = 0.6;              // relaxation time (shear viscosity), must be > 0.5
  Collision collision = Collision::BGK;
  double trt_lambda = 3.0 / 16.0;  // TRT / MRT magic parameter Lambda, > 0 (bounded near tau = 1/2, see TRT)
  // Smagorinsky constant Cs of the LES model (typically 0.1 - 0.2; filter
  // width = one cell). The relaxation time becomes local, from the
  // non-equilibrium stress. 0 = off (no LES).
  double smagorinsky = 0.0;
  // HRR blending parameter sigma, 0 <= sigma <= 1: weight of the projected
  // non-equilibrium stress; 1 - sigma goes to the finite-difference strain
  // rate (more dissipation of under-resolved modes). Papers use 0.98 - 0.995.
  double hrr_sigma = 0.995;
  // MPI domain decomposition (regular Solver only; needs a build with
  // -DLATTIFLOW_ENABLE_MPI=ON). Point it at an MPI_Comm, e.g.
  //   MPI_Comm comm = MPI_COMM_WORLD;  cfg.mpi_comm = &comm;
  // and call make_solver() on every rank of it. The grid is cut into slabs
  // along x; every function stays collective and takes / returns the global
  // arrays on every rank. Only read by make_solver(). nullptr = one device.
  const void* mpi_comm = nullptr;
  Equilibrium equilibrium = Equilibrium::Standard;  // Corrected: D3Q19 only (see Equilibrium)
  ForceTerm forcing = ForceTerm::Guo;  // the force term of the collision (see ForceTerm)
};

enum class BoundaryType {
  // No-slip wall (half-way bounce-back). A non-zero velocity makes it a
  // moving wall, e.g. the lid of a cavity; its momentum term uses the local
  // fluid density (`density` is not used).
  Wall,
  // Velocity inlet: imposes `velocity` (bounce-back with momentum
  // correction, the same scheme as a moving wall, with density `density`).
  Velocity,
  // Pressure / density outlet: imposes `density` (anti-bounce-back).
  Pressure,
  // Convective outflow: the populations entering from the outlet are carried
  // out with the local velocity (dphi/dt + U dphi/dn = 0, Yang 2013) and
  // pulled weakly towards `density`, so pressure waves leave with much less
  // reflection than at a Pressure outlet. Use it with a velocity inlet.
  // `velocity` is not used. Guide: docs/boundaries/outflow-guide.md.
  Outflow,
  // Free slip = stress-free wall = symmetry plane: u_n = 0, du_t/dn = 0
  // (specular reflection). Guide: docs/boundaries/boundary-guide.md.
  FreeSlip,
  // Partial slip (Navier): u_t = slip_length du_t/dn at the wall, through a
  // mix of bounce-back and specular reflection (Succi 2002).
  PartialSlip,
  // Zero-gradient (Neumann) outlet: the outlet cell copies its fluid
  // neighbour along the normal (du/dn = 0 and drho/dn = 0, first order); no
  // density level is held. Only for outflows without a streamwise pressure
  // gradient (free-slip sides, open faces): behind no-slip walls mass piles
  // up without bound; use Pressure or Outflow there.
  ZeroGradient,
  // Pressure / density outlet by non-equilibrium extrapolation (Guo, Zheng &
  // Shi 2002): the outlet cell has the density `density`, and the velocity and
  // the non-equilibrium part of its fluid neighbour along the normal. Stays
  // stable at tau close to 1/2, where Pressure grows a cell-to-cell
  // oscillation. The density holds at the centre of the outlet cell, half a
  // cell behind the face where Pressure holds it.
  PressureExtrapolated,
};

// Most scalars one solver can carry (e.g. temperature + salinity).
inline constexpr int kMaxScalars = 4;

// How a scalar is advanced (Solver::add_scalar(diffusivity, scheme)).
enum class ScalarScheme {
  // D2Q5 / D3Q7 populations updated inside the flow step (the default).
  Lattice,
  // Finite volumes: one value per cell, face fluxes with fifth-order WENO-Z
  // reconstruction from the upwind side, central diffusion, SSP-RK3 once
  // every m flow steps (m from the largest mass flux, at most 16). For sharp,
  // under-resolved scalars of very low diffusivity (cell Peclet number |u| / D
  // above about 20); below that Lattice is accurate enough and costs less.
  // Not with MPI; run() refuses immersed bodies and porous zones
  // (docs/algorithms/weno_scalar.md).
  Weno5,
  // Finite volumes as Weno5, with MUSCL face values (kappa = 1/3, limiter of van
  // Albada) and SSP-RK2: no new maxima or minima, so that a concentration that
  // starts in [0, 1] stays there (a source or a Flux boundary can take it out).
  // Second order, more diffusive than Weno5.
  Muscl,
  // The same with other values at the face between the upwind cell c and the cell d
  // beyond it; b is the cell behind c.
  MusclMinmod,  // c + minmod(c - b, d - c) / 2: keeps the bounds too, more diffusive than Muscl
  Upwind3,      // (-b + 5 c + 2 d) / 6, no limiter: under- and overshoots at sharp fronts
  Upwind1,      // c: keeps the bounds, very diffusive (first order)
  Centered2,    // (c + d) / 2, no limiter, no diffusion of its own; SSP-RK3
};

// What a boundary does to a scalar (see Solver::add_scalar).
enum class ScalarBC {
  Auto,      // walls -> ZeroFlux, Velocity (inlet) -> Value, every outlet -> Outflow
  Value,     // fixed value `scalar_value` (Dirichlet; anti-bounce-back)
  ZeroFlux,  // no diffusive flux through it, e.g. an insulated wall (bounce-back)
  Outflow,   // zero normal gradient: lets the scalar leave with the flow
  Flux,      // fixed flux `scalar_value` into the fluid per unit area and time (Neumann)
  Robin,     // flux scalar_transfer * (scalar_value - C_wall) into the fluid (convective)
};

struct Boundary {
  BoundaryType type = BoundaryType::Wall;
  std::array<double, 3> velocity{0.0, 0.0, 0.0};  // Wall / Velocity
  double density = 1.0;                           // Pressure (and Velocity inlet density)
  // Per scalar, indexed like add_scalar() returns (default Auto / 0).
  std::array<ScalarBC, kMaxScalars> scalar_bc{};
  std::array<double, kMaxScalars> scalar_value{};  // Value: C_w; Flux: q; Robin: C_inf
  std::array<double, kMaxScalars> scalar_transfer{};  // Robin: transfer coefficient h
  // Flux at a body of add_geometry() with an interpolated wall: per area of the body itself. Else it is per
  // area of the cell faces, which are larger where the wall is slanted (cell/wall_flux.hpp).
  bool flux_by_area = false;
  double slip_length = 0.0;  // PartialSlip: Navier slip length (level-0 lattice units)
  // Velocity inlet: multiplies `velocity` or the cell profile given with
  // set_boundary_profile(). Change it with update_boundary() between steps
  // for an inlet that varies in time.
  double amplitude = 1.0;
  // FreeSlip on a flat face of the regular grid: force on the fluid per area of the face
  // (lattice units), along the face, e.g. a wind stress (docs/source-sponge-guide.md section 8).
  std::array<double, 3> stress{0.0, 0.0, 0.0};
  // Wall with two fluids (add_phase_field): the angle in degrees at which the interface meets
  // it, measured in the heavy fluid. Below 90 the heavy fluid spreads on the wall.
  double contact_angle = 90.0;
};

// How a body added with add_geometry() acts on the flow.
enum class WallMethod {
  Auto,          // static body: Interpolated; moving body (velocity or angular
                 // velocity given in GeometryOptions): IBM
  Interpolated,  // interpolated bounce-back (Bouzidi et al. 2001): sharp wall at
                 // its exact position between cells, second order
  Staircase,     // plain half-way bounce-back on the cells inside the body
  IBM,           // immersed boundary method (direct forcing, Peskin 4-point
                 // delta): markers on the surface, the body may move
};

// Spring mount of an IBM body (fluid-structure interaction): along its free
// axes the body moves under the hydrodynamic force,
//   m x'' + c x' + k x = F,   c = 2 zeta sqrt(k m),
// x = displacement of the centre from where the body was added. Lattice units
// (fluid density 1; 2D: per unit length), so the mass ratio is
// m* = mass / body volume (2D: area). Checked in 2D for m* = 0.5 and above
// (docs/methods.md §13.1). With `inertia` the flow turns the body about its centre too (2D),
//   I a'' + c_t a' + k_t a = T,   c_t = 2 zeta sqrt(k_t I),
// a = angle since the body was added. Either or both; the motion that is not free is prescribed.
struct SpringMount {
  double mass = 0.0;       // m; 0 = no motion along the axes but the prescribed one
  double stiffness = 0.0;  // k, the same on every free axis
  double damping = 0.0;    // damping ratio zeta
  std::array<bool, 3> dof{false, true, false};  // free axes (default: y, transverse)
  double inertia = 0.0;    // I about the centre; 0 = turns only as prescribed
  double torsion = 0.0;    // k_t, torque per radian
  bool used() const { return mass > 0 || inertia > 0; }
};

struct GeometryOptions {
  Placement placement;  // x_lattice = scale * x + offset
  WallMethod method = WallMethod::Auto;
  // Prescribed rigid motion (lattice units) of an IBM body; change it later
  // with set_body_motion(). Rotation is about the body centre (the centroid
  // of its surface), which moves with `velocity`. 2D: angular_velocity[2].
  // On the free axes of a spring-mounted body, `velocity` is the initial velocity (a body
  // that the flow turns: also `angular_velocity`).
  std::array<double, 3> velocity{0.0, 0.0, 0.0};
  std::array<double, 3> angular_velocity{0.0, 0.0, 0.0};
  SpringMount spring;  // mass or inertia > 0: spring-mounted body (IBM)
  // > 0: a free body (IBM), the density over that of the fluid (1), the same everywhere in it. It
  // falls or rises by its weight less that of the fluid it displaces, with the gravity of
  // set_gravity(), and shifts and turns by the force and torque of the fluid. The centre is then
  // that of its mass; `velocity` and `angular_velocity` are the values at the start. No contact
  // model: a run stops when the body comes within about two cells of a wall or three of another body.
  double density = 0.0;
  bool moved_by_flow() const { return spring.used() || density > 0; }
  // The shape is a vessel: the fluid is inside it and every cell outside it is solid. The surface must
  // be closed. Only at rest, with Interpolated (Auto) or Staircase walls.
  bool fluid_inside = false;
};

// The spring mount and the density as the solvers take them.
inline void check_spring(const GeometryOptions& o, int dim) {
  const SpringMount& sp = o.spring;
  if (o.density < 0 || (o.density > 0 && sp.used()))
    throw std::invalid_argument("lattiflow::add_geometry: a free body has a density > 0 and no spring");
  if (sp.stiffness < 0 || sp.damping < 0 || sp.torsion < 0)
    throw std::invalid_argument("lattiflow::add_geometry: spring torsion, stiffness and damping must be >= 0");
  if (sp.inertia > 0 && dim == 3)
    throw std::invalid_argument("lattiflow::add_geometry: a body on a spring that the flow turns (inertia) is "
                                "for 2D");
}

// Whether a vessel is given together with what only a body in the flow can have.
inline void check_vessel(const GeometryOptions& o) {
  if (!o.fluid_inside) return;
  bool moves = o.method == WallMethod::IBM || o.moved_by_flow();
  for (int a = 0; a < 3; ++a) moves = moves || o.velocity[a] != 0.0 || o.angular_velocity[a] != 0.0;
  if (moves)
    throw std::invalid_argument("lattiflow::add_geometry: a shape with the fluid inside does not move: no velocity, "
                                "angular_velocity, spring, density or WallMethod::IBM");
}

// The part of a unit cell that a porous shape fills, on a grid fixed to the shape:
// values[i + n[0] (j + n[1] k)] is that part for a cell with its centre at
// centre + origin + spacing (i, j, k) (lattice units; before the shape turns).
struct PorousCoverage {
  std::array<int, 3> n{1, 1, 1};
  double spacing = 1.0;
  std::array<double, 3> origin{};
  std::array<double, 3> centre{};
  std::vector<double> values;
};

// One time step of a spring-mounted body (Solver::body_history()).
struct BodyRecord {
  std::array<double, 3> displacement;  // centre - initial centre, end of the step
  std::array<double, 3> velocity;      // end of the step
  std::array<double, 3> force;         // hydrodynamic force during the step
  // Turned since the body was added (radians), end of the step. 3D: axis times angle (0 to pi).
  std::array<double, 3> angle;
  std::array<double, 3> angular_velocity;  // end of the step
  std::array<double, 3> torque;            // hydrodynamic torque about the centre during the step
};

using CellId = std::uint8_t;
inline constexpr CellId kFluid = 0;
// Ids 1 .. kFirstPorousId - 1 are boundaries, kFirstPorousId .. 255 porous zones.
inline constexpr CellId kFirstPorousId = 128;

// A porous zone at the representative-volume (Darcy / Brinkman) scale: its
// cells hold fluid that feels the drag of an unresolved solid matrix, after
// Guo & Zhao (2002), generalized LBM for the Brinkman-Forchheimer equation
//   du/dt + (u . grad)(u / eps) = -grad(eps p) / rho + nu lap u + F,
//   F = -eps nu / K u - eps F_eps / sqrt(K) |u| u + eps G.
// u is the superficial (Darcy) velocity; clear fluid is eps = 1, K = inf.
struct PorousZone {
  double porosity = 0.5;     // eps, in (0, 1]
  double permeability = 1.0;  // K, lattice units (cells^2 at level 0)
  // Forchheimer coefficient F_eps: < 0 = Ergun's 1.75 / sqrt(150 eps^3),
  // 0 = pure Darcy-Brinkman (no inertial drag).
  double forchheimer = -1.0;
};

// A formula per cell (Solver::set_reaction, set_viscosity): operations on a stack, in the order of
// evaluation. Constant pushes value; X, Y, Z push the index of the cell; Scalar pushes the value of
// scalar number `value`; Time pushes the number of the step, ShearRate the shear rate per time step and
// VelocityX, Y, Z the velocity (only where a call says so); the others take their arguments from the stack (Where: condition, then, else).
// A ready law is one operation followed by its constants (operation Constant):
//   Decay(s), k               -k C_s
//   Logistic(s), r, 1 / K     r C_s (1 - C_s / K)
//   MichaelisMenten(s), v, m  -v C_s / (m + C_s)
//   SecondOrder(s), k, q      k C_s C_q
struct Formula {
  enum Op : int {
    Constant, X, Y, Z, Time, ShearRate, VelocityX, VelocityY, VelocityZ, Scalar, Add, Subtract, Multiply, Divide, Power, Minimum, Maximum, Less,
    LessEqual, Where, Exp, Log, Sqrt, Sin, Cos, Tanh, Abs, Decay, Logistic, MichaelisMenten,
    SecondOrder
  };
  std::vector<int> op;
  std::vector<double> value;  // as many as op; used by Constant, Scalar and the ready laws
};
inline constexpr int kMaxFormulaOps = 64;   // of the reactions of all scalars together; of each other formula
inline constexpr int kMaxFormulaStack = 8;  // values waiting at one time

// Source term Q of a scalar (Solver::set_scalar_source):
//   dC/dt + div(C u) = D lap C + Q,   Q = rate + velocity . (rho u) + field(x).
// Per time step, lattice units. `velocity` multiplies the mass flux rho u, the
// flux that advects the scalar (rho = 1 up to O(Ma^2)): with C = Cb(x) + C'
// and a uniform background gradient grad Cb = G, C' obeys the same equation
// with velocity = -G.
struct ScalarSource {
  double rate = 0.0;                              // uniform part
  std::array<double, 3> velocity{0.0, 0.0, 0.0};  // g: Q += g . (rho u)
  std::vector<double> field;                      // per cell (nx, ny, nz), or empty
};

// Sponge (relaxation) layer (Solver::set_sponge): where rate(x) > 0 the flow
// and the chosen scalars are relaxed towards target values,
//   F = -rate rho (u - u_target),   Q_s = -rate (C_s - C_target,s).
// rate: per cell (nx, ny, nz), per time step, 0 <= rate < 2 (0 = no sponge
// there; sponge_ramp() builds the usual layers); empty = no sponge.
// directions: factor of the rate for each velocity component, 0 to 1, e.g.
// {1, 0, 0} for a drag on u_x alone (a strong magnetic field along y). Not 1
// everywhere: not with porous zones. The scalars are relaxed at the full rate.
// A target is uniform, or a profile given per cell: velocity_field
// (dim, nx, ny, nz) replaces `velocity`, scalar_fields[s] (nx, ny, nz) replaces
// scalars[s]. A scalar is relaxed if it has a field or a value that is not
// NaN; scalars beyond the end of both lists are not relaxed.
struct Sponge {
  std::vector<double> rate;
  std::array<double, 3> velocity{0.0, 0.0, 0.0};
  std::vector<double> velocity_field;
  std::vector<double> scalars;
  std::vector<std::vector<double>> scalar_fields;
  std::array<double, 3> directions{1.0, 1.0, 1.0};
  // Adds -rate rho (rotation x (u - velocity)): the Coriolis force of the Coriolis
  // parameter rate * rotation (2D: about z). Each component from -1 to 1.
  std::array<double, 3> rotation{0.0, 0.0, 0.0};
};

// Rate field for Sponge::rate: layers next to the faces of the grid, 0 at the
// inner edge of a layer and rising quadratically to `rate` at the face,
//   rate (1 - d / width)^2,  d = distance of the cell centre from the face.
// widths: layer thickness in cells at the faces x-, x+, y-, y+, z-, z+ (0 = no
// layer). Where layers overlap the larger rate is taken.
std::vector<double> sponge_ramp(std::array<int, 3> shape, std::array<double, 6> widths,
                                double rate);

// Ice in fresh or salt water (Solver::add_ice), in lattice units.
struct Ice {
  int temperature = 0;         // the scalar that is the temperature
  double latent_heat = 1.0;    // heat to melt over the heat capacity of the water, in units of the temperature
  double melting_point = 0.0;  // temperature at which ice melts and water freezes
  double conductivity = 1.0;   // of the ice over that of the water
  double heat_capacity = 1.0;  // of the ice over that of the water, per volume
  int salt = -1;               // the scalar that is the salinity, of a finite-volume scheme; -1: fresh water
  double melting_slope = 0.0;  // the melting point is melting_point - melting_slope * salinity
};

// Two immiscible fluids with a conservative phase field (docs/methods.md §18):
// an order parameter phi = 0 in the light and 1 in the heavy fluid, moved by
// the conservative Allen-Cahn equation (Geier et al. 2015, Fakhari et al.
// 2017) and coupled to an incompressible, velocity-based hydrodynamic model
// that stays stable at large density ratios (Fakhari et al. 2017). Density and
// dynamic viscosity rho nu are linear in phi; surface tension acts as the
// force mu_phi grad phi. All values in lattice units.
struct PhaseField {
  double rho_light = 1.0, rho_heavy = 1.0;  // densities (phi = 0 / phi = 1)
  double nu_light = 1.0 / 6.0;              // kinematic viscosities
  double nu_heavy = 1.0 / 6.0;
  double sigma = 1e-3;     // surface tension
  double width = 4.0;      // interface width W (cells), typically 3 - 5
  double mobility = 0.02;  // M of the Allen-Cahn equation, > 0
  // How the phase is moved: Lattice, by populations of its own (Geier et al. 2015), or Weno5, by
  // finite volumes with the equation of the phase unchanged: fewer values per cell (26 in place of
  // 41 in 2D, 47 of 81 in 3D), the amount of each fluid kept to round-off; mobility below 0.375
  // (D3Q27: 0.346). Chosen with the first add_phase_field(). On a refined grid
  // the limit is that of the finest level: divided by 2^M.
  ScalarScheme scheme = ScalarScheme::Lattice;
};

// String helpers, e.g. for command lines and Python ("D2Q9", "gpu", ...).
Lattice parse_lattice(const std::string& name);
Device parse_device(const std::string& name);
Precision parse_precision(const std::string& name);  // "double"/"fp64", "single"/"float"/"fp32"
Collision parse_collision(const std::string& name);  // "bgk", "trt", "mrt", "hrr"
Equilibrium parse_equilibrium(const std::string& name);  // "standard", "corrected"
ForceTerm parse_force_term(const std::string& name);     // "guo", "first_order"
std::string to_string(Lattice lattice);
std::string to_string(Device device);
std::string to_string(Precision precision);
std::string to_string(Collision collision);
std::string to_string(Equilibrium equilibrium);
std::string to_string(ForceTerm forcing);

// Kokkos lifetime. initialize() is safe to call more than once. Every Solver
// must be destroyed before finalize(); after finalize() LattiFlow cannot restart
// in the same process.
void initialize(int argc = 0, char** argv = nullptr);
void finalize();
bool is_initialized();
/// Number of CPU threads the backend runs with (0 before initialize()).
int num_threads();
bool gpu_available();  // true if a GPU backend (CUDA/HIP/SYCL) was compiled in
// True if this build has the solvers in single precision too (CMake option
// LATTIFLOW_SINGLE_PRECISION, default OFF); without them make_solver() and
// make_refined_solver() throw std::runtime_error for Precision::Single.
bool single_precision_available();

// A view of an array in the solver's memory (GPU or host), no copy: what
// Solver::device_populations() etc. return. Element (i0, i1, ...) is at
// data + sum_k i_k * strides[k] (strides in elements). The memory belongs to
// the solver; see those functions for how long the contents stay valid.
struct DeviceArray {
  void* data = nullptr;
  int bits = 64;                      // float64 or float32
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;  // in elements
  bool gpu = false;                   // false: host memory
  int device_id = 0;                  // GPU number when gpu
};

// ---- post-processing (docs/algorithms/derivatives.md, reductions.md) ----------
// The field a post-processing function acts on: a quantity by name, or values
// on the grid (`array`, used when `name` is empty).
//   names: "velocity", "density", "pressure" (c_s^2 (rho - 1)), "scalar"
//          (= "scalar:0"), "scalar:<s>", any derived quantity of the flow
//          ("vorticity", "q_criterion", ... see Solver::derived), and time
//          averages "avg:<name>", "rms:<name>" (see start_averaging()).
//   array: shape (nx, ny, nz) or (c, nx, ny, nz), float32 or float64, host
//          memory or the solver's device; any strides.
struct FieldRef {
  std::string name;
  DeviceArray array;
  FieldRef() = default;
  FieldRef(const char* n) : name(n) {}
  FieldRef(std::string n) : name(std::move(n)) {}
  FieldRef(DeviceArray a) : array(std::move(a)) {}
  bool empty() const { return name.empty() && array.data == nullptr; }
};

struct PostOptions {
  double dx = 1.0;            // grid spacing (lattice units: 1); derivatives scale with 1/dx
  std::string method = "fd";  // strain_rate / dissipation: "fd" or "moments"
};

// A host result: values in C order and their shape, e.g. (nx, ny, nz),
// (dim, nx, ny, nz) or (dim, dim, nx, ny, nz).
struct FieldData {
  std::vector<double> values;
  std::vector<std::int64_t> shape;
};

struct ReduceOptions {
  double dx = 1.0;   // cell volume dx^dim (surface integrals: dx^(dim-1))
  int axis = -1;     // plane_average / surface_integral (default: last axis)
  int index = 0;     // surface_integral: the plane's cell index along axis
  // Region: the box lo <= (x, y, z) < hi (hi < 0: the grid's end) and, if
  // given, the cells where mask != 0. Always fluid cells only.
  std::array<int, 3> lo{0, 0, 0}, hi{-1, -1, -1};
  FieldRef mask;
};

// Nusselt (or Sherwood) number of a scalar between two walls normal to an
// axis (Ahlers, Grossmann & Lohse 2009, Rev. Mod. Phys. 81, 503, eqs. 5, 9,
// 10), lattice units. H = number of fluid planes along the axis (half-way
// walls), delta = T(low wall) - T(high wall), kappa = scalar diffusivity,
// nu = viscosity, Ra = g beta delta H^3 / (nu kappa), Pr = nu / kappa:
//   wall        -<dT/dz> H / delta at the two walls (one-sided, wall value)
//   volume      1 + <u_z T>' H / (kappa delta),  <u_z T>' = <u_z T> - <u_z><T>
//   dissipation_u  1 + <eps_u> H^4 Pr^2 / (nu^3 Ra),  eps_u = nu |grad u|^2
//   dissipation_t  <eps_T> H^2 / (kappa delta^2),     eps_T = kappa |grad T|^2
// <.> = mean over the fluid cells. dissipation_u: NaN if scalar s has no uniform buoyancy; <eps_u> is
// without the work of the other buoyant scalars. It holds for a flow that buoyancy alone drives.
struct Nusselt {
  double wall = 0, wall_low = 0, wall_high = 0, volume = 0, dissipation_u = 0, dissipation_t = 0;
  double delta = 0, height = 0, rayleigh = 0, prandtl = 0;
};

// ---- adjoint (docs/adjoint-guide.md §12, docs/algorithms/adjoint.md) ----------
// Objective J of a steady flow for Solver::objective() / adjoint(). Every term
// is optional and J is their sum. rho and u are the density and velocity of
// each fluid cell as the collision uses them (pre-collision, with the half
// force and the Brinkman drag); arrays use the conventions above.
//   J = sum_cells [ a rho + b . (rho u) + c/2 |u - u_t|^2 ]
//     + dissipation * sum_cells [ sigma:sigma / (2 rho nu) + alpha rho |u|^2 ]
//     + force_direction . F(force_id)
// sigma is the viscous stress from the non-equilibrium moments (Guo forcing
// included), F the momentum-exchange force of boundary_force().
struct Objective {
  std::vector<double> density_weight;   // a, (nx, ny, nz)
  std::vector<double> momentum_weight;  // b, (dim, nx, ny, nz)
  std::vector<double> velocity_weight;  // c, (nx, ny, nz)
  std::vector<double> velocity_target;  // u_t, (dim, nx, ny, nz)
  double dissipation = 0.0;
  CellId force_id = 0;  // 0 = no force term
  std::array<double, 3> force_direction{0.0, 0.0, 0.0};
  // Scalar terms (solvers with scalars; docs/adjoint-guide.md §14):
  //   + sum_s sum_cells [ w_s C_s + q_s . F_s ] + scalar_flux_scale * Q
  // C_s the value of scalar s (as scalar()), F_s its flux (advective +
  // diffusive), Q the net flux of scalar scalar_flux_scalar from boundary
  // scalar_flux_id into the fluid (per step, summed over the boundary links).
  std::vector<double> scalar_weight;       // w, (num_scalars, nx, ny, nz)
  std::vector<double> scalar_flux_weight;  // q, (num_scalars, dim, nx, ny, nz)
  CellId scalar_flux_id = 0;               // 0 = no boundary flux term
  int scalar_flux_scalar = 0;
  double scalar_flux_scale = 1.0;
};

// Fixed-point iteration of the steady adjoint, lambda <- Phi_f^T lambda + dJ/df.
// Stops when max|lambda_new - lambda| <= tolerance * max|lambda| (checked
// every check_every steps) or after max_steps.
struct AdjointOptions {
  int max_steps = 200000;
  double tolerance = 1e-10;
  int check_every = 100;
};

struct AdjointResult {
  double objective = 0.0;
  std::vector<double> gradient;           // dJ/dalpha, (nx, ny, nz); 0 on boundary cells
  std::vector<double> boundary_gradient;  // dJ/d(u_x, u_y, u_z, density) of each id, (256, 4)
  int steps = 0;
  double residual = 0.0;
  bool converged = false;
  bool mass_mode = false;  // the uniform adjoint mode was projected out (no pressure boundary)
  // with scalars:
  std::vector<double> diffusivity_gradient;      // dJ/dD_s per cell, (num_scalars, nx, ny, nz)
  std::vector<double> scalar_boundary_gradient;  // dJ/d scalar_value[s] of each id, (256, kMaxScalars)
};

// Transposed one-step Jacobian (Solver::adjoint_step).
struct AdjointStep {
  std::vector<double> populations;  // (nx, ny, nz, q), then each scalar's (nx, ny, nz, qs)
  std::vector<double> brinkman;     // (nx, ny, nz)
  std::vector<double> boundary;     // (256, 4), as AdjointResult::boundary_gradient
  std::vector<double> diffusivity;      // with scalars: (num_scalars, nx, ny, nz)
  std::vector<double> scalar_boundary;  // with scalars: (256, kMaxScalars)
};

// Unsteady adjoint (Solver::unsteady_adjoint, docs/adjoint-guide.md §13): from
// the current state f*_0, run f*_n+1 = Phi(f*_n) for n < steps = N and take
//   J = s * sum_{n = average_from}^{N} j(f*_n) + j_final(f*_N) + <final_adjoint, f*_N>
// j and j_final are Objectives as above, evaluated at the state f*_n as
// Solver::objective() does; s = 1 / (N - average_from + 1) if average, else 1.
// The forward states are recomputed from `checkpoints` stored ones (binomial
// checkpointing, revolve); checkpoints >= N + 1 stores every state.
struct UnsteadyOptions {
  int steps = 1;
  int average_from = 1;  // first sample n of the running objective (0..steps)
  bool average = true;   // s = 1 / number of samples (else 1: a sum)
  int checkpoints = 20;  // states kept in device memory (>= 1), the initial one included
  bool gradient = true;  // false: J only (one forward run, nothing stored)
  Objective final_objective;         // j_final (empty: none)
  std::vector<double> final_adjoint;  // cotangent of f*_N, (nx, ny, nz, q) (empty: none)
};

struct UnsteadyResult {
  double objective = 0.0;
  std::vector<double> gradient;           // dJ/dalpha, (nx, ny, nz)
  std::vector<double> boundary_gradient;  // dJ/d(u_x, u_y, u_z, density) of each id, (256, 4)
  std::vector<double> initial;            // dJ/df*_0, (nx, ny, nz, q); 0 on boundary cells
  long long forward_steps = 0;            // time steps run, recomputations included
  int checkpoints = 0;                    // states stored at most
};

// Shape sensitivities (docs/adjoint-guide.md "Shape sensitivities"): the
// steady adjoint with respect to IBM marker positions / weights and to the
// link fractions of interpolated bounce-back (Solver::shape_adjoint).
struct ShapeResult {
  double objective = 0.0;
  std::vector<double> positions;  // dJ/dX, (markers, 3)
  std::vector<double> weights;    // dJ/dw, (markers)
  std::vector<double> fractions;  // dJ/dq, (links)
  int steps = 0;
  double residual = 0.0;
  bool converged = false;
  bool mass_mode = false;
};
struct ShapeStep {  // transposed one-step Jacobian (Solver::shape_adjoint_step)
  std::vector<double> populations, positions, weights, fractions;
};

// RAII wrapper: initialize() on construction, finalize() on destruction.
class ScopeGuard {
 public:
  explicit ScopeGuard(int argc = 0, char** argv = nullptr) { initialize(argc, argv); }
  ~ScopeGuard() { finalize(); }
  ScopeGuard(const ScopeGuard&) = delete;
  ScopeGuard& operator=(const ScopeGuard&) = delete;
};

class Solver {
 public:
  virtual ~Solver() = default;

  // ---- description -------------------------------------------------------
  virtual const Config& config() const = 0;  // device is resolved (never Auto)
  virtual int dim() const = 0;                // 2 or 3
  virtual int q() const = 0;                  // number of lattice velocities
  virtual std::array<int, 3> shape() const = 0;
  virtual long long num_cells() const = 0;
  virtual std::string backend() const = 0;    // Kokkos backend, e.g. "Cuda", "OpenMP"
  virtual double viscosity() const = 0;       // lattice units: (tau - 0.5) / 3
  virtual std::size_t memory_bytes() const = 0;  // population storage on the device

  // ---- initial state (sets populations to equilibrium) -------------------
  virtual void set_uniform(double rho, double ux, double uy, double uz = 0.0) = 0;
  // rho: nx*ny*nz values; u: dim*nx*ny*nz values (see conventions above).
  virtual void set_fields(const std::vector<double>& rho, const std::vector<double>& u) = 0;

  // ---- geometry, boundaries and forcing -----------------------------------
  // Register a boundary behaviour; returns its cell id (1..127). Calling it
  // again later with the same id via update_boundary() changes the values
  // (e.g. ramp an inlet velocity) without touching the geometry.
  virtual CellId add_boundary(const Boundary& boundary) = 0;  // ids 1 .. 127
  virtual void update_boundary(CellId id, const Boundary& boundary) = 0;
  // Per-cell inlet velocity of the Velocity boundary `id` (e.g. a parabolic
  // profile): dim*nx*ny*nz values like velocity(); only the cells marked
  // with `id` are used. The inlet then imposes amplitude * u(cell) instead
  // of amplitude * velocity.
  virtual void set_boundary_profile(CellId id, const std::vector<double>& u) = 0;
  // Register a porous zone; returns its cell id (128 .. 255). Mark cells with
  // it in set_geometry() like a boundary; they stay fluid cells.
  virtual CellId add_porous(const PorousZone& zone) = 0;
  virtual void update_porous(CellId id, const PorousZone& zone) = 0;
  // Give the cells with inside[cell] != 0 (nx*ny*nz values like set_geometry()) the id of
  // porous zone `id`, where they are fluid or belong to another zone. Boundary cells and
  // bodies of add_geometry() stay as they are (set_geometry() would remove the bodies).
  virtual void mark_porous(CellId id, const std::vector<CellId>& inside) {
    (void)id, (void)inside;
    throw std::logic_error("lattiflow::mark_porous: not available on this solver");
  }
  // Porous zone `id` becomes a body that moves like an IBM body: options.velocity,
  // options.angular_velocity and options.spring, then set_body_motion(), body_position(),
  // body_history() and boundary_force() with its id. The drag acts on the velocity of the
  // fluid relative to the body, in the part of every cell that `cover` gives; cells marked
  // with the id are fluid cells again. spring.mass is the mass of the solid matrix.
  virtual void move_porous(CellId id, const PorousCoverage& cover, const GeometryOptions& options) {
    (void)id, (void)cover, (void)options;
    throw std::logic_error("lattiflow::move_porous: not available on this solver");
  }
  // Add a solid body (3D: triangle mesh, e.g. from load_stl(); 2D: polygon)
  // as a new wall id. Its cells are the cells whose centre lies inside; with
  // WallMethod::Auto / Interpolated the wall acts at its exact surface
  // position (interpolated bounce-back). Call after set_geometry(), which
  // replaces everything including bodies. The body must lie inside the domain.
  // With WallMethod::IBM (or Auto with a motion) the cells stay fluid and the
  // body acts through a force on the fluid near its surface.
  virtual CellId add_geometry(const Mesh& mesh, const GeometryOptions& options = {}) = 0;
  virtual CellId add_geometry(const Polygon& polygon, const GeometryOptions& options = {}) = 0;
  // Make the cells of an opening of a vessel (GeometryOptions::fluid_inside, added before) cells of
  // boundary `id`, a Velocity or Pressure boundary: an inlet or outlet in any direction. What the
  // vessel holds behind the cut is closed off by a wall and stays at rest.
  // std::invalid_argument if there is no fluid in front of it.
  virtual void mark_opening(CellId id, const Opening& opening) = 0;
  // Hydrodynamic force (fx, fy, fz) and torque (tx, ty, tz) about `centre` on
  // the cells of boundary id `id`, by momentum exchange, in lattice units per
  // time step (force on the body, from the fluid). For an IBM body: minus the
  // sum of the marker forces of the last time step, plus the translational
  // inertia of the enclosed fluid (volume * change of velocity in that step).
  // For the id of a porous zone (add_porous()): the drag that the medium took
  // from the fluid in the last time step, the sum over the cells of the zone of
  // rho eps (nu / K + F_eps |u| / sqrt(K)) u, plus the pressure on its solid part at the end
  // of the step, and the moment about `centre`. With openings (mark_opening()) the pressure counts
  // from that of density 1. std::invalid_argument for a slip, outflow or
  // extrapolated pressure boundary: the exchange there is not a force on a wall.
  virtual std::array<double, 6> boundary_force(CellId id,
                                               std::array<double, 3> centre = {0.0, 0.0, 0.0}) const = 0;
  // Mass that enters the fluid through the cells of the Velocity or Pressure boundary `id` per time
  // step (below 0: it leaves), in lattice units: the exact exchange over the links of the next step.
  virtual double boundary_flow(CellId id) const = 0;
  // What the wall at rest `id` (a boundary, or a body of add_geometry() that is not an IBM body) gives to scalar s
  // per time step, value times cells, > 0 into the fluid: what the step itself brings through the faces to the cells
  // beside it, as the mean of two steps, because that of one step can jump up and down. The first call for a wall and
  // scalar takes the last and the next step; from then on the last two steps of every run() are kept (with a
  // finite-volume scalar its last window, and one step more if it has an odd number), and this is returned.
  virtual double scalar_flux(CellId id, int s) = 0;
  // Prescribed motion of an IBM body (constant until changed); the body
  // moves by `velocity` every time step and turns about its centre. The free
  // axes of a spring-mounted body ignore `velocity` (and `angular_velocity`, if the flow turns it).
  virtual void set_body_motion(CellId id, std::array<double, 3> velocity,
                               std::array<double, 3> angular_velocity = {0.0, 0.0, 0.0}) = 0;
  // Current centre of an IBM body (centroid of its surface, lattice units).
  virtual std::array<double, 3> body_position(CellId id) const = 0;
  // Centre minus the centre when the body was added, and current velocity
  // (lattice units per step) of an IBM body.
  virtual std::array<double, 3> body_displacement(CellId id) const = 0;
  virtual std::array<double, 3> body_velocity(CellId id) const = 0;
  // Every time step of a spring-mounted body since it was added (or since
  // the last clear = true).
  virtual std::vector<BodyRecord> body_history(CellId id, bool clear = false) = 0;
  // Points that follow the velocity (tracers) from `start` on: (x, y, z) of each, in cells (cell i spans
  // [i, i + 1]; z = 0 in 2D). Returns their number for particle_positions(). They move after every step,
  // second order in time, with the velocity interpolated linearly between the cell centres and, beside a
  // wall, to that of the wall. They do not enter walls and bodies with cells of their own; one that gets
  // into an outlet, or through a Velocity boundary, stays there. Not with porous zones, a Brinkman field
  // or the adjoint. std::invalid_argument if a point is not in the fluid.
  //
  // With a diameter (cells) and a density (over that of the fluid) they are small spheres that settle or
  // rise under set_gravity() and lag behind the flow (docs/algorithms/particles.md). The flow does not feel
  // them. One that meets a wall stays there for good. Not with two fluids, a viscosity per cell or a rotation.
  virtual int add_particles(const std::vector<double>& start, double diameter = 0.0, double density = 0.0) {
    (void)start, (void)diameter, (void)density;
    throw std::logic_error("lattiflow::add_particles: not available on this solver");
  }
  // Their positions now, as given to add_particles(). Crossings of periodic sides count: a tracer that
  // leaves through the upper side of a grid of nx cells is at x > nx.
  virtual std::vector<double> particle_positions(int id) const {
    (void)id;
    throw std::logic_error("lattiflow::particle_positions: not available on this solver");
  }
  // Of the particles with a weight that still move, now: the largest Reynolds number |u - v| d / nu (the drag
  // holds up to 800) and the largest speed in cells per step (above 1 they can pass through a thin wall).
  virtual std::array<double, 2> particle_limits(int id) const {
    (void)id;
    throw std::logic_error("lattiflow::particle_limits: not available on this solver");
  }
  // ids: nx*ny*nz values, kFluid or an id from add_boundary() / add_porous().
  virtual void set_geometry(const std::vector<CellId>& ids) = 0;
  virtual std::vector<CellId> geometry() const = 0;
  virtual long long num_fluid_cells() const = 0;
  // Uniform body force per unit volume (Guo forcing), e.g. a pressure
  // gradient or gravity. Velocities reported by velocity() include the
  // half-step force correction.
  virtual void set_body_force(double fx, double fy, double fz = 0.0) = 0;
  // A steady body force per cell, added to the uniform one: dim*nx*ny*nz
  // values (one component after the other, like set_fields()), the same Guo
  // forcing (second order). A new call replaces it, an empty vector removes
  // it. Set it before set_fields() / set_uniform(), like the uniform force.
  // Not part of a checkpoint: set it again before load_checkpoint(). Not with
  // a phase field or the adjoint (run() throws).
  virtual void set_body_force_field(const std::vector<double>& f) = 0;

  // ---- scalars (temperature, salinity, concentration, dye) ----------------
  // add_scalar() adds an advection-diffusion equation dC/dt + u.grad C =
  // D lap C carried by the flow, on D2Q5 (2D) or D3Q7 (3D) with BGK
  // relaxation tau_c = D / c_s^2 + 1/2 (c_s^2 = 1/3 for D2Q5, 1/4 for D3Q7).
  // Returns the scalar's index s (0, 1, ... up to kMaxScalars - 1), used by
  // the functions below and by Boundary::scalar_bc[s] / scalar_value[s].
  // Initial value 0. Passive unless set_buoyancy() is called.
  virtual int add_scalar(double diffusivity) = 0;
  // The same with a choice of scheme (ScalarScheme above); Lattice is
  // add_scalar(diffusivity). Both kinds share one index space and the
  // functions below. A finite-volume scalar (every other scheme) needs
  // diffusivity <= 1 / (4 dim) and has no populations (populations(s) and
  // checkpoints refuse it).
  // turbulent_prandtl: an eddy diffusivity with the Smagorinsky model (Config::smagorinsky). The
  // scalar diffuses with diffusivity + nu_t / turbulent_prandtl, nu_t the eddy viscosity of the flow
  // in the same cell and step (for salt it is the turbulent Schmidt number). 0: none, the scalar
  // keeps its diffusivity.
  // finer: 2 or 4 puts the scalar on cells that many times finer in each direction than those of the flow
  // (docs/algorithms/fine_scalar.md). Weno5 without turbulent_prandtl; all scalars with finer > 1 have the
  // same number. The run needs walls, free-slip or periodic sides, and no bounds for this scalar. The flow, the
  // other scalars, a reaction and the output see the mean over the finer cells, ice the finer cells beside it.
  virtual int add_scalar(double diffusivity, ScalarScheme scheme, double turbulent_prandtl = 0.0, int finer = 1) {
    if (finer != 1) throw std::logic_error("lattiflow::add_scalar: finer needs the regular Solver on one device");
    if (scheme == ScalarScheme::Lattice && turbulent_prandtl == 0.0) return add_scalar(diffusivity);
    if (scheme == ScalarScheme::Lattice)
      throw std::logic_error("lattiflow::add_scalar: an eddy diffusivity (turbulent_prandtl) needs "
                             "the regular Solver on one device (not with MPI)");
    throw std::logic_error("lattiflow::add_scalar: a finite-volume scalar (every ScalarScheme but "
                           "Lattice) needs the regular Solver on one device (not with MPI)");
  }
  // Limits for the values of a finite-volume scalar, -infinity or infinity for none. The schemes with
  // limited face values (Muscl, MusclMinmod, Upwind1) keep the bounds of the start and of the boundaries by
  // themselves; the others get flux-corrected transport (docs/algorithms/weno_scalar.md). It moves the
  // scalar and makes or destroys none: values that start outside the bounds, or that a source, a
  // boundary with a given flux (ScalarBC::Flux) or a value outside at a boundary brings there, are not cut off.
  virtual void set_scalar_bounds(int /*s*/, double /*lower*/, double /*upper*/) { no_fv("set_scalar_bounds"); }
  // Ice that melts and freezes in the water, by the temperature in the scalar Ice::temperature (a lattice
  // scalar). share: the share of ice in each cell at the start, 0 to 1, (nx, ny, nz). A cell with more ice
  // than water is a wall at rest for the flow. With Ice::salt freezing leaves the salt in the water; the ice
  // cells hold the salt of the water in them. total_scalar() of the temperature is then the heat of water and
  // ice with the latent heat, over the heat capacity of the water, and that of the salinity the salt of both.
  // Regular grid, no other scalars.
  virtual void add_ice(const Ice& /*ice*/, const std::vector<double>& /*share*/) {
    throw std::logic_error("lattiflow::add_ice: ice needs the regular Solver on one device");
  }
  // Flat ice: the boundary `wall` (a Wall at rest, with no value or flux for the two scalars) stays where it is, and in
  // every cell beside it the temperature and the salinity on the wall follow from the melting there: at the melting
  // point, the heat from the water melts the ice, and the melt water has no salt (docs/algorithms/ice.md). Its volume
  // is not added. No heat goes into the ice: Ice::conductivity and heat_capacity must be 1. One call per wall.
  virtual void add_ice(const Ice& /*ice*/, CellId /*wall*/) {
    throw std::logic_error("lattiflow::add_ice: ice needs the regular Solver on one device");
  }
  // How fast it melts now (mean over the last steps, as scalar_flux()), in cells per step, < 0 where water freezes: nx*ny*nz values, 0 in the cells not beside it.
  virtual std::vector<double> melting_rate(CellId /*wall*/) {
    throw std::logic_error("lattiflow::melting_rate: call add_ice() with a wall first");
  }
  // The part of the ice cells at the surface that have water on two opposite sides: ice one cell thin, which
  // the grid does not resolve. It grows in strong freezing of salt water.
  virtual double ice_needles() const { return 0.0; }
  // The share of water in each cell, 1 water, 0 ice.
  virtual std::vector<double> liquid_fraction() const {
    throw std::logic_error("lattiflow::liquid_fraction: call add_ice() first");
  }
  virtual int num_scalars() const = 0;
  virtual ScalarScheme scalar_scheme(int /*s*/ = 0) const { return ScalarScheme::Lattice; }
  virtual double scalar_diffusivity(int s = 0) const = 0;
  virtual void set_scalar_uniform(double value, int s = 0) = 0;
  // (nx, ny, nz) values, or for a scalar with finer = r > 1 also (r nx, r ny, r nz), in 2D (r nx, r ny, 1)
  virtual void set_scalar(const std::vector<double>& values, int s = 0) = 0;
  virtual std::vector<double> scalar(int s = 0) const = 0;                   // (nx, ny, nz)
  virtual int scalar_finer(int /*s*/ = 0) const { return 1; }                // finer of add_scalar()
  // The values on the finer cells of a scalar with finer > 1.
  virtual std::vector<double> finer_scalar(int /*s*/ = 0) const {
    throw std::logic_error("lattiflow::finer_scalar: the scalar has no finer cells (finer of add_scalar)");
  }
  // sum over fluid cells (finite-volume scalar: of rho C)
  virtual double total_scalar(int s = 0) const = 0;
  // Source term of scalar s (ScalarSource above); a default ScalarSource
  // removes it. Second order in time: the collision uses C = sum_i h_i + Q/2
  // (docs/algorithms/scalar.md). The value does not jump when the source
  // changes. Not part of a checkpoint: set it again before load_checkpoint().
  virtual void set_scalar_source(int s, const ScalarSource& source) = 0;
  // Changes ScalarSource::rate alone; the velocity term and the field stay as they are and are not
  // sent again. For a rate that changes in every step.
  virtual void set_scalar_source_rate(int /*s*/, double /*rate*/) {
    throw std::logic_error("lattiflow::set_scalar_source_rate: needs the Solver on one device");
  }
  // Reaction of scalar s: the source R(C_0, C_1, ..., x, y, z) per time step (Formula above), added to
  // set_scalar_source(); an empty Formula removes it. Second order in time, evaluated with the values of
  // the step itself (docs/algorithms/scalar.md), so a run holds no history of it. The value does not
  // jump when the reaction changes. Not part of a checkpoint: set it again before load_checkpoint().
  // A finite-volume scalar gets the mean rate of each window (docs/algorithms/weno_scalar.md). A
  // reaction and the scalars that it reads are all lattice scalars or all finite-volume ones, and a
  // reaction of a lattice scalar needs a solver without finite-volume scalars. The regular Solver on
  // one device; not with the adjoint.
  virtual void set_reaction(int /*s*/, const Formula& /*reaction*/) {
    throw std::logic_error("lattiflow::set_reaction: needs the regular Solver on one device (not with MPI)");
  }
  // How fast the reactions change the scalars now, per time step: the largest sum over j of |dR_s / dC_j|
  // in a cell, as the mean slope over a hundredth of the largest value of scalar j. A run holds up to 2;
  // above 1 it is not accurate. 0 without a reaction.
  virtual double reaction_speed() const { return 0.0; }

  // Body force per unit volume from one formula per component, F(x, y, z, t, u, C_0, C_1, ...) in lattice
  // units, added to set_body_force_field(); an empty list removes it. Evaluated before every step
  // (detail/formula/force_formula.hpp), second order in time. Set it before the initial state. The formulas are
  // not part of a checkpoint: set them again before load_checkpoint(). Regular and refined grids on one
  // device; not with two fluids or the adjoint.
  virtual void set_body_force_formula(const std::vector<Formula>& /*force*/) {
    throw std::logic_error("lattiflow::set_body_force_formula: needs the regular Solver on one device");
  }
  // Buoyancy F = b(x) (C_s - reference) with b of shape (dim, nx, ny, nz), next to set_buoyancy(); an
  // empty b removes it. The rules of set_body_force_formula() hold.
  virtual void set_buoyancy_field(int /*s*/, const std::vector<double>& /*b*/, double /*reference*/) {
    throw std::logic_error("lattiflow::set_buoyancy_field: needs the regular Solver on one device");
  }
  // Source of scalar s from a formula Q(x, y, z, t) per time step, in place of ScalarSource::field; the
  // next set_scalar_source() removes it. The value does not jump. Lattice scalars.
  virtual void set_scalar_source_formula(int /*s*/, const Formula& /*source*/) {
    throw std::logic_error("lattiflow::set_scalar_source_formula: needs the regular Solver on one device");
  }

  // Kinematic viscosity of each cell, nu(x, y, z, C_0, C_1, ..., shear_rate) in lattice units, in place
  // of (tau - 1/2) / 3; an empty Formula goes back to that. shear_rate = sqrt(2 S_ab S_ab), of the step
  // before. Values below `lowest` or above `highest` are set to these limits. The formula is evaluated
  // before every step, or once when it reads the position alone. The shear rate is part of a
  // checkpoint, the formula is not: set it again before load_checkpoint(). Lattice scalars, regular and
  // refined grids on one device; not with LES, HRR, porous zones, two fluids or the adjoint.
  virtual void set_viscosity(const Formula& /*nu*/, double /*lowest*/, double /*highest*/) {
    throw std::logic_error("lattiflow::set_viscosity: needs the regular Solver on one device (not with MPI)");
  }
  // The viscosity of each cell (nx, ny, nz) now, and the number of cells whose formula is outside the limits.
  virtual std::vector<double> viscosity_field() const {
    throw std::logic_error("lattiflow::viscosity_field: needs the regular Solver on one device");
  }
  virtual long long viscosity_limited() const { return 0; }

  // ---- sponge (relaxation) layers -------------------------------------------
  // Relax the flow and the scalars towards targets where Sponge::rate > 0, e.g.
  // in front of outlets and open sides so that waves and vortices leave
  // without reflection. Adds to the body force, buoyancy and porous drag; the
  // force is solved exactly with the velocity it depends on, so every rate
  // 0 <= rate < 2 is stable and a difference to the target shrinks by
  // (1 - rate/2) / (1 + rate/2) per step. One sponge per solver: a new call
  // replaces it, a Sponge without rate removes it. Not part of a checkpoint.
  // Not with immersed (IBM) bodies, a phase field or the adjoint.
  virtual void set_sponge(const Sponge& sponge) = 0;
  // The Coriolis force F = -rho f x u with a Coriolis parameter f that differs
  // from plane to plane of the z axis (the vortex force of a Stokes drift
  // u_s(z) is the one of f = (dv_s/dz, -du_s/dz, 0)): 3 nz values, (f_x, f_y,
  // f_z) of the plane z = 0, then of z = 1, ...; each component below 2 in
  // size, per time step. Solved together with the velocity like the rotation
  // of Sponge, with the same result to round-off when all planes are equal
  // (kernels of its own). 3D only. An
  // empty vector removes it. Together with set_sponge() (the same rate in
  // every direction, no rotation of its own) the force is
  //   F = -rate rho (u - velocity) - rho f x u,
  // solved together with the velocity too: the target belongs to the sponge
  // alone. Not with immersed (IBM) bodies, porous zones, a phase field or the
  // adjoint; not with MPI. Not part of a checkpoint.
  virtual void set_rotation_profile(const std::vector<double>& f) {
    if (!f.empty())
      throw std::logic_error("lattiflow::set_rotation_profile: needs the regular Solver on one "
                             "device (not with MPI)");
  }

  // ---- buoyancy (Boussinesq) ----------------------------------------------
  // Scalars act on the flow through the body force
  //   F = -g * sum_s beta_s (C_s - C0_s)
  // i.e. a density rho0 (1 - sum_s beta_s (C_s - C0_s)) in the gravity term
  // only. beta > 0 for temperature (warm fluid rises), beta < 0 for salinity
  // (salty fluid sinks). The force uses each scalar's value from the
  // previous time step, and adds to set_body_force().
  virtual void set_gravity(double gx, double gy, double gz = 0.0) = 0;
  virtual void set_buoyancy(int s, double expansion, double reference = 0.0) = 0;

  // ---- two-phase flow (phase field) ----------------------------------------
  // add_phase_field() switches the solver to two immiscible fluids (see
  // PhaseField). Call it after set_geometry() / add_boundary(); then set the
  // initial phi with set_phase(). In this mode
  //   - density() is rho(phi), velocity() the fluid velocity, pressure() the
  //     hydrodynamic pressure p, phase() the order parameter phi;
  //   - set_gravity(g) applies the force rho(phi) g, set_body_force() adds a
  //     uniform force per volume (e.g. -rho_mean g in a periodic direction);
  //   - walls (Wall / Velocity boundaries, also moving) are supported, with
  //     the angle Boundary::contact_angle; Pressure boundaries, porous zones, scalars,
  //     immersed or interpolated bodies, LES and probes are not;
  //   - the flow uses Config::collision (BGK / TRT / MRT), phi uses BGK;
  //   - boundary_force(), nusselt() and the derived fields that need one viscosity
  //     (dissipation, wall_shear_stress, strain_rate by moments) throw.
  // Changing the parameters later (calling it again) keeps the state.
  virtual void add_phase_field(const PhaseField& params) = 0;
  virtual bool has_phase_field() const = 0;
  // phi: nx*ny*nz values (0 light, 1 heavy). Starts the fluid at rest with
  // the pressure p (nx*ny*nz values, e.g. hydrostatic; empty: p = 0) and
  // resets the time-step counter.
  virtual void set_phase(const std::vector<double>& phi,
                         const std::vector<double>& pressure = {}) = 0;
  virtual std::vector<double> phase() const = 0;     // (nx, ny, nz)
  // Hydrodynamic pressure p (nx, ny, nz). Single-phase: rho c_s^2 = rho / 3.
  virtual std::vector<double> pressure() const = 0;

  // ---- time stepping -----------------------------------------------------
  virtual void run(int steps) = 0;
  void step() { run(1); }
  virtual long long time_step() const = 0;

  // ---- results (copied to host) ------------------------------------------
  // On boundary cells density() / velocity() report the boundary's values.
  virtual std::vector<double> density() const = 0;   // (nx, ny, nz)
  virtual std::vector<double> velocity() const = 0;  // (dim, nx, ny, nz)
  virtual double total_mass() const = 0;             // sum over fluid cells

  // ---- full state (for Newton-Krylov / exact coherent structures) --------
  // The populations at the start of the next step, shape (nx, ny, nz, q) in C
  // order: field -1 is the flow f (q = Q), field s >= 0 is scalar s (q = 5
  // or 7). Setting the flow and every scalar restores the state (in double
  // precision to round-off); the time-step counter is not changed.
  virtual std::vector<double> populations(int field = -1) const = 0;
  virtual void set_populations(const std::vector<double>& values, int field = -1) = 0;
  // The same for a finite-volume scalar, which has no populations. What
  // it carries from one run() to the next: its values now and its values one
  // window ago, (2, nx, ny, nz) in C order (the buoyancy of the next window is
  // extrapolated from the two; the same twice if no window ran since the values
  // were set), and fv_last_window(), the steps of that window, one number for
  // all of them. Boundary cells: fv_state() gives their scalar value,
  // set_fv_state() ignores what it gets there.
  virtual std::vector<double> fv_state(int /*s*/ = 0) const {
    no_fv("fv_state");
    return {};
  }
  virtual void set_fv_state(const std::vector<double>& /*values*/, int /*s*/ = 0) {
    no_fv("set_fv_state");
  }
  virtual int fv_last_window() const {
    no_fv("fv_last_window");
    return 1;
  }
  virtual void set_fv_last_window(int /*steps*/) { no_fv("set_fv_last_window"); }
  // The window of these scalars. 0 (default): run() chooses its length m at the
  // start of every window, from the largest sum_axes |rho u_axis| in a cell. m > 0 fixes it: run(n)
  // then makes whole windows of m steps and one shorter window for the steps
  // left, so that it is the same function of the state at every call (needed by
  // Newton-Krylov methods, lattiflow.ecs). A fixed window is not adapted to the
  // flow: keep m sum_axes max|rho u_axis| at about 0.5 or below. run() throws
  // if m is above 1 / (4 dim D) of a scalar or 1 / (4 rate) of a sponge.
  // fv_adaptive_window(): the m that run() would choose for the present state; margin: a
  // shorter one for a window that will be fixed, from the sum above.
  virtual void set_fv_window(int /*steps*/) { no_fv("set_fv_window"); }
  virtual int fv_window() const { return 0; }
  virtual int fv_adaptive_window(bool /*margin*/ = false) {
    no_fv("fv_adaptive_window");
    return 1;
  }
  virtual int fv_last_parts() const { return 1; }  // most parts of a window in the last run(), for lattiflow.ecs
  // Change the relaxation time / a scalar's diffusivity between runs.
  virtual void set_tau(double tau) = 0;
  virtual void set_scalar_diffusivity(int s, double diffusivity) = 0;

  // ---- checkpoint and restart (docs/algorithms/checkpoint.md) -------------
  // save_checkpoint() writes everything that changes in time to one binary
  // file: the time step, the populations of the flow, the scalars and the
  // phase field, the force of the last step, the state of immersed bodies
  // and the running averages. To restart, build the solver as before (grid,
  // boundaries, geometry, bodies, scalars, forces), then call
  // load_checkpoint() in place of the initial condition: the run continues
  // exactly as the run that wrote the file would have (bit for bit on the
  // same build and device). load_checkpoint() throws std::runtime_error that
  // names what differs if the file does not fit the solver (lattice, grid
  // size, precision, MPI ranks, ...). The setup itself is not in the file.
  // The file holds raw numbers in the solver's precision: read it with a
  // build of the same precision (CPU or GPU). With MPI every rank also
  // writes path + ".rank<r>", and the restart needs the same number of ranks.
  // check_checkpoint(): the error of save_checkpoint() for a setup whose state a
  // file cannot hold (a moving porous shape, ...), without writing one.
  virtual void check_checkpoint() const {}
  virtual void save_checkpoint(const std::string& path) const = 0;
  virtual void load_checkpoint(const std::string& path) = 0;

  // ---- zero-copy views (for CuPy / PyTorch through DLPack) ----------------
  // device_populations(): the stored populations of the flow (field -1) or of
  // scalar `field`, shape (nx, ny, nz, q), in the precision the solver runs
  // in, with the backend's layout (strides; x fastest on GPUs). The two
  // population buffers are swapped every time step, so the view holds the
  // current state only until the next run() / set_*() call. Writing through
  // it changes the state (a scalar's buoyancy uses its value from before the
  // write for one step; set_populations() refreshes it).
  virtual DeviceArray device_populations(int field = -1) = 0;
  // Outputs computed on the device into a buffer the solver owns (one per
  // quantity), exactly density() / velocity() / scalar() without the copy to
  // the host: shapes (nx, ny, nz), (dim, nx, ny, nz), (nx, ny, nz), C order,
  // float64. Each call recomputes the buffer, so it changes what an earlier
  // view of the same quantity shows; copy it to keep a value.
  virtual DeviceArray device_density() = 0;
  virtual DeviceArray device_velocity() = 0;
  virtual DeviceArray device_scalar(int s = 0) = 0;

  // ---- point probes ---------------------------------------------------------
  // Values at a few cells, computed on the device and only those copied back.
  // cells: (x, y, z) indices (z = 0 in 2D). Returns, row-major, per cell
  //   rho, u_0 .. u_{dim-1}, C_0 .. C_{num_scalars-1}
  // (n x (1 + dim + num_scalars) values), equal to density(), velocity() and
  // scalar() at those cells.
  virtual std::vector<double> probe(const std::vector<std::array<int, 3>>& cells) const = 0;
  // run(steps), recording probe(cells) after every `every` steps in a device
  // buffer that is copied back once at the end: (steps / every) x n x
  // (1 + dim + num_scalars) values. Sample k is taken after (k + 1) * every steps.
  virtual std::vector<double> run_probes(int steps, const std::vector<std::array<int, 3>>& cells,
                                         int every = 1) = 0;

  // ---- performance of the last run() call --------------------------------
  virtual double last_run_seconds() const = 0;
  virtual double last_mlups() const = 0;  // million lattice-cell updates / s

  // ---- MPI (Config::mpi_comm) ------------------------------------------------
  // Rank of this process and number of ranks the grid is split over (0 and 1
  // without MPI).
  virtual int mpi_rank() const { return 0; }
  virtual int mpi_size() const { return 1; }
  // True if `ok` is true on every rank (collective).
  virtual bool mpi_all_ok(bool ok) const { return ok; }

  // ---- post-processing: derivatives (docs/algorithms/derivatives.md) -------
  // Computed on the device. Second-order central differences in the fluid,
  // periodic wrap, one-sided second-order differences next to non-fluid
  // cells (first order with a single fluid neighbour); 0 on non-fluid cells.
  // `quantity`:
  //   applied to `field` (any FieldRef):
  //     "value"      the field itself
  //     "grad"       scalar -> (dim, ...); vector -> (dim, dim, ...), [i][j] = du_i/dx_j
  //     "div"        vector -> scalar
  //     "curl"       vector -> scalar omega_z (2D) or vector (3D)
  //     "laplacian"  same shape as the field
  //   of the velocity (or of `field` if given, e.g. "avg:velocity"):
  //     "vorticity", "strain_rate" (dim, dim), "dissipation" 2 nu S:S,
  //     "q_criterion", "lambda2" (3D), "liutex" (3D vector R r, 2D scalar),
  //     "liutex_magnitude" R, "omega_criterion", "liutex_omega", "delta_criterion",
  //     "kinetic_energy_density" |u|^2 / 2, "enstrophy_density" |omega|^2 / 2,
  //     "wall_shear_stress" (dim, ...), "stream_function" (2D)
  //   "thermal_dissipation" kappa |grad C|^2 of `field` = "scalar:<s>" (default 0)
  //   "buoyancy_flux" the buoyancy force . u per cell
  //   "time_average", "time_rms" of `field` (a name given to start_averaging),
  //   "reynolds_stress" <u_i' u_j'> (dim, dim)
  // PostOptions::method = "moments" makes strain_rate / dissipation local:
  //   S = -sum_i c_i c_i (f_i - f_i^eq + F_i / 2) / (2 rho c_s^2 tau)
  // from the populations entering the next step (no finite differences).
  // derived(): copied to the host, in double. device_derived(): in the
  // solver's precision in a buffer the solver owns (one per quantity, valid
  // until the next call for the same quantity).
  virtual FieldData derived(const std::string& quantity, const FieldRef& field = {},
                            const PostOptions& options = {}) const = 0;
  virtual DeviceArray device_derived(const std::string& quantity, const FieldRef& field = {},
                                     const PostOptions& options = {}) = 0;

  FieldData grad(const FieldRef& f, double dx = 1.0) const { return derived("grad", f, {dx}); }
  FieldData div(const FieldRef& f, double dx = 1.0) const { return derived("div", f, {dx}); }
  FieldData curl(const FieldRef& f, double dx = 1.0) const { return derived("curl", f, {dx}); }
  FieldData laplacian(const FieldRef& f, double dx = 1.0) const { return derived("laplacian", f, {dx}); }
  FieldData vorticity(double dx = 1.0) const { return derived("vorticity", {}, {dx}); }
  FieldData strain_rate(const std::string& method = "fd", double dx = 1.0) const {
    return derived("strain_rate", {}, {dx, method});
  }
  FieldData q_criterion(double dx = 1.0) const { return derived("q_criterion", {}, {dx}); }
  FieldData liutex(double dx = 1.0) const { return derived("liutex", {}, {dx}); }

  // ---- post-processing: reductions (docs/algorithms/reductions.md) ---------
  // Over the fluid cells of the region, accumulated in double on the device.
  // `op` (v = a component, |f| = the magnitude over all components):
  //   "integrate"  sum v dx^dim, per component          -> c values
  //   "mean"       fluid-volume average, per component  -> c values
  //   "norm1" sum |f| dx^dim, "norm2" sqrt(sum |f|^2 dx^dim), "norm_inf" max |f|,
  //   "rms" sqrt(mean |f|^2), "volume" (fluid volume)   -> 1 value
  //   "max", "min" of |f| (of v for one component)      -> value, x, y, z
  //   "plane_average"  mean over each plane normal to axis -> (c, n_axis)
  //                    (NaN for planes without fluid)
  //   "surface_integral"  sum v dx^(dim-1) over plane `index` -> c values
  virtual std::vector<double> reduce(const std::string& op, const FieldRef& field,
                                     const ReduceOptions& options = {}) const = 0;

  double kinetic_energy(double dx = 1.0) const {  // (1/2) int |u|^2 dV
    ReduceOptions o;
    o.dx = dx;
    return reduce("integrate", "kinetic_energy_density", o)[0];
  }
  double enstrophy(double dx = 1.0) const {  // (1/2) int |omega|^2 dV
    ReduceOptions o;
    o.dx = dx;
    return reduce("integrate", "enstrophy_density", o)[0];
  }
  // U_rms L / nu with U_rms = sqrt(<|u|^2>) over the fluid (lattice units).
  double reynolds_number(double length) const {
    return reduce("rms", "velocity")[0] * length / viscosity();
  }
  // Mean over the fluid of the buoyancy force . u (power per volume, = <eps_u>
  // in a statistically steady convection cell).
  double buoyancy_flux() const { return reduce("mean", "buoyancy_flux")[0]; }
  // Nusselt / Sherwood number of scalar s across walls normal to `axis`
  // (default: the last axis). delta NaN, height < 0: taken from the walls.
  virtual Nusselt nusselt(int s = 0, int axis = -1, double delta = std::numeric_limits<double>::quiet_NaN(),
                          double height = -1.0) const = 0;
  // Buoyancy settings (set_gravity, set_buoyancy): gravity vector, and the
  // expansion coefficient and reference value of scalar s.
  virtual std::array<double, 3> gravity() const = 0;
  virtual std::array<double, 2> buoyancy(int s) const = 0;

  // ---- time averages (docs/algorithms/reductions.md) ----------------------
  // Accumulate running sums of `fields` (names as for FieldRef) on the device,
  // in double, after every `every` steps of run() / run_probes(); with
  // `products` also of all pairwise component products (Reynolds stresses,
  // <u_i T>, <T^2>). Calling it again with the same fields and settings
  // resumes; otherwise the sums restart. Off by default: then run() is
  // unchanged.
  virtual void start_averaging(const std::vector<std::string>& fields, int every = 1,
                               bool products = true) = 0;
  virtual void stop_averaging() = 0;   // pause (the sums are kept)
  virtual void reset_averaging() = 0;  // clear the sums and the sample count
  virtual long long averaging_samples() const = 0;
  // <a_i b_j> - <a_i><b_j> of two averaged fields: (c_a, c_b, nx, ny, nz).
  virtual FieldData time_covariance(const std::string& a, const std::string& b) const = 0;
  FieldData time_average(const std::string& name) const {
    return derived("time_average", name);
  }
  FieldData time_rms(const std::string& name) const { return derived("time_rms", name); }
  FieldData reynolds_stress() const { return derived("reynolds_stress"); }

  // ---- adjoint and design sensitivities (docs/algorithms/adjoint.md) --------
  // Uniform Solver only (not MPI); BGK or TRT, walls, velocity and pressure
  // boundaries, a uniform body force, scalars with buoyancy (value, zero-flux
  // and outflow scalar boundaries). Not with IBM, porous zones, interpolated
  // walls, LES, MRT or a phase field. With scalars, the populations of
  // tangent_step / adjoint_step are the flow's (nx, ny, nz, q) followed by
  // each scalar's (nx, ny, nz, qs).
  //
  // Brinkman field alpha(x) >= 0 (lattice units, nx*ny*nz values): a drag
  // -alpha rho u on the fluid of each cell, implicit as in Guo & Zhao (2002).
  // alpha = 0 is fluid, large alpha a solid: the design variable of topology
  // optimization. Once set, run() uses the Brinkman step; velocity() reports
  // u = (j* - F_b/2) / (rho (1 - alpha/2)), undefined where alpha = 2 exactly.
  // It uses the alpha and tau set now: after a change they are right from the next step on.
  virtual void set_brinkman(const std::vector<double>& alpha) { no_adjoint("set_brinkman"); }
  virtual std::vector<double> brinkman() const { no_adjoint("brinkman"); return {}; }
  // J of the current (steady) state.
  virtual double objective(const Objective& obj) const { no_adjoint("objective"); return 0; }
  // Steady discrete adjoint around the current state, which should be a
  // converged steady state: dJ/dalpha and dJ/d(boundary values).
  virtual AdjointResult adjoint(const Objective& obj, const AdjointOptions& options = {}) {
    no_adjoint("adjoint");
    return {};
  }
  // One time step, linearized at the current state (the state is not changed):
  // the tangent J v (+ dalpha, dboundary (256, 4) perturbations) and the
  // transpose J^T w. part: "step" (the whole step), "streaming" (streaming +
  // boundaries) or "collision" (at the pre-collision populations of the state).
  // With scalars also ddiffusivity (num_scalars, nx, ny, nz) and
  // dscalar_boundary (256, kMaxScalars) perturbations.
  virtual std::vector<double> tangent_step(const std::vector<double>& v,
                                           const std::vector<double>& dalpha = {},
                                           const std::vector<double>& dboundary = {},
                                           const std::string& part = "step",
                                           const std::vector<double>& ddiffusivity = {},
                                           const std::vector<double>& dscalar_boundary = {}) const {
    no_adjoint("tangent_step");
    return {};
  }
  virtual AdjointStep adjoint_step(const std::vector<double>& w,
                                   const std::string& part = "step") const {
    no_adjoint("adjoint_step");
    return {};
  }
  // Diffusivity of scalar s per cell (nx*ny*nz values > 0, lattice units), the
  // design field of heat-transfer optimization (solid vs fluid conduction).
  // It replaces the uniform diffusivity; run() then uses the coupled step of
  // the adjoint (as after set_brinkman).
  virtual void set_diffusivity_field(const std::vector<double>& values, int s = 0) {
    no_adjoint("set_diffusivity_field");
  }
  virtual std::vector<double> diffusivity_field(int s = 0) const {
    no_adjoint("diffusivity_field");
    return {};
  }
  // Unsteady adjoint of options.steps time steps from the current state (which
  // is not changed): J of the running objective obj and options' final terms,
  // dJ/dalpha, dJ/d(boundary values) and dJ/d(initial populations). With an
  // empty obj and options.final_adjoint = w, `initial` is the vector-Jacobian
  // product (dF^N)^T w of the N-step map, and `gradient`, `boundary` its
  // parameter parts.
  virtual UnsteadyResult unsteady_adjoint(const Objective& obj, const UnsteadyOptions& options) const {
    no_adjoint("unsteady_adjoint");
    return {};
  }
  // N-step tangent: the change of the populations after `steps` steps from the
  // current state for a change v of the populations (0 on boundary cells),
  // dalpha of the Brinkman field and dboundary (256, 4) of the boundary values.
  virtual std::vector<double> tangent_steps(const std::vector<double>& v, int steps,
                                            const std::vector<double>& dalpha = {},
                                            const std::vector<double>& dboundary = {}) const {
    no_adjoint("tangent_steps");
    return {};
  }

  // ---- shape sensitivities (docs/adjoint-guide.md "Shape sensitivities") -----
  // A body whose shape is a design variable, given explicitly so that the
  // step is smooth in it. Markers (IBM, multi-direct forcing with Peskin's
  // 4-point delta as WallMethod::IBM): positions (markers, 3) in lattice
  // units, weights (patch length 2D / area 3D), the body velocity. Links
  // (interpolated bounce-back): cells (links, 3), directions k (the wall
  // cell is cell + c_k, a static wall of set_geometry()), fractions q in
  // (0, 1]. Once set, run() uses this step (BGK or TRT; walls, inlets,
  // pressure outlets, a body force). clear_shape() removes both.
  virtual void set_shape_markers(const std::vector<double>& positions, const std::vector<double>& weights,
                                 std::array<double, 3> velocity = {0.0, 0.0, 0.0}) {
    no_adjoint("set_shape_markers");
  }
  virtual void set_shape_links(const std::vector<int>& cells, const std::vector<int>& directions,
                               const std::vector<double>& fractions) {
    no_adjoint("set_shape_links");
  }
  virtual void clear_shape() { no_adjoint("clear_shape"); }
  // J = obj (its force term with interpolated links) + e . (-sum_m w_m F_m).
  virtual double shape_objective(const Objective& obj, std::array<double, 3> marker_force_direction = {}) {
    no_adjoint("shape_objective");
    return 0;
  }
  virtual ShapeResult shape_adjoint(const Objective& obj, std::array<double, 3> marker_force_direction,
                                    const AdjointOptions& options = {}) {
    no_adjoint("shape_adjoint");
    return {};
  }
  virtual std::vector<double> shape_tangent_step(const std::vector<double>& v,
                                                 const std::vector<double>& dpositions = {},
                                                 const std::vector<double>& dweights = {},
                                                 const std::vector<double>& dfractions = {}) {
    no_adjoint("shape_tangent_step");
    return {};
  }
  virtual ShapeStep shape_adjoint_step(const std::vector<double>& w) {
    no_adjoint("shape_adjoint_step");
    return {};
  }

 private:
  [[noreturn]] static void no_adjoint(const char* what) {
    throw std::logic_error(std::string("lattiflow::") + what +
                           ": the adjoint is not supported by this solver (uniform Solver on one "
                           "device only, not MPI)");
  }
  [[noreturn]] static void no_fv(const char* what) {
    throw std::logic_error(std::string("lattiflow::") + what +
                           ": ScalarScheme::Weno5 needs the regular Solver on one device (not "
                           "with MPI)");
  }
};

// Create a solver. Throws std::invalid_argument for a bad Config and
// std::runtime_error if the device is unavailable or memory runs out.
std::unique_ptr<Solver> make_solver(const Config& config);

}  // namespace lattiflow
