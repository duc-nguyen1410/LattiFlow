// Lattiflow public API.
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
#include <memory>
#include <string>
#include <vector>

#include "lattiflow/geometry.hpp"

namespace lattiflow {

// Flow lattices. D3Q19 is the standard 3D choice; D3Q27 is more isotropic and
// is the option for fully turbulent flows. (Scalars use D2Q5 / D3Q7
// internally, see add_scalar().)
enum class Lattice { D2Q9, D3Q19, D3Q27 };
enum class Device { Auto, CPU, GPU };
// Storage and arithmetic precision of the populations. Single is several
// times faster on GPUs with weak FP64 (GeForce / workstation cards) and halves
// memory, but loses accuracy at very low Mach number (the populations f_i are
// stored as they are, so small deviations from equilibrium lose digits).
// Double is the default and the choice for research. Results are always
// returned as double.
enum class Precision { Double, Single };
// Collision operator of the flow (docs/methods.md §4.1). tau sets the shear
// viscosity in all three.
//   BGK: single relaxation time (default).
//   TRT: two relaxation times; the odd rate follows from trt_lambda. With
//        Lambda = 3/16 bounce-back walls sit exactly half-way for every tau
//        (Poiseuille), instead of moving with tau as in BGK.
//   MRT: multiple relaxation times in moment space, D2Q9 (Lallemand & Luo
//        2000) and D3Q19 (d'Humieres et al. 2002) only. Odd moments relax
//        like TRT (trt_lambda), the other non-hydrodynamic moments at fixed
//        rates from those papers.
// Only the regular Solver supports TRT / MRT / LES; RefinedSolver is BGK only.
enum class Collision { BGK, TRT, MRT };

struct Config {
  Lattice lattice = Lattice::D2Q9;
  Device device = Device::Auto;  // Auto = GPU if one was compiled in, else CPU
  Precision precision = Precision::Double;
  int nx = 128;
  int ny = 128;
  int nz = 1;                    // ignored (forced to 1) for 2D lattices
  double tau = 0.6;              // relaxation time (shear viscosity), must be > 0.5
  Collision collision = Collision::BGK;
  double trt_lambda = 3.0 / 16.0;  // TRT / MRT magic parameter Lambda, > 0
  // Smagorinsky constant Cs of the LES model (typically 0.1 - 0.2; filter
  // width = one cell). The relaxation time becomes local, from the
  // non-equilibrium stress. 0 = off (no LES).
  double smagorinsky = 0.0;
  // MPI domain decomposition (regular Solver only; needs a build with
  // -DLATTIFLOW_ENABLE_MPI=ON). Point it at an MPI_Comm, e.g.
  //   MPI_Comm comm = MPI_COMM_WORLD;  cfg.mpi_comm = &comm;
  // and call make_solver() on every rank of it. The grid is cut into slabs
  // along x; every function stays collective and takes / returns the global
  // arrays on every rank. Only read by make_solver(). nullptr = one device.
  const void* mpi_comm = nullptr;
};

enum class BoundaryType {
  // No-slip wall (half-way bounce-back). A non-zero velocity makes it a
  // moving wall, e.g. the lid of a cavity.
  Wall,
  // Velocity inlet: imposes `velocity` (bounce-back with momentum
  // correction, the same scheme as a moving wall).
  Velocity,
  // Pressure / density outlet: imposes `density` (anti-bounce-back).
  Pressure,
};

// Most scalars one solver can carry (e.g. temperature + salinity).
inline constexpr int kMaxScalars = 4;

// What a boundary does to a scalar (see Solver::add_scalar).
enum class ScalarBC {
  Auto,      // Wall -> ZeroFlux, Velocity (inlet) -> Value, Pressure (outlet) -> Outflow
  Value,     // fixed value `scalar_value` (Dirichlet; anti-bounce-back)
  ZeroFlux,  // no diffusive flux through it, e.g. an insulated wall (bounce-back)
  Outflow,   // zero normal gradient: lets the scalar leave with the flow
};

struct Boundary {
  BoundaryType type = BoundaryType::Wall;
  std::array<double, 3> velocity{0.0, 0.0, 0.0};  // Wall / Velocity
  double density = 1.0;                           // Pressure (and wall density)
  // Per scalar, indexed like add_scalar() returns (default Auto / 0).
  std::array<ScalarBC, kMaxScalars> scalar_bc{};
  std::array<double, kMaxScalars> scalar_value{};  // for ScalarBC::Value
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
// m* = mass / body volume (2D: area). The coupling is explicit: light bodies
// can be unstable (docs/methods.md §13.1). Rotation stays prescribed.
struct SpringMount {
  double mass = 0.0;       // m; 0 = no spring mount (prescribed motion only)
  double stiffness = 0.0;  // k, the same on every free axis
  double damping = 0.0;    // damping ratio zeta
  std::array<bool, 3> dof{false, true, false};  // free axes (default: y, transverse)
};

struct GeometryOptions {
  Placement placement;  // x_lattice = scale * x + offset
  WallMethod method = WallMethod::Auto;
  // Prescribed rigid motion (lattice units) of an IBM body; change it later
  // with set_body_motion(). Rotation is about the body centre (the centroid
  // of its surface), which moves with `velocity`. 2D: angular_velocity[2].
  // On the free axes of a spring-mounted body, `velocity` is the initial velocity.
  std::array<double, 3> velocity{0.0, 0.0, 0.0};
  std::array<double, 3> angular_velocity{0.0, 0.0, 0.0};
  SpringMount spring;  // mass > 0: spring-mounted body (IBM)
};

// One time step of a spring-mounted body (Solver::body_history()).
struct BodyRecord {
  std::array<double, 3> displacement;  // centre - initial centre, end of the step
  std::array<double, 3> velocity;      // end of the step
  std::array<double, 3> force;         // hydrodynamic force during the step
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
};

// String helpers, e.g. for command lines and Python ("D2Q9", "gpu", ...).
Lattice parse_lattice(const std::string& name);
Device parse_device(const std::string& name);
Precision parse_precision(const std::string& name);  // "double"/"fp64", "single"/"float"/"fp32"
Collision parse_collision(const std::string& name);  // "bgk", "trt", "mrt"
std::string to_string(Lattice lattice);
std::string to_string(Device device);
std::string to_string(Precision precision);
std::string to_string(Collision collision);

// Kokkos lifetime. initialize() is safe to call more than once. Every Solver
// must be destroyed before finalize(); after finalize() Lattiflow cannot restart
// in the same process.
void initialize(int argc = 0, char** argv = nullptr);
void finalize();
bool is_initialized();
bool gpu_available();  // true if a GPU backend (CUDA/HIP/SYCL) was compiled in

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
  // Register a porous zone; returns its cell id (128 .. 255). Mark cells with
  // it in set_geometry() like a boundary; they stay fluid cells.
  virtual CellId add_porous(const PorousZone& zone) = 0;
  virtual void update_porous(CellId id, const PorousZone& zone) = 0;
  // Add a solid body (3D: triangle mesh, e.g. from load_stl(); 2D: polygon)
  // as a new wall id. Its cells are the cells whose centre lies inside; with
  // WallMethod::Auto / Interpolated the wall acts at its exact surface
  // position (interpolated bounce-back). Call after set_geometry(), which
  // replaces everything including bodies. The body must lie inside the domain.
  // With WallMethod::IBM (or Auto with a motion) the cells stay fluid and the
  // body acts through a force on the fluid near its surface.
  virtual CellId add_geometry(const Mesh& mesh, const GeometryOptions& options = {}) = 0;
  virtual CellId add_geometry(const Polygon& polygon, const GeometryOptions& options = {}) = 0;
  // Hydrodynamic force (fx, fy, fz) and torque (tx, ty, tz) about `centre` on
  // the cells of boundary id `id`, by momentum exchange, in lattice units per
  // time step (force on the body, from the fluid). For an IBM body: minus the
  // sum of the marker forces of the last time step, plus the translational
  // inertia of the enclosed fluid (volume * change of velocity in that step).
  virtual std::array<double, 6> boundary_force(CellId id,
                                               std::array<double, 3> centre = {0.0, 0.0, 0.0}) const = 0;
  // Prescribed motion of an IBM body (constant until changed); the body
  // moves by `velocity` every time step and turns about its centre. The free
  // axes of a spring-mounted body ignore `velocity`.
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
  // ids: nx*ny*nz values, kFluid or an id from add_boundary() / add_porous().
  virtual void set_geometry(const std::vector<CellId>& ids) = 0;
  virtual std::vector<CellId> geometry() const = 0;
  virtual long long num_fluid_cells() const = 0;
  // Uniform body force per unit volume (Guo forcing), e.g. a pressure
  // gradient or gravity. Velocities reported by velocity() include the
  // half-step force correction.
  virtual void set_body_force(double fx, double fy, double fz = 0.0) = 0;

  // ---- scalars (temperature, salinity, concentration, dye) ----------------
  // add_scalar() adds an advection-diffusion equation dC/dt + u.grad C =
  // D lap C carried by the flow, on D2Q5 (2D) or D3Q7 (3D) with BGK
  // relaxation tau_c = D / c_s^2 + 1/2 (c_s^2 = 1/3 for D2Q5, 1/4 for D3Q7).
  // Returns the scalar's index s (0, 1, ... up to kMaxScalars - 1), used by
  // the functions below and by Boundary::scalar_bc[s] / scalar_value[s].
  // Initial value 0. Passive unless set_buoyancy() is called.
  virtual int add_scalar(double diffusivity) = 0;
  virtual int num_scalars() const = 0;
  virtual double scalar_diffusivity(int s = 0) const = 0;
  virtual void set_scalar_uniform(double value, int s = 0) = 0;
  virtual void set_scalar(const std::vector<double>& values, int s = 0) = 0;  // (nx, ny, nz)
  virtual std::vector<double> scalar(int s = 0) const = 0;                   // (nx, ny, nz)
  virtual double total_scalar(int s = 0) const = 0;  // sum over fluid cells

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
  //     a 90 degree contact angle; Pressure boundaries, porous zones, scalars,
  //     immersed or interpolated bodies, LES and probes are not;
  //   - the flow uses Config::collision (BGK / TRT / MRT), phi uses BGK.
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
  // Change the relaxation time / a scalar's diffusivity between runs.
  virtual void set_tau(double tau) = 0;
  virtual void set_scalar_diffusivity(int s, double diffusivity) = 0;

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
};

// Create a solver. Throws std::invalid_argument for a bad Config and
// std::runtime_error if the device is unavailable or memory runs out.
std::unique_ptr<Solver> make_solver(const Config& config);

}  // namespace lattiflow
