// Kokkos implementation of lattiflow::Solver, the regular (uniform-grid)
// solver. Internal header: only the lattiflow library compiles it, so user
// code never needs Kokkos or a CUDA compiler.
//
// The algorithm is split into one file per step (docs/algorithms/):
//   stencils.hpp .......... lattices D2Q9, D3Q19, D3Q27, D2Q5, D3Q7
//   grid.hpp .............. indexing, periodic wrap
//   boundary_table.hpp .... what each cell id means (wall, outlet, porous)
//   equilibrium.hpp ....... f^eq
//   streaming.hpp ......... f_i(x) = f*_i(x - c_i)
//   boundary.hpp .......... bounce-back, anti-bounce-back, Bouzidi
//   moments.hpp ........... rho, u
//   forcing.hpp ........... body force, buoyancy, Guo term, porous drag
//   collision.hpp ......... BGK + Guo forcing
//   flow_cell.hpp ......... the steps of one cell in order
//   time_step.hpp ......... the kernel that runs them on every cell
//   scalar.hpp ............ advection-diffusion of scalars
//   fields.hpp ............ initial states and outputs
//   momentum_exchange.hpp . force and torque on walls
//   porous_force.hpp ...... force and torque on the medium of a porous zone
//   porous_motion.hpp ..... porous shapes that move (prescribed motion, springs)
//   phase_field.hpp ....... two-phase flow: per-cell phase-field physics
//   phase_step.hpp ........ two-phase flow: kernels of the regular solver
//   derivatives.hpp ....... post-processing: grad, div, curl, vortex criteria
//   reductions.hpp ........ post-processing: integrals, norms, time averages
//   ibm.hpp ............... immersed boundary method (moving bodies): kernels
//   ibm_markers.hpp ....... IBM markers and body motion (host)
//   spring.hpp ............ dynamics of spring-mounted bodies (host)
//   particles.hpp ......... tracers, points that follow the velocity, and grains with a weight
// This file: the Solver class that owns the memory and runs the time loop
// (KokkosSolver::run_steps).
//
// Populations are the textbook f_i (rho = sum_i f_i), stored in Real
// (double or float). Formulas and references: docs/methods.md.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <vector>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "lattiflow/detail/adjoint/adjoint_solver.hpp"
#include "lattiflow/detail/adjoint/shape_adjoint.hpp"
#include "lattiflow/detail/adjoint/unsteady_adjoint.hpp"
#include "lattiflow/detail/cell/fine_scalar.hpp"
#include "lattiflow/detail/cell/flat_ice.hpp"
#include "lattiflow/detail/cell/boundary.hpp"
#include "lattiflow/detail/cell/boundary_table.hpp"
#include "lattiflow/detail/output/checkpoint.hpp"
#include "lattiflow/detail/cell/collision.hpp"
#include "lattiflow/detail/output/derivatives.hpp"
#include "lattiflow/detail/output/grid_post.hpp"
#include "lattiflow/detail/cell/equilibrium.hpp"
#include "lattiflow/detail/uniform/fields.hpp"
#include "lattiflow/detail/uniform/formula_fill.hpp"
#include "lattiflow/detail/cell/forcing.hpp"
#include "lattiflow/detail/cell/grid.hpp"
#include "lattiflow/detail/cell/moments.hpp"
#include "lattiflow/detail/uniform/momentum_exchange.hpp"
#include "lattiflow/detail/uniform/phase_step.hpp"
#include "lattiflow/detail/uniform/porous_force.hpp"
#include "lattiflow/detail/bodies/porous_motion.hpp"
#include "lattiflow/detail/output/reductions.hpp"
#include "lattiflow/detail/cell/scalar.hpp"
#include "lattiflow/detail/adjoint/scalar_adjoint_solver.hpp"
#include "lattiflow/detail/cell/scalar_bounds.hpp"
#include "lattiflow/detail/cell/stencils.hpp"
#include "lattiflow/detail/cell/streaming.hpp"
#include "lattiflow/detail/uniform/time_step.hpp"
#include "lattiflow/detail/cell/link_flux.hpp"
#include "lattiflow/detail/uniform/weno_inner.hpp"
#include "lattiflow/detail/cell/wall_flux.hpp"
#include "lattiflow/detail/cell/weno_scalar.hpp"
#include "lattiflow/lattiflow.hpp"

#include "lattiflow/detail/bodies/ibm.hpp"
#include "lattiflow/detail/bodies/spring.hpp"
#include "lattiflow/detail/bodies/spring_coupling.hpp"
#include "lattiflow/detail/particles.hpp"

namespace lattiflow::detail {

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

template <class Real>
struct IceLaw;  // solver_ice.hpp

template <class S, class Exec, class Real>
class KokkosSolver final
    : public Solver,
      public GridPost<KokkosSolver<S, Exec, Real>, Exec, typename Exec::array_layout> {
  using Output = GridPost<KokkosSolver<S, Exec, Real>, Exec, typename Exec::array_layout>;
  static_assert(std::is_same_v<Real, double> || std::is_same_v<Real, float>);

 public:
  // Scalar-transport lattice paired with the flow lattice.
  using SS = std::conditional_t<S::dim == 2, D2Q5, D3Q7>;
  using Mem = typename Exec::memory_space;
  using Layout = typename Exec::array_layout;
  using DeviceT = Kokkos::Device<Exec, Mem>;
  // Populations f(x, y, z, i). Layout follows the backend: LayoutLeft
  // (x fastest, "structure of arrays") on GPUs, LayoutRight (i fastest) on CPUs.
  using FView = Kokkos::View<Real****, Layout, DeviceT>;
  using CView = Kokkos::View<Real***, Layout, DeviceT>;  // one value per cell
  using ViscosityT = ViscosityModel<Real, CView>;  // set_viscosity()
  using DensityView = Kokkos::View<double***, Layout, DeviceT>;
  using FlagView = Kokkos::View<CellId***, Layout, DeviceT>;
  using TableView = Kokkos::View<BcEntry<Real>*, DeviceT>;
  using ForcingT = Forcing<Real, CView>;
  // Rotation per plane of the z axis (set_rotation_profile) and the forcing with it, which
  // has kernels of its own (ForcingRot in forcing.hpp).
  using RotView = Kokkos::View<const Real* [4], DeviceT>;
  using ForcingRotT = ForcingRot<Real, CView, RotView>;
  using ScalarSourcesT = ScalarSources<Real, CView>;
  using LinkIdx = Kokkos::View<int***, Layout, DeviceT>;
  using LinkQ = Kokkos::View<float**, Kokkos::LayoutRight, DeviceT>;
  // Macroscopic fields: double, C order on every backend, so they copy
  // straight into the host std::vectors.
  using ScalarView = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;
  using VectorView = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;
  using HostScalar = Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                  Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using HostVector = Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                                  Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using HostCells = Kokkos::View<CellId***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  KokkosSolver(const Config& cfg, Device resolved_device) : cfg_(cfg) {
    cfg_.device = resolved_device;
    cfg_.precision = std::is_same_v<Real, float> ? Precision::Single : Precision::Double;
    if (S::dim == 2) cfg_.nz = 1;
    if (cfg_.nx < 1 || cfg_.ny < 1 || cfg_.nz < 1)
      throw std::invalid_argument("lattiflow: grid size must be at least 1 in every direction");
    if (!(cfg_.tau > 0.5))
      throw std::invalid_argument("lattiflow: tau must be > 0.5 (got " + std::to_string(cfg_.tau) +
                                  ")");
    if (!(cfg_.trt_lambda > 0.0))
      throw std::invalid_argument("lattiflow: trt_lambda must be > 0 (got " +
                                  std::to_string(cfg_.trt_lambda) + ")");
    if (!(cfg_.smagorinsky >= 0.0))
      throw std::invalid_argument("lattiflow: smagorinsky must be >= 0 (got " +
                                  std::to_string(cfg_.smagorinsky) + ")");
    if (cfg_.collision == Collision::MRT && !MrtBasis<S>::defined)
      throw std::invalid_argument("lattiflow: MRT collision is implemented for D2Q9 and D3Q19 "
                                  "only; use TRT or BGK with " + to_string(cfg_.lattice));
    check_hrr(cfg_);
    omega_ = Real(1.0 / cfg_.tau);
    const long long cells = 1LL * cfg_.nx * cfg_.ny * cfg_.nz;
    if (cells > INT_MAX)
      throw std::invalid_argument("lattiflow: grid has " + std::to_string(cells) +
                                  " cells; the limit per device is 2^31 - 1");
    cells_ = static_cast<index_t>(cells);
    fluid_cells_ = cells_;

    // Fail early with a clear message instead of a late CUDA error.
    const std::size_t need = memory_bytes(), avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error(
          "lattiflow: grid " + std::to_string(cfg_.nx) + "x" + std::to_string(cfg_.ny) + "x" +
          std::to_string(cfg_.nz) + " needs " + std::to_string(need / 1073741824.0) +
          " GiB but only " + std::to_string(avail / 1073741824.0) + " GiB is free on " +
          Exec::name() + ". Use a smaller grid or single precision.");

    try {
      const auto alloc = [&](const char* label) {
        return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)),
                     cfg_.nx, cfg_.ny, cfg_.nz, S::Q);
      };
      f_ = alloc("lattiflow::f");
      f_next_ = alloc("lattiflow::f_next");
      flags_ = FlagView("lattiflow::cell_ids", cfg_.nx, cfg_.ny, cfg_.nz);  // zero = all fluid
    } catch (const std::exception& e) {
      throw std::runtime_error("lattiflow: could not allocate " +
                               std::to_string(memory_bytes() / 1073741824.0) +
                               " GiB for the populations on " + std::string(Exec::name()) +
                               ". Use a smaller grid.\nKokkos said: " + e.what());
    }
    table_ = TableView("lattiflow::boundaries", kMaxBoundaryIds);
    table_host_ = Kokkos::create_mirror_view(table_);
    set_uniform(1.0, 0.0, 0.0, 0.0);
  }

  // ---- description -------------------------------------------------------
  const Config& config() const override { return cfg_; }
  int dim() const override { return S::dim; }
  int q() const override { return S::Q; }
  std::array<int, 3> shape() const override { return {cfg_.nx, cfg_.ny, cfg_.nz}; }
  long long num_cells() const override { return cells_; }
  std::string backend() const override { return Exec::name(); }
  double viscosity() const override { return (cfg_.tau - 0.5) / 3.0; }
  std::size_t memory_bytes() const override {
    std::size_t sb = 0;
    for (const ScalarField& sc : scalars_) sb += sc.fv ? fv_scalar_bytes() : scalar_bytes();
    if (any_fv()) sb += fv_work_bytes();
    bool first = true;
    for (const ScalarField& sc : scalars_)
      if (sc.fine.data()) sb += fine_bytes(fine_.r, first), first = false;
    if (fv_nut_.data() != nullptr) sb += std::size_t(cells_) * sizeof(Real);
    if (fv_anti_.data()) sb += fv_anti_bytes();
    return std::size_t(2) * std::size_t(cells_) * S::Q * sizeof(Real) +
           std::size_t(cells_) * (has_boundaries_ ? 2 : 1) + sb + (phase_on_ ? phase_bytes() : 0);
  }

  // The Brinkman field if set (the fills store the momentum with its drag in
  // its cells, fields.hpp add_half_force), else an empty view.
  auto brinkman_skip() const {
    using A = std::decay_t<decltype(adj_.alpha_view(cfg_))>;
    return adj_.active() ? A(adj_.alpha_view(cfg_)) : A();
  }

  // ---- initial state -----------------------------------------------------
  void set_uniform(double rho, double ux, double uy, double uz) override;

  void set_fields(const std::vector<double>& rho, const std::vector<double>& u) override;

  // ---- geometry, boundaries and forcing -----------------------------------
  CellId add_boundary(const Boundary& b) override;

  void update_boundary(CellId id, const Boundary& b) override;

  void set_boundary_profile(CellId id, const std::vector<double>& u) override;

  CellId add_porous(const PorousZone& z) override;

  void update_porous(CellId id, const PorousZone& z) override;

  // Zone `id` becomes a body that moves (porous_motion.hpp): its cells are fluid cells again
  // and its entry in the table of the kernels has no drag.
  void move_porous(CellId id, const PorousCoverage& cover, const GeometryOptions& o) override;

  void mark_porous(CellId id, const std::vector<CellId>& inside) override;

  // ---- bodies -----------------------------------------------------------------
  CellId add_geometry(const Mesh& mesh, const GeometryOptions& o) override;

  CellId add_geometry(const Polygon& polygon, const GeometryOptions& o) override;

  void mark_opening(CellId id, const Opening& opening) override;

  void set_body_motion(CellId id, std::array<double, 3> velocity,
                       std::array<double, 3> angular_velocity) override;

  std::array<double, 3> body_position(CellId id) const override {
    if (pm_.has(id)) return pm_.position(id);
    const IbmBody& b = ibm_body(id, "body_position");
    return {b.s.c[0], b.s.c[1], b.s.c[2]};
  }

  std::array<double, 3> body_displacement(CellId id) const override {
    if (pm_.has(id)) return pm_.displacement(id);
    const IbmBody& b = ibm_body(id, "body_displacement");
    return {b.s.c[0] - b.c0[0], b.s.c[1] - b.c0[1], b.s.c[2] - b.c0[2]};
  }

  std::array<double, 3> body_velocity(CellId id) const override {
    if (pm_.has(id)) return pm_.velocity(id);
    const IbmBody& b = ibm_body(id, "body_velocity");
    return {b.s.V[0], b.s.V[1], b.s.V[2]};
  }

  std::vector<BodyRecord> body_history(CellId id, bool clear) override;

  std::array<double, 6> boundary_force(CellId id, std::array<double, 3> centre) const override;
  double boundary_flow(CellId id) const override;

  int add_particles(const std::vector<double>& start, double diameter, double density) override;
  std::array<double, 2> particle_limits(int id) const override { return tracers_.limits(id, viscosity()); }
  std::vector<double> particle_positions(int id) const override { return tracers_.positions(id); }

  double scalar_flux(CellId id, int s) override;

  void set_geometry(const std::vector<CellId>& ids) override;

  std::vector<CellId> geometry() const override;

  long long num_fluid_cells() const override { return fluid_cells_; }

  void set_body_force(double fx, double fy, double fz) override {
    force_[0] = fx;
    force_[1] = fy;
    force_[2] = S::dim == 3 ? fz : 0.0;
  }

  void set_body_force_field(const std::vector<double>& f) override;

  void set_body_force_formula(const std::vector<Formula>& force) override;

  // ---- scalars -------------------------------------------------------------
  int add_scalar(double diffusivity) override;

  // The finite-volume schemes: one value per cell (weno_scalar.hpp), advanced in
  // windows of flow steps by advance_fv().
  int add_scalar(double diffusivity, ScalarScheme scheme, double turbulent_prandtl, int finer) override;

  void set_scalar_bounds(int s, double lower, double upper) override;

  // Ice (solver_ice.hpp), advanced after each flow step by advance_ice().
  void add_ice(const Ice& ice, const std::vector<double>& share) override;
  std::vector<double> liquid_fraction() const override;
  // Flat ice at a wall (solver_flat_ice.hpp), part of every flow step and of the windows of the salt.
  void add_ice(const Ice& ice, CellId wall) override;
  std::vector<double> melting_rate(CellId wall) override;
  double ice_needles() const override;

  int num_scalars() const override { return int(scalars_.size()); }
  ScalarScheme scalar_scheme(int s) const override {
    return field(s, "scalar_scheme").scheme;
  }
  double scalar_diffusivity(int s) const override {
    return field(s, "scalar_diffusivity").diffusivity;
  }

  void set_scalar_uniform(double value, int s) override;

  void set_scalar(const std::vector<double>& values, int s) override;

  std::vector<double> scalar(int s) const override;

  double total_scalar(int s) const override;

  // ---- scalar source terms and sponge layers ----------------------------------
  void set_scalar_source(int s, const ScalarSource& src) override;
  void set_scalar_source_rate(int s, double rate) override;

  void set_scalar_source_formula(int s, const Formula& source) override;

  void set_reaction(int s, const Formula& reaction) override;

  void set_viscosity(const Formula& nu, double lowest, double highest) override;

  std::vector<double> viscosity_field() const override;

  long long viscosity_limited() const override;

  void set_sponge(const Sponge& sp) override;

  void set_rotation_profile(const std::vector<double>& f) override;

  // ---- buoyancy --------------------------------------------------------------
  void set_gravity(double gx, double gy, double gz) override;

  void set_buoyancy(int s, double expansion, double reference) override;

  void set_buoyancy_field(int s, const std::vector<double>& b, double reference) override;

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    Kokkos::fence();
    const FlushDenormals flush(kOnCpu<Exec>);
    const SteadyTimer timer;
    advance_sampled(steps);
    Kokkos::fence();
    finish_run(steps, timer.seconds());
  }

  long long time_step() const override { return time_step_; }

  // ---- results -----------------------------------------------------------
  std::vector<double> density() const override;

  std::vector<double> velocity() const override;

  double total_mass() const override;

  // ---- full state ----------------------------------------------------------
  using PopsView = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;
  using HostPops = Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  std::vector<double> populations(int which) const override;

  void set_populations(const std::vector<double>& values, int which) override;

  // The state of a finite-volume scalar (lattiflow.hpp): c, then c_prev.
  std::vector<double> fv_state(int s) const override;

  void set_fv_state(const std::vector<double>& values, int s) override;

  int fv_last_window() const override { return fv_m_prev_; }
  void set_fv_last_window(int steps) override;

  void set_fv_window(int steps) override;
  int fv_window() const override { return fv_fixed_; }
  int fv_last_parts() const override { return fv_parts_; }
  int fv_adaptive_window(bool margin) override;

  void set_tau(double tau) override;

  void set_scalar_diffusivity(int s, double diffusivity) override;

  // ---- checkpoint and restart (checkpoint.hpp, docs/algorithms/checkpoint.md) --
  // Everything that changes in time; the setup (boundaries, geometry, bodies,
  // forces) is not in the file.
  void check_checkpoint() const override;

  void save_checkpoint(const std::string& path) const override;

  void load_checkpoint(const std::string& path) override;

  // ---- zero-copy views ---------------------------------------------------------
  DeviceArray device_populations(int which) override {
    if (which >= 0) no_populations(which, "device_populations");
    const FView& src = which < 0 ? f_ : field(which, "device_populations").h;
    return view_of(src, int(sizeof(Real) * 8));
  }

  DeviceArray device_density() override;

  DeviceArray device_velocity() override;

  DeviceArray device_scalar(int s) override;

  // ---- point probes ------------------------------------------------------------
  std::vector<double> probe(const std::vector<std::array<int, 3>>& cells) const override;

  std::vector<double> run_probes(int steps, const std::vector<std::array<int, 3>>& cells,
                                 int every) override;

  // ---- two-phase flow (phase_field.hpp, phase_step.hpp) ------------------------
  void add_phase_field(const PhaseField& p) override;

  bool has_phase_field() const override { return phase_on_; }

  void set_phase(const std::vector<double>& values,
                 const std::vector<double>& pressure = {}) override;

  std::vector<double> phase() const override;

  std::vector<double> pressure() const override;

  // ---- post-processing (derivatives.hpp, reductions.hpp) ---------------------
  FieldData derived(const std::string& quantity, const FieldRef& fr,
                    const PostOptions& options) const override {
    return this->field_data(derived_post(quantity, fr, options));
  }

  DeviceArray device_derived(const std::string& quantity, const FieldRef& fr,
                             const PostOptions& options) override;

  std::vector<double> reduce(const std::string& op, const FieldRef& fr,
                             const ReduceOptions& opt) const override {
    return this->reduce_field(op, fr, opt);
  }

  Nusselt nusselt(int s, int axis, double delta, double height) const override;

  std::array<double, 3> gravity() const override { return {gravity_[0], gravity_[1], gravity_[2]}; }
  std::array<double, 2> buoyancy(int s) const override {
    const ScalarField& sc = field(s, "buoyancy");
    return {sc.expansion, sc.reference};
  }

  // ---- time averages -----------------------------------------------------------
  void start_averaging(const std::vector<std::string>& fields, int every, bool products) override;

  void stop_averaging() override { avg_.on = false; }

  void reset_averaging() override;

  long long averaging_samples() const override { return avg_.samples; }

  FieldData time_covariance(const std::string& a, const std::string& b) const override {
    return this->field_data(covariance(a, b));
  }

  // ---- performance -------------------------------------------------------
  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }

  // Post-processing helpers: public because CUDA lambdas need a public enclosing function.
  // ---- post-processing (derivatives.hpp, reductions.hpp) ---------------------
  // GridPost (output/grid_post.hpp) has the derived fields and reductions; here is what it asks for.
  using typename Output::Post;
  using typename Output::PostView;
  using Output::buffer;
  using Output::derived_post;
  using Output::for_cells;
  using Output::full_shape;
  using Output::grid_ext;
  using Output::make_post;
  using Output::resolve;
  using Output::scalar_index;
  using RealPost = Kokkos::View<Real****, Kokkos::LayoutRight, DeviceT>;

  PostInfo post_info() const;
  const FlagView& post_flags() const { return flags_; }
  const TableView& post_table() const { return table_; }
  const std::vector<CellId>& post_ids() const { return ids_host_; }
  std::vector<char> value_walls(int s) const;

  Post post_source(const std::string& n) const;

  Post post_own(const std::string& q, const FieldRef& fr, const PostOptions& o) const;

  static std::int64_t product(const std::vector<std::int64_t>& v) {
    std::int64_t p = 1;
    for (auto x : v) p *= x;
    return p;
  }

  // ---- time averages -------------------------------------------------------------
  struct Averaging {
    std::vector<std::string> fields;
    std::vector<int> offset;
    std::vector<std::vector<std::int64_t>> comps;
    int nk = 0, every = 1, phase = 0;
    bool products = true, on = false;
    long long samples = 0;
    PostView work, shift, sum1, sum2;  // sums of (sample - shift), shift = first sample
  };
  Averaging avg_;

  int averaged_field(const std::string& name, const char* what) const;

  Post covariance(const std::string& a, const std::string& b) const;

  void accumulate_average();

  // advance() plus a time-average sample after every `every` steps (counted
  // across calls). With averaging off it is exactly advance().
  void advance_sampled(int steps);

  std::map<std::string, RealPost> post_out_;          // device_derived() outputs

  // ---- adjoint (adjoint_solver.hpp, docs/algorithms/adjoint.md) -----------------
  // With scalars, everything goes through sadj_ (scalar_adjoint_solver.hpp).
  void set_brinkman(const std::vector<double>& alpha) override {
    adj_.set_brinkman(adjoint_flow(!scalars_.empty()), alpha);
  }
  std::vector<double> brinkman() const override { return adj_.brinkman(cfg_); }
  double objective(const Objective& obj) const override {
    if (!scalars_.empty()) return sadj_.objective(adjoint_flow(true), scalar_flow(), adj_, obj);
    no_scalar_terms(obj);
    return adj_.objective(adjoint_flow(), obj);
  }
  AdjointResult adjoint(const Objective& obj, const AdjointOptions& options) override {
    if (!scalars_.empty()) return sadj_.adjoint(adjoint_flow(true), scalar_flow(), adj_, obj, options);
    no_scalar_terms(obj);
    return adj_.adjoint(adjoint_flow(), obj, options);
  }
  std::vector<double> tangent_step(const std::vector<double>& v, const std::vector<double>& dalpha,
                                   const std::vector<double>& dboundary, const std::string& part,
                                   const std::vector<double>& ddiffusivity,
                                   const std::vector<double>& dscalar_boundary) const override;
  AdjointStep adjoint_step(const std::vector<double>& w, const std::string& part) const override {
    if (!scalars_.empty()) return sadj_.adjoint_step(adjoint_flow(true), scalar_flow(), adj_, w, part);
    return adj_.adjoint_step(adjoint_flow(), w, part);
  }
  void set_diffusivity_field(const std::vector<double>& values, int s) override {
    sadj_.set_diffusivity(adjoint_flow(true), scalar_flow(), s, values);
  }
  std::vector<double> diffusivity_field(int s) const override {
    return sadj_.diffusivity(cfg_, scalar_flow(), s);
  }
  UnsteadyResult unsteady_adjoint(const Objective& obj, const UnsteadyOptions& options) const override {
    no_scalar_terms(obj);
    return UnsteadyAdjoint<S, Exec, Real>::run(adj_, adjoint_flow(), obj, options);
  }
  std::vector<double> tangent_steps(const std::vector<double>& v, int steps,
                                    const std::vector<double>& dalpha,
                                    const std::vector<double>& dboundary) const override {
    return UnsteadyAdjoint<S, Exec, Real>::tangent(adj_, adjoint_flow(), v, steps, dalpha, dboundary);
  }

  // shape sensitivities (shape_adjoint.hpp)
  void set_shape_markers(const std::vector<double>& p, const std::vector<double>& w,
                         std::array<double, 3> v) override {
    shape_.set_markers(p, w, v);
  }
  void set_shape_links(const std::vector<int>& c, const std::vector<int>& d,
                       const std::vector<double>& q) override {
    shape_.set_links(c, d, q);
  }
  void clear_shape() override { shape_.clear(); }
  double shape_objective(const Objective& obj, std::array<double, 3> e) override {
    no_scalar_terms(obj);
    return shape_.objective(adj_, adjoint_flow(false, true), obj, e);
  }
  ShapeResult shape_adjoint(const Objective& obj, std::array<double, 3> e,
                            const AdjointOptions& options) override {
    no_scalar_terms(obj);
    return shape_.adjoint(adj_, adjoint_flow(false, true), obj, e, options);
  }
  std::vector<double> shape_tangent_step(const std::vector<double>& v, const std::vector<double>& dp,
                                         const std::vector<double>& dw,
                                         const std::vector<double>& dq) override {
    return shape_.tangent(adj_, adjoint_flow(false, true), v, dp, dw, dq);
  }
  ShapeStep shape_adjoint_step(const std::vector<double>& w) override {
    return shape_.adjoint_step(adj_, adjoint_flow(false, true), w);
  }

 private:
  static void no_scalar_terms(const Objective& obj) {
    if (has_scalar_terms(obj))
      throw std::invalid_argument("lattiflow::Objective: scalar terms need a solver with scalars");
  }

  // Scalars, buoyancy and the uniform diffusivities for the scalar adjoint
  // (the same force as forcing(), in double).
  ScalarFlow<FView, CView> scalar_flow() const;

  // with_scalars: the scalar adjoint handles them (else they are rejected);
  // shape: the shape engine handles shape markers / links (shape_adjoint.hpp).
  AdjointFlow<FView, FlagView, TableView> adjoint_flow(bool with_scalars = false, bool shape = false) const;
  AdjointEngine<S, Exec, Real> adj_;
  ScalarAdjointEngine<S, SS, Exec, Real> sadj_;
  ShapeEngine<S, Exec, Real> shape_;

  // Lattice directions for the link fractions.
  static detail::Directions dirs();

  // Mark a rasterised body as a new wall id; with interpolated bounce-back,
  // record the link fractions of the fluid cells next to it.
  CellId add_body(const detail::Raster& r, const GeometryOptions& o);

  // Count and upload the cell ids and the link fractions after cells were marked.
  void ids_changed();

  void upload_ids();

  void upload_links();

  struct ScalarField {
    FView h, h_next;  // finite-volume scalar: no populations (extent 0 in the last index)
    CView c;  // value per cell, kept up to date for buoyant scalars
    // Finite-volume scalars (weno_scalar.hpp): c is the value, c_mid the
    // buoyancy of the window being run, extrapolated to its middle (fv_midpoint).
    bool fv = false;
    ScalarScheme scheme = ScalarScheme::Lattice;
    CView c_mid;
    CView c_prev;            // the values one window ago
    CView c_force;           // what a formula of the force reads in the window, or empty (fv_midpoint)
    bool have_prev = false;  // since the values were set
    double lo = -std::numeric_limits<double>::infinity(), hi = -lo;  // set_scalar_bounds
    bool bounded() const { return fv && fv_bounded(scheme, lo, hi); }
    double diffusivity = 0.0;
    double prandtl = 0.0;  // turbulent Prandtl number, 0: no eddy diffusivity (eddy_diffusivity.hpp)
    double expansion = 0.0, reference = 0.0;
    Real omega = 1;
    // Source term (set_scalar_source) and sponge target (set_sponge).
    double rate = 0.0, g[3] = {0.0, 0.0, 0.0};
    CView q;                  // per-cell source, or empty
    bool relax = false;       // relaxed by the sponge
    double target = 0.0;      // towards this value, or
    CView target_field;       // towards this profile
    Formula q_formula;        // set_scalar_source_formula: fills q before every step, or empty
    Formula reaction;         // set_reaction, or empty
    CView q_react;            // finite-volume scalar with a reaction: its rate in the window, with q
    CView q_wall;             // finite-volume scalar beside a wall with flux_by_area: that, with q or q_react (cells of fine)
    CView buoyancy[3];        // set_buoyancy_field, or empty
    double buoyancy_reference = 0.0;
    CView fine, fine_to;      // of a scalar on finer cells (solver_fine_scalar.hpp), or empty
  };

  // Scalar s has a source term or is relaxed by the sponge: its value is
  // C = sum_i h_i + Q/2 and is kept per cell in ScalarField::c (scalar.hpp).
  bool source_on(int s) const { return source_term(s) || force_reads(s); }
  bool source_term(int s) const;  // the same without a force that reads its value
  // A reaction of a lattice scalar, which its kernel solves; those of finite-volume scalars: fv_react().
  bool reacts(int s) const { return !scalars_[s].fv && !scalars_[s].reaction.op.empty(); }
  bool any_reaction() const {
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (reacts(s)) return true;
    return false;
  }
  bool in_reaction(int s) const { return detail::in_reaction(scalars_, s); }
  Reactions<Real> reactions() const { return pack_reactions<Real>(scalars_); }
  bool any_source() const {
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (source_on(s)) return true;
    return false;
  }
  // A force on the fluid: the body force, immersed bodies (IBM) or the drag of a porous zone.
  bool any_force() const {
    return force_[0] != 0.0 || force_[1] != 0.0 || force_[2] != 0.0 || !ibm_.empty() ||
           next_porous_ > kFirstPorousId;
  }
  // A stress on a free-slip face (Boundary::stress).
  bool any_stress() const;
  // The per-cell value of a scalar with a source term or of a finite-volume
  // scalar (for the outputs), else empty.
  CView stored_value(int s) const {
    return scalars_[s].fv || is_ice(s) || source_on(s) ? scalars_[s].c : CView();
  }

  // The source terms as passed to the kernels.
  ScalarSourcesT sources() const;

  // C = sum_i h_i per cell of a scalar without a source term, into its c.
  void refresh_value(int s) {
    if (scalars_[s].fv || is_ice(s)) return;  // c is the value
    compute_scalar<SS, Exec>(scalars_[s].h, flags_, table_, scalars_[s].c, s, CView());
  }

  // Runs change(), which alters values or reactions of the scalars, and keeps the stored
  // populations at sum_i h_i = C + Q/2 with the reaction part of Q. change() has filled the
  // populations of scalar `fresh` anew, without a reaction (kNoScalar: of none, kAllScalars).
  static constexpr int kNoScalar = -1, kAllScalars = -2;
  template <class Change>
  void with_reactions(int fresh, const Change& change);

  // Every scalar at its present values, in equilibrium with the velocity of f_ (a new
  // initial state of the flow).
  void refill_scalars() {
    with_reactions(kAllScalars, [&] { fill_scalars_again(); });
    Kokkos::fence();
  }
  void fill_scalars_again();

  // Keep the value of scalar s when its source changes (fields.hpp).
  void shift_source(int s, const ScalarSourcesT& before, const ScalarSourcesT& after);

  // A host array (nx, ny, nz), C order, as a per-cell view of the kernels.
  CView to_cells(const double* values, const char* label) const {
    HostScalar hv(const_cast<double*>(values), cfg_.nx, cfg_.ny, cfg_.nz);
    auto dv = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    return cells_from<Real, CView, Exec>(dv, cfg_.nx, cfg_.ny, cfg_.nz, label);
  }

  // Body force + buoyancy as passed to the kernels.
  ForcingT forcing() const;

  // A sponge with the same rate in every direction and no rotation of its own.
  static bool plain_sponge(const std::array<double, 3>& directions,
                           const std::array<double, 3>& rotation);

  // ---- force and sources from a formula (force_formula.hpp) ------------------------
  bool has_force_formula() const {
    return !force_formula_.empty() ||
           std::any_of(scalars_.begin(), scalars_.end(),
                       [](const ScalarField& sc) { return sc.buoyancy[0].data() != nullptr; });
  }
  // The formula of the force or a buoyancy field reads scalar s.
  bool force_reads(int s) const {
    return scalars_[s].buoyancy[0].data() != nullptr ||
           std::any_of(force_formula_.begin(), force_formula_.end(),
                       [s](const Formula& f) { return formula_names(f, s); });
  }
  // The force depends on what changes in every step: the velocity or a lattice scalar. The value of a
  // finite-volume scalar is that of its window.
  bool force_reads_flow() const {
    if (formula_has(force_formula_, Formula::VelocityX, Formula::VelocityZ)) return true;
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (!scalars_[s].fv && force_reads(s)) return true;
    return false;
  }
  // Within a window of the finite-volume scalars: the force of its first step still holds.
  bool force_stays() const {
    return flux_sum_ == FluxSum::Add && !force_reads_flow() &&
           !formula_has(force_formula_, Formula::Time, Formula::Time);
  }
  // set() changes the formula or the buoyancy fields. The state keeps the views of its own force.
  template <class Set>
  void change_force(const Set& set);
  // The force for the step that ends at `time`; last: the force of the step before.
  void update_force(const ForcingT& last, const RotView& rot, double time);
  template <class T, class Force>
  void fill_force(const Force& last, double time);
  // Source of the scalars with a formula at `time`.
  void fill_sources(double time);
  // A new state at time 0: fill(F) with the force F of that state. The velocity of a first fill gives
  // the force of the formula, the second one holds half of it.
  template <class Fill>
  void fill_state(const Fill& fill);

  // ---- viscosity per cell (viscosity.hpp) ----------------------------------------
  bool has_viscosity() const { return !viscosity_formula_.op.empty(); }
  void check_viscosity_support(const char* what) const;
  ViscosityFill<Real, CView, FlagView> viscosity_fill() const;
  void update_viscosity() const {
    Kokkos::parallel_for("lattiflow::viscosity",
                         Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
                         viscosity_fill());
  }

 public:  // CUDA lambdas need a public enclosing function
  // The shear rate of the velocity field, for the first step from a new state: f is then an
  // equilibrium and holds no stress.
  void shear_of_velocity() const;
  // The rate of the reaction of scalar s at the stored values.
  CView reaction_rate(int s) const;
  double reaction_speed() const override;
  // Sponge layer together with a rotation per plane (ForcingRot): the kernels relax u to the
  // velocity ut' at which the two forces cancel, s ut' + Omega x ut' = s ut, which is
  //   ut' = (s^2 ut + (Omega . ut) Omega - s Omega x ut) / (s^2 + |Omega|^2)
  // where the rate s > 0, and 0 elsewhere. Stored per cell in rot_ut_ (new views: the state
  // of the outputs keeps the old ones); left empty when the target ut is zero everywhere.
  void update_rotation_target();

  // Tracers: the wall number of every cell (tracer_wall_).
  void find_tracer_walls();

 private:

  // No force of the immersed bodies yet: a new initial state of the flow.
  void clear_ibm_field() {
    if (ib_field_[0].data() != nullptr)
      for (auto& f : ib_field_) Kokkos::deep_copy(f, Real(0));
  }

  // The force the outputs (velocity(), probes, post-processing) subtract half
  // of: the one that goes with the stored populations f*, i.e. the force of
  // the last step, or after set_uniform / set_fields / set_populations the
  // force set at that call; not the force set now (it may have changed since,
  // e.g. in a continuation). The per-cell values (scalars, IBM field) are the
  // current ones, which are those of the last step. The sponge and the given
  // force per cell are those of the last step too.
  void mark_state() {
    use_new_porous();
    state_forcing_ = forcing();
    state_rot_ = rot_;
    state_viscosity_ = viscosity();
    adj_.mark_state();
  }
  ForcingT output_forcing() const {
    ForcingT F = forcing();
    const ForcingT& h = state_forcing_;
    for (int k = 0; k < 3; ++k) F.f[k] = h.f[k];
    F.n = h.n;
    for (int s = 0; s < F.n; ++s) {
      F.c[s] = buoyant_value(s);
      for (int k = 0; k < 3; ++k) F.b[s][k] = h.b[s][k];
    }
    if (h.ibm) {  // also if the bodies have been removed since
      F.ibm = true;
      for (int k = 0; k < 3; ++k) F.ib[k] = h.ib[k];
    }
    F.sponge = h.sponge;
    F.sig = h.sig;
    for (int k = 0; k < 6; ++k) F.w[k] = h.w[k];
    for (int k = 0; k < 3; ++k) {
      F.ut[k] = h.ut[k];
      F.utf[k] = h.utf[k];
      F.ff[k] = h.ff[k];
    }
    return F;
  }
  // Calls fn with the force F, or with a rotation per plane (set_rotation_profile) with the
  // type whose kernels know it (ForcingRot).
  template <class Fn>
  static void with_rotation(const ForcingT& F, const RotView& rot, const Fn& fn) {
    if constexpr (S::dim == 3) {
      if (rot.data() != nullptr) return fn(ForcingRotT(F, rot));
    }
    fn(F);
  }
  template <class Fn>
  void with_output_forcing(const Fn& fn) const {  // the force of the outputs
    with_rotation(output_forcing(), state_rot_, fn);
  }
  // For the velocity that new values of a scalar go with. Before the first step without the buoyancy: a
  // scalar that has no value yet is 0, far from its reference value, and would give a false velocity.
  template <class Fn>
  void with_start_forcing(const Fn& fn) const {
    ForcingT F = output_forcing();
    if (flow_step_ == 0 && F.n > 0) {
      F.n = 0;
      for (int k = 0; k < 3; ++k) F.f[k] = Real(force_[k]);
    }
    with_rotation(F, state_rot_, fn);
  }

  // The time loop (docs/algorithms/time_step.md). One step:
  //   1. IBM force of the immersed bodies          ibm_forcing()
  //   2. stream, boundaries, moments, collision and scalars of every cell,
  //      in one fused pass                         stream_collide()
  //   3. swap the buffers: f* at t + 1 becomes the input of the next step
  //   4. move the immersed bodies                  ibm_move()
  // Sources: a body force per cell, a sponge layer, scalar source terms, a stress on a
  // boundary or a porous zone are set (their own kernels).
  template <bool General, bool Scalars, bool Sources, class Model>
  void run_steps(int steps, const Model& model) {
    const ForcingT F = forcing();
    for (int step = 0; step < steps; ++step) {
      if (step > 0 && has_force_formula()) update_force(F, rot_, double(flow_step_ + 1));
      fill_sources(double(flow_step_ + 1));
      if constexpr (kIsViscosity<Model>)
        if (!nu_fixed_) update_viscosity();
      if (!ibm_.empty()) ibm_forcing(F);
      if (pm_.active())  // moving porous shapes: their drag into the same force field
        pm_.forcing(f_, flags_, F, ib_field_, !ibm_.empty(), viscosity(), cfg_.nx, cfg_.ny, cfg_.nz);
      if (next_porous_ > kFirstPorousId) porous_jump(F);
      if constexpr (Scalars)
        for (int s = 0; area_flux_.cells.extent(0) > 0 && s < int(scalars_.size()); ++s)
          if (!scalars_[s].fv) add_area_flux(s, scalars_[s].h, CView());
      if constexpr (Scalars) {
        if (!any_fv()) {  // else advance_fv(): a window of the finite volumes
          if (!ice_.on) start_fluxes(1);  // else advance_ice()
          flat_ice_start();
        }
        flat_ice_heat();
      }
      if constexpr (Sources && S::dim == 3) {
        if (rot_.data() != nullptr)  // a rotation per plane: its own kernels
          stream_collide<General, Scalars, Sources>(ForcingRotT(F, rot_), model);
        else
          stream_collide<General, Scalars, Sources>(F, model);
      } else {
        stream_collide<General, Scalars, Sources>(F, model);
      }
      swap_buffers();
      ++flow_step_;
      if constexpr (kIsViscosity<Model>) shear_known_ = true;
      if (!ibm_.empty()) ibm_move();
      if (pm_.active()) {
        pm_.advect(f_, 1.0 / (3.0 * viscosity() + 0.5));
        pm_.move();
      }
      if (tracers_.any()) step_tracers();
      if constexpr (Scalars)
        if (!ice_.on) record_fluxes();  // advance_ice() does it at the end of its step
    }
  }

  // scalar_flux() of the lattice scalars, in the last window of a run. h_next: the populations that the step started from.
  void start_fluxes(int m) {
    if (flow_step_ + m == run_end_)
      fluxes_.start(m, run_end_, fluxes_.ran == flow_step_, [&](const FluxRecord::Entry& e) { return last_flux(e.id, e.s); });
  }
  void record_fluxes() {
    fluxes_.add(false, -1, [&](const FluxRecord::Entry& e) { return last_flux(e.id, e.s); });
    fluxes_.ran = flow_step_;
  }
  double last_flux(CellId id, int s) const {
    return lattice_wall_flux(id, s, scalars_[s].h_next) + area_flux_sum(id, s) + flat_ice_flux(id, s, false);
  }
  // After new values of a scalar: no step has used them.
  void forget_fluxes() {
    fluxes_.forget();
    for (auto& w : flat_ice_) w.steps = 0;
  }

  // Steps 1 - 5 of time_step.hpp on every cell: f_ (time t) -> f_next_ (t + 1).
  // Defined in solver_advance.hpp, compiled in units of their own.
  // Force: ForcingT, or ForcingRotT with a rotation per plane.
  template <bool General, bool Scalars, bool Sources, class Model, class Force>
  void stream_collide(const Force& F, const Model& model);
  // React: with the reactions of the scalars (ScalarSet)
  template <bool General, bool Scalars, bool Sources, bool React, class Model, class Force>
  void stream_collide_set(const Force& F, const Model& model);

  // ---- tracers (solver_particles.hpp) -------------------------------------------
  void check_tracers(bool grains) const;  // throws if a feature in use does not know them
  template <class Fn>
  void with_tracer_sampler(const Fn& fn);
  void start_tracers();  // before the first step of a run: the velocity at the tracers
  void step_tracers();   // after a step of the flow

  void swap_buffers() {
    std::swap(f_, f_next_);
    if (ice_.on) return;  // advance_ice() swaps those of the temperature
    for (auto& sc : scalars_) std::swap(sc.h, sc.h_next);
  }

  // run() without the fences and the bookkeeping of finish_run().
  void advance(int steps) {
    if (steps > 0 && tracers_.any()) start_tracers();
    if (steps > 0) find_area_flux();
    if (steps > 0 && !flat_ice_.empty()) check_flat_ice("run"), find_flat_ice();
    run_end_ = flow_step_ + steps;
    try {
      if (ice_.on)
        advance_ice(steps);
      else if (any_fv())
        advance_fv(steps);
      else
        advance_flow(steps);
    } catch (...) {  // a body at a wall, for example: the steps before it count
      time_step_ = flow_step_;
      throw;
    }
    fluxes_.on[0] = false;
  }

  bool first_order() const { return cfg_.forcing == ForceTerm::FirstOrder; }

  // The flow and the lattice scalars. The default BGK without LES runs the
  // plain collide() (BgkOnly). With an eddy diffusivity the kernels are those with source terms
  // for every case (EddyModel).
  void advance_flow(int steps) {
    if (sponge_sig_.data() != nullptr && !ibm_.empty())
      throw std::logic_error("lattiflow::run: sponge layers (set_sponge) cannot be combined with "
                             "immersed (IBM) bodies yet");
    if (pm_.active() && (sponge_sig_.data() != nullptr || shape_.active() || adj_.active() ||
                         sadj_.active()))
      throw std::logic_error("lattiflow::run: sponge layers (set_sponge) and the adjoint cannot be "
                             "combined with moving porous shapes yet; let the shape rest (no velocity, "
                             "no spring, no set_body_motion)");
    if (rot_.data() != nullptr && (!ibm_.empty() || next_porous_ > kFirstPorousId))
      throw std::logic_error("lattiflow::run: a rotation that differs from plane to plane "
                             "(set_rotation_profile, a Stokes drift) cannot be combined with "
                             "immersed (IBM) bodies or porous zones (add_porous)");
    if (sponge_sig_.data() != nullptr && next_porous_ > kFirstPorousId &&
        (sponge_w_[0] != 1.0 || sponge_w_[1] != 1.0 || sponge_w_[2] != 1.0 || sponge_w_[3] != 0.0 ||
         sponge_w_[4] != 0.0 || sponge_w_[5] != 0.0))
      throw std::logic_error("lattiflow::run: a rotation, or a drag that differs between the "
                             "components, does not support porous zones (add_porous)");
    if (has_viscosity()) check_viscosity_support("run");
    if (steps > 0 && nu_shear_.data() != nullptr && !shear_known_)
      shear_of_velocity();  // before the force of the state changes: its velocity holds half of it
    if (has_force_formula() && steps > 0 && !force_stays())  // the first step: with the force of the state
      update_force(output_forcing(), state_rot_, double(flow_step_ + 1));
    if (steps > 0) mark_state();  // the force of the last step, for the outputs
    if (has_viscosity()) {
      run_steps<true, true, true>(
          steps, ViscosityModel<Real, CView>{{cfg_.collision, Real(cfg_.trt_lambda), Real(0),
                                              Real(first_order() ? 0 : 1)}, nu_rate_, nu_shear_});
      return;
    }
    if (shape_.active()) {  // shape markers / links: the shape engine's step
      const auto fl = adjoint_flow(false, true);
      const auto td = shape_.prepare_run(adj_, fl);
      for (int step = 0; step < steps; ++step) {
        shape_.forward_step(adj_, fl, td, f_, f_next_);
        swap_buffers();
      }
      return;
    }
    if ((adj_.active() || sadj_.active()) && !scalars_.empty()) {  // the coupled step of the adjoint
      const auto fl = adjoint_flow(true);
      if (!fl.unsupported.empty())
        throw std::logic_error("lattiflow::run: the scalar adjoint does not support " + fl.unsupported);
      sadj_.sync(cfg_, scalar_flow());
      for (int step = 0; step < steps; ++step) {
        sadj_.forward_step(fl, scalar_flow(), adj_, f_, f_next_);
        swap_buffers();
      }
      return;
    }
    if (adj_.active()) {  // Brinkman field set: the adjoint's forward step
      const auto fl = adjoint_flow();
      if (!fl.unsupported.empty())
        throw std::logic_error("lattiflow::run: set_brinkman() does not support " + fl.unsupported);
      for (int step = 0; step < steps; ++step) {
        adj_.forward_step(fl, f_, f_next_);
        swap_buffers();
      }
      return;
    }
    if (cfg_.collision == Collision::BGK && cfg_.smagorinsky == 0.0 && !first_order())
      advance(steps, BgkOnly{});
    else if (cfg_.collision == Collision::HRR)
      advance(steps, HrrModel<Real>{Real(cfg_.hrr_sigma)});
    else {  // two-phase flow: tau differs from cell to cell, Lambda as given
      const CollisionModel<Real> model{cfg_.collision,
                                       Real(phase_on_ ? cfg_.trt_lambda
                                                      : bounded_lambda(cfg_.trt_lambda, cfg_.tau)),
                                       Real(cfg_.smagorinsky * cfg_.smagorinsky),
                                       Real(first_order() ? 0 : 1)};
      if (any_eddy(scalars_) && !phase_on_)
        run_steps<true, true, true>(steps, eddy_model<SS>(model, scalars_));
      else
        advance(steps, model);
    }
  }

  // The time steps with one collision model: the kernels for the terms in use.
  template <class Model>
  void advance(int steps, const Model& model) {
    if (phase_on_) {
      if constexpr (kIsHrr<Model>)
        throw std::logic_error("lattiflow::run: the HRR collision cannot be combined with a phase field");
      else if (tracers_.any())
        for (int step = 0; step < steps; ++step) {
          run_phase_steps(1, model);
          step_tracers();
        }
      else
        run_phase_steps(steps, model);
      return;
    }
    // The kernels step the lattice scalars. Of a finite-volume scalar they read only the buoyancy,
    // which is part of the force: alone it takes the kernels without scalars.
    bool scalars = false, source = false;
    for (int s = 0; s < int(scalars_.size()); ++s)
      if (!scalars_[s].fv && !is_ice(s)) scalars = true, source = source || source_on(s);
    const bool general = has_boundaries_ || scalars || any_force() || forcing().n > 0;
    const bool sources = force_field_[0].data() != nullptr || sponge_sig_.data() != nullptr ||
                         rot_.data() != nullptr || source || any_stress() || next_porous_ > kFirstPorousId;
    if (sources && scalars)
      run_steps<true, true, true>(steps, model);
    else if (sources)
      run_steps<true, false, true>(steps, model);
    else if (scalars)
      run_steps<true, true, false>(steps, model);
    else if (general)
      run_steps<true, false, false>(steps, model);
    else
      run_steps<false, false, false>(steps, model);
  }

  // ---- finite-volume scalars (weno_scalar.hpp) -----------------------------------
  // run() with them, in windows of m flow steps (docs/algorithms/weno_scalar.md):
  //   1. m from the flow at the start, with s the largest sum_axes |rho u_axis| in a cell:
  //      m s <= kFvCfl for Weno5, m fv_loss(s) <= 1 for the other schemes; at most 16 and
  //      the steps left (or the fixed m of set_fv_window, at most the steps left);
  //      a reaction: at most kFvReaction / (its speed);
  //   2. the flow feels their buoyancy at the middle of the window, extrapolated from the
  //      values now and one window ago (now alone after set_scalar);
  //   3. the m flow steps (lattice scalars included); after each one the mass that
  //      its links carried through the faces is added up (link_flux.hpp);
  //   4. one Runge-Kutta step over the window of every finite-volume scalar, or several
  //      shorter ones where the bounds of a limited scheme or an eddy diffusivity need them
  //      (fv_parts()).
  static constexpr int kFvMaxWindow = 16;

  bool any_fv() const {
    for (const ScalarField& sc : scalars_)
      if (sc.fv) return true;
    return false;
  }
  // The value the buoyancy force reads.
  CView buoyant_value(int s) const { return scalars_[s].fv ? scalars_[s].c_mid : scalars_[s].c; }

  void no_populations(int s, const char* what) const;
  // Scalar s, which must be a finite-volume one.
  const ScalarField& fv_field(int s, const char* what) const;
  ScalarField& fv_field(int s, const char* what) {
    return const_cast<ScalarField&>(std::as_const(*this).fv_field(s, what));
  }
  void no_fv_scalars(const char* what, const char* feature) const;
  // The explicit update needs D m 4 dim <= 1 (RK3 is stable to 2.51 on the
  // negative real axis, RK2 to 2), and m >= 1.
  static void fv_check_diffusivity(double d, const char* what);

  // What run() cannot do with finite-volume scalars (empty: all is supported).
  std::string fv_unsupported();

  void advance_fv(int steps);

  // ---- ice (solver_ice.hpp) --------------------------------------------------------
  struct IceState {
    bool on = false;
    Ice law;
    CellId id = kFluid;  // of the cells that are ice
    CView phi;           // share of water
    CView salt, give;    // salt water: the salt in the ice cells, and what they give in this step
    FlagView next;       // ids after the step
    bool moved = false;  // flags_ has changed since ids_host_ was written
  } ice_;
  bool is_ice(int s) const { return ice_.on && s == ice_.law.temperature; }
  void check_ice(const char* what) const;
  IceLaw<Real> ice_law() const;
  void advance_ice(int steps);
  bool is_ice_salt(int s) const { return ice_.on && s == ice_.law.salt; }

 public:  // the steps below: CUDA lambdas need a public enclosing function
  using FvRange = Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>;

  void fill_heat(bool salt = false);
  void ice_capacity();
  void ice_exchange();
  void ice_corners(bool after);
  template <class Force>
  long long ice_step(const Force& F);
  void ice_change();
  void values_in_ice(int s, const ScalarView& out) const;

  // Step 1: the density into fv_rho_; returns the window m: the one of set_fv_window
  // (fixed), else the one that the flow allows. margin: a shorter one, to be kept while the flow
  // changes, with the largest |rho u_axis| of each axis wherever it occurs. An eddy diffusivity is known
  // after the window only, where fv_update() takes more parts if it has to; with margin, and for a
  // scalar with bounds, one part has to do: D and twice the largest one of the window before.
  int fv_start(bool fixed, bool margin = false);

  // Step 2: c_mid = c + r (c - c_prev), the value the buoyancy reads in the window of m steps, at its
  // middle; c_force, what a formula reads: a step has the force of its end, so the mean of the window is
  // that at (m + 1) / 2 steps, and one step less if the force goes one step on (ForceFill): the change
  // between two windows then counts once more, in one step.
  void fv_midpoint(int s, int m);
  void fv_ahead(int s, const CView& out, double r);
  // The mean rates of the reactions in the window of m steps (window_rates()), each with the source per cell
  // of its scalar: what fv_update() adds.
  void fv_react(int m);
  // New values c: what the force reads until the next window.
  void fv_reset_midpoint(const ScalarField& sc) {
    Kokkos::deep_copy(sc.c_mid, sc.c);
    if (sc.c_force.data()) Kokkos::deep_copy(sc.c_force, sc.c);
  }

  // The cells beside a boundary cell, in a porous zone or beside one, as a list, and the cell ids with these cells marked as
  // boundary cells. Only they need the rules for boundaries, in the time step and in
  // link_flux(), where these cost a GPU 14 times the short form.
  void find_near();
  // What the surfaces of the porous zones add to the populations of the next step (cell_values.hpp).
  void porous_jump(const ForcingT& F);
  // Two fluids: phi in the walls beside each fluid cell, from their contact angles (cell_values.hpp).
  void wall_phase();
  void move_phase();  // PhaseMove, with the buffers of phi swapped

  // Step 3: add the mass that the links carried in the last flow step (f_next_ holds
  // the populations that were streamed) to fv_js_.
  void fv_add_links(bool first) {
    if (flux_sum_ != FluxSum::Off) fv_add_links<false>(first);  // the cells away from boundaries
    if (has_boundaries_) fv_add_links<true>(first);            // the cells beside them
    flux_sum_ = FluxSum::Off;
  }
  template <bool Near>
  void fv_add_links(bool first);

  // After the window: density fv_rho1_ = rho_0 - div J - E, and E, the mass that
  // left through boundaries (0 away from them, round-off beside walls at rest).
  void fv_exchange();

  // The largest part of its mass that a cell gave away in the window (fv_parts()).
  double fv_outflow() const;

  // The largest eddy viscosity of a cell, added up over the window.
  double fv_largest_eddy() const;

  // The cells whose step needs the rules for boundaries (weno_inner.hpp).
  void find_rule_cells();

  // Step 4: finite-volume scalar s over the window of m flow steps; out: fv_outflow().
  void fv_update(int s, int m, double out);
  template <class Faces, class Eddy>
  void fv_update(const Faces& faces, const Eddy& eddy, int s, int m, int n);

  // A finite-volume scalar on cells r times finer (solver_fine_scalar.hpp).
  using WeightView = Kokkos::View<Real***, Kokkos::LayoutRight, DeviceT>;
  struct FineState {
    int r = 1;
    double cfl = 0.0;             // largest of a fine cell over the window
    CView c2;                     // work buffer
    FView js;                     // mass through the lower fine faces in the window, times r^2
    WeightView along, inverse;
    FlagView marks;               // cells near walls, and their list (weno_inner.hpp)
    Kokkos::View<index_t*, DeviceT> list;
    bool rules_known = false;
  } fine_;
  void fine_setup(ScalarField& sc, int r);
  std::size_t fine_bytes(int r, bool first) const {  // of one more scalar
    return std::size_t(cells_) * (S::dim == 3 ? r * r * r : r * r) * (first ? 3 + S::dim : 2) * sizeof(Real);
  }
  void set_fine_scalar(const std::vector<double>& values, ScalarField& sc);
  void fine_fill(const CView& fine, const CView& c);
  void fine_mean(const CView& fine, const CView& c);
  template <int R>
  double fine_split();
  CoarseOf<CView> fine_source(int s, int m);
  void fine_update(int s, int m);
  std::vector<double> finer_scalar(int s) const override;
  int scalar_finer(int s) const override { return field(s, "scalar_finer").fine.data() ? fine_.r : 1; }

  // sum rho C over the fluid cells: what the update of a finite-volume scalar keeps.
  double fv_total(const CView& c) const;
  double total_heat() const;
  double total_salt() const;

  // ---- what the walls give to the scalars (cell/wall_flux.hpp) ---------------------
  // Sum of through(x, y, z, i) over the faces between a fluid cell and the wall `id` at x - c_i (i of SS);
  // with_ice: and those of ice, which conducts heat.
  template <class Through>
  double sum_wall_faces(CellId id, const Through& through, bool with_ice = false) const;
  // Of a lattice scalar in the step that starts from the populations h, and of a finite-volume one with the
  // values c in dt steps (eddy: share of fv_nut_ in the diffusivity), both without flux_by_area.
  double lattice_wall_flux(CellId id, int s, const FView& h) const;
  double fv_wall_flux(CellId id, int s, const CView& c, double dt, double eddy) const;
  // What the bounds of a scalar held back of it, after FvBounds.
  double fv_wall_held(CellId id) const;
  double fv_eddy_share(int s) const {
    return scalars_[s].prandtl > 0.0 && scalars_[s].have_prev ? 1.0 / (fv_m_prev_ * scalars_[s].prandtl) : 0.0;
  }
  // The walls with flux_by_area: their cells and what these get, added to h or to the source q; its sum.
  void find_area_flux();
  void add_area_flux(int s, const FView& h, const CView& q) const;
  double area_flux_sum(CellId id, int s) const;

  // ---- flat ice (solver_flat_ice.hpp) ----------------------------------------------
  void check_flat_ice(const char* call) const;  // throws if a wall or a scalar of it does not fit
  void find_flat_ice();                         // its links, after a change of the cell ids
  bool flat_ice_gives(int s) const {  // salt
    for (const auto& w : flat_ice_)
      if (w.ice.salt == s) return true;
    return false;
  }
  auto flat_ice_cell(const FlatIce<DeviceT>& w) const;
  void flat_ice_start();                             // a window of m steps: S_b
  void flat_ice_heat();                              // before every step: the heat, into the temperature
  void flat_ice_salt(int s, const CView& q, int m) const;  // after them: into the source of the salt, per step
  // What it gives to scalar s: in the last step (salt: the last window), or now: in the next one.
  double flat_ice_flux(CellId id, int s, bool now) const;

 private:
  Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>> fv_cells() const {
    return {{0, 0, 0}, {cfg_.nx, cfg_.ny, cfg_.nz}};
  }
  Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>> fine_cells() const {
    return {{0, 0, 0}, {fine_.r * cfg_.nx, fine_.r * cfg_.ny, (S::dim == 3 ? fine_.r : 1) * cfg_.nz}};
  }
  // Work buffers of the finite-volume scalars (allocated by the first one).
  CView fv_c1_, fv_c2_;
  DensityView fv_rho_, fv_rho1_;  // density at the start and at the end of the window
  CView fv_ex_;                  // mass that left through the boundaries of a cell in it
  FView fv_js_;                  // mass through the lower faces (x, y, z, axis) in it
  CView fv_nut_;                 // eddy viscosity added up over it (allocated with an eddy diffusivity)
  double fv_eddy_ = 0.0;         // its largest mean over the last window
  FView fv_anti_;                // scalars with bounds: A of scalar_bounds.hpp (x, y, z, axis or dim)
  // What the next flow step is to do with fv_js_: nothing, or start or go on with the sum of a window,
  // where the kernel can (FlowAndFlux, on a GPU); it then sets Off. Else fv_add_links() does it.
  enum class FluxSum { Off, Start, Add } flux_sum_ = FluxSum::Off;
  double sponge_max_ = 0.0;    // largest rate of the sponge layers
  int fv_m_prev_ = 1;          // steps of the last window
  int fv_fixed_ = 0;           // set_fv_window: steps of every window, 0: from the flow
  int fv_parts_ = 1;           // most parts of a window in the last run()

  // ---- two-phase flow ----------------------------------------------------------
  std::size_t phase_bytes() const {
    return std::size_t(cells_) * sizeof(Real) * (5 + (phase_volumes() ? 1 + S::dim : 2 * S::Q));
  }

  // The phase is moved by finite volumes (phase_volumes.hpp), not by populations h.
  bool phase_volumes() const { return phase_.scheme == ScalarScheme::Weno5; }

  void phase_check(const char* what) const {
    if (!phase_on_)
      throw std::logic_error(std::string("lattiflow::") + what + ": call add_phase_field() first");
  }

  PhaseParams<Real> phase_params() const;

  // What the two-phase step does not support (checked before every run).
  void phase_check_support() const;

  // Results that need one density and one viscosity.
  void no_phase(const std::string& what) const {
    if (phase_on_)
      throw std::logic_error("lattiflow::" + what + ": not available with a phase field");
  }

  void no_diffusivity_field(int s, const std::string& what) const {
    if (sadj_.has_field(s))
      throw std::logic_error("lattiflow::" + what + ": not available with a diffusivity per cell "
                             "(set_diffusivity_field)");
  }

  void phase_outputs(const ScalarView& phi, const ScalarView& rho, const ScalarView& p,
                     const VectorView& u) const;

  // The two-phase time loop (docs/algorithms/phase_step.md). One step:
  //   1. phi = sum_i h_i after streaming                PhaseSum
  //      or, by finite volumes, one step of phi         move_phase()
  //      and in the walls with a contact angle          wall_phase()
  //   2. stream g and h, interface forces, collisions   PhaseStreamCollide
  //   3. swap the buffers of g and h
  // Defined in solver_advance.hpp, compiled in units of their own.
  template <class Model>
  void run_phase_steps(int steps, const Model& model);

  void finish_run(int steps, double seconds) {
    last_seconds_ = seconds;
    last_mlups_ = (steps > 0 && last_seconds_ > 0)
                      ? double(fluid_cells_) * steps / last_seconds_ / 1.0e6
                      : 0.0;
    time_step_ += steps;
    flow_step_ = time_step_;
  }

  // ---- zero-copy views and probes ---------------------------------------------
  template <class View>
  DeviceArray view_of(const View& v, int bits) const;

  // Probe cells (x, y, z) on the device; probe series (sample, cell, value).
  using CellsView = Kokkos::View<int* [3], Kokkos::LayoutRight, DeviceT>;
  using ProbeView = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;

  int probe_values() const { return 1 + S::dim + int(scalars_.size()); }

  CellsView cells_on_device(const std::vector<std::array<int, 3>>& cells, const char* what) const;

  void record_probes(const CellsView& cells, const ProbeView& out, int sample) const;

  static std::vector<double> to_host(const ProbeView& out);

  // With a Brinkman field (set_brinkman) velocity() divides u by 1 - alpha/2
  // (adj_.fix_velocity); the probes v (samples x cells x values) get the same.
  std::vector<double> brinkman_probes(const std::vector<std::array<int, 3>>& cells,
                                      std::vector<double> v) const;

  // ---- immersed boundary method -------------------------------------------
  using MView = Kokkos::View<double* [3], Kokkos::LayoutRight, DeviceT>;
  using WView = Kokkos::View<double*, DeviceT>;
  using IView = Kokkos::View<int*, DeviceT>;
  using BView = Kokkos::View<BodyState*, DeviceT>;

  struct IbmBody {
    CellId id;
    BodyState s;
    double volume;        // enclosed volume (cells)
    double radius;        // largest distance of a marker from the centre
    double v_last[3];     // velocity in the previous step
    double inertia[3];    // of the enclosed fluid in the last step: volume * change of velocity
    double c0[3];         // centre when the body was added
    bool spring;          // spring-mounted: free axes follow dyn
    SpringBody dyn;
    MView inside;  // spring-mounted: a point in each cell inside, from the centre
    std::vector<BodyRecord> history;  // spring-mounted bodies: one record per step
  };

  static bool moving(const GeometryOptions& o) {
    for (int a = 0; a < 3; ++a)
      if (o.velocity[a] != 0.0 || o.angular_velocity[a] != 0.0) return true;
    return o.moved_by_flow();
  }

  static bool uses_ibm(const GeometryOptions& o);

  static void set_motion(BodyState& s, std::array<double, 3> v, std::array<double, 3> w);

  IbmBody& ibm_body(CellId id, const char* what) {
    return const_cast<IbmBody&>(std::as_const(*this).ibm_body(id, what));
  }
  const IbmBody& ibm_body(CellId id, const char* what) const;

  CellId add_ibm_body(const MarkerSet& ms, const std::vector<std::array<double, 3>>& cells,
                      const ShapeMass& shape, const GeometryOptions& o);

  // Spring mount (spring.hpp).
  void set_spring(IbmBody& b, const SpringMount& sp);
  // The free axes move with the velocity of the spring mount.
  static void own_velocity(IbmBody& b) {
    for (int a = 0; a < 3; ++a) {
      if (b.dyn.free[a]) b.s.V[a] = b.dyn.v[a];
      if (b.dyn.free[3 + a]) b.s.W[a] = b.dyn.w[a];
    }
  }

  void upload_markers(const std::vector<std::array<double, 3>>& pos, const std::vector<double>& w,
                      const std::vector<int>& body);

  // IBM force field for this step (F carries the field views).
  void ibm_forcing(const ForcingT& F);

  // Move markers and centres over the step just taken; keep the positions
  // the forces were computed at for boundary_force().
  void ibm_move();

  // Spring-mounted bodies, after the IBM force at their old velocity: their new
  // velocity and the IBM force at it (spring_coupling.hpp). Puts the displacement
  // (and angle) of the step in V (and W) for IbmMove (ibm_move() then restores the velocity).
  void spring_step();

  std::array<double, 6> ibm_force(int b, std::array<double, 3> centre) const;

  // The drag that the medium of porous zone `id` took from the fluid in the last step, and
  // its moment about `centre` (porous_force.hpp).
  std::array<double, 6> porous_force(CellId id, std::array<double, 3> centre) const;
  std::array<double, 7> link_sums(CellId id, std::array<double, 3> centre, const char* call) const;

  // ---- checkpoint: a pair of population buffers --------------------------------
  // C-order index of the boundary cells: the cells a time step does not rewrite.
  std::vector<index_t> boundary_cells() const;

  // `in` (read by the next step) in full; of `out` only the boundary cells
  // `bc`: the step writes every other cell of `out` before anything reads it.
  // Boundary cells keep their values, e.g. the ghost populations of an Outflow.
  void save_buffers(CheckpointWriter& w, const FView& in, const FView& out,
                    const std::vector<index_t>& bc) const;

  void load_buffers(CheckpointReader& r, const FView& in, const FView& out,
                    const std::vector<index_t>& bc, const std::string& what);

  // A finite-volume scalar (its value, the last one and that of the buoyancy), and the
  // work arrays that all of them share.
  std::size_t fv_scalar_bytes() const { return std::size_t(cells_) * 3 * sizeof(Real); }
  std::size_t fv_work_bytes() const {  // fv_marks_: on a GPU only (fv_short_form())
    return std::size_t(cells_) * ((3 + S::dim) * sizeof(Real) + 2 * sizeof(double) +
                                  (kOnCpu<Exec> ? 0 : sizeof(CellId)));
  }
  std::size_t fv_anti_bytes() const { return std::size_t(cells_) * (S::dim + 1) * sizeof(Real); }
  std::size_t scalar_bytes() const { return std::size_t(cells_) * (2 * SS::Q + 1) * sizeof(Real); }

  ScalarField& field(int s, const char* what) {
    return const_cast<ScalarField&>(std::as_const(*this).field(s, what));
  }
  const ScalarField& field(int s, const char* what) const;

  Config cfg_;
  Real omega_ = 1;
  // Viscosity per cell (set_viscosity, viscosity.hpp): the formula, its limits, the relaxation rate of
  // each cell and the shear rate of the last step (empty: the formula does not read it).
  Formula viscosity_formula_;
  double nu_lowest_ = 0.0, nu_highest_ = 0.0;
  bool nu_fixed_ = false;  // it reads the position alone
  CView nu_rate_, nu_shear_;
  mutable bool shear_known_ = false;  // false: a new state of the flow, take shear_of_velocity()
  index_t cells_ = 0;
  long long fluid_cells_ = 0;
  FView f_, f_next_;
  FlagView flags_;
  FlagView inner_ids_;  // find_near(): flags_, the cells beside a boundary marked as boundary cells
  using IndexList = Kokkos::View<index_t*, DeviceT>;
  IndexList near_cells_;     // the list of these cells
  bool near_known_ = false;  // false after a change of the cell ids
  CellValues<Real, DeviceT> jump_;  // porous_jump(); the list of its cells:
  bool jump_known_ = false;         // false after a change of the cell ids
  Kokkos::View<PorousSide<Real>*, DeviceT> porous_sides_;  // of these cells
  FlagView fv_marks_;        // find_rule_cells(): 1 in the boundary cells and those of the list
  IndexList fv_rule_list_;   // the fluid cells where a scalar needs the rules for boundaries
  bool fv_rules_known_ = false;
  TableView table_;
  typename TableView::host_mirror_type table_host_;
  int next_id_ = 1;
  int next_porous_ = kFirstPorousId;
  // Geometry on the host (C order) and interpolated bounce-back link
  // fractions of the bodies added with add_geometry().
  std::vector<CellId> ids_host_;
  std::map<std::int64_t, int> link_rows_;          // cell -> row
  std::vector<std::array<float, S::Q>> link_qs_;  // row -> q per direction (-1: none)
  LinkIdx link_row_;
  std::array<BoundaryType, kMaxBoundaryIds> types_{};  // as given to add / update_boundary()
  std::set<CellId> interpolated_;  // bodies whose walls are interpolated
  FluxRecord fluxes_;              // scalar_flux()
  long long run_end_ = 0;          // the time step after the run that goes on
  AreaFlux<Real, DeviceT> area_flux_;
  std::vector<FlatIce<DeviceT>> flat_ice_;
  bool flat_ice_known_ = false;    // their links
  CellId vessel_ = kFluid;         // the wall of the shape with the fluid inside
  bool openings_ = false;          // mark_opening() was called
  FView bc_u_;  // (x, y, z, a): inlet profile velocities (set_boundary_profile), or empty
  LinkQ link_q_;
  // Immersed-boundary bodies, their markers and the IBM force field.
  using PorousMotionT = PorousMotion<S, Exec, Real, FView, FlagView, CView, ForcingT>;
  PorousMotionT pm_;  // moving porous shapes (porous_motion.hpp); their drag goes into ib_field_
  std::vector<IbmBody> ibm_;
  MView ib_pos_, ib_pos_used_, ib_force_, ib_dforce_;
  WView ib_w_;
  IView ib_body_;
  BView ib_state_;
  typename BView::host_mirror_type ib_state_host_;
  CView ib_field_[3];
  CView ib_unit_[3];     // spring-mounted bodies: IBM force field and marker
  Kokkos::Array<MView, 4> ib_unit_force_;  // forces for the velocity 1 (spring_coupling.hpp)
  FView ib_mom_;  // (x, y, z, 4 or 7): rho and velocity without the IBM force (IbmMoments)
  bool has_springs_ = false;
  bool has_boundaries_ = false;
  double force_[3] = {0.0, 0.0, 0.0};
  CView force_field_[3];  // force per cell of the kernels, or empty: force_base_ and the formula
  CView force_base_[3];   // set_body_force_field, or empty
  std::vector<Formula> force_formula_;  // set_body_force_formula: one per component, or empty
  CView force_prev_[3], force_prev2_[3];  // its values one and two steps ago, when it reads the flow
  bool force_prev_known_ = false;
  long long flow_step_ = 0;  // time_step_, counted up within a run
  double gravity_[3] = {0.0, 0.0, 0.0};
  ForcingT state_forcing_;  // the force that goes with f_ (output_forcing)
  // Values of porous zones that update_porous() has set since the last step. The outputs go on with
  // those of the last step (output_forcing()); mark_state() puts the new ones into the table.
  std::map<CellId, BcEntry<Real>> porous_next_;
  void use_new_porous() {
    if (porous_next_.empty()) return;
    for (const auto& [id, e] : porous_next_) table_host_(id) = e;
    porous_next_.clear();
    Kokkos::deep_copy(table_, table_host_);
  }
  double state_viscosity_ = 0.0;  // and the viscosity, for the drag of porous cells
  // Sponge layer (set_sponge): rate per cell (empty: none) and the target
  // velocity, uniform or per cell (sponge_uf_, if allocated).
  CView sponge_sig_;
  double sponge_u_[3] = {0.0, 0.0, 0.0};
  double sponge_w_[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 0.0};  // drag_matrix (forcing.hpp)
  CView sponge_uf_[3];
  // set_rotation_profile (or empty), the one that goes with f_ (output_forcing), and the
  // sponge target of the two together (update_rotation_target).
  RotView rot_, state_rot_;
  CView rot_ut_[3];
  std::vector<ScalarField> scalars_;
  // Two-phase flow: f_ / f_next_ hold the hydrodynamic g, ph_h_ the phase field.
  bool phase_on_ = false;
  PhaseField phase_;
  FView ph_h_, ph_h_next_;
  CView ph_phi_, ph_p_, ph_u_[3];  // phi, p and u of the last step
  CView ph_phi_next_, ph_s_[3];    // phase_volumes(), without ph_h_: PhaseCellOut::sharp of the last step
  CellValues<Real, DeviceT> ph_wall_;  // wall_phase(); the list of its cells:
  bool ph_wall_known_ = false;         // false after a change of the cell ids
  // Tracers (particles.hpp): what each cell is for them (empty: no boundaries), the velocity of all cells.
  Tracers<S::dim, Exec> tracers_;
  ScalarView tracer_wall_;
  bool tracer_walls_known_ = false;  // false after a change of the cell ids or the boundaries
  VectorView tracer_u_;
  // Output buffers of device_density() / device_velocity() / device_scalar().
  ScalarView out_rho_;
  VectorView out_u_;
  ScalarView out_c_[kMaxScalars];
  long long time_step_ = 0;
  double last_seconds_ = 0.0;
  double last_mlups_ = 0.0;
};

}  // namespace lattiflow::detail

// The function bodies of the class, one file per topic
#include "lattiflow/detail/uniform/solver_adjoint.hpp"
#include "lattiflow/detail/uniform/solver_bodies.hpp"
#include "lattiflow/detail/uniform/solver_forcing.hpp"
#include "lattiflow/detail/uniform/solver_particles.hpp"
#include "lattiflow/detail/uniform/solver_fine_scalar.hpp"
#include "lattiflow/detail/uniform/solver_flat_ice.hpp"
#include "lattiflow/detail/uniform/solver_fv_scalars.hpp"
#include "lattiflow/detail/uniform/solver_ice.hpp"
#include "lattiflow/detail/uniform/solver_phase.hpp"
#include "lattiflow/detail/uniform/solver_results.hpp"
#include "lattiflow/detail/uniform/solver_scalars.hpp"
#include "lattiflow/detail/uniform/solver_setup.hpp"
#include "lattiflow/detail/uniform/solver_state.hpp"
#include "lattiflow/detail/uniform/solver_wall_flux.hpp"
