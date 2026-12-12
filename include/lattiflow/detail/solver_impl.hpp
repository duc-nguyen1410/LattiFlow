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
//   time_step.hpp ......... the steps of one cell in order + the kernel
//   scalar.hpp ............ advection-diffusion of scalars
//   fields.hpp ............ initial states and outputs
//   momentum_exchange.hpp . force and torque on walls
//   phase_field.hpp ....... two-phase flow: per-cell phase-field physics
//   phase_step.hpp ........ two-phase flow: kernels of the regular solver
//   ibm.hpp ............... immersed boundary method (moving bodies): kernels
//   ibm_markers.hpp ....... IBM markers and body motion (host)
//   spring.hpp ............ dynamics of spring-mounted bodies (host)
// This file: the Solver class that owns the memory and runs the time loop
// (KokkosSolver::run_steps).
//
// Populations are the textbook f_i (rho = sum_i f_i), stored in Real
// (double or float). Formulas and references: docs/methods.md.
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "lattiflow/detail/boundary.hpp"
#include "lattiflow/detail/boundary_table.hpp"
#include "lattiflow/detail/collision.hpp"
#include "lattiflow/detail/equilibrium.hpp"
#include "lattiflow/detail/fields.hpp"
#include "lattiflow/detail/forcing.hpp"
#include "lattiflow/detail/grid.hpp"
#include "lattiflow/detail/moments.hpp"
#include "lattiflow/detail/momentum_exchange.hpp"
#include "lattiflow/detail/phase_step.hpp"
#include "lattiflow/detail/scalar.hpp"
#include "lattiflow/detail/stencils.hpp"
#include "lattiflow/detail/streaming.hpp"
#include "lattiflow/detail/time_step.hpp"
#include "lattiflow/lattiflow.hpp"

#include "lattiflow/detail/ibm.hpp"
#include "lattiflow/detail/spring.hpp"

namespace lattiflow::detail {

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

template <class S, class Exec, class Real>
class KokkosSolver final : public Solver {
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
  using FlagView = Kokkos::View<CellId***, Layout, DeviceT>;
  using TableView = Kokkos::View<BcEntry<Real>*, DeviceT>;
  using ForcingT = Forcing<Real, CView>;
  using ScalarSetT = ScalarSet<SS, Real, FView, CView>;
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
    return std::size_t(2) * std::size_t(cells_) * S::Q * sizeof(Real) + std::size_t(cells_) +
           scalars_.size() * scalar_bytes() + (phase_on_ ? phase_bytes() : 0);
  }

  // ---- initial state -----------------------------------------------------
  void set_uniform(double rho, double ux, double uy, double uz) override {
    if (phase_on_) throw std::logic_error("lattiflow::set_uniform: with a phase field use set_phase()");
    if (S::dim == 2) uz = 0.0;
    fill_uniform<S, Exec>(f_, f_next_, rho, ux, uy, uz);
    Kokkos::fence();
    time_step_ = 0;
  }

  void set_fields(const std::vector<double>& rho, const std::vector<double>& u) override {
    if (phase_on_) throw std::logic_error("lattiflow::set_fields: with a phase field use set_phase()");
    const std::size_t n = std::size_t(cells_);
    if (rho.size() != n)
      throw std::invalid_argument("lattiflow::set_fields: rho has " + std::to_string(rho.size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(n));
    if (u.size() != n * S::dim)
      throw std::invalid_argument("lattiflow::set_fields: u has " + std::to_string(u.size()) +
                                  " values, expected dim*nx*ny*nz = " +
                                  std::to_string(n * S::dim));
    // const_cast is safe: the host views are only read from.
    HostScalar h_rho(const_cast<double*>(rho.data()), cfg_.nx, cfg_.ny, cfg_.nz);
    HostVector h_u(const_cast<double*>(u.data()), S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
    auto d_rho = Kokkos::create_mirror_view_and_copy(Mem(), h_rho);
    auto d_u = Kokkos::create_mirror_view_and_copy(Mem(), h_u);
    fill_from_fields<S, Exec>(f_, f_next_, d_rho, d_u);
    Kokkos::fence();
    time_step_ = 0;
  }

  // ---- geometry, boundaries and forcing -----------------------------------
  CellId add_boundary(const Boundary& b) override {
    if (next_id_ >= kFirstPorousId)
      throw std::runtime_error("lattiflow: at most " + std::to_string(kFirstPorousId - 1) +
                               " boundary ids can be registered");
    const CellId id = static_cast<CellId>(next_id_++);
    update_boundary(id, b);
    return id;
  }

  void update_boundary(CellId id, const Boundary& b) override {
    if (id == kFluid || id >= next_id_)
      throw std::invalid_argument("lattiflow::update_boundary: id " + std::to_string(int(id)) +
                                  " was not returned by add_boundary()");
    table_host_(id) = make_bc_entry<Real>(b, S::dim);
    Kokkos::deep_copy(table_, table_host_);
  }

  CellId add_porous(const PorousZone& z) override {
    if (next_porous_ >= kMaxBoundaryIds)
      throw std::runtime_error("lattiflow: at most " + std::to_string(256 - kFirstPorousId) +
                               " porous zones can be registered");
    const CellId id = static_cast<CellId>(next_porous_++);
    update_porous(id, z);
    return id;
  }

  void update_porous(CellId id, const PorousZone& z) override {
    if (id < kFirstPorousId || id >= next_porous_)
      throw std::invalid_argument("lattiflow::update_porous: id " + std::to_string(int(id)) +
                                  " was not returned by add_porous()");
    table_host_(id) = make_porous_entry<Real>(z);
    Kokkos::deep_copy(table_, table_host_);
  }

  // ---- bodies -----------------------------------------------------------------
  CellId add_geometry(const Mesh& mesh, const GeometryOptions& o) override {
    if (S::dim != 3)
      throw std::invalid_argument("lattiflow::add_geometry: a Mesh needs a 3D lattice (use a "
                                  "Polygon in 2D)");
    auto r = detail::rasterize(mesh, o.placement, {cfg_.nx, cfg_.ny, cfg_.nz}, dirs());
    if (uses_ibm(o)) return add_ibm_body(make_markers(mesh, o.placement, kIbmSpacing, kIbmRetraction), r, o);
    return add_body(r, o);
  }

  CellId add_geometry(const Polygon& polygon, const GeometryOptions& o) override {
    if (S::dim != 2)
      throw std::invalid_argument("lattiflow::add_geometry: a Polygon needs a 2D lattice (use a "
                                  "Mesh in 3D)");
    auto r = detail::rasterize(polygon, o.placement, {cfg_.nx, cfg_.ny, cfg_.nz}, dirs());
    if (uses_ibm(o)) return add_ibm_body(make_markers(polygon, o.placement, kIbmSpacing, kIbmRetraction), r, o);
    return add_body(r, o);
  }

  void set_body_motion(CellId id, std::array<double, 3> velocity,
                       std::array<double, 3> angular_velocity) override {
    IbmBody& b = ibm_body(id, "set_body_motion");
    set_motion(b.s, velocity, angular_velocity);
    if (b.spring)  // the free axes keep their own velocity
      for (int a = 0; a < 3; ++a)
        if (b.dyn.free[a]) b.s.V[a] = b.dyn.v[a];
  }

  std::array<double, 3> body_position(CellId id) const override {
    const IbmBody& b = ibm_body(id, "body_position");
    return {b.s.c[0], b.s.c[1], b.s.c[2]};
  }

  std::array<double, 3> body_displacement(CellId id) const override {
    const IbmBody& b = ibm_body(id, "body_displacement");
    return {b.s.c[0] - b.c0[0], b.s.c[1] - b.c0[1], b.s.c[2] - b.c0[2]};
  }

  std::array<double, 3> body_velocity(CellId id) const override {
    const IbmBody& b = ibm_body(id, "body_velocity");
    return {b.s.V[0], b.s.V[1], b.s.V[2]};
  }

  std::vector<BodyRecord> body_history(CellId id, bool clear) override {
    IbmBody& b = ibm_body(id, "body_history");
    if (!b.spring)
      throw std::invalid_argument("lattiflow::body_history: id " + std::to_string(int(id)) +
                                  " is not a spring-mounted body");
    std::vector<BodyRecord> h = b.history;
    if (clear) b.history.clear();
    return h;
  }

  std::array<double, 6> boundary_force(CellId id, std::array<double, 3> centre) const override {
    for (std::size_t b = 0; b < ibm_.size(); ++b)
      if (ibm_[b].id == id) return ibm_force(int(b), centre);
    if (!is_boundary(id) || id >= next_id_)
      throw std::invalid_argument("lattiflow::boundary_force: id " + std::to_string(int(id)) +
                                  " is not a registered boundary");
    using Fn = MomentumExchange<S, Real, FView, FlagView, TableView, LinkIdx, LinkQ>;
    Fn fn{6, f_, flags_, table_, link_row_, link_q_, id, cfg_.nx, cfg_.ny, cfg_.nz,
          {centre[0], centre[1], centre[2]}};
    std::array<double, 6> out{};
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> res(out.data(),
                                                                                          6);
    Kokkos::parallel_reduce("lattiflow::momentum_exchange",
                            Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_), fn,
                            res);
    Kokkos::fence();
    return out;
  }

  void set_geometry(const std::vector<CellId>& ids) override {
    if (ids.size() != std::size_t(cells_))
      throw std::invalid_argument("lattiflow::set_geometry: got " + std::to_string(ids.size()) +
                                  " ids, expected nx*ny*nz = " + std::to_string(cells_));
    long long fluid = 0, special = 0;
    for (CellId id : ids) {
      if (id != kFluid) ++special;
      if (!is_boundary(id)) ++fluid;  // porous cells hold fluid too
      if ((is_boundary(id) && id >= next_id_) || (id >= kFirstPorousId && id >= next_porous_))
        throw std::invalid_argument("lattiflow::set_geometry: id " + std::to_string(int(id)) +
                                    " was not registered with add_boundary() / add_porous()");
    }
    ids_host_ = ids;
    link_rows_.clear();  // bodies added with add_geometry() are replaced too
    link_qs_.clear();
    link_row_ = LinkIdx();
    link_q_ = LinkQ();
    ibm_.clear();
    has_springs_ = false;
    upload_markers({}, {}, {});
    upload_ids();
    Kokkos::fence();
    fluid_cells_ = fluid;
    has_boundaries_ = special > 0;  // boundaries or porous zones: general kernel
  }

  std::vector<CellId> geometry() const override {
    std::vector<CellId> out(static_cast<std::size_t>(cells_));
    Kokkos::View<CellId***, Kokkos::LayoutRight, DeviceT> d("lattiflow::ids_c", cfg_.nx, cfg_.ny,
                                                             cfg_.nz);
    copy_cells<Exec>(d, flags_);
    Kokkos::fence();
    Kokkos::deep_copy(HostCells(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
    return out;
  }

  long long num_fluid_cells() const override { return fluid_cells_; }

  void set_body_force(double fx, double fy, double fz) override {
    force_[0] = fx;
    force_[1] = fy;
    force_[2] = S::dim == 3 ? fz : 0.0;
  }

  // ---- scalars -------------------------------------------------------------
  int add_scalar(double diffusivity) override {
    if (!(diffusivity > 0.0))
      throw std::invalid_argument("lattiflow::add_scalar: diffusivity must be > 0");
    if (int(scalars_.size()) >= kMaxScalars)
      throw std::runtime_error("lattiflow::add_scalar: at most " + std::to_string(kMaxScalars) +
                               " scalars are supported");
    const std::size_t need = scalar_bytes();
    const std::size_t avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error("lattiflow::add_scalar: needs " + std::to_string(need / 1073741824.0) +
                               " GiB but only " + std::to_string(avail / 1073741824.0) +
                               " GiB is free on " + Exec::name());
    const auto alloc = [&](const char* label, int n4) {
      return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), cfg_.nx,
                   cfg_.ny, cfg_.nz, n4);
    };
    ScalarField f;
    f.h = alloc("lattiflow::h", SS::Q);
    f.h_next = alloc("lattiflow::h_next", SS::Q);
    f.c = CView("lattiflow::c", cfg_.nx, cfg_.ny, cfg_.nz);
    f.diffusivity = diffusivity;
    f.omega = Real(1.0 / (diffusivity / SS::cs2 + 0.5));
    scalars_.push_back(f);
    const int s = int(scalars_.size()) - 1;
    set_scalar_uniform(0.0, s);
    return s;
  }

  int num_scalars() const override { return int(scalars_.size()); }
  double scalar_diffusivity(int s) const override {
    return field(s, "scalar_diffusivity").diffusivity;
  }

  void set_scalar_uniform(double value, int s) override {
    ScalarField& sc = field(s, "set_scalar_uniform");
    fill_scalar<S, SS, Exec>(sc.h, sc.h_next, sc.c, f_, ScalarView(), value, force_);
    Kokkos::fence();
  }

  void set_scalar(const std::vector<double>& values, int s) override {
    ScalarField& sc = field(s, "set_scalar");
    if (values.size() != std::size_t(cells_))
      throw std::invalid_argument("lattiflow::set_scalar: got " + std::to_string(values.size()) +
                                  " values, expected nx*ny*nz = " + std::to_string(cells_));
    HostScalar hv(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz);
    auto dv = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    fill_scalar<S, SS, Exec>(sc.h, sc.h_next, sc.c, f_, dv, 0.0, force_);
    Kokkos::fence();
  }

  std::vector<double> scalar(int s) const override {
    const ScalarField& sc = field(s, "scalar");
    std::vector<double> out(static_cast<std::size_t>(cells_));
    ScalarView d("lattiflow::scalar", cfg_.nx, cfg_.ny, cfg_.nz);
    compute_scalar<SS, Exec>(sc.h, flags_, table_, d, s);
    Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
    return out;
  }

  double total_scalar(int s) const override {
    const ScalarField& sc = field(s, "total_scalar");
    return sum_populations<SS, Exec>(sc.h, flags_);
  }

  // ---- buoyancy --------------------------------------------------------------
  void set_gravity(double gx, double gy, double gz) override {
    gravity_[0] = gx;
    gravity_[1] = gy;
    gravity_[2] = S::dim == 3 ? gz : 0.0;
  }

  void set_buoyancy(int s, double expansion, double reference) override {
    ScalarField& sc = field(s, "set_buoyancy");
    sc.expansion = expansion;
    sc.reference = reference;
    // The stored per-cell value is only kept up to date for buoyant scalars:
    // refresh it from the populations.
    compute_scalar<SS, Exec>(sc.h, flags_, table_, sc.c, s);
    Kokkos::fence();
  }

  // ---- time stepping -----------------------------------------------------
  void run(int steps) override {
    if (steps < 0) throw std::invalid_argument("lattiflow::run: steps must be >= 0");
    Kokkos::fence();
    Kokkos::Timer timer;
    advance(steps);
    Kokkos::fence();
    finish_run(steps, timer.seconds());
  }

  long long time_step() const override { return time_step_; }

  // ---- results -----------------------------------------------------------
  std::vector<double> density() const override {
    std::vector<double> out(static_cast<std::size_t>(cells_));
    ScalarView d_rho("lattiflow::rho", cfg_.nx, cfg_.ny, cfg_.nz);
    if (phase_on_)
      phase_outputs(ScalarView(), d_rho, ScalarView(), VectorView());
    else
      compute_moments<S, Exec>(f_, flags_, table_, forcing(), d_rho, VectorView(), viscosity());
    Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d_rho);
    return out;
  }

  std::vector<double> velocity() const override {
    std::vector<double> out(static_cast<std::size_t>(cells_) * S::dim);
    VectorView d_u("lattiflow::u", S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
    if (phase_on_)
      phase_outputs(ScalarView(), ScalarView(), ScalarView(), d_u);
    else
      compute_moments<S, Exec>(f_, flags_, table_, forcing(), ScalarView(), d_u, viscosity());
    Kokkos::deep_copy(HostVector(out.data(), S::dim, cfg_.nx, cfg_.ny, cfg_.nz), d_u);
    return out;
  }

  double total_mass() const override {
    if (phase_on_) {  // sum of rho(phi) over fluid cells
      const std::vector<double> r = density();
      double m = 0.0;
      for (std::size_t c = 0; c < r.size(); ++c)
        if (ids_host_.empty() || !is_boundary(ids_host_[c])) m += r[c];
      return m;
    }
    return sum_populations<S, Exec>(f_, flags_);
  }

  // ---- full state ----------------------------------------------------------
  using PopsView = Kokkos::View<double****, Kokkos::LayoutRight, DeviceT>;
  using HostPops = Kokkos::View<double****, Kokkos::LayoutRight, Kokkos::HostSpace,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  std::vector<double> populations(int which) const override {
    const FView& src = which < 0 ? f_ : field(which, "populations").h;
    const int q = int(src.extent(3));
    std::vector<double> out(std::size_t(cells_) * q);
    PopsView d("lattiflow::pops", cfg_.nx, cfg_.ny, cfg_.nz, q);
    copy_populations<Exec>(d, src);
    Kokkos::fence();
    Kokkos::deep_copy(HostPops(out.data(), cfg_.nx, cfg_.ny, cfg_.nz, q), d);
    return out;
  }

  void set_populations(const std::vector<double>& values, int which) override {
    FView dst = which < 0 ? f_ : field(which, "set_populations").h;
    const int q = int(dst.extent(3));
    if (values.size() != std::size_t(cells_) * q)
      throw std::invalid_argument("lattiflow::set_populations: got " +
                                  std::to_string(values.size()) + " values, expected nx*ny*nz*" +
                                  std::to_string(q));
    HostPops h(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz, q);
    auto d = Kokkos::create_mirror_view_and_copy(Mem(), h);
    copy_populations<Exec>(dst, d);
    if (which >= 0) {
      // The buoyancy force reads C from the previous step; C = sum_i h_i of the
      // populations entering this step (collision conserves the sum).
      auto c = scalars_[which].c;
      Kokkos::parallel_for(
          "lattiflow::scalar_from_populations",
          Kokkos::MDRangePolicy<Exec, Kokkos::Rank<3>>({0, 0, 0}, {cfg_.nx, cfg_.ny, cfg_.nz}),
          KOKKOS_LAMBDA(const int x, const int y, const int z) {
            Real s = 0;
            for (int i = 0; i < q; ++i) s += dst(x, y, z, i);
            c(x, y, z) = s;
          });
    }
    Kokkos::fence();
  }

  void set_tau(double tau) override {
    if (!(tau > 0.5))
      throw std::invalid_argument("lattiflow::set_tau: tau must be > 0.5 (got " +
                                  std::to_string(tau) + ")");
    cfg_.tau = tau;
    omega_ = Real(1.0 / tau);
  }

  void set_scalar_diffusivity(int s, double diffusivity) override {
    if (!(diffusivity > 0.0))
      throw std::invalid_argument("lattiflow::set_scalar_diffusivity: diffusivity must be > 0");
    ScalarField& sc = field(s, "set_scalar_diffusivity");
    sc.diffusivity = diffusivity;
    sc.omega = Real(1.0 / (diffusivity / SS::cs2 + 0.5));
  }

  // ---- zero-copy views ---------------------------------------------------------
  DeviceArray device_populations(int which) override {
    const FView& src = which < 0 ? f_ : field(which, "device_populations").h;
    return view_of(src, int(sizeof(Real) * 8));
  }

  DeviceArray device_density() override {
    if (!out_rho_.data()) out_rho_ = ScalarView("lattiflow::rho_out", cfg_.nx, cfg_.ny, cfg_.nz);
    if (phase_on_)
      phase_outputs(ScalarView(), out_rho_, ScalarView(), VectorView());
    else
      compute_moments<S, Exec>(f_, flags_, table_, forcing(), out_rho_, VectorView(), viscosity());
    Kokkos::fence();
    return view_of(out_rho_, 64);
  }

  DeviceArray device_velocity() override {
    if (!out_u_.data()) out_u_ = VectorView("lattiflow::u_out", S::dim, cfg_.nx, cfg_.ny, cfg_.nz);
    if (phase_on_)
      phase_outputs(ScalarView(), ScalarView(), ScalarView(), out_u_);
    else
      compute_moments<S, Exec>(f_, flags_, table_, forcing(), ScalarView(), out_u_, viscosity());
    Kokkos::fence();
    return view_of(out_u_, 64);
  }

  DeviceArray device_scalar(int s) override {
    const ScalarField& sc = field(s, "device_scalar");
    ScalarView& out = out_c_[s];
    if (!out.data()) out = ScalarView("lattiflow::scalar_out", cfg_.nx, cfg_.ny, cfg_.nz);
    compute_scalar<SS, Exec>(sc.h, flags_, table_, out, s);
    Kokkos::fence();
    return view_of(out, 64);
  }

  // ---- point probes ------------------------------------------------------------
  std::vector<double> probe(const std::vector<std::array<int, 3>>& cells) const override {
    if (phase_on_) throw std::logic_error("lattiflow::probe: not available with a phase field");
    const CellsView d = cells_on_device(cells, "probe");
    ProbeView out("lattiflow::probes", 1, d.extent(0), probe_values());
    record_probes(d, out, 0);
    return to_host(out);
  }

  std::vector<double> run_probes(int steps, const std::vector<std::array<int, 3>>& cells,
                                 int every) override {
    if (steps < 0) throw std::invalid_argument("lattiflow::run_probes: steps must be >= 0");
    if (every < 1) throw std::invalid_argument("lattiflow::run_probes: every must be >= 1");
    if (phase_on_) throw std::logic_error("lattiflow::run_probes: not available with a phase field");
    const CellsView d = cells_on_device(cells, "run_probes");
    const int samples = steps / every;
    ProbeView out("lattiflow::probe_series", samples, d.extent(0), probe_values());
    Kokkos::fence();
    Kokkos::Timer timer;
    for (int k = 0; k < samples; ++k) {
      advance(every);
      record_probes(d, out, k);
    }
    advance(steps - samples * every);
    Kokkos::fence();
    finish_run(steps, timer.seconds());
    return to_host(out);
  }

  // ---- two-phase flow (phase_field.hpp, phase_step.hpp) ------------------------
  void add_phase_field(const PhaseField& p) override {
    const auto positive = [](double v, const char* name) {
      if (!(v > 0.0))
        throw std::invalid_argument(std::string("lattiflow::add_phase_field: ") + name +
                                    " must be > 0 (got " + std::to_string(v) + ")");
    };
    positive(p.rho_light, "rho_light");
    positive(p.rho_heavy, "rho_heavy");
    positive(p.nu_light, "nu_light");
    positive(p.nu_heavy, "nu_heavy");
    positive(p.width, "width");
    positive(p.mobility, "mobility");
    if (!(p.sigma >= 0.0))
      throw std::invalid_argument("lattiflow::add_phase_field: sigma must be >= 0");
    phase_ = p;
    if (phase_on_) return;  // new parameters, same state
    const std::size_t need = phase_bytes(), avail = free_device_bytes<Exec>();
    if (need > avail)
      throw std::runtime_error("lattiflow::add_phase_field: needs " +
                               std::to_string(need / 1073741824.0) + " GiB but only " +
                               std::to_string(avail / 1073741824.0) + " GiB is free on " +
                               Exec::name());
    const auto alloc = [&](const char* label) {
      return FView(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), cfg_.nx,
                   cfg_.ny, cfg_.nz, S::Q);
    };
    ph_h_ = alloc("lattiflow::phase_h");
    ph_h_next_ = alloc("lattiflow::phase_h_next");
    ph_phi_ = CView("lattiflow::phase_phi", cfg_.nx, cfg_.ny, cfg_.nz);
    ph_p_ = CView("lattiflow::phase_p", cfg_.nx, cfg_.ny, cfg_.nz);
    for (auto& u : ph_u_) u = CView("lattiflow::phase_u", cfg_.nx, cfg_.ny, cfg_.nz);
    phase_on_ = true;
    set_phase(std::vector<double>(std::size_t(cells_), 0.0));
  }

  bool has_phase_field() const override { return phase_on_; }

  void set_phase(const std::vector<double>& values,
                 const std::vector<double>& pressure = {}) override {
    phase_check("set_phase");
    for (const auto* v : {&values, &pressure})
      if (v->size() != std::size_t(cells_) && !(v == &pressure && v->empty()))
        throw std::invalid_argument("lattiflow::set_phase: got " + std::to_string(v->size()) +
                                    " values, expected nx*ny*nz = " + std::to_string(cells_));
    HostScalar hv(const_cast<double*>(values.data()), cfg_.nx, cfg_.ny, cfg_.nz);
    auto dv = Kokkos::create_mirror_view_and_copy(Mem(), hv);
    decltype(dv) dp;
    if (!pressure.empty())
      dp = Kokkos::create_mirror_view_and_copy(
          Mem(), HostScalar(const_cast<double*>(pressure.data()), cfg_.nx, cfg_.ny, cfg_.nz));
    fill_phase<S, Exec>(f_, f_next_, ph_h_, ph_h_next_, ph_phi_, ph_p_, ph_u_, flags_, dv, dp,
                        phase_params());
    Kokkos::fence();
    time_step_ = 0;
  }

  std::vector<double> phase() const override {
    phase_check("phase");
    std::vector<double> out(static_cast<std::size_t>(cells_));
    ScalarView d("lattiflow::phi", cfg_.nx, cfg_.ny, cfg_.nz);
    phase_outputs(d, ScalarView(), ScalarView(), VectorView());
    Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
    return out;
  }

  std::vector<double> pressure() const override {
    if (!phase_on_) {
      std::vector<double> out = density();
      for (double& v : out) v /= 3.0;
      return out;
    }
    std::vector<double> out(static_cast<std::size_t>(cells_));
    ScalarView d("lattiflow::p", cfg_.nx, cfg_.ny, cfg_.nz);
    phase_outputs(ScalarView(), ScalarView(), d, VectorView());
    Kokkos::deep_copy(HostScalar(out.data(), cfg_.nx, cfg_.ny, cfg_.nz), d);
    return out;
  }

  // ---- performance -------------------------------------------------------
  double last_run_seconds() const override { return last_seconds_; }
  double last_mlups() const override { return last_mlups_; }

 private:
  // Lattice directions for the link fractions.
  static detail::Directions dirs() {
    detail::Directions d;
    d.q = S::Q;
    for (int i = 0; i < S::Q; ++i) d.c.push_back({S::cx(i), S::cy(i), S::cz(i)});
    return d;
  }

  // Mark a rasterised body as a new wall id; with interpolated bounce-back,
  // record the link fractions of the fluid cells next to it.
  CellId add_body(const detail::Raster& r, const GeometryOptions& o) {
    if (r.inside.empty())
      throw std::invalid_argument("lattiflow::add_geometry: the body covers no cell centre (check "
                                  "its placement and size)");
    const CellId id = add_boundary({BoundaryType::Wall});
    if (ids_host_.empty()) ids_host_.assign(std::size_t(cells_), kFluid);
    for (std::int64_t c : r.inside) ids_host_[std::size_t(c)] = id;
    if (o.method != WallMethod::Staircase) {  // Auto / Interpolated for a static body
      for (const auto& L : r.links) {
        if (is_boundary(ids_host_[std::size_t(L.cell)])) continue;
        auto [it, added] = link_rows_.try_emplace(L.cell, int(link_qs_.size()));
        if (added) {
          link_qs_.emplace_back();
          link_qs_.back().fill(-1.0f);
        }
        link_qs_[it->second][L.dir] = L.q;
      }
    }
    long long fluid = 0, special = 0;
    for (CellId c : ids_host_) {
      if (c != kFluid) ++special;
      if (!is_boundary(c)) ++fluid;
    }
    fluid_cells_ = fluid;
    has_boundaries_ = special > 0;
    upload_ids();
    upload_links();
    return id;
  }

  void upload_ids() {
    HostCells h(ids_host_.data(), cfg_.nx, cfg_.ny, cfg_.nz);
    auto d = Kokkos::create_mirror_view_and_copy(Mem(), h);  // C order on the device
    copy_cells<Exec>(flags_, d);                             // -> device layout
    Kokkos::fence();
  }

  void upload_links() {
    if (link_qs_.empty()) return;
    std::vector<int> rows(std::size_t(cells_), -1);
    for (const auto& [cell, row] : link_rows_) rows[std::size_t(cell)] = row;
    Kokkos::View<int***, Kokkos::LayoutRight, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        hr(rows.data(), cfg_.nx, cfg_.ny, cfg_.nz);
    auto dr = Kokkos::create_mirror_view_and_copy(Mem(), hr);
    link_row_ = LinkIdx("lattiflow::link_row", cfg_.nx, cfg_.ny, cfg_.nz);
    copy_cells<Exec>(link_row_, dr);
    link_q_ = LinkQ("lattiflow::link_q", link_qs_.size(), S::Q);
    auto hq = Kokkos::create_mirror_view(link_q_);
    for (std::size_t r = 0; r < link_qs_.size(); ++r)
      for (int i = 0; i < S::Q; ++i) hq(r, i) = link_qs_[r][i];
    Kokkos::deep_copy(link_q_, hq);
    Kokkos::fence();
  }

  struct ScalarField {
    FView h, h_next;
    CView c;  // value per cell, kept up to date for buoyant scalars
    double diffusivity = 0.0;
    double expansion = 0.0, reference = 0.0;
    Real omega = 1;
  };

  // Body force + buoyancy as passed to the kernels.
  ForcingT forcing() const {
    ForcingT F;
    double f[3] = {force_[0], force_[1], force_[2]};
    const bool gravity = gravity_[0] != 0.0 || gravity_[1] != 0.0 || gravity_[2] != 0.0;
    for (int s = 0; gravity && s < int(scalars_.size()); ++s) {
      const ScalarField& sf = scalars_[s];
      if (sf.expansion == 0.0) continue;
      F.n = s + 1;
      for (int k = 0; k < 3; ++k) {
        const double b = -gravity_[k] * sf.expansion;  // F += b (C - C0)
        F.b[s][k] = Real(b);
        f[k] -= b * sf.reference;
      }
    }
    for (int s = 0; s < F.n; ++s) F.c[s] = scalars_[s].c;
    for (int k = 0; k < 3; ++k) F.f[k] = Real(f[k]);
    if (!ibm_.empty()) {
      F.ibm = true;
      for (int k = 0; k < 3; ++k) F.ib[k] = ib_field_[k];
    }
    return F;
  }

  // The time loop (docs/algorithms/time_step.md). One step:
  //   1. IBM force of the immersed bodies          ibm_forcing()
  //   2. stream, boundaries, moments, collision and scalars of every cell,
  //      in one fused pass                         stream_collide()
  //   3. swap the buffers: f* at t + 1 becomes the input of the next step
  //   4. move the immersed bodies                  ibm_move()
  template <bool General, bool Scalars, class Model>
  void run_steps(int steps, const Model& model) {
    const ForcingT F = forcing();
    for (int step = 0; step < steps; ++step) {
      if (!ibm_.empty()) ibm_forcing(F);
      stream_collide<General, Scalars>(F, model);
      swap_buffers();
      if (!ibm_.empty()) ibm_move();
    }
  }

  // Steps 1 - 5 of time_step.hpp on every cell: f_ (time t) -> f_next_ (t + 1).
  template <bool General, bool Scalars, class Model>
  void stream_collide(const ForcingT& F, const Model& model) {
    using Kernel = StreamCollide<S, Real, FView, FlagView, TableView, ForcingT, ScalarSetT,
                                 LinkIdx, LinkQ, General, Scalars, Model>;
    ScalarSetT set;
    set.n = int(scalars_.size());
    for (int s = 0; s < set.n; ++s) {
      set.h_in[s] = scalars_[s].h;
      set.h_out[s] = scalars_[s].h_next;
      set.omega[s] = scalars_[s].omega;
      if (s < F.n) set.c_out[s] = scalars_[s].c;  // only buoyant scalars need C stored
    }
    Kokkos::parallel_for(
        "lattiflow::stream_collide", Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>>(0, cells_),
        Kernel{f_, f_next_, flags_, table_, F, set, link_row_, link_q_, omega_, cfg_.nx, cfg_.ny,
               cfg_.nz, model});
  }

  void swap_buffers() {
    std::swap(f_, f_next_);
    for (auto& sc : scalars_) std::swap(sc.h, sc.h_next);
  }

  // run() without the fences and the bookkeeping of finish_run().
  // The default BGK without LES runs the plain collide() (BgkOnly).
  void advance(int steps) {
    if (cfg_.collision == Collision::BGK && cfg_.smagorinsky == 0.0)
      advance(steps, BgkOnly{});
    else
      advance(steps, CollisionModel<Real>{cfg_.collision, Real(cfg_.trt_lambda),
                                          Real(cfg_.smagorinsky * cfg_.smagorinsky)});
  }

  template <class Model>
  void advance(int steps, const Model& model) {
    if (phase_on_) {
      run_phase_steps(steps, model);
      return;
    }
    const bool general = has_boundaries_ || !scalars_.empty() || !ibm_.empty() ||
                         force_[0] != 0.0 || force_[1] != 0.0 || force_[2] != 0.0;
    if (!scalars_.empty())
      run_steps<true, true>(steps, model);
    else if (general)
      run_steps<true, false>(steps, model);
    else
      run_steps<false, false>(steps, model);
  }

  // ---- two-phase flow ----------------------------------------------------------
  std::size_t phase_bytes() const {
    return std::size_t(cells_) * (2 * S::Q * sizeof(Real) + 5 * sizeof(Real));
  }

  void phase_check(const char* what) const {
    if (!phase_on_)
      throw std::logic_error(std::string("lattiflow::") + what + ": call add_phase_field() first");
  }

  PhaseParams<Real> phase_params() const {
    const PhaseField& p = phase_;
    PhaseParams<Real> pp;
    pp.rho_l = Real(p.rho_light);
    pp.rho_h = Real(p.rho_heavy);
    pp.nu_l = Real(p.nu_light);
    pp.nu_h = Real(p.nu_heavy);
    pp.beta = Real(12.0 * p.sigma / p.width);
    pp.kappa = Real(1.5 * p.sigma * p.width);
    pp.four_over_w = Real(4.0 / p.width);
    pp.omega_phi = Real(1.0 / (3.0 * p.mobility + 0.5));
    for (int k = 0; k < 3; ++k) {
      pp.g[k] = Real(gravity_[k]);
      pp.f[k] = Real(force_[k]);
    }
    return pp;
  }

  // What the two-phase step does not support (checked before every run).
  void phase_check_support() const {
    const auto no = [](const char* what) {
      throw std::logic_error(std::string("lattiflow::run: ") + what +
                             " cannot be combined with a phase field");
    };
    if (!scalars_.empty()) no("scalars");
    if (!ibm_.empty()) no("immersed (IBM) bodies");
    if (!link_qs_.empty()) no("interpolated bounce-back bodies (use WallMethod::Staircase)");
    if (cfg_.smagorinsky != 0.0) no("the Smagorinsky model");
    for (CellId c : ids_host_) {
      if (c >= kFirstPorousId) no("porous zones");
      if (is_boundary(c) && table_host_(c).type == kBcPressure) no("Pressure boundaries");
    }
  }

  void phase_outputs(const ScalarView& phi, const ScalarView& rho, const ScalarView& p,
                     const VectorView& u) const {
    compute_phase_outputs<S, Exec>(ph_phi_, ph_p_, ph_u_, flags_, table_, phase_params(), phi, rho,
                                   p, u);
    Kokkos::fence();
  }

  // The two-phase time loop (docs/algorithms/phase_step.md). One step:
  //   1. phi = sum_i h_i after streaming                PhaseSum
  //   2. stream g and h, interface forces, collisions   PhaseStreamCollide
  //   3. swap the buffers of g and h
  template <class Model>
  void run_phase_steps(int steps, const Model& model) {
    phase_check_support();
    const PhaseParams<Real> pp = phase_params();
    const Kokkos::RangePolicy<Exec, Kokkos::IndexType<index_t>> cells(0, cells_);
    using Sum = PhaseSum<S, Real, FView, CView, FlagView>;
    using Step = PhaseStreamCollide<S, Real, FView, CView, FlagView, TableView, Model>;
    for (int step = 0; step < steps; ++step) {
      Kokkos::parallel_for("lattiflow::phase_sum", cells,
                           Sum{ph_h_, flags_, ph_phi_, cfg_.nx, cfg_.ny, cfg_.nz});
      Kokkos::parallel_for("lattiflow::phase_stream_collide", cells,
                           Step{f_, ph_h_, f_next_, ph_h_next_, ph_phi_, flags_, table_, pp, ph_p_,
                                ph_u_[0], ph_u_[1], ph_u_[2], cfg_.nx, cfg_.ny, cfg_.nz, model});
      std::swap(f_, f_next_);
      std::swap(ph_h_, ph_h_next_);
    }
  }

  void finish_run(int steps, double seconds) {
    last_seconds_ = seconds;
    last_mlups_ = (steps > 0 && last_seconds_ > 0)
                      ? double(fluid_cells_) * steps / last_seconds_ / 1.0e6
                      : 0.0;
    time_step_ += steps;
  }

  // ---- zero-copy views and probes ---------------------------------------------
  template <class View>
  DeviceArray view_of(const View& v, int bits) const {
    DeviceArray a;
    a.data = v.data();
    a.bits = bits;
    for (int k = 0; k < int(View::rank); ++k) {
      a.shape.push_back(std::int64_t(v.extent(k)));
      a.strides.push_back(std::int64_t(v.stride(k)));
    }
    a.gpu = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (std::is_same_v<Exec, Kokkos::Cuda>) a.device_id = Exec().cuda_device();
#endif
    return a;
  }

  // Probe cells (x, y, z) on the device; probe series (sample, cell, value).
  using CellsView = Kokkos::View<int* [3], Kokkos::LayoutRight, DeviceT>;
  using ProbeView = Kokkos::View<double***, Kokkos::LayoutRight, DeviceT>;

  int probe_values() const { return 1 + S::dim + int(scalars_.size()); }

  CellsView cells_on_device(const std::vector<std::array<int, 3>>& cells, const char* what) const {
    for (const auto& c : cells)
      if (c[0] < 0 || c[0] >= cfg_.nx || c[1] < 0 || c[1] >= cfg_.ny || c[2] < 0 ||
          c[2] >= cfg_.nz)
        throw std::out_of_range(std::string("lattiflow::") + what + ": cell (" +
                                std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " +
                                std::to_string(c[2]) + ") is outside the grid");
    CellsView d("lattiflow::probe_cells", cells.size());
    Kokkos::View<const int* [3], Kokkos::LayoutRight, Kokkos::HostSpace,
                 Kokkos::MemoryTraits<Kokkos::Unmanaged>>
        h(cells.empty() ? nullptr : cells[0].data(), cells.size());
    Kokkos::deep_copy(d, h);
    return d;
  }

  void record_probes(const CellsView& cells, const ProbeView& out, int sample) const {
    Kokkos::Array<FView, kMaxScalars> h;
    for (int s = 0; s < int(scalars_.size()); ++s) h[s] = scalars_[s].h;
    probe_cells<S, SS, Exec>(f_, h, int(scalars_.size()), flags_, table_, forcing(), viscosity(),
                             cells, Kokkos::subview(out, sample, Kokkos::ALL, Kokkos::ALL));
  }

  static std::vector<double> to_host(const ProbeView& out) {
    std::vector<double> res(out.size());
    Kokkos::deep_copy(Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace,
                                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
                          res.data(), out.extent(0), out.extent(1), out.extent(2)),
                      out);
    return res;
  }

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
    double inertia[3];    // volume * change of velocity in the last step
    double c0[3];         // centre when the body was added
    bool spring;          // spring-mounted: free axes follow dyn
    SpringBody dyn;
    std::vector<BodyRecord> history;  // spring-mounted bodies: one record per step
  };

  static bool moving(const GeometryOptions& o) {
    for (int a = 0; a < 3; ++a)
      if (o.velocity[a] != 0.0 || o.angular_velocity[a] != 0.0) return true;
    return o.spring.mass > 0;
  }

  static bool uses_ibm(const GeometryOptions& o) {
    if (o.method == WallMethod::IBM) return true;
    if (!moving(o)) return false;
    if (o.method == WallMethod::Auto) return true;
    throw std::invalid_argument("lattiflow::add_geometry: a moving body needs WallMethod::IBM (or "
                                "Auto)");
  }

  static void set_motion(BodyState& s, std::array<double, 3> v, std::array<double, 3> w) {
    for (int a = 0; a < 3; ++a) {
      s.V[a] = (S::dim == 2 && a == 2) ? 0.0 : v[a];
      s.W[a] = (S::dim == 2 && a < 2) ? 0.0 : w[a];
    }
    step_rotation(s);
  }

  IbmBody& ibm_body(CellId id, const char* what) {
    return const_cast<IbmBody&>(std::as_const(*this).ibm_body(id, what));
  }
  const IbmBody& ibm_body(CellId id, const char* what) const {
    for (const auto& b : ibm_)
      if (b.id == id) return b;
    throw std::invalid_argument(std::string("lattiflow::") + what + ": id " + std::to_string(int(id)) +
                                " is not a body added with the immersed boundary method");
  }

  CellId add_ibm_body(const MarkerSet& ms, const detail::Raster& r, const GeometryOptions& o) {
    if (ms.pos.empty()) throw std::invalid_argument("lattiflow::add_geometry: the body has no surface");
    if (o.spring.mass > 0) check_spring(o.spring);
    // current markers of the other bodies (they may have moved)
    std::vector<std::array<double, 3>> pos;
    std::vector<double> w;
    std::vector<int> body;
    if (ib_pos_.extent(0) > 0) {
      auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_pos_);
      auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_w_);
      auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_body_);
      for (std::size_t m = 0; m < hp.extent(0); ++m) {
        pos.push_back({hp(m, 0), hp(m, 1), hp(m, 2)});
        w.push_back(hw(m));
        body.push_back(hb(m));
      }
    }
    IbmBody b{};
    b.id = add_boundary({BoundaryType::Wall});  // an id only: no cell is marked
    double area = 0;
    for (std::size_t m = 0; m < ms.pos.size(); ++m) {
      area += ms.weight[m];
      for (int a = 0; a < 3; ++a) b.s.c[a] += ms.weight[m] * ms.pos[m][a];
      pos.push_back(ms.pos[m]);
      w.push_back(ms.weight[m]);
      body.push_back(int(ibm_.size()));
    }
    for (int a = 0; a < 3; ++a) b.s.c[a] /= area;
    for (const auto& p : ms.pos)
      b.radius = std::max(b.radius, std::hypot(p[0] - b.s.c[0], p[1] - b.s.c[1],
                                               S::dim == 3 ? p[2] - b.s.c[2] : 0.0));
    set_motion(b.s, o.velocity, o.angular_velocity);
    b.volume = double(r.inside.size());
    for (int a = 0; a < 3; ++a) b.v_last[a] = b.s.V[a];
    for (int a = 0; a < 3; ++a) b.c0[a] = b.s.c[a];
    if (o.spring.mass > 0) set_spring(b, o.spring);
    ibm_.push_back(b);
    upload_markers(pos, w, body);
    return b.id;
  }

  // Spring mount (spring.hpp); the fluid inside the body (density 1,
  // volume = cells inside) moves with it.
  static void check_spring(const SpringMount& sp) {
    if (sp.stiffness < 0 || sp.damping < 0)
      throw std::invalid_argument("lattiflow::add_geometry: spring stiffness and damping must be >= 0");
  }
  void set_spring(IbmBody& b, const SpringMount& sp) {
    b.spring = true;
    has_springs_ = true;
    b.dyn.m = sp.mass;
    b.dyn.m_fluid = b.volume;
    b.dyn.k = sp.stiffness;
    b.dyn.c = 2 * sp.damping * std::sqrt(sp.stiffness * sp.mass);
    for (int a = 0; a < 3; ++a) {
      b.dyn.free[a] = sp.dof[a] && a < S::dim;
      b.dyn.v[a] = b.s.V[a];
    }
  }

  void upload_markers(const std::vector<std::array<double, 3>>& pos, const std::vector<double>& w,
                      const std::vector<int>& body) {
    const std::size_t n = pos.size();
    ib_pos_ = MView("lattiflow::ibm_pos", n);
    ib_pos_used_ = MView("lattiflow::ibm_pos_used", n);
    ib_force_ = MView("lattiflow::ibm_force", n);
    ib_dforce_ = MView("lattiflow::ibm_dforce", n);
    ib_w_ = WView("lattiflow::ibm_weight", n);
    ib_body_ = IView("lattiflow::ibm_body", n);
    ib_state_ = BView("lattiflow::ibm_state", ibm_.size());
    ib_state_host_ = Kokkos::create_mirror_view(ib_state_);
    if (n == 0) {
      for (auto& f : ib_field_) f = CView();
      ib_mom_ = FView();
      return;
    }
    auto hp = Kokkos::create_mirror_view(ib_pos_);
    auto hw = Kokkos::create_mirror_view(ib_w_);
    auto hb = Kokkos::create_mirror_view(ib_body_);
    for (std::size_t m = 0; m < n; ++m) {
      for (int a = 0; a < 3; ++a) hp(m, a) = pos[m][a];
      hw(m) = w[m];
      hb(m) = body[m];
    }
    Kokkos::deep_copy(ib_pos_, hp);
    Kokkos::deep_copy(ib_pos_used_, hp);
    Kokkos::deep_copy(ib_w_, hw);
    Kokkos::deep_copy(ib_body_, hb);
    if (ib_field_[0].extent(0) == 0) {
      for (auto& f : ib_field_) f = CView("lattiflow::ibm_field", cfg_.nx, cfg_.ny, cfg_.nz);
      ib_mom_ = FView("lattiflow::ibm_moments", cfg_.nx, cfg_.ny, cfg_.nz, 4);
    }
  }

  // IBM force field for this step (F carries the field views).
  void ibm_forcing(const ForcingT& F) {
    for (std::size_t b = 0; b < ibm_.size(); ++b) {
      IbmBody& body = ibm_[b];
      ib_state_host_(b) = body.s;
      for (int a = 0; a < 3; ++a) {
        body.inertia[a] = body.volume * (body.s.V[a] - body.v_last[a]);
        body.v_last[a] = body.s.V[a];
      }
    }
    Kokkos::deep_copy(ib_state_, ib_state_host_);
    for (auto& f : ib_field_) Kokkos::deep_copy(f, Real(0));
    Kokkos::deep_copy(ib_force_, 0.0);
    // moments without the IBM force in a box around each body
    ForcingT other = F;
    other.ibm = false;
    using Moments = IbmMoments<S, Real, FView, FlagView, ForcingT, FView>;
    const int n[3] = {cfg_.nx, cfg_.ny, cfg_.nz};
    for (const IbmBody& body : ibm_) {
      int lo[3], size[3] = {1, 1, 1};
      for (int a = 0; a < S::dim; ++a) {
        lo[a] = int(std::floor(body.s.c[a] - body.radius)) - 3;
        size[a] = std::min(n[a], int(std::ceil(body.s.c[a] + body.radius)) + 4 - lo[a]);
      }
      if (S::dim == 2) lo[2] = 0;
      Kokkos::parallel_for("lattiflow::ibm_moments",
                           Kokkos::RangePolicy<Exec>(0, size[0] * size[1] * size[2]),
                           Moments{f_, flags_, other, ib_mom_, lo[0], lo[1], lo[2], size[0],
                                   size[1], cfg_.nx, cfg_.ny, cfg_.nz});
    }
    const Kokkos::RangePolicy<Exec> markers(0, int(ib_pos_.extent(0)));
    using Interp = IbmInterpolate<S::dim, FView, CView, MView, IView, BView>;
    using Spread = IbmSpread<S::dim, Real, MView, WView, CView>;
    for (int it = 0; it < kIbmIterations; ++it) {
      Kokkos::parallel_for("lattiflow::ibm_interpolate", markers,
                           Interp{ib_mom_, ib_field_[0], ib_field_[1], ib_field_[2], ib_pos_,
                                  ib_body_, ib_state_, ib_force_, ib_dforce_, cfg_.nx, cfg_.ny,
                                  cfg_.nz});
      Kokkos::parallel_for("lattiflow::ibm_spread", markers,
                           Spread{ib_pos_, ib_dforce_, ib_w_, ib_field_[0], ib_field_[1],
                                  ib_field_[2], cfg_.nx, cfg_.ny, cfg_.nz});
    }
  }

  // Move markers and centres over the step just taken; keep the positions
  // the forces were computed at for boundary_force().
  void ibm_move() {
    Kokkos::deep_copy(ib_pos_used_, ib_pos_);
    if (has_springs_) spring_step();
    Kokkos::parallel_for("lattiflow::ibm_move", Kokkos::RangePolicy<Exec>(0, int(ib_pos_.extent(0))),
                         IbmMove<MView, IView, BView>{ib_pos_, ib_body_, ib_state_});
    for (auto& b : ibm_)
      for (int a = 0; a < 3; ++a) b.s.c[a] += b.s.V[a];
    if (has_springs_)
      for (auto& b : ibm_)
        for (int a = 0; a < 3; ++a)
          if (b.spring && b.dyn.free[a]) b.s.V[a] = b.dyn.v[a];
  }

  // Spring-mounted bodies: advance the dynamics (spring.hpp) over the step
  // just taken under the IBM force of that step, and put the displacement of
  // the step in V for IbmMove (ibm_move() then restores the velocity).
  void spring_step() {
    const Kokkos::RangePolicy<Exec> markers(0, int(ib_pos_.extent(0)));
    for (std::size_t b = 0; b < ibm_.size(); ++b) {
      IbmBody& body = ibm_[b];
      if (!body.spring) continue;
      double F[3] = {0, 0, 0}, dx[3], Fh[3];
      Kokkos::parallel_reduce("lattiflow::ibm_body_force", markers,
                              IbmBodyForce<MView, WView, IView>{ib_force_, ib_w_, ib_body_, int(b)}, F);
      body.dyn.step(F, 1.0, dx, Fh);
      BodyRecord rec;
      for (int a = 0; a < 3; ++a) {
        if (body.dyn.free[a]) {
          body.s.V[a] = dx[a];
          body.inertia[a] = Fh[a] - F[a];  // m_f times the previous acceleration
        }
        rec.displacement[a] = body.s.c[a] + body.s.V[a] - body.c0[a];
        rec.velocity[a] = body.dyn.free[a] ? body.dyn.v[a] : body.s.V[a];
        rec.force[a] = F[a] + body.inertia[a];
      }
      body.history.push_back(rec);
      ib_state_host_(b) = body.s;
    }
    Kokkos::deep_copy(ib_state_, ib_state_host_);
  }

  std::array<double, 6> ibm_force(int b, std::array<double, 3> centre) const {
    auto hp = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_pos_used_);
    auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_force_);
    auto hw = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_w_);
    auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ib_body_);
    std::array<double, 6> out{};
    for (std::size_t m = 0; m < hp.extent(0); ++m) {
      if (hb(m) != b) continue;
      double f[3], r[3];
      for (int a = 0; a < 3; ++a) {
        f[a] = -hf(m, a) * hw(m);
        r[a] = hp(m, a) - centre[a];
        out[a] += f[a];
      }
      out[3] += r[1] * f[2] - r[2] * f[1];
      out[4] += r[2] * f[0] - r[0] * f[2];
      out[5] += r[0] * f[1] - r[1] * f[0];
    }
    for (int a = 0; a < 3; ++a) out[a] += ibm_[b].inertia[a];
    return out;
  }

  std::size_t scalar_bytes() const { return std::size_t(cells_) * (2 * SS::Q + 1) * sizeof(Real); }

  ScalarField& field(int s, const char* what) {
    return const_cast<ScalarField&>(std::as_const(*this).field(s, what));
  }
  const ScalarField& field(int s, const char* what) const {
    if (scalars_.empty())
      throw std::logic_error(std::string("lattiflow::") + what +
                             ": call add_scalar(diffusivity) first");
    if (s < 0 || s >= int(scalars_.size()))
      throw std::out_of_range(std::string("lattiflow::") + what + ": scalar index " +
                              std::to_string(s) + " out of range (have " +
                              std::to_string(scalars_.size()) + ")");
    return scalars_[s];
  }

  Config cfg_;
  Real omega_ = 1;
  index_t cells_ = 0;
  long long fluid_cells_ = 0;
  FView f_, f_next_;
  FlagView flags_;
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
  LinkQ link_q_;
  // Immersed-boundary bodies, their markers and the IBM force field.
  std::vector<IbmBody> ibm_;
  MView ib_pos_, ib_pos_used_, ib_force_, ib_dforce_;
  WView ib_w_;
  IView ib_body_;
  BView ib_state_;
  typename BView::host_mirror_type ib_state_host_;
  CView ib_field_[3];
  FView ib_mom_;  // (x, y, z, 4): rho and velocity without the IBM force
  bool has_springs_ = false;
  bool has_boundaries_ = false;
  double force_[3] = {0.0, 0.0, 0.0};
  double gravity_[3] = {0.0, 0.0, 0.0};
  std::vector<ScalarField> scalars_;
  // Two-phase flow: f_ / f_next_ hold the hydrodynamic g, ph_h_ the phase field.
  bool phase_on_ = false;
  PhaseField phase_;
  FView ph_h_, ph_h_next_;
  CView ph_phi_, ph_p_, ph_u_[3];  // phi, p and u of the last step
  // Output buffers of device_density() / device_velocity() / device_scalar().
  ScalarView out_rho_;
  VectorView out_u_;
  ScalarView out_c_[kMaxScalars];
  long long time_step_ = 0;
  double last_seconds_ = 0.0;
  double last_mlups_ = 0.0;
};

}  // namespace lattiflow::detail
